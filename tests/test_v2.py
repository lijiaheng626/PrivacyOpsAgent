from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from pydantic import ValidationError

from app import db, engine, model_gateway as gateway
from app.config import WORKSPACES_DIR
from app.model_gateway import IntentProposal
from app.planning_v2 import ClarificationRequired, admit_plan, compile_plan, create_plan, planner_settings

OBS = {"metadata": {"exif_count": 2, "has_gps": True}, "private_path": "/not-for-provider"}
FACES = {"boxes": [[5, 5, 30, 30]], "count": 1}


def proposal(**changes):
    return {"intent": "face_privacy", "face_scope": "all", "mode": "blur", "strength": 27,
            "keep_metadata": False, "explanation": "Protect all faces", **changes}


def envelope(content=None, finish="stop"):
    return {"choices": [{"finish_reason": finish, "message": {
        "content": json.dumps(proposal()) if content is None else content}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 50, "total_tokens": 170}}


class GatewayTests(unittest.TestCase):
    def test_agentops_is_opt_in_and_task_only(self):
        from agent.model_client import build_model_client, RuleBasedModelClient
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(planner_settings()["mode"], "rules")
            os.environ["PRIVACYOPS_USE_AGENTOPS"] = "1"
            self.assertIsInstance(build_model_client(), RuleBasedModelClient)
            body = envelope()
            body["model"] = "deepseek-flash"
            with patch.object(gateway, "agentops_key", return_value="fixture-only"), \
                    patch.object(gateway, "request_completion", return_value=body) as post:
                plan = create_plan("保护所有人脸", OBS, FACES, **planner_settings())
            self.assertEqual(post.call_count, 1)
            self.assertEqual(post.call_args.args[1], "fixture-only")
            self.assertEqual(plan["planner"]["provider_model"], "deepseek-flash")
            self.assertNotIn("fixture-only", json.dumps(plan))
            self.assertNotIn("PRIVACYOPS_LLM_API_KEY", os.environ)

    def test_bridge_rejects_wrong_provider_or_missing_key(self):
        config = ("AGENTOPS_LLM_PROVIDER=deepseek\nAGENTOPS_LLM_BASE_URL=https://api.deepseek.com/v1\n"
                  "AGENTOPS_LLM_API_KEY='fixture-only'\n")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / ".env"
            with patch.object(gateway, "AGENTOPS_ENV", path):
                path.write_text(config)
                self.assertEqual(gateway.agentops_key(), "fixture-only")
                for bad in (config.replace("api.deepseek.com", "example.org"),
                            config.replace("fixture-only", ""), config.replace("=deepseek", "=other")):
                    path.write_text(bad)
                    with self.assertRaises(ValueError):
                        gateway.agentops_key()

    def setUp(self):
        self.env = patch.dict(os.environ, {"PRIVACYOPS_LLM_API_KEY": "test-only-not-a-real-key"})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_receipt_and_data_minimization(self):
        with patch.object(gateway, "request_completion", return_value=envelope()) as http:
            parsed, receipt = gateway.propose("公开发布全部人脸模糊", OBS, FACES, "test-model")
        payload = http.call_args.args[0]
        context = json.loads(payload["messages"][1]["content"])
        self.assertEqual(set(context["observation"]), {"detected_faces", "has_gps", "has_exif"})
        self.assertNotIn("private_path", json.dumps(payload))
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(parsed.mode, "blur")
        self.assertEqual(receipt["usage"]["total_tokens"], 170)

    def test_schema_rejects_extra_tools_paths_and_coercions(self):
        for change in ({"tool": "shell"}, {"path": "/etc/passwd"}, {"strength": "27"},
                       {"strength": True}, {"strength": 100}, {"mode": "exec"}):
            with self.subTest(change=change), patch.object(
                gateway, "request_completion", return_value=envelope(json.dumps(proposal(**change)))):
                with self.assertRaises(ValidationError):
                    gateway.propose("保护所有人脸", OBS, FACES, "test-model")

    def test_invalid_or_empty_json_rejected(self):
        for content in ("", "not json", "null", "{}", "```json\n{}\n```"):
            with self.subTest(content=content), patch.object(
                gateway, "request_completion", return_value=envelope(content)):
                with self.assertRaises((ValueError, TypeError)):
                    gateway.propose("保护所有人脸", OBS, FACES, "test-model")

    def test_truncation_and_unsupported_tool_call_rejected(self):
        for reason in ("length", "tool_calls", "content_filter"):
            with self.subTest(reason=reason), patch.object(
                gateway, "request_completion", return_value=envelope(finish=reason)):
                with self.assertRaises(ValueError):
                    gateway.propose("保护所有人脸", OBS, FACES, "test-model")

    def test_provider_failure_has_no_rule_fallback(self):
        with patch.object(gateway, "request_completion", side_effect=TimeoutError("test")) as http:
            with self.assertRaises(TimeoutError):
                create_plan("保护所有人脸", OBS, FACES, "llm", "test-model")
        self.assertEqual(http.call_count, 1)

    def test_credentials_required_before_request(self):
        with patch.dict(os.environ, {"PRIVACYOPS_LLM_API_KEY": ""}), patch.object(gateway, "request_completion") as http:
            with self.assertRaises(ValueError):
                gateway.propose("保护所有人脸", OBS, FACES, "test-model")
            http.assert_not_called()

    def test_token_overrun_rejected(self):
        response = envelope()
        response["usage"]["completion_tokens"] = 513
        with patch.object(gateway, "request_completion", return_value=response):
            with self.assertRaises(ValueError):
                gateway.propose("保护所有人脸", OBS, FACES, "test-model")


class PolicyTests(unittest.TestCase):
    def compile(self, **changes):
        return compile_plan(IntentProposal(**proposal(**changes)), OBS, FACES, {"source": "fixture"})

    def test_metadata_only_skips_face_action(self):
        plan = self.compile(intent="metadata_only", face_scope="none")
        self.assertEqual(plan["face_boxes"], [])
        self.assertEqual(plan["detected_face_count"], 1)
        self.assertNotIn("apply_face_protection", [step["tool"] for step in plan["actions"]])
        self.assertEqual(plan["estimated_tool_calls"], 3)

    def test_metadata_policy_cannot_be_overridden(self):
        plan = self.compile(keep_metadata=True)
        self.assertTrue(plan["remove_metadata"])
        self.assertTrue(any("覆盖" in item for item in plan["assumptions"]))
        self.assertEqual(plan["risk_level"], "high")

    def test_subset_requires_clarification(self):
        with self.assertRaises(ClarificationRequired):
            self.compile(face_scope="selection_required")

    def test_inconsistent_intent_rejected(self):
        with self.assertRaises(ValueError):
            self.compile(intent="metadata_only", face_scope="all")

    def test_budget_admission_before_approval(self):
        plan = self.compile()
        admit_plan(plan, used_calls=3, tool_budget=7)
        with self.assertRaises(ValueError):
            admit_plan(plan, used_calls=3, tool_budget=6)

    def test_tool_graph_tampering_rejected(self):
        plan = self.compile()
        plan["actions"][0]["tool"] = "shell"
        with self.assertRaises(ValueError):
            admit_plan(plan, 0, 8)

    def test_no_face_is_not_claimed_safe(self):
        plan = compile_plan(IntentProposal(**proposal()), OBS, {"boxes": []}, {"source": "fixture"})
        self.assertTrue(any("不代表无人脸" in text for text in plan["assumptions"]))

    def test_rule_mode_is_explicit(self):
        plan = create_plan("仅清理元数据", OBS, FACES, "rules")
        self.assertEqual(plan["intent"], "metadata_only")
        self.assertEqual(plan["planner"]["source"], "rules-demo")


class SimulatedProcessCrash(BaseException):
    pass


class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="privacyops-test-")
        self.old_db = db.DB_PATH
        db.DB_PATH = Path(self.folder.name) / "tasks.db"
        db.init_db()
        self.env = patch.dict(os.environ, {"PRIVACYOPS_PLANNER": "rules"})
        self.env.start()
        self.task_id = str(uuid.uuid4())
        self.task_dir = WORKSPACES_DIR / self.task_id
        self.task_dir.mkdir(parents=True)
        self.source = self.task_dir / "source.png"
        image = Image.new("RGB", (64, 64))
        for x in range(64):
            for y in range(64):
                image.putpixel((x, y), ((x * 7) % 256, (y * 9) % 256, (x * y) % 256))
        image.save(self.source)
        self.original = self.source.read_bytes()

    async def asyncTearDown(self):
        self.env.stop()
        db.DB_PATH = self.old_db
        self.folder.cleanup()
        shutil.rmtree(self.task_dir)

    def insert(self, goal="全部人脸马赛克", budget=8):
        now = db.now_iso()
        db.insert_task({"id": self.task_id, "created_at": now, "updated_at": now,
                        "status": "analyzing", "goal": goal, "input_name": "synthetic.png",
                        "input_path": str(self.source), "input_sha256": hashlib.sha256(self.original).hexdigest(),
                        "tool_budget": budget})

    async def analyze(self):
        # Synthetic known boxes test execution, not the detector's real-world accuracy.
        with patch.object(engine, "detect_faces", return_value=FACES):
            await engine.analyze_task(self.task_id)

    def approve(self):
        db.decide_approval(self.task_id, "approved", "test approval")
        db.update_task(self.task_id, status="queued")

    async def test_end_to_end_approval_and_duplicate_delivery(self):
        self.insert()
        await self.analyze()
        self.assertEqual(db.get_task(self.task_id)["status"], "waiting_approval")
        self.assertFalse((self.task_dir / "output").exists())
        self.approve()
        await engine.execute_task(self.task_id)
        task = db.get_task(self.task_id)
        self.assertEqual(task["status"], "completed", task["error"])
        self.assertEqual(task["tool_calls"], 7)
        self.assertEqual(task["result"]["protection"]["processed_faces"], 1)
        self.assertTrue(task["result"]["verification"]["metadata_clean"])
        self.assertEqual(self.source.read_bytes(), self.original)
        await engine.execute_task(self.task_id)
        self.assertEqual(db.get_task(self.task_id)["tool_calls"], 7)
        self.assertTrue(db.verify_event_chain(self.task_id)["valid"])

    async def test_no_approval_no_media_writes(self):
        self.insert()
        await self.analyze()
        await engine.execute_task(self.task_id)
        self.assertEqual(db.get_task(self.task_id)["status"], "failed")
        self.assertFalse((self.task_dir / "output").exists())

    async def test_metadata_only_preserves_decoded_pixels(self):
        self.insert(goal="仅清理元数据")
        await self.analyze()
        self.approve()
        await engine.execute_task(self.task_id)
        task = db.get_task(self.task_id)
        self.assertEqual(task["status"], "completed", task["error"])
        with Image.open(task["output_path"]) as output, Image.open(self.source) as original:
            self.assertEqual(output.tobytes(), original.tobytes())
        self.assertEqual(task["tool_calls"], 6)

    async def test_insufficient_budget_never_requests_approval(self):
        self.insert(budget=5)
        await self.analyze()
        self.assertEqual(db.get_task(self.task_id)["status"], "failed")
        self.assertIsNone(db.get_approval(self.task_id))
        self.assertFalse((self.task_dir / "output").exists())

    async def test_provider_failure_is_fail_closed(self):
        self.insert()
        with patch.dict(os.environ, {"PRIVACYOPS_PLANNER": "llm", "PRIVACYOPS_LLM_MODEL": "test-model"}), \
                patch.object(engine, "create_plan", side_effect=ValueError("invalid model JSON")):
            await self.analyze()
        self.assertEqual(db.get_task(self.task_id)["status"], "failed")
        self.assertIsNone(db.get_approval(self.task_id))

    async def test_verification_failure_not_published(self):
        self.insert()
        await self.analyze()
        self.approve()
        with patch.object(engine, "verify_privacy", return_value={"metadata_clean": False}):
            await engine.execute_task(self.task_id)
        task = db.get_task(self.task_id)
        self.assertEqual(task["status"], "failed")
        self.assertIsNone(task["output_path"])
        self.assertIsNone(task["result"])

    async def test_restart_replays_completed_receipts(self):
        self.insert()
        await self.analyze()
        self.approve()
        original_run = engine.run_tool

        async def crash_after_copy(task_id, name, func, **kwargs):
            result = await original_run(task_id, name, func, **kwargs)
            if name == "prepare_private_copy":
                raise SimulatedProcessCrash()
            return result

        with patch.object(engine, "run_tool", side_effect=crash_after_copy):
            with self.assertRaises(SimulatedProcessCrash):
                await engine.execute_task(self.task_id)
        self.assertEqual(db.get_task(self.task_id)["status"], "running")
        await engine.recover_incomplete_tasks()
        for _ in range(100):
            if db.get_task(self.task_id)["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(0.02)
        task = db.get_task(self.task_id)
        self.assertEqual(task["status"], "completed", task["error"])
        self.assertEqual(task["tool_calls"], 7)
        self.assertEqual(sum(event["kind"] == "tool_cache_hit" for event in db.list_events(self.task_id)), 1)

    async def test_asgi_health_approval_and_download(self):
        # Exercise FastAPI routes through ASGI without adding httpx as a runtime dependency.
        from app.main import app

        async def request(method, path, body=b"", content_type=b"application/json"):
            sent = []
            received = False

            async def receive():
                nonlocal received
                if not received:
                    received = True
                    return {"type": "http.request", "body": body, "more_body": False}
                await asyncio.Event().wait()

            async def send(message):
                sent.append(message)

            scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
                     "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
                     "query_string": b"", "root_path": "", "headers": [(b"content-type", content_type)],
                     "client": ("127.0.0.1", 1234), "server": ("127.0.0.1", 8879)}
            await app(scope, receive, send)
            return next(msg["status"] for msg in sent if msg["type"] == "http.response.start"), \
                b"".join(msg.get("body", b"") for msg in sent if msg["type"] == "http.response.body")

        status, body = await request("GET", "/api/health")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["planner"]["mode"], "rules")
        self.insert()
        await self.analyze()
        status, body = await request("POST", f"/api/tasks/{self.task_id}/decision", b'{"decision":"approve"}')
        self.assertEqual(status, 200)
        for _ in range(100):
            if db.get_task(self.task_id)["status"] in {"completed", "failed"}:
                break
            await asyncio.sleep(0.02)
        status, body = await request("GET", f"/api/tasks/{self.task_id}")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["status"], "completed")
        self.assertNotIn("input_path", json.loads(body))
        status, image = await request("GET", f"/api/tasks/{self.task_id}/output")
        self.assertEqual(status, 200)
        self.assertTrue(image.startswith(b"\x89PNG"))
        status, _ = await request("POST", f"/api/tasks/{self.task_id}/decision", b'{"decision":"approve"}')
        self.assertEqual(status, 409)


if __name__ == "__main__":
    unittest.main()
