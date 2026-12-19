from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from agent import (
    AgentRuntime,
    BaseModelClient,
    ContextManager,
    CoordinatorAgent,
    ExecutionPolicy,
    MaxStepsExceeded,
    ModelResponse,
    ToolCall,
    create_default_registry,
)
from app import db
from app.config import AGENT_TOOL_BUDGET, WORKSPACES_DIR


class _LoopingMockModel(BaseModelClient):
    """Always requests tools until max_steps is exceeded."""

    async def chat(self, messages, tools=None, tool_choice="auto") -> ModelResponse:
        return ModelResponse(
            tool_calls=[ToolCall(id="loop", name="inspect_media", arguments={"path": "/tmp/invalid.png"})],
            finish_reason="tool_calls",
        )


class AgentArchitectureTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="privacyops-agent-test-")
        self.old_db = db.DB_PATH
        db.DB_PATH = Path(self.folder.name) / "agent_test.db"
        db.init_db()
        self.env = patch.dict(os.environ, {"PRIVACYOPS_PLANNER": "rules"})
        self.env.start()

        self.task_id = str(uuid.uuid4())
        self.task_dir = WORKSPACES_DIR / self.task_id
        (self.task_dir / "input").mkdir(parents=True)
        self.source = self.task_dir / "input" / "source.png"
        image = Image.new("RGB", (96, 96), "white")
        for x in range(20, 70):
            for y in range(20, 70):
                image.putpixel((x, y), ((x * 5) % 256, (y * 7) % 256, 120))
        image.save(self.source)
        self.original_bytes = self.source.read_bytes()

    async def asyncTearDown(self):
        self.env.stop()
        db.DB_PATH = self.old_db
        self.folder.cleanup()
        shutil.rmtree(self.task_dir, ignore_errors=True)

    def _insert_task(self, goal="全部人脸马赛克", budget=AGENT_TOOL_BUDGET):
        now = db.now_iso()
        db.insert_task(
            {
                "id": self.task_id,
                "created_at": now,
                "updated_at": now,
                "status": "analyzing",
                "goal": goal,
                "input_name": "source.png",
                "input_path": str(self.source),
                "input_sha256": hashlib.sha256(self.original_bytes).hexdigest(),
                "tool_budget": budget,
            }
        )

    async def test_tool_registry_policy_and_read_before_write(self):
        self._insert_task()
        policy = ExecutionPolicy()
        registry = create_default_registry(policy=policy)

        # 1. Calling write tool before reading source is blocked by read-before-write policy
        dst = self.task_dir / "output" / "copy.png"
        res1 = await registry.execute(
            self.task_id,
            ToolCall(id="c1", name="strip_metadata", arguments={"source": str(self.source), "destination": str(dst)}),
            require_read_before_write=True,
        )
        self.assertFalse(res1.ok)
        self.assertIn("read-before-write", res1.error or "")

        # 2. Reading source via inspect_media unlocks write
        res2 = await registry.execute(
            self.task_id,
            ToolCall(id="c2", name="inspect_media", arguments={"path": str(self.source)}),
        )
        self.assertTrue(res2.ok)

        res3 = await registry.execute(
            self.task_id,
            ToolCall(id="c3", name="strip_metadata", arguments={"source": str(self.source), "destination": str(dst)}),
            require_read_before_write=True,
        )
        self.assertTrue(res3.ok)
        self.assertTrue(dst.exists())

        # 3. Disallowed tool for agent role is blocked
        res4 = await registry.execute(
            self.task_id,
            ToolCall(id="c4", name="strip_metadata", arguments={"source": str(self.source), "destination": str(dst)}),
            agent_allowed_tools=["inspect_media", "detect_faces"],
        )
        self.assertFalse(res4.ok)
        self.assertIn("无权调用", res4.error or "")

    async def test_agent_runtime_max_steps_guard(self):
        self._insert_task()
        registry = create_default_registry()
        runtime = AgentRuntime(
            model_client=_LoopingMockModel(),
            tool_registry=registry,
            context_manager=ContextManager(),
            max_steps=3,
        )
        with self.assertRaises(MaxStepsExceeded):
            await runtime.run(
                task_id=self.task_id,
                agent_name="planner",
                system_prompt="test",
                task_context={"input_path": str(self.source)},
                allowed_tools=["inspect_media"],
            )

    async def test_context_manager_three_tiers_and_window(self):
        sid = str(uuid.uuid4())
        db.create_session(sid)
        ctx = ContextManager(history_limit=3)
        for i in range(5):
            ctx.save_turn(sid, "user" if i % 2 == 0 else "assistant", f"turn-{i}")

        msgs = ctx.build_messages(
            agent_tag="planner",
            system_prompt="L1 prompt",
            task_context={"task_id": "t1"},
            session_id=sid,
        )
        # 2 system messages (L1 + L2) + 3 windowed history messages (L3)
        self.assertEqual(len(msgs), 5)
        self.assertEqual(msgs[2]["content"], "turn-2")
        self.assertEqual(msgs[-1]["content"], "turn-4")

    async def test_multi_agent_clarification_and_verifier_retry(self):
        sid = str(uuid.uuid4())
        db.create_session(sid)
        self._insert_task(goal="只处理路人，保留我")
        db.update_session(sid, task_id=self.task_id)
        db.insert_message(sid, "user", "只处理路人，保留我")

        coord = CoordinatorAgent(max_retries=1)
        fake_faces = {"count": 1, "boxes": [[10, 10, 40, 40]], "detector": "mock"}

        # Turn 1: Ambiguous goal -> Planner asks clarification
        with patch("tools.detect.detect_faces", return_value=fake_faces), \
             patch("agent.tool_defs.detect_faces", return_value=fake_faces):
            # Re-register detect_faces with patched callable via registry override
            coord.registry.get("detect_faces").function = lambda path: fake_faces
            out1 = await coord.plan_turn(self.task_id, session_id=sid)

        self.assertEqual(out1["status"], "needs_clarification")
        self.assertEqual(db.get_task(self.task_id)["status"], "needs_clarification")

        # Turn 2: User clarifies -> Planner generates plan
        db.insert_message(sid, "user", "那就保护全部人脸，用马赛克")
        db.update_task(self.task_id, goal="只处理路人，保留我\n用户补充：那就保护全部人脸，用马赛克")
        out2 = await coord.plan_turn(self.task_id, session_id=sid)
        self.assertEqual(out2["status"], "waiting_approval")

        # Approve plan -> Executor runs -> Verifier detects 1 remaining face on first try -> triggers retry!
        db.decide_approval(self.task_id, "approved", "go")
        db.update_task(self.task_id, status="queued")

        verify_calls = {"n": 0}

        def dynamic_verify(original, protected, original_face_count):
            verify_calls["n"] += 1
            # First Executor verify + First Verifier check return redetected=1; after retry return 0
            redetected = 1 if verify_calls["n"] <= 2 else 0
            return {
                "original_face_count": original_face_count,
                "metadata_clean": True,
                "redetected_face_count": redetected,
                "face_detectability_reduction": 0.0 if redetected else 1.0,
                "mean_visual_change": 0.1,
                "proxy_only": True,
                "claim_boundary": "test",
            }

        coord.registry.get("verify_privacy").function = dynamic_verify
        exec_out = await coord.execute_approved(self.task_id, session_id=sid)

        self.assertEqual(exec_out["status"], "completed")
        self.assertEqual(exec_out["result"]["retries"], 1)
        steps = db.list_agent_steps(self.task_id)
        agents_involved = {s["agent_name"] for s in steps}
        self.assertEqual(agents_involved, {"planner", "executor", "verifier"})
        events = [e["kind"] for e in db.list_events(self.task_id)]
        self.assertIn("agent_replan_triggered", events)
        self.assertTrue(db.verify_event_chain(self.task_id)["valid"])

    async def test_asgi_session_workflow(self):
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

            scope = {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": method,
                "scheme": "http",
                "path": path,
                "raw_path": path.encode(),
                "query_string": b"",
                "root_path": "",
                "headers": [(b"content-type", content_type)],
                "client": ("127.0.0.1", 1234),
                "server": ("127.0.0.1", 8879),
            }
            await app(scope, receive, send)
            return (
                next(msg["status"] for msg in sent if msg["type"] == "http.response.start"),
                b"".join(msg.get("body", b"") for msg in sent if msg["type"] == "http.response.body"),
            )

        status, body = await request("POST", "/api/sessions")
        self.assertEqual(status, 201)
        sid = json.loads(body)["id"]

        boundary = "----PrivacyOpsBoundary"
        multipart = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="message"\r\n\r\n'
            f"全部人脸模糊，清理元数据\r\n"
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="test.png"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8") + self.original_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")

        status, body = await request(
            "POST",
            f"/api/sessions/{sid}/messages",
            body=multipart,
            content_type=f"multipart/form-data; boundary={boundary}".encode("utf-8"),
        )
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(payload["outcome"]["status"], "waiting_approval")
        tid = payload["task_id"]

        status, body = await request("POST", f"/api/sessions/{sid}/approval", b'{"decision":"approve"}')
        self.assertEqual(status, 200)
        done_payload = json.loads(body)
        self.assertEqual(done_payload["outcome"]["status"], "completed")
        self.assertGreaterEqual(len(done_payload["task"]["steps"]), 4)

        # Clean up created workspace dir
        shutil.rmtree(WORKSPACES_DIR / tid, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
