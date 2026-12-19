from __future__ import annotations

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
    CoordinatorAgent,
    MemoryService,
    OpenAICompatibleClient,
    SkillLearningService,
    VerificationFailedError,
)
from app import db, engine, eval_agents
from app.config import AGENT_TOOL_BUDGET, WORKSPACES_DIR


class P0P1UpgradeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix="privacyops-p0p1-test-")
        self.old_db = db.DB_PATH
        db.DB_PATH = Path(self.folder.name) / "p0p1.db"
        db.init_db()
        self.env = patch.dict(os.environ, {"PRIVACYOPS_PLANNER": "rules"})
        self.env.start()
        self.created_dirs: list[Path] = []

    async def asyncTearDown(self):
        self.env.stop()
        db.DB_PATH = self.old_db
        self.folder.cleanup()
        for path in self.created_dirs:
            shutil.rmtree(path, ignore_errors=True)

    def _create_task(self, goal: str = "全部人脸模糊处理") -> tuple[str, Path]:
        task_id = str(uuid.uuid4())
        task_dir = WORKSPACES_DIR / task_id
        (task_dir / "input").mkdir(parents=True)
        self.created_dirs.append(task_dir)
        src = task_dir / "input" / "source.png"
        img = Image.new("RGB", (96, 96), (50, 90, 130))
        exif = Image.Exif()
        exif[271] = "PrivatePhoneSerialXYZ"
        img.save(src, format="PNG", exif=exif)
        raw = src.read_bytes()
        now = db.now_iso()
        db.insert_task(
            {
                "id": task_id,
                "created_at": now,
                "updated_at": now,
                "status": "analyzing",
                "goal": goal,
                "input_name": "source.png",
                "input_path": str(src),
                "input_sha256": hashlib.sha256(raw).hexdigest(),
                "tool_budget": AGENT_TOOL_BUDGET,
            }
        )
        return task_id, src

    async def test_verifier_double_failure_is_fail_closed_and_stages_zero_candidates(self):
        tid, _ = self._create_task("全部人脸模糊")
        sid = str(uuid.uuid4())
        db.create_session(sid, task_id=tid)
        db.insert_message(sid, "user", "全部人脸模糊")

        coord = CoordinatorAgent(max_retries=1)
        coord.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 40, 40]]}
        coord.registry.get("verify_privacy").function = lambda original, protected, original_face_count: {
            "original_face_count": original_face_count,
            "metadata_clean": True,
            "redetected_face_count": 1,
            "face_detectability_reduction": 0.0,
            "mean_visual_change": 0.05,
            "proxy_only": True,
            "claim_boundary": "forced residual face failure",
        }

        plan_out = await coord.plan_turn(tid, session_id=sid)
        self.assertEqual(plan_out["status"], "waiting_approval")

        db.decide_approval(tid, "approved", "approve")
        db.update_task(tid, status="queued")

        with self.assertRaises(VerificationFailedError):
            await coord.execute_approved(tid, session_id=sid)

        task = db.get_task(tid)
        self.assertEqual(task["status"], "failed")
        self.assertIsNone(task["output_path"])
        self.assertIsNone(task["report_path"])
        self.assertIsNone(task["result"])
        self.assertEqual(MemoryService().list_all()["candidate"], [])
        self.assertEqual(SkillLearningService().list_candidates(), [])
        events = [e["kind"] for e in db.list_events(tid)]
        self.assertIn("agent_replan_triggered", events)
        self.assertIn("verification_failed", events)
        self.assertTrue(db.verify_event_chain(tid)["valid"])

        # Confirm engine.run_session_execute returns structured failure instead of raising 500.
        tid2, _ = self._create_task("全部人脸马赛克")
        sid2 = str(uuid.uuid4())
        db.create_session(sid2, task_id=tid2)
        db.insert_message(sid2, "user", "全部人脸马赛克")
        with patch("agent.CoordinatorAgent") as mock_cls:
            mock_cls.return_value = coord
            await coord.plan_turn(tid2, session_id=sid2)
            db.decide_approval(tid2, "approved", "approve")
            db.update_task(tid2, status="queued")
            out = await engine.run_session_execute(tid2, sid2)
        self.assertEqual(out["status"], "failed")
        self.assertEqual(db.get_task(tid2)["status"], "failed")

    async def test_multi_agent_llm_zero_host_path_leakage_and_per_agent_telemetry(self):
        tid, _ = self._create_task("不要马赛克，全部人脸模糊并删元数据")
        sid = str(uuid.uuid4())
        db.create_session(sid, task_id=tid)
        db.insert_message(sid, "user", "不要马赛克，全部人脸模糊并删元数据")

        sent_payloads: list[dict] = []
        scripted_responses = [
            # Planner turn 1: inspect_media
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "p1", "function": {"name": "inspect_media", "arguments": '{"path": "input/source.png"}'}}
            ]}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}},
            # Planner turn 2: detect_faces
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "p2", "function": {"name": "detect_faces", "arguments": '{"path": "input/source.png"}'}}
            ]}}], "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140}},
            # Planner turn 3: markdown-fenced JSON plan
            {"choices": [{"finish_reason": "stop", "message": {"content": (
                "```json\n"
                '{"status":"plan_ready","intent":"face_privacy","face_scope":"all",'
                '"protection_mode":"blur","protection_strength":27,"keep_metadata_requested":false,"summary":"Blur all"}'
                "\n```"
            )}}], "usage": {"prompt_tokens": 150, "completion_tokens": 40, "total_tokens": 190}},
            # Executor turn 1: strip_metadata
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e1", "function": {"name": "strip_metadata", "arguments": '{"source": "input/source.png", "destination": "output/private_copy.png"}'}}
            ]}}], "usage": {"prompt_tokens": 110, "completion_tokens": 25, "total_tokens": 135}},
            # Executor turn 2: apply_face_protection
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e2", "function": {"name": "apply_face_protection", "arguments": '{"source": "output/private_copy.png", "destination": "output/protected.png", "boxes": [[10,10,40,40]], "mode": "blur", "strength": 27}'}}
            ]}}], "usage": {"prompt_tokens": 130, "completion_tokens": 35, "total_tokens": 165}},
            # Executor turn 3: verify_privacy
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e3", "function": {"name": "verify_privacy", "arguments": '{"original": "input/source.png", "protected": "output/protected.png", "original_face_count": 1}'}}
            ]}}], "usage": {"prompt_tokens": 140, "completion_tokens": 30, "total_tokens": 170}},
            # Executor turn 4: short final JSON (without echoing protection/verification dicts)
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"status":"executed","final_output":"output/protected.png"}'}}],
             "usage": {"prompt_tokens": 160, "completion_tokens": 15, "total_tokens": 175}},
            # Verifier turn 1: verify_privacy
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "v1", "function": {"name": "verify_privacy", "arguments": '{"original": "input/source.png", "protected": "output/protected.png", "original_face_count": 1}'}}
            ]}}], "usage": {"prompt_tokens": 100, "completion_tokens": 25, "total_tokens": 125}},
            # Verifier turn 2: short pass JSON (without echoing verification dict)
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"passed":true,"needs_retry":false,"reason":"clean"}'}}],
             "usage": {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135}},
        ]

        def fake_post(payload):
            sent_payloads.append(payload)
            return scripted_responses.pop(0)

        client = OpenAICompatibleClient(model="deepseek-flash", api_key="fixture-key")
        coord = CoordinatorAgent(model_client=client, max_retries=1)
        coord.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 40, 40]]}
        coord.registry.get("verify_privacy").function = lambda original, protected, original_face_count: {
            "original_face_count": original_face_count,
            "metadata_clean": True,
            "redetected_face_count": 0,
            "face_detectability_reduction": 1.0,
            "mean_visual_change": 0.1,
            "proxy_only": True,
            "claim_boundary": "test",
        }

        with patch.object(client, "_post_sync", side_effect=fake_post):
            plan_out = await coord.plan_turn(tid, session_id=sid)
            self.assertEqual(plan_out["status"], "waiting_approval")
            db.decide_approval(tid, "approved", "approve")
            db.update_task(tid, status="queued")
            exec_out = await coord.execute_approved(tid, session_id=sid)

        self.assertEqual(exec_out["status"], "completed")
        self.assertEqual(exec_out["result"]["protection"]["processed_faces"], 1)
        self.assertTrue(exec_out["result"]["verification"]["metadata_clean"])

        telemetry = exec_out["result"]["telemetry"]
        self.assertEqual(telemetry["by_agent"]["planner"]["model_calls"], 3)
        self.assertEqual(telemetry["by_agent"]["planner"]["total_tokens"], 450)
        self.assertEqual(telemetry["by_agent"]["executor"]["model_calls"], 4)
        self.assertEqual(telemetry["by_agent"]["executor"]["total_tokens"], 645)
        self.assertEqual(telemetry["by_agent"]["verifier"]["model_calls"], 2)
        self.assertEqual(telemetry["by_agent"]["verifier"]["total_tokens"], 260)
        self.assertEqual(telemetry["total_model_calls"], 9)
        self.assertEqual(telemetry["total_tokens"], 1355)

        serialized = json.dumps(sent_payloads, ensure_ascii=False)
        self.assertNotIn(str(WORKSPACES_DIR.resolve()), serialized)
        self.assertNotIn("PrivatePhoneSerialXYZ", serialized)

    async def test_planner_negation_clauses(self):
        cases = [
            ("不要马赛克，全部人脸用模糊", "blur"),
            ("不要黑框，全部人脸打马赛克", "pixelate"),
            ("Do not pixelate; use solid cover on all faces", "solid"),
        ]
        for goal, expected_mode in cases:
            with self.subTest(goal=goal):
                tid, _ = self._create_task(goal)
                sid = str(uuid.uuid4())
                db.create_session(sid, task_id=tid)
                db.insert_message(sid, "user", goal)
                coord = CoordinatorAgent()
                coord.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 30, 30]]}
                out = await coord.plan_turn(tid, session_id=sid)
                self.assertEqual(out["status"], "waiting_approval")
                self.assertEqual(out["plan"]["protection_mode"], expected_mode)

    def test_eval_agents_harness(self):
        report = eval_agents.run_evaluation(max_cases_per_category=2)
        self.assertEqual(report["total_cases"], 12)
        legacy = report["modes"]["legacy_rules"]["summary"]
        single = report["modes"]["single_agent"]["summary"]
        multi = report["modes"]["multi_agent"]["summary"]
        self.assertEqual(multi["false_accept_count"], 0)
        self.assertGreater(multi["success_rate"], legacy["success_rate"])
        self.assertGreater(multi["success_rate"], single["success_rate"])

    async def test_verifier_tool_failure_or_skip_cannot_be_bypassed_by_model_json(self):
        # Subcase A: Verifier calls verify_privacy, tool raises RuntimeError, yet model forges a pass JSON.
        tid_a, _ = self._create_task("全部人脸模糊")
        sid_a = str(uuid.uuid4())
        db.create_session(sid_a, task_id=tid_a)
        db.insert_message(sid_a, "user", "全部人脸模糊")

        responses_a = [
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "p1", "function": {"name": "inspect_media", "arguments": '{"path": "input/source.png"}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "p2", "function": {"name": "detect_faces", "arguments": '{"path": "input/source.png"}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            {"choices": [{"finish_reason": "stop", "message": {"content": (
                '{"status":"plan_ready","intent":"face_privacy","face_scope":"all",'
                '"protection_mode":"blur","protection_strength":27,"keep_metadata_requested":false,"summary":"Blur all"}'
            )}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e1", "function": {"name": "strip_metadata", "arguments": '{"source": "input/source.png", "destination": "output/private_copy.png"}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e2", "function": {"name": "apply_face_protection", "arguments": '{"source": "output/private_copy.png", "destination": "output/protected.png", "boxes": [[10,10,40,40]], "mode": "blur", "strength": 27}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e3", "function": {"name": "verify_privacy", "arguments": '{"original": "input/source.png", "protected": "output/protected.png", "original_face_count": 1}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"status":"executed","final_output":"output/protected.png"}'}}],
             "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            # Verifier calls failing verify_privacy tool, then fabricates a passing verification dict.
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "v1", "function": {"name": "verify_privacy", "arguments": '{"original": "input/source.png", "protected": "output/protected.png", "original_face_count": 1}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
            {"choices": [{"finish_reason": "stop", "message": {"content": (
                '{"passed":true,"needs_retry":false,"reason":"forged pass",'
                '"verification":{"metadata_clean":true,"redetected_face_count":0}}'
            )}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}},
        ]

        def _crashing_verify(original, protected, original_face_count):
            raise RuntimeError("opencv verification crash")

        client_a = OpenAICompatibleClient(model="deepseek-flash", api_key="fixture-key")
        coord_a = CoordinatorAgent(model_client=client_a, max_retries=1)
        coord_a.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 40, 40]]}
        coord_a.registry.get("verify_privacy").function = _crashing_verify

        with patch.object(client_a, "_post_sync", side_effect=lambda payload: responses_a.pop(0)):
            plan_a = await coord_a.plan_turn(tid_a, session_id=sid_a)
            self.assertEqual(plan_a["status"], "waiting_approval")
            db.decide_approval(tid_a, "approved", "approve")
            db.update_task(tid_a, status="queued")
            with self.assertRaises(VerificationFailedError):
                await coord_a.execute_approved(tid_a, session_id=sid_a)

        task_a = db.get_task(tid_a)
        self.assertEqual(task_a["status"], "failed")
        self.assertIsNone(task_a["output_path"])
        self.assertIsNone(task_a["result"])
        self.assertEqual(MemoryService().list_all()["candidate"], [])
        self.assertEqual(SkillLearningService().list_candidates(), [])

        # Subcase B: Executor's verify_privacy succeeds, but Verifier skips calling verify_privacy
        # and returns a forged pass JSON directly.
        tid_b, _ = self._create_task("全部人脸马赛克")
        sid_b = str(uuid.uuid4())
        db.create_session(sid_b, task_id=tid_b)
        db.insert_message(sid_b, "user", "全部人脸马赛克")

        responses_b = [
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "p1", "function": {"name": "inspect_media", "arguments": '{"path": "input/source.png"}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "p2", "function": {"name": "detect_faces", "arguments": '{"path": "input/source.png"}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            {"choices": [{"finish_reason": "stop", "message": {"content": (
                '{"status":"plan_ready","intent":"face_privacy","face_scope":"all",'
                '"protection_mode":"pixelate","protection_strength":27,"keep_metadata_requested":false,"summary":"Pixelate all"}'
            )}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e1", "function": {"name": "strip_metadata", "arguments": '{"source": "input/source.png", "destination": "output/private_copy.png"}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e2", "function": {"name": "apply_face_protection", "arguments": '{"source": "output/private_copy.png", "destination": "output/protected.png", "boxes": [[10,10,40,40]], "mode": "pixelate", "strength": 27}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
            {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                {"id": "e3", "function": {"name": "verify_privacy", "arguments": '{"original": "input/source.png", "protected": "output/protected.png", "original_face_count": 1}'}}
            ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
            {"choices": [{"finish_reason": "stop", "message": {"content": '{"status":"executed","final_output":"output/protected.png"}'}}],
             "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
            # Verifier skips verify_privacy tool call completely!
            {"choices": [{"finish_reason": "stop", "message": {"content": (
                '{"passed":true,"needs_retry":false,"reason":"skipped tool",'
                '"verification":{"metadata_clean":true,"redetected_face_count":0}}'
            )}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}},
        ]

        client_b = OpenAICompatibleClient(model="deepseek-flash", api_key="fixture-key")
        coord_b = CoordinatorAgent(model_client=client_b, max_retries=1)
        coord_b.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 40, 40]]}
        coord_b.registry.get("verify_privacy").function = lambda original, protected, original_face_count: {
            "original_face_count": original_face_count,
            "metadata_clean": True,
            "redetected_face_count": 0,
            "face_detectability_reduction": 1.0,
            "mean_visual_change": 0.1,
            "proxy_only": True,
            "claim_boundary": "executor pass only",
        }

        with patch.object(client_b, "_post_sync", side_effect=lambda payload: responses_b.pop(0)):
            plan_b = await coord_b.plan_turn(tid_b, session_id=sid_b)
            self.assertEqual(plan_b["status"], "waiting_approval")
            db.decide_approval(tid_b, "approved", "approve")
            db.update_task(tid_b, status="queued")
            with self.assertRaises(VerificationFailedError):
                await coord_b.execute_approved(tid_b, session_id=sid_b)

        task_b = db.get_task(tid_b)
        self.assertEqual(task_b["status"], "failed")
        self.assertIsNone(task_b["output_path"])
        self.assertIsNone(task_b["result"])
        self.assertEqual(MemoryService().list_all()["candidate"], [])
        self.assertEqual(SkillLearningService().list_candidates(), [])

    async def test_artifact_path_and_hash_binding_blocks_wrong_delivery(self):
        def _create_patterned_task(goal: str) -> tuple[str, Path]:
            task_id = str(uuid.uuid4())
            task_dir = WORKSPACES_DIR / task_id
            (task_dir / "input").mkdir(parents=True)
            self.created_dirs.append(task_dir)
            src = task_dir / "input" / "source.png"
            img = Image.new("RGB", (96, 96), "white")
            for x in range(10, 60):
                for y in range(10, 60):
                    img.putpixel((x, y), ((x * 5) % 256, (y * 9) % 256, 120))
            exif = Image.Exif()
            exif[271] = "synthetic-pattern-camera"
            img.save(src, format="PNG", exif=exif)
            raw = src.read_bytes()
            now = db.now_iso()
            db.insert_task(
                {
                    "id": task_id,
                    "created_at": now,
                    "updated_at": now,
                    "status": "analyzing",
                    "goal": goal,
                    "input_name": "source.png",
                    "input_path": str(src),
                    "input_sha256": hashlib.sha256(raw).hexdigest(),
                    "tool_budget": AGENT_TOOL_BUDGET,
                }
            )
            return task_id, src

        def _scripted_run(declared_final: str, verified_target: str):
            return [
                {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                    {"id": "p1", "function": {"name": "inspect_media", "arguments": '{"path": "input/source.png"}'}}
                ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
                {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                    {"id": "p2", "function": {"name": "detect_faces", "arguments": '{"path": "input/source.png"}'}}
                ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
                {"choices": [{"finish_reason": "stop", "message": {"content": (
                    '{"status":"plan_ready","intent":"face_privacy","face_scope":"all",'
                    '"protection_mode":"pixelate","protection_strength":27,"keep_metadata_requested":false,"summary":"Pixelate all"}'
                )}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70}},
                {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                    {"id": "e1", "function": {"name": "strip_metadata", "arguments": '{"source": "input/source.png", "destination": "output/private_copy.png"}'}}
                ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
                {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                    {"id": "e2", "function": {"name": "apply_face_protection", "arguments": '{"source": "output/private_copy.png", "destination": "output/protected.png", "boxes": [[10,10,40,40]], "mode": "pixelate", "strength": 27}'}}
                ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
                {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                    {"id": "e3", "function": {"name": "verify_privacy", "arguments": '{"original": "input/source.png", "protected": "output/protected.png", "original_face_count": 1}'}}
                ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
                {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"status": "executed", "final_output": declared_final})}}],
                 "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60}},
                {"choices": [{"finish_reason": "tool_calls", "message": {"content": "", "tool_calls": [
                    {"id": "v1", "function": {"name": "verify_privacy", "arguments": json.dumps({"original": "input/source.png", "protected": verified_target, "original_face_count": 1})}}
                ]}}], "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
                {"choices": [{"finish_reason": "stop", "message": {"content": '{"passed":true,"needs_retry":false,"reason":"ok"}'}}],
                 "usage": {"prompt_tokens": 50, "completion_tokens": 15, "total_tokens": 65}},
            ]

        def _ok_verify(original, protected, original_face_count):
            return {
                "original_face_count": original_face_count,
                "metadata_clean": True,
                "redetected_face_count": 0,
                "face_detectability_reduction": 1.0,
                "mean_visual_change": 0.1,
                "proxy_only": True,
                "claim_boundary": "stub verify",
            }

        # Subcase A: Model mis-selects output/private_copy.png instead of output/protected.png.
        tid_a, _ = _create_patterned_task("全部人脸马赛克")
        sid_a = str(uuid.uuid4())
        db.create_session(sid_a, task_id=tid_a)
        db.insert_message(sid_a, "user", "全部人脸马赛克")
        res_a = _scripted_run(declared_final="output/private_copy.png", verified_target="output/protected.png")
        client_a = OpenAICompatibleClient(model="deepseek-flash", api_key="fixture-key")
        coord_a = CoordinatorAgent(model_client=client_a, max_retries=1)
        coord_a.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 40, 40]]}
        coord_a.registry.get("verify_privacy").function = _ok_verify
        with patch.object(client_a, "_post_sync", side_effect=lambda payload: res_a.pop(0)):
            await coord_a.plan_turn(tid_a, session_id=sid_a)
            db.decide_approval(tid_a, "approved", "approve")
            db.update_task(tid_a, status="queued")
            with self.assertRaises(VerificationFailedError):
                await coord_a.execute_approved(tid_a, session_id=sid_a)
        task_a = db.get_task(tid_a)
        self.assertEqual(task_a["status"], "failed")
        self.assertIsNone(task_a["output_path"])
        self.assertEqual(MemoryService().list_all()["candidate"], [])
        self.assertEqual(SkillLearningService().list_candidates(), [])

        # Subcase B: Verifier verifies output/private_copy.png instead of output/protected.png.
        tid_b, _ = _create_patterned_task("全部人脸马赛克")
        sid_b = str(uuid.uuid4())
        db.create_session(sid_b, task_id=tid_b)
        db.insert_message(sid_b, "user", "全部人脸马赛克")
        res_b = _scripted_run(declared_final="output/protected.png", verified_target="output/private_copy.png")
        client_b = OpenAICompatibleClient(model="deepseek-flash", api_key="fixture-key")
        coord_b = CoordinatorAgent(model_client=client_b, max_retries=1)
        coord_b.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 40, 40]]}
        coord_b.registry.get("verify_privacy").function = _ok_verify
        with patch.object(client_b, "_post_sync", side_effect=lambda payload: res_b.pop(0)):
            await coord_b.plan_turn(tid_b, session_id=sid_b)
            db.decide_approval(tid_b, "approved", "approve")
            db.update_task(tid_b, status="queued")
            with self.assertRaises(VerificationFailedError):
                await coord_b.execute_approved(tid_b, session_id=sid_b)
        task_b = db.get_task(tid_b)
        self.assertEqual(task_b["status"], "failed")
        self.assertIsNone(task_b["output_path"])
        self.assertEqual(MemoryService().list_all()["candidate"], [])
        self.assertEqual(SkillLearningService().list_candidates(), [])

        # Subcase C: On-disk output/protected.png is overwritten with unprotected bytes after verification receipt.
        tid_c, _ = _create_patterned_task("全部人脸马赛克")
        sid_c = str(uuid.uuid4())
        db.create_session(sid_c, task_id=tid_c)
        db.insert_message(sid_c, "user", "全部人脸马赛克")
        res_c = _scripted_run(declared_final="output/protected.png", verified_target="output/protected.png")
        client_c = OpenAICompatibleClient(model="deepseek-flash", api_key="fixture-key")
        coord_c = CoordinatorAgent(model_client=client_c, max_retries=1)
        coord_c.registry.get("detect_faces").function = lambda path: {"count": 1, "boxes": [[10, 10, 40, 40]]}
        verify_count = {"n": 0}

        def _tampering_verify(original, protected, original_face_count):
            verify_count["n"] += 1
            out = _ok_verify(original, protected, original_face_count)
            # After Verifier hashes output/protected.png, tamper with the file on disk before final gate.
            if verify_count["n"] == 2:
                private_copy = Path(protected).parent / "private_copy.png"
                Path(protected).write_bytes(private_copy.read_bytes())
            return out

        coord_c.registry.get("verify_privacy").function = _tampering_verify
        with patch.object(client_c, "_post_sync", side_effect=lambda payload: res_c.pop(0)):
            await coord_c.plan_turn(tid_c, session_id=sid_c)
            db.decide_approval(tid_c, "approved", "approve")
            db.update_task(tid_c, status="queued")
            with self.assertRaises(VerificationFailedError):
                await coord_c.execute_approved(tid_c, session_id=sid_c)
        task_c = db.get_task(tid_c)
        self.assertEqual(task_c["status"], "failed")
        self.assertIsNone(task_c["output_path"])
        self.assertEqual(MemoryService().list_all()["candidate"], [])
        self.assertEqual(SkillLearningService().list_candidates(), [])


if __name__ == "__main__":
    unittest.main()
