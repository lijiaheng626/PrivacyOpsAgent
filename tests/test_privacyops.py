from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path

from PIL import Image

from app import db
from app.config import WORKSPACES_DIR
from app.planner import build_plan
from app.tools import apply_face_protection, assert_workspace_path, inspect_media, prepare_private_copy


class PlannerTests(unittest.TestCase):
    def test_plan_is_typed_and_safe_by_default(self) -> None:
        plan = build_plan(
            "保留 GPS，用马赛克处理后公开发布",
            {"metadata": {"exif_count": 3, "has_gps": True}},
            {"boxes": [[10, 20, 80, 80]]},
        )
        self.assertEqual(plan["protection_mode"], "pixelate")
        self.assertTrue(plan["remove_metadata"])
        self.assertEqual(plan["risk_level"], "high")
        self.assertTrue(any("不可被 Agent 覆盖" in item for item in plan["assumptions"]))

    def test_no_face_limitation_is_disclosed(self) -> None:
        plan = build_plan(
            "清理后发布",
            {"metadata": {"exif_count": 0, "has_gps": False}},
            {"boxes": []},
        )
        self.assertTrue(any("未检测到" in item for item in plan["assumptions"]))


class ToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.task_dir = WORKSPACES_DIR / f"test-{uuid.uuid4()}"
        self.task_dir.mkdir(parents=True)

    def tearDown(self) -> None:
        for path in sorted(self.task_dir.rglob("*"), reverse=True):
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
        self.task_dir.rmdir()

    def test_metadata_is_removed_and_source_is_unchanged(self) -> None:
        source = self.task_dir / "source.jpg"
        destination = self.task_dir / "clean.png"
        exif = Image.Exif()
        exif[271] = "PrivacyOps Test Camera"
        Image.new("RGB", (160, 120), "white").save(source, exif=exif)
        before = source.read_bytes()

        prepare_private_copy(source, destination)
        self.assertEqual(source.read_bytes(), before)
        self.assertGreater(inspect_media(source)["metadata"]["exif_count"], 0)
        self.assertEqual(inspect_media(destination)["metadata"]["exif_count"], 0)

    def test_pixelate_changes_only_output(self) -> None:
        source = self.task_dir / "source.png"
        output = self.task_dir / "protected.png"
        image = Image.new("RGB", (200, 160), "white")
        for x in range(50, 130):
            for y in range(35, 115):
                image.putpixel((x, y), ((x * 3) % 255, (y * 5) % 255, 120))
        image.save(source)
        before = source.read_bytes()
        result = apply_face_protection(source, output, [[50, 35, 80, 80]], "pixelate", 27)
        self.assertEqual(result["processed_faces"], 1)
        self.assertEqual(source.read_bytes(), before)
        self.assertNotEqual(output.read_bytes(), before)

    def test_path_escape_is_blocked(self) -> None:
        with self.assertRaises(ValueError):
            assert_workspace_path(Path("/tmp/outside-privacyops.png"))


class AuditTests(unittest.TestCase):
    def test_hash_chain_detects_tampering(self) -> None:
        original_db_path = db.DB_PATH
        try:
            with tempfile.TemporaryDirectory() as folder:
                db.DB_PATH = Path(folder) / "test.db"
                db.init_db()
                task_id = str(uuid.uuid4())
                created = db.now_iso()
                db.insert_task(
                    {
                        "id": task_id,
                        "created_at": created,
                        "updated_at": created,
                        "status": "analyzing",
                        "goal": "test",
                        "input_name": "test.png",
                        "input_path": str(WORKSPACES_DIR / "test.png"),
                        "input_sha256": "0" * 64,
                        "tool_budget": 8,
                    }
                )
                db.emit_event(task_id, "created", "created")
                db.emit_event(task_id, "planned", "planned")
                self.assertTrue(db.verify_event_chain(task_id)["valid"])
                with db.connect() as conn:
                    conn.execute("UPDATE events SET message = 'tampered' WHERE task_id = ? AND id = 1", (task_id,))
                self.assertFalse(db.verify_event_chain(task_id)["valid"])
        finally:
            db.DB_PATH = original_db_path


if __name__ == "__main__":
    unittest.main()
