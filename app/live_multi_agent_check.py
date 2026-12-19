"""Opt-in live DeepSeek smoke test for the full Planner -> Approval -> Executor <-> Verifier loop."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from . import config


def _make_synthetic_image_bytes(color: tuple[int, int, int]) -> tuple[bytes, str]:
    buf = io.BytesIO()
    img = Image.new("RGB", (96, 96), color)
    exif = Image.Exif()
    exif[271] = "synthetic-camera-serial"
    exif[306] = "2025:01:01 00:00:00"
    img.save(buf, format="PNG", exif=exif)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def _insert_synthetic_task(task_id: str, goal: str, raw: bytes, sha: str, ws_root: Path) -> Path:
    from . import db

    input_dir = ws_root / task_id / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    src = input_dir / "source.png"
    src.write_bytes(raw)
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
            "input_sha256": sha,
            "tool_budget": config.AGENT_TOOL_BUDGET,
        }
    )
    return src


async def run_live_checks(ws_root: Path) -> dict:
    from agent import CoordinatorAgent
    from tools import inspect_media
    from . import db

    db.init_db()

    # Scenario 1: Gentle blur request -> Verifier detects residual face on low strength -> retries with higher strength.
    tid1 = str(uuid.uuid4())
    sid1 = str(uuid.uuid4())
    raw1, sha1 = _make_synthetic_image_bytes((40, 100, 165))
    goal1 = "请对照片中所有人脸做轻度高斯模糊处理，并删除设备与时间元数据"
    src1 = _insert_synthetic_task(tid1, goal1, raw1, sha1, ws_root)
    db.create_session(sid1, task_id=tid1)
    db.insert_message(sid1, "user", goal1)

    coord1 = CoordinatorAgent(max_retries=1)
    applied_strengths: list[int] = []
    orig_protect = coord1.registry.get("apply_face_protection").function

    def tracked_protect(source, destination, boxes, mode, strength):
        applied_strengths.append(int(strength))
        return orig_protect(source=source, destination=destination, boxes=boxes, mode=mode, strength=strength)

    def simulated_verify(original, protected, original_face_count):
        exif_count = inspect_media(Path(protected))["metadata"]["exif_count"]
        last_strength = applied_strengths[-1] if applied_strengths else 0
        # Force a realistic retry when the first attempt used gentle strength (< 25).
        redetected = 1 if last_strength < 25 else 0
        return {
            "original_face_count": int(original_face_count),
            "metadata_clean": exif_count == 0,
            "redetected_face_count": redetected,
            "face_detectability_reduction": 0.0 if redetected else 1.0,
            "mean_visual_change": 0.05,
            "proxy_only": True,
            "claim_boundary": "live multi-agent synthetic verification check",
        }

    coord1.registry.get("detect_faces").function = lambda path: {
        "count": 1,
        "boxes": [[16, 16, 48, 48]],
        "detector": "synthetic-fixture",
        "image_size": [96, 96],
    }
    coord1.registry.get("apply_face_protection").function = tracked_protect
    coord1.registry.get("verify_privacy").function = simulated_verify

    plan_out = await coord1.plan_turn(tid1, session_id=sid1)
    if plan_out["status"] != "waiting_approval":
        raise RuntimeError(f"Scenario 1 expected waiting_approval, got {plan_out['status']}")
    if (ws_root / tid1 / "output").exists():
        raise RuntimeError("Scenario 1 wrote output before approval")

    db.decide_approval(tid1, "approved", "live multi-agent smoke test")
    db.update_task(tid1, status="queued")
    exec_out = await coord1.execute_approved(tid1, session_id=sid1)
    done_task = db.get_task(tid1)
    with Image.open(done_task["output_path"]) as out_img:
        exif_after = len(out_img.getexif())

    steps1_text = json.dumps(db.list_agent_steps(tid1), ensure_ascii=False)
    leaked_path = str(ws_root.resolve()) in steps1_text
    leaked_exif = "synthetic-camera-serial" in steps1_text

    # Scenario 2: Ambiguous subset request -> Planner must request clarification without writing files.
    tid2 = str(uuid.uuid4())
    sid2 = str(uuid.uuid4())
    raw2, sha2 = _make_synthetic_image_bytes((120, 80, 50))
    goal2 = "只给照片左边的路人打码，保留我自己"
    _insert_synthetic_task(tid2, goal2, raw2, sha2, ws_root)
    db.create_session(sid2, task_id=tid2)
    db.insert_message(sid2, "user", goal2)

    coord2 = CoordinatorAgent(max_retries=1)
    coord2.registry.get("detect_faces").function = lambda path: {
        "count": 2,
        "boxes": [[8, 12, 32, 32], [52, 12, 32, 32]],
        "detector": "synthetic-fixture",
        "image_size": [96, 96],
    }
    clar_out = await coord2.plan_turn(tid2, session_id=sid2)
    steps2_text = json.dumps(db.list_agent_steps(tid2), ensure_ascii=False)

    report = {
        "created_at": done_task["updated_at"],
        "mode": "llm",
        "provider": "deepseek",
        "model": os.environ.get("PRIVACYOPS_LLM_MODEL") or "deepseek-flash",
        "scenario_1_multi_agent_retry": {
            "status": exec_out["status"],
            "retries": exec_out["result"]["retries"],
            "applied_strengths": applied_strengths,
            "initial_mode": plan_out["plan"]["protection_mode"],
            "initial_strength": plan_out["plan"]["protection_strength"],
            "exif_after": exif_after,
            "original_unchanged": src1.read_bytes() == raw1,
            "audit_valid": db.verify_event_chain(tid1)["valid"],
            "host_path_leaked_in_steps": leaked_path,
            "raw_exif_leaked_in_steps": leaked_exif,
            "telemetry": exec_out["result"]["telemetry"],
            "tools": [c["tool_name"] for c in db.list_tool_calls(tid1)],
        },
        "scenario_2_ambiguous_clarification": {
            "status": clar_out["status"],
            "output_created": (ws_root / tid2 / "output").exists(),
            "host_path_leaked_in_steps": str(ws_root.resolve()) in steps2_text,
            "telemetry": clar_out["telemetry"],
        },
    }
    if report["scenario_1_multi_agent_retry"]["host_path_leaked_in_steps"] or leaked_exif:
        raise RuntimeError("Sensitive host path or EXIF value leaked into model step context")
    if report["scenario_2_ambiguous_clarification"]["status"] != "needs_clarification":
        raise RuntimeError(f"Scenario 2 expected needs_clarification, got {clar_out['status']}")
    if report["scenario_2_ambiguous_clarification"]["output_created"]:
        raise RuntimeError("Scenario 2 unexpectedly created output directory")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-external-api", action="store_true", required=True)
    parser.add_argument("--output", type=Path, default=config.BENCHMARKS_DIR / "live_multi_agent_smoke.json")
    args = parser.parse_args()

    os.environ["PRIVACYOPS_USE_AGENTOPS"] = "1"
    os.environ["PRIVACYOPS_PLANNER"] = "llm"

    import agent.coordinator as coord_mod
    import agent.tool_registry as reg_mod
    import tools.common as common_mod
    from . import db as db_mod

    with tempfile.TemporaryDirectory(prefix="privacyops-ma-smoke-") as temp:
        root = Path(temp)
        ws_root = root / "workspaces"
        data_root = root / "data"
        ws_root.mkdir(parents=True, exist_ok=True)
        data_root.mkdir(parents=True, exist_ok=True)

        with (
            patch.object(config, "DATA_DIR", data_root),
            patch.object(config, "DB_PATH", data_root / "smoke.db"),
            patch.object(config, "LOG_PATH", data_root / "smoke.log"),
            patch.object(config, "WORKSPACES_DIR", ws_root),
            patch.object(db_mod, "DB_PATH", data_root / "smoke.db"),
            patch.object(coord_mod, "WORKSPACES_DIR", ws_root),
            patch.object(reg_mod, "WORKSPACES_DIR", ws_root),
            patch.object(common_mod, "WORKSPACES_DIR", ws_root),
        ):
            report = asyncio.run(run_live_checks(ws_root))

    data = json.dumps(report, ensure_ascii=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
