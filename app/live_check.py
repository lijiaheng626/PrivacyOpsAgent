"""One opt-in DeepSeek planning call on synthetic data, plus local approval and verification."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import tempfile
from pathlib import Path

from PIL import Image

from . import config

GOAL = "请把照片里的拍摄时间、位置和设备信息都删掉，保留画面原样，不要改动任何人的脸。"


async def check() -> dict:
    from . import db, main
    from .planning_v2 import create_plan

    db.init_db()
    raw = io.BytesIO()
    fixture = Image.new("RGB", (96, 96), (35, 93, 162))
    tags = Image.Exif()
    tags[271] = "synthetic-device"
    tags[306] = "2001:01:01 00:00:00"
    fixture.save(raw, format="PNG", exif=tags)
    original = raw.getvalue()
    raw.seek(0)
    created = await main.create_task(goal=GOAL, file=main.UploadFile(file=raw, filename="fixture.png"))
    tid = created["id"]

    async def wait_for(expected: str) -> dict:
        while True:
            task = db.get_task(tid)
            if task["status"] == "failed":
                # Never dump provider bodies, exception payloads or secrets.
                code = re.search(r"Model provider HTTP (\d{3})", task["error"] or "")
                reason = "HTTP " + code[1] if code else (task["error"] or "").split(":")[0]
                raise RuntimeError(f"Failed before {expected}: {reason[:40]}")
            if task["status"] == expected:
                return task
            await asyncio.sleep(0.05)

    task = await asyncio.wait_for(wait_for("waiting_approval"), 35)
    plan = task["plan"]
    receipt = plan["planner"]
    source = Path(task["input_path"])
    output_dir = config.WORKSPACES_DIR / tid / "output"
    cache = db.get_media_cache(task["input_sha256"])
    baseline = create_plan(GOAL, cache["inspection"], cache["faces"], "rules")
    report = {"created_at": task["created_at"], "fixture": "synthetic PNG, no people",
              "goal": GOAL, "rules_intent": baseline["intent"], "intent": plan["intent"],
              "planner": receipt, "exif_before": cache["inspection"]["metadata"]["exif_count"]}
    if (receipt["source"] != "llm" or plan["intent"] != "metadata_only" or
            output_dir.exists() or plan["face_boxes"] or not plan["remove_metadata"]):
        raise RuntimeError("Expected a metadata-only LLM plan with no pre-approval output")
    # Approve ONLY the newly generated test fixture in the disposable database.
    await main.decide(tid, main.DecisionRequest(decision="approve", note="Synthetic smoke test"))
    done = await asyncio.wait_for(wait_for("completed"), 35)
    with Image.open(done["output_path"]) as out:
        report.update(exif_after=len(out.getexif()), pixels_unchanged=out.convert("RGB").tobytes()==fixture.tobytes())
    report.update(status=done["status"], approval="synthetic test only", original_unchanged=source.read_bytes()==original,
                  audit_valid=db.verify_event_chain(tid)["valid"],
                  tools=[c["tool_name"] for c in db.list_tool_calls(tid)])
    if not (report["exif_before"] > 0 and report["exif_after"] == 0 and report["original_unchanged"]
            and report["pixels_unchanged"] and report["audit_valid"] and report["tools"].count("plan_goal") == 1):
        raise RuntimeError("Verification failed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-external-api", action="store_true", required=True)
    parser.parse_args()
    os.environ["PRIVACYOPS_USE_AGENTOPS"] = "1"
    os.environ["PRIVACYOPS_PLANNER"] = "rules"
    # Set paths before importing the engine, DB and tools. No existing tasks are loaded.
    with tempfile.TemporaryDirectory(prefix="privacyops-smoke-") as temp:
        root = Path(temp)
        config.DATA_DIR = root / "data"
        config.DB_PATH = config.DATA_DIR / "smoke.db"
        config.LOG_PATH = config.DATA_DIR / "smoke.log"
        config.WORKSPACES_DIR = root / "workspaces"
        report = asyncio.run(check())
    data = json.dumps(report, ensure_ascii=False, indent=2)
    destination = config.BENCHMARKS_DIR / "live_smoke.json"
    destination.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
