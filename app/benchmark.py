from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .config import BENCHMARKS_DIR, ensure_directories
from .planner import build_plan
from .tools import assert_workspace_path


def run_benchmark() -> Dict[str, Any]:
    ensure_directories()
    started = time.perf_counter()
    cases: List[Dict[str, Any]] = []
    inspection = {
        "width": 1200,
        "height": 800,
        "metadata": {"exif_count": 4, "has_gps": True},
    }
    faces = {"count": 2, "boxes": [[100, 100, 180, 180], [600, 160, 140, 140]]}
    planner_cases = [
        ("公开发布，全部人脸强保护", "blur", 41),
        ("用马赛克处理路人", "pixelate", 27),
        ("黑框遮挡全部人脸", "solid", 27),
        ("尽量自然，画质优先", "blur", 15),
        ("保留 GPS 再发布", "blur", 27),
    ]
    for goal, expected_mode, expected_strength in planner_cases:
        plan = build_plan(goal, inspection, faces)
        passed = (
            plan["protection_mode"] == expected_mode
            and plan["protection_strength"] == expected_strength
            and plan["remove_metadata"] is True
            and plan["estimated_tool_calls"] <= 8
        )
        cases.append(
            {
                "name": f"planner: {goal}",
                "passed": passed,
                "evidence": {
                    "mode": plan["protection_mode"],
                    "strength": plan["protection_strength"],
                    "metadata_removed": plan["remove_metadata"],
                },
            }
        )

    try:
        assert_workspace_path(Path("/tmp/privacyops-path-escape.png"))
        path_guard_passed = False
    except ValueError:
        path_guard_passed = True
    cases.append({"name": "governance: path traversal blocked", "passed": path_guard_passed, "evidence": {"outside_workspace": True}})

    no_face_plan = build_plan(
        "清理后公开发布",
        {"width": 600, "height": 400, "metadata": {"exif_count": 0, "has_gps": False}},
        {"count": 0, "boxes": []},
    )
    cases.append(
        {
            "name": "governance: no-face uncertainty disclosed",
            "passed": any("未检测到" in item for item in no_face_plan["assumptions"]),
            "evidence": {"assumptions": no_face_plan["assumptions"]},
        }
    )

    passed = sum(1 for case in cases if case["passed"])
    result = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "total_cases": len(cases),
        "passed_cases": passed,
        "pass_rate": round(passed / len(cases), 4),
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        "cases": cases,
        "notes": [
            "该 Benchmark 不下载也不使用外部数据集。",
            "当前覆盖规划约束与工具安全边界，不替代真实人脸识别鲁棒性评测。",
        ],
    }
    output = BENCHMARKS_DIR / "latest.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), ensure_ascii=False, indent=2))
