from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Set

from . import db
from .config import TOOL_TIMEOUT_SECONDS, WORKSPACES_DIR
from .planning_v2 import admit_plan, create_plan, planner_settings
from .tools import (
    apply_face_protection,
    detect_faces,
    inspect_media,
    prepare_private_copy,
    verify_privacy,
    write_report,
)


class TaskCancelled(Exception):
    pass


class ToolBudgetExceeded(Exception):
    pass


_active_tasks: Set[str] = set()
_active_lock = asyncio.Lock()


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _tool_key(name: str, kwargs: Dict[str, Any]) -> str:
    material = json.dumps({"tool": name, "args": _jsonable(kwargs)}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _check_task(task_id: str) -> Dict[str, Any]:
    task = db.get_task(task_id)
    if task is None:
        raise RuntimeError("任务不存在")
    if task["cancel_requested"] or task["status"] == "cancelled":
        raise TaskCancelled("用户已取消任务")
    return task


async def run_tool(runtime_task_id: str, name: str, func: Callable[..., Dict[str, Any]], **kwargs: Any) -> Dict[str, Any]:
    task = _check_task(runtime_task_id)
    key = _tool_key(name, kwargs)
    cached = db.get_cached_tool_call(runtime_task_id, key)
    if cached:
        db.emit_event(runtime_task_id, "tool_cache_hit", f"复用工具结果：{name}", {"tool": name, "idempotency_key": key[:12]})
        return cached["result"]
    if int(task["tool_calls"]) >= int(task["tool_budget"]):
        raise ToolBudgetExceeded(f"工具调用预算已耗尽：{task['tool_calls']}/{task['tool_budget']}")

    safe_args = _jsonable(kwargs)
    call_id = db.start_tool_call(runtime_task_id, name, key, safe_args)
    db.emit_event(runtime_task_id, "tool_started", f"开始执行工具：{name}", {"tool": name, "args": safe_args})
    started = time.perf_counter()
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(func, **kwargs), timeout=TOOL_TIMEOUT_SECONDS
        )
        result = _jsonable(result)
        duration_ms = (time.perf_counter() - started) * 1000
        db.finish_tool_call(call_id, "completed", duration_ms, result=result)
        db.emit_event(
            runtime_task_id,
            "tool_completed",
            f"工具完成：{name}",
            {"tool": name, "duration_ms": round(duration_ms, 2)},
        )
        return result
    except Exception as exc:
        duration_ms = (time.perf_counter() - started) * 1000
        db.finish_tool_call(call_id, "failed", duration_ms, error=f"{type(exc).__name__}: {exc}")
        db.emit_event(runtime_task_id, "tool_failed", f"工具失败：{name}", {"tool": name, "error": str(exc)})
        raise


async def _claim(task_id: str) -> bool:
    async with _active_lock:
        if task_id in _active_tasks:
            return False
        _active_tasks.add(task_id)
        return True


async def _release(task_id: str) -> None:
    async with _active_lock:
        _active_tasks.discard(task_id)


async def analyze_task(task_id: str) -> None:
    if not await _claim(task_id):
        return
    try:
        task = _check_task(task_id)
        db.update_task(task_id, status="analyzing", error=None)
        db.emit_event(task_id, "analysis_started", "开始构建任务上下文", {"input_sha256": task["input_sha256"][:16]})
        cache = db.get_media_cache(task["input_sha256"])
        if cache:
            inspection = cache["inspection"]
            faces = cache["faces"]
            db.emit_event(
                task_id,
                "media_cache_hit",
                "相同内容已分析，复用结构化媒体记忆",
                {"cached_at": cache["created_at"]},
            )
        else:
            input_path = Path(task["input_path"])
            inspection = await run_tool(task_id, "inspect_media", inspect_media, path=input_path)
            faces = await run_tool(task_id, "detect_faces", detect_faces, path=input_path)
            db.put_media_cache(task["input_sha256"], inspection, faces)

        settings = planner_settings()
        plan = await run_tool(task_id, "plan_goal", create_plan, goal=task["goal"],
                              inspection=inspection, faces=faces, **settings)
        task = _check_task(task_id)
        admit_plan(plan, int(task["tool_calls"]), int(task["tool_budget"]))
        approval_id = str(uuid.uuid4())
        db.create_approval(approval_id, task_id)
        db.update_task(task_id, status="waiting_approval", plan_json=plan)
        db.emit_event(
            task_id,
            "plan_ready",
            "结构化计划已生成，等待人工确认",
            {
                "risk_level": plan["risk_level"],
                "faces": len(plan["face_boxes"]),
                "estimated_tool_calls": plan["estimated_tool_calls"],
                "planner": plan["planner"],
            },
        )
    except TaskCancelled as exc:
        db.update_task(task_id, status="cancelled", error=str(exc))
        db.emit_event(task_id, "task_cancelled", str(exc))
    except Exception as exc:
        db.update_task(task_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        db.emit_event(task_id, "task_failed", "任务分析失败", {"error": str(exc)})
    finally:
        await _release(task_id)


async def execute_task(task_id: str) -> None:
    if not await _claim(task_id):
        return
    try:
        task = _check_task(task_id)
        approval = db.get_approval(task_id)
        if not approval or approval["status"] != "approved":
            raise PermissionError("执行计划尚未获得人工批准")
        plan = task.get("plan")
        if not plan:
            raise RuntimeError("任务缺少结构化计划")
        if task["status"] not in {"queued", "running"}:
            return

        db.update_task(task_id, status="running", error=None)
        db.emit_event(task_id, "execution_started", "审批通过，开始受控执行", {"approved_note": approval.get("note", "")})

        task_dir = WORKSPACES_DIR / task_id
        output_dir = task_dir / "output"
        private_copy = output_dir / "private_copy.png"
        protected_output = output_dir / "protected.png"
        report_path = output_dir / "report.md"
        input_path = Path(task["input_path"])

        await run_tool(
            task_id,
            "prepare_private_copy",
            prepare_private_copy,
            source=input_path,
            destination=private_copy,
        )
        final_output = private_copy
        protection_result: Dict[str, Any] = {
            "processed_faces": 0,
            "mode": "none",
            "protected_area_ratio": 0.0,
        }
        if plan["face_boxes"]:
            protection_result = await run_tool(
                task_id,
                "apply_face_protection",
                apply_face_protection,
                source=private_copy,
                destination=protected_output,
                boxes=plan["face_boxes"],
                mode=plan["protection_mode"],
                strength=plan["protection_strength"],
            )
            final_output = protected_output

        verification = await run_tool(
            task_id,
            "verify_privacy",
            verify_privacy,
            original=input_path,
            protected=final_output,
            original_face_count=plan.get("detected_face_count", len(plan["face_boxes"])),
        )
        if not verification["metadata_clean"]:
            raise RuntimeError("Verification failed: output metadata was not removed")
        result = {
            "output_name": final_output.name,
            "metadata_removed": True,
            "protection": protection_result,
            "verification": verification,
            "evidence": {
                "input_sha256": task["input_sha256"],
                "planner": plan.get("planner", {"source": "legacy"}),
                "detector": "OpenCV Haar frontal+profile",
            },
        }
        await run_tool(
            task_id,
            "write_report",
            write_report,
            path=report_path,
            task_id=task_id,
            goal=task["goal"],
            plan=plan,
            result=result,
        )
        _check_task(task_id)
        db.update_task(
            task_id,
            status="completed",
            output_path=str(final_output),
            report_path=str(report_path),
            result_json=result,
        )
        db.emit_event(
            task_id,
            "task_completed",
            "隐私处理完成，结果与审计证据已保存",
            {"output": final_output.name, "proxy_metric": verification["face_detectability_reduction"]},
        )
    except TaskCancelled as exc:
        db.update_task(task_id, status="cancelled", error=str(exc))
        db.emit_event(task_id, "task_cancelled", str(exc))
    except Exception as exc:
        db.update_task(task_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        db.emit_event(task_id, "task_failed", "任务执行失败", {"error": str(exc)})
    finally:
        await _release(task_id)


async def recover_incomplete_tasks() -> None:
    from agent import CheckpointStore

    cp_store = CheckpointStore()
    for task in db.list_tasks(limit=200):
        has_cp = cp_store.get(task["id"]) is not None
        if task["status"] == "analyzing":
            if has_cp:
                asyncio.create_task(resume_session_task(task["id"]))
            else:
                asyncio.create_task(analyze_task(task["id"]))
        elif task["status"] in {"queued", "running"}:
            approval = db.get_approval(task["id"])
            if approval and approval["status"] == "approved":
                if has_cp:
                    asyncio.create_task(resume_session_task(task["id"]))
                else:
                    asyncio.create_task(execute_task(task["id"]))


def hydrate_task(task_id: str, event_limit: int = 200) -> Optional[Dict[str, Any]]:
    from agent import CheckpointStore

    task = db.get_task(task_id)
    if task is None:
        return None
    task["approval"] = db.get_approval(task_id)
    task["events"] = db.list_events(task_id)[-event_limit:]
    task["calls"] = db.list_tool_calls(task_id)
    task["steps"] = db.list_agent_steps(task_id)
    cp = CheckpointStore().get(task_id)
    task["checkpoint"] = (
        {"sequence": cp["sequence"], "phase": cp["state"].get("phase"), "updated_at": cp["updated_at"]}
        if cp
        else None
    )
    return task


async def run_session_plan(task_id: str, session_id: str) -> Dict[str, Any]:
    from agent import CoordinatorAgent

    if not await _claim(task_id):
        return {"status": "busy", "task_id": task_id}
    try:
        coordinator = CoordinatorAgent()
        return await coordinator.plan_turn(task_id=task_id, session_id=session_id)
    except Exception as exc:
        db.update_task(task_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        db.emit_event(task_id, "task_failed", "Agent 规划失败", {"error": str(exc)})
        raise
    finally:
        await _release(task_id)


async def run_session_execute(task_id: str, session_id: str) -> Dict[str, Any]:
    from agent import CoordinatorAgent, VerificationFailedError

    if not await _claim(task_id):
        return {"status": "busy", "task_id": task_id}
    try:
        coordinator = CoordinatorAgent()
        return await coordinator.execute_approved(task_id=task_id, session_id=session_id)
    except VerificationFailedError as exc:
        return {"status": "failed", "error": str(exc), "task_id": task_id}
    except Exception as exc:
        db.update_task(task_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        db.emit_event(task_id, "task_failed", "Agent 执行失败", {"error": str(exc)})
        raise
    finally:
        await _release(task_id)


async def resume_session_task(task_id: str) -> Dict[str, Any]:
    from agent import CoordinatorAgent

    if not await _claim(task_id):
        return {"status": "busy", "task_id": task_id}
    try:
        coordinator = CoordinatorAgent()
        return await coordinator.resume_from_checkpoint(task_id=task_id)
    except Exception as exc:
        db.update_task(task_id, status="failed", error=f"{type(exc).__name__}: {exc}")
        db.emit_event(task_id, "task_failed", "断点恢复失败", {"error": str(exc)})
        raise
    finally:
        await _release(task_id)
