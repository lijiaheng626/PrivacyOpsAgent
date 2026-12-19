from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse

from . import db
from .benchmark import run_benchmark
from .config import (
    AGENT_TOOL_BUDGET,
    ALLOWED_SUFFIXES,
    DEFAULT_TOOL_BUDGET,
    LOG_PATH,
    MAX_UPLOAD_BYTES,
    PID_PATH,
    STATIC_DIR,
    WORKSPACES_DIR,
    ensure_directories,
)
from .engine import (
    analyze_task,
    execute_task,
    hydrate_task,
    recover_incomplete_tasks,
    resume_session_task,
    run_session_execute,
    run_session_plan,
)
from .schemas import (
    DecisionRequest,
    EvolutionReviewRequest,
    MemoryCreateRequest,
    QuarantineRequest,
    SkillToggleRequest,
)
from .planning_v2 import planner_settings
from .tools import assert_workspace_path


ensure_directories()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[logging.FileHandler(LOG_PATH, encoding="utf-8"), logging.StreamHandler()],
)
logger = logging.getLogger("privacyops")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    db.init_db()
    PID_PATH.write_text(str(os.getpid()), encoding="utf-8")
    await recover_incomplete_tasks()
    try:
        yield
    finally:
        try:
            if PID_PATH.exists() and PID_PATH.read_text(encoding="utf-8").strip() == str(os.getpid()):
                PID_PATH.unlink()
        except OSError:
            logger.warning("无法清理 PID 文件", exc_info=True)


app = FastAPI(
    title="PrivacyOps Agent",
    description="面向图像隐私任务的安全 Agent 运行后端",
    version="0.2.1",
    lifespan=lifespan,
)


def _require_task(task_id: str) -> Dict:
    task = hydrate_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return task


async def _save_uploaded_image(file: UploadFile, task_id: str) -> tuple[str, Path, str, int]:
    original_name = Path(file.filename or "upload.png").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="仅支持 JPG、PNG、WEBP 和 BMP 图片")

    input_dir = WORKSPACES_DIR / task_id / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    destination = assert_workspace_path(input_dir / f"source{suffix}")
    digest = hashlib.sha256()
    total = 0
    try:
        with destination.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="图片不能超过 12 MB")
                digest.update(chunk)
                output.write(chunk)
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    if total == 0:
        destination.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传文件为空")

    return original_name, destination, digest.hexdigest(), total


@app.get("/", response_class=HTMLResponse)
async def home() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> Dict:
    return {
        "status": "ok",
        "service": "PrivacyOps Agent",
        "version": "0.2.1",
        "dataset_downloaded": False,
        "planner": planner_settings(),
        "session_mode": os.environ.get("PRIVACYOPS_PLANNER", "rules"),
        "scope": "local single-process demo; no authentication; bind loopback only",
        "detector": "OpenCV built-in Haar frontal+profile",
        "stats": db.task_stats(),
    }


@app.post("/api/tasks", status_code=202)
async def create_task(
    goal: str = Form(..., min_length=3, max_length=1000),
    file: UploadFile = File(...),
) -> Dict:
    task_id = str(uuid.uuid4())
    original_name, destination, sha256_hex, total = await _save_uploaded_image(file, task_id)

    created_at = db.now_iso()
    db.insert_task(
        {
            "id": task_id,
            "created_at": created_at,
            "updated_at": created_at,
            "status": "analyzing",
            "goal": goal.strip(),
            "input_name": original_name,
            "input_path": str(destination),
            "input_sha256": sha256_hex,
            "tool_budget": DEFAULT_TOOL_BUDGET,
        }
    )
    db.emit_event(
        task_id,
        "task_created",
        "任务已创建，原图保存在隔离工作区",
        {"input_name": original_name, "bytes": total, "tool_budget": DEFAULT_TOOL_BUDGET},
    )
    asyncio.create_task(analyze_task(task_id))
    return {"id": task_id, "status": "analyzing"}


@app.get("/api/tasks")
async def tasks(limit: int = 50) -> List[Dict]:
    limit = max(1, min(limit, 200))
    result = []
    for task in db.list_tasks(limit=limit):
        task["approval"] = db.get_approval(task["id"])
        task.pop("input_path", None)
        task.pop("output_path", None)
        task.pop("report_path", None)
        result.append(task)
    return result


@app.get("/api/tasks/{task_id}")
async def task_detail(task_id: str) -> Dict:
    task = _require_task(task_id)
    task.pop("input_path", None)
    task.pop("output_path", None)
    task.pop("report_path", None)
    return task


@app.post("/api/tasks/{task_id}/decision")
async def decide(task_id: str, request: DecisionRequest) -> Dict:
    task = _require_task(task_id)
    if task["status"] != "waiting_approval":
        raise HTTPException(status_code=409, detail=f"当前状态不能审批：{task['status']}")
    if request.decision == "reject":
        db.decide_approval(task_id, "rejected", request.note)
        db.update_task(task_id, status="rejected")
        db.emit_event(task_id, "approval_rejected", "用户拒绝执行计划", {"note": request.note})
        return {"id": task_id, "status": "rejected"}

    db.decide_approval(task_id, "approved", request.note)
    db.update_task(task_id, status="queued")
    db.emit_event(task_id, "approval_granted", "用户批准执行计划", {"note": request.note})
    asyncio.create_task(execute_task(task_id))
    return {"id": task_id, "status": "queued"}


@app.post("/api/tasks/{task_id}/cancel")
async def cancel(task_id: str) -> Dict:
    task = _require_task(task_id)
    if task["status"] in {"completed", "failed", "rejected", "cancelled"}:
        raise HTTPException(status_code=409, detail=f"任务已经结束：{task['status']}")
    db.update_task(task_id, cancel_requested=1, status="cancelled")
    db.emit_event(task_id, "cancel_requested", "用户请求取消任务")
    return {"id": task_id, "status": "cancelled"}


@app.get("/api/tasks/{task_id}/original")
async def original_image(task_id: str) -> FileResponse:
    task = db.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    path = assert_workspace_path(Path(task["input_path"]))
    return FileResponse(path, filename=task["input_name"])


@app.get("/api/tasks/{task_id}/output")
async def output_image(task_id: str) -> FileResponse:
    task = db.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if not task.get("output_path"):
        raise HTTPException(status_code=404, detail="任务还没有输出文件")
    path = assert_workspace_path(Path(task["output_path"]))
    return FileResponse(path, filename=f"privacyops-{task_id[:8]}.png")


@app.get("/api/tasks/{task_id}/report")
async def report(task_id: str) -> FileResponse:
    task = db.get_task(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if not task.get("report_path"):
        raise HTTPException(status_code=404, detail="任务还没有报告")
    path = assert_workspace_path(Path(task["report_path"]))
    return FileResponse(path, media_type="text/markdown", filename=f"privacyops-{task_id[:8]}-report.md")


@app.get("/api/tasks/{task_id}/audit/verify")
async def verify_audit(task_id: str) -> Dict:
    _require_task(task_id)
    return db.verify_event_chain(task_id)


@app.get("/api/tasks/{task_id}/stream")
async def stream(task_id: str) -> StreamingResponse:
    _require_task(task_id)

    async def events() -> AsyncIterator[str]:
        last_id = 0
        terminal_seen = False
        while True:
            current = db.list_events(task_id)
            for event in current:
                if event["id"] > last_id:
                    last_id = event["id"]
                    yield f"id: {last_id}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
            task = db.get_task(task_id)
            if task and task["status"] in {"completed", "failed", "rejected", "cancelled"}:
                if terminal_seen:
                    break
                terminal_seen = True
            yield ": heartbeat\n\n"
            await asyncio.sleep(0.75)

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/benchmark")
async def benchmark() -> Dict:
    return await asyncio.to_thread(run_benchmark)


@app.get("/api/benchmark/latest")
async def latest_benchmark() -> Dict:
    path = Path(__file__).resolve().parent.parent / "benchmarks" / "latest.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="尚未运行 Benchmark")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Conversational Multi-Agent Session APIs
# ---------------------------------------------------------------------------


@app.post("/api/sessions", status_code=201)
async def create_session_route() -> Dict:
    session_id = str(uuid.uuid4())
    return db.create_session(session_id)


@app.get("/api/sessions")
async def list_sessions_route(limit: int = 20) -> List[Dict]:
    return db.list_sessions(limit=max(1, min(limit, 100)))


@app.get("/api/sessions/{session_id}")
async def get_session_route(session_id: str) -> Dict:
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    messages = db.get_session_messages(session_id, limit=100)
    task = hydrate_task(session["task_id"]) if session.get("task_id") else None
    if task:
        task.pop("input_path", None)
        task.pop("output_path", None)
        task.pop("report_path", None)
    return {"session": session, "messages": messages, "task": task}


@app.post("/api/sessions/{session_id}/messages")
async def send_session_message(
    session_id: str,
    message: str = Form(..., min_length=1, max_length=1000),
    file: Optional[UploadFile] = File(None),
) -> Dict:
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")

    clean_msg = message.strip()
    db.insert_message(session_id=session_id, role="user", content=clean_msg, token_count=max(1, len(clean_msg) // 4))

    task_id = session.get("task_id")
    if file is not None:
        task_id = str(uuid.uuid4())
        original_name, destination, sha256_hex, total = await _save_uploaded_image(file, task_id)
        created_at = db.now_iso()
        db.insert_task(
            {
                "id": task_id,
                "created_at": created_at,
                "updated_at": created_at,
                "status": "analyzing",
                "goal": clean_msg,
                "input_name": original_name,
                "input_path": str(destination),
                "input_sha256": sha256_hex,
                "tool_budget": AGENT_TOOL_BUDGET,
            }
        )
        db.emit_event(
            task_id,
            "task_created",
            "会话任务已创建，原图保存在隔离工作区",
            {"session_id": session_id, "input_name": original_name, "bytes": total, "tool_budget": AGENT_TOOL_BUDGET},
        )
        db.update_session(session_id, task_id=task_id)
    elif not task_id:
        raise HTTPException(status_code=400, detail="首次对话请上传一张图片")
    else:
        task = db.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail="关联任务不存在")
        db.update_task(task_id, goal=f"{task['goal']}\n用户补充：{clean_msg}")

    outcome = await run_session_plan(task_id=task_id, session_id=session_id)
    updated_task = hydrate_task(task_id)
    if updated_task:
        updated_task.pop("input_path", None)
        updated_task.pop("output_path", None)
        updated_task.pop("report_path", None)
    return {
        "session_id": session_id,
        "task_id": task_id,
        "outcome": outcome,
        "messages": db.get_session_messages(session_id, limit=100),
        "task": updated_task,
    }


# ---------------------------------------------------------------------------
# Checkpoint Resume & Controlled Self-Evolution Governance APIs
# ---------------------------------------------------------------------------


@app.post("/api/tasks/{task_id}/resume")
async def resume_task_route(task_id: str) -> Dict:
    _require_task(task_id)
    try:
        outcome = await resume_session_task(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    updated = hydrate_task(task_id)
    if updated:
        updated.pop("input_path", None)
        updated.pop("output_path", None)
        updated.pop("report_path", None)
    return {"task_id": task_id, "outcome": outcome, "task": updated}


@app.get("/api/evolution/memories")
async def list_memories_route() -> Dict:
    from agent import MemoryService

    return MemoryService().list_all()


@app.post("/api/evolution/memories", status_code=201)
async def create_memory_route(request: MemoryCreateRequest) -> Dict:
    from agent import MemoryService

    try:
        return MemoryService().create(
            title=request.title,
            summary=request.summary,
            content=request.content,
            applicability=request.applicability,
            preferences=request.preferences,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/memories/{memory_id}/approve")
async def approve_memory_route(memory_id: str, request: EvolutionReviewRequest) -> Dict:
    from agent import MemoryService

    try:
        return MemoryService().approve(memory_id, reviewer=request.reviewer, checks=request.checks)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/memories/{memory_id}/quarantine")
async def quarantine_memory_route(memory_id: str, request: QuarantineRequest) -> Dict:
    from agent import MemoryService

    try:
        return MemoryService().quarantine(memory_id, reason=request.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/evolution/skills")
async def list_skills_route() -> Dict:
    from agent import SkillLearningService

    svc = SkillLearningService()
    return {
        "candidates": svc.list_candidates(),
        "skills": svc.list_skills(),
    }


@app.post("/api/evolution/skills/{candidate_id}/promote")
async def promote_skill_route(candidate_id: str, request: EvolutionReviewRequest) -> Dict:
    from agent import SkillLearningService

    try:
        return SkillLearningService().review_and_promote(
            candidate_id,
            reviewer=request.reviewer,
            checks=request.checks,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/skills/{candidate_id}/quarantine")
async def quarantine_skill_route(candidate_id: str, request: QuarantineRequest) -> Dict:
    from agent import SkillLearningService

    try:
        return SkillLearningService().quarantine(candidate_id, reason=request.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/skills/{skill_name}/toggle")
async def toggle_skill_route(skill_name: str, request: SkillToggleRequest) -> Dict:
    from agent import SkillLearningService

    try:
        return SkillLearningService().toggle_skill(skill_name, enabled=request.enabled)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/sessions/{session_id}/approval")
async def approve_session_route(session_id: str, request: DecisionRequest) -> Dict:
    session = db.get_session(session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    task_id = session.get("task_id")
    if not task_id:
        raise HTTPException(status_code=400, detail="当前会话还没有关联任务")
    task = _require_task(task_id)
    if task["status"] != "waiting_approval":
        raise HTTPException(status_code=409, detail=f"当前状态不能审批：{task['status']}")

    if request.decision == "reject":
        db.decide_approval(task_id, "rejected", request.note)
        db.update_task(task_id, status="rejected")
        db.emit_event(task_id, "approval_rejected", "用户拒绝执行计划", {"note": request.note})
        db.insert_message(session_id=session_id, role="assistant", content="你已拒绝该计划，任务已终止，未对图片做任何修改。")
        return {"session_id": session_id, "task_id": task_id, "status": "rejected", "messages": db.get_session_messages(session_id, limit=100)}

    db.decide_approval(task_id, "approved", request.note)
    db.update_task(task_id, status="queued")
    db.emit_event(task_id, "approval_granted", "用户批准执行计划，调度多 Agent 执行", {"note": request.note})
    outcome = await run_session_execute(task_id=task_id, session_id=session_id)
    updated_task = hydrate_task(task_id)
    if updated_task:
        updated_task.pop("input_path", None)
        updated_task.pop("output_path", None)
        updated_task.pop("report_path", None)
    return {
        "session_id": session_id,
        "task_id": task_id,
        "outcome": outcome,
        "messages": db.get_session_messages(session_id, limit=100),
        "task": updated_task,
    }


# ---------------------------------------------------------------------------
# Checkpoint Resume & Controlled Self-Evolution Governance APIs
# ---------------------------------------------------------------------------


@app.post("/api/tasks/{task_id}/resume")
async def resume_task_route(task_id: str) -> Dict:
    _require_task(task_id)
    try:
        outcome = await resume_session_task(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    updated = hydrate_task(task_id)
    if updated:
        updated.pop("input_path", None)
        updated.pop("output_path", None)
        updated.pop("report_path", None)
    return {"task_id": task_id, "outcome": outcome, "task": updated}


@app.get("/api/evolution/memories")
async def list_memories_route() -> Dict:
    from agent import MemoryService

    return MemoryService().list_all()


@app.post("/api/evolution/memories", status_code=201)
async def create_memory_route(request: MemoryCreateRequest) -> Dict:
    from agent import MemoryService

    try:
        return MemoryService().create(
            title=request.title,
            summary=request.summary,
            content=request.content,
            applicability=request.applicability,
            preferences=request.preferences,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/memories/{memory_id}/approve")
async def approve_memory_route(memory_id: str, request: EvolutionReviewRequest) -> Dict:
    from agent import MemoryService

    try:
        return MemoryService().approve(memory_id, reviewer=request.reviewer, checks=request.checks)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/memories/{memory_id}/quarantine")
async def quarantine_memory_route(memory_id: str, request: QuarantineRequest) -> Dict:
    from agent import MemoryService

    try:
        return MemoryService().quarantine(memory_id, reason=request.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/evolution/skills")
async def list_skills_route() -> Dict:
    from agent import SkillLearningService

    svc = SkillLearningService()
    return {
        "candidates": svc.list_candidates(),
        "skills": svc.list_skills(),
    }


@app.post("/api/evolution/skills/{candidate_id}/promote")
async def promote_skill_route(candidate_id: str, request: EvolutionReviewRequest) -> Dict:
    from agent import SkillLearningService

    try:
        return SkillLearningService().review_and_promote(
            candidate_id,
            reviewer=request.reviewer,
            checks=request.checks,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/skills/{candidate_id}/quarantine")
async def quarantine_skill_route(candidate_id: str, request: QuarantineRequest) -> Dict:
    from agent import SkillLearningService

    try:
        return SkillLearningService().quarantine(candidate_id, reason=request.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evolution/skills/{skill_name}/toggle")
async def toggle_skill_route(skill_name: str, request: SkillToggleRequest) -> Dict:
    from agent import SkillLearningService

    try:
        return SkillLearningService().toggle_skill(skill_name, enabled=request.enabled)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
