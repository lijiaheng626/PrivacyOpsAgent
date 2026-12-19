from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, Iterator, List, Optional

from .config import DB_PATH, ensure_directories


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    ensure_directories()
    conn = sqlite3.connect(str(DB_PATH), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    with connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                goal TEXT NOT NULL,
                input_name TEXT NOT NULL,
                input_path TEXT NOT NULL,
                input_sha256 TEXT NOT NULL,
                output_path TEXT,
                report_path TEXT,
                plan_json TEXT,
                result_json TEXT,
                error TEXT,
                tool_budget INTEGER NOT NULL DEFAULT 8,
                tool_calls INTEGER NOT NULL DEFAULT 0,
                cancel_requested INTEGER NOT NULL DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS approvals (
                id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL UNIQUE,
                status TEXT NOT NULL,
                requested_at TEXT NOT NULL,
                decided_at TEXT,
                note TEXT NOT NULL DEFAULT '',
                FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                kind TEXT NOT NULL,
                message TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                prev_hash TEXT NOT NULL,
                event_hash TEXT NOT NULL,
                FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                duration_ms REAL,
                args_json TEXT NOT NULL,
                result_json TEXT,
                error TEXT,
                UNIQUE(task_id, idempotency_key),
                FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS media_cache (
                input_sha256 TEXT PRIMARY KEY,
                inspection_json TEXT NOT NULL,
                faces_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                task_id TEXT,
                FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                tool_call_id TEXT,
                created_at TEXT NOT NULL,
                token_count INTEGER,
                FOREIGN KEY(session_id) REFERENCES sessions(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS agent_steps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id TEXT NOT NULL,
                step_number INTEGER NOT NULL,
                agent_name TEXT NOT NULL,
                action_type TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                duration_ms REAL,
                FOREIGN KEY(task_id) REFERENCES tasks(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                data_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS skill_candidates (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS skills (
                name TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                data_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS checkpoints (
                run_id TEXT PRIMARY KEY,
                session_id TEXT,
                sequence INTEGER NOT NULL,
                data_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS kv (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_events_task_id ON events(task_id, id);
            CREATE INDEX IF NOT EXISTS idx_calls_task_id ON tool_calls(task_id, id);
            CREATE INDEX IF NOT EXISTS idx_tasks_created_at ON tasks(created_at DESC);
            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
            CREATE INDEX IF NOT EXISTS idx_steps_task ON agent_steps(task_id, step_number, id);
            CREATE INDEX IF NOT EXISTS idx_memories_status ON memories(status, updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_skill_candidates_status ON skill_candidates(status, updated_at DESC);
            """
        )


def row_to_dict(row: Optional[sqlite3.Row]) -> Optional[Dict[str, Any]]:
    return dict(row) if row is not None else None


def insert_task(task: Dict[str, Any]) -> None:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO tasks (
                id, created_at, updated_at, status, goal, input_name,
                input_path, input_sha256, tool_budget
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                task["id"], task["created_at"], task["updated_at"], task["status"],
                task["goal"], task["input_name"], task["input_path"],
                task["input_sha256"], task["tool_budget"],
            ),
        )


def update_task(task_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = now_iso()
    json_fields = {"plan_json", "result_json"}
    normalized: Dict[str, Any] = {}
    for key, value in fields.items():
        normalized[key] = json.dumps(value, ensure_ascii=False, sort_keys=True) if key in json_fields and value is not None else value
    assignments = ", ".join(f"{key} = ?" for key in normalized)
    with connect() as conn:
        conn.execute(
            f"UPDATE tasks SET {assignments} WHERE id = ?",  # nosec: keys are internal only
            (*normalized.values(), task_id),
        )


def get_task(task_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
    task = row_to_dict(row)
    if task:
        plan_json = task.pop("plan_json", None)
        result_json = task.pop("result_json", None)
        task["plan"] = json.loads(plan_json) if plan_json else None
        task["result"] = json.loads(result_json) if result_json else None
        task["cancel_requested"] = bool(task["cancel_requested"])
    return task


def list_tasks(limit: int = 50) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    result = []
    for row in rows:
        task = row_to_dict(row) or {}
        plan_json = task.pop("plan_json", None)
        result_json = task.pop("result_json", None)
        task["plan"] = json.loads(plan_json) if plan_json else None
        task["result"] = json.loads(result_json) if result_json else None
        task["cancel_requested"] = bool(task["cancel_requested"])
        result.append(task)
    return result


def get_approval(task_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM approvals WHERE task_id = ?", (task_id,)).fetchone()
    return row_to_dict(row)


def create_approval(approval_id: str, task_id: str) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO approvals (id, task_id, status, requested_at, note) VALUES (?, ?, 'pending', ?, '')",
            (approval_id, task_id, now_iso()),
        )


def decide_approval(task_id: str, status: str, note: str) -> None:
    with connect() as conn:
        conn.execute(
            "UPDATE approvals SET status = ?, decided_at = ?, note = ? WHERE task_id = ?",
            (status, now_iso(), note, task_id),
        )


def emit_event(task_id: str, kind: str, message: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload = payload or {}
    created_at = now_iso()
    payload_json = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    with connect() as conn:
        previous = conn.execute(
            "SELECT event_hash FROM events WHERE task_id = ? ORDER BY id DESC LIMIT 1",
            (task_id,),
        ).fetchone()
        prev_hash = previous["event_hash"] if previous else "GENESIS"
        material = "|".join((prev_hash, task_id, created_at, kind, message, payload_json))
        event_hash = hashlib.sha256(material.encode("utf-8")).hexdigest()
        cursor = conn.execute(
            """
            INSERT INTO events (
                task_id, created_at, kind, message, payload_json, prev_hash, event_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (task_id, created_at, kind, message, payload_json, prev_hash, event_hash),
        )
        event_id = cursor.lastrowid
    return {
        "id": event_id,
        "task_id": task_id,
        "created_at": created_at,
        "kind": kind,
        "message": message,
        "payload": payload,
        "prev_hash": prev_hash,
        "event_hash": event_hash,
    }


def list_events(task_id: str) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM events WHERE task_id = ? ORDER BY id", (task_id,)).fetchall()
    events = []
    for row in rows:
        event = dict(row)
        event["payload"] = json.loads(event.pop("payload_json"))
        events.append(event)
    return events


def verify_event_chain(task_id: str) -> Dict[str, Any]:
    events = list_events(task_id)
    prev_hash = "GENESIS"
    for event in events:
        if event["prev_hash"] != prev_hash:
            return {"valid": False, "event_id": event["id"], "reason": "prev_hash mismatch", "count": len(events)}
        payload_json = json.dumps(event["payload"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        material = "|".join((prev_hash, task_id, event["created_at"], event["kind"], event["message"], payload_json))
        expected = hashlib.sha256(material.encode("utf-8")).hexdigest()
        if expected != event["event_hash"]:
            return {"valid": False, "event_id": event["id"], "reason": "event_hash mismatch", "count": len(events)}
        prev_hash = expected
    return {"valid": True, "count": len(events), "head": prev_hash}


def list_tool_calls(task_id: str) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM tool_calls WHERE task_id = ? ORDER BY id", (task_id,)).fetchall()
    calls = []
    for row in rows:
        call = dict(row)
        call["args"] = json.loads(call.pop("args_json"))
        call["result"] = json.loads(call.pop("result_json")) if call.get("result_json") else None
        calls.append(call)
    return calls


def get_cached_tool_call(task_id: str, idempotency_key: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM tool_calls WHERE task_id = ? AND idempotency_key = ? AND status = 'completed'",
            (task_id, idempotency_key),
        ).fetchone()
    call = row_to_dict(row)
    if call and call.get("result_json"):
        call["result"] = json.loads(call["result_json"])
    return call


def start_tool_call(task_id: str, tool_name: str, idempotency_key: str, args: Dict[str, Any]) -> int:
    with connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO tool_calls (task_id, tool_name, idempotency_key, status, started_at, args_json)
            VALUES (?, ?, ?, 'running', ?, ?)
            ON CONFLICT(task_id, idempotency_key) DO UPDATE SET
                status='running', started_at=excluded.started_at, finished_at=NULL,
                duration_ms=NULL, result_json=NULL, error=NULL
            """,
            (task_id, tool_name, idempotency_key, now_iso(), json.dumps(args, ensure_ascii=False, sort_keys=True)),
        )
        row = conn.execute(
            "SELECT id FROM tool_calls WHERE task_id = ? AND idempotency_key = ?",
            (task_id, idempotency_key),
        ).fetchone()
        conn.execute("UPDATE tasks SET tool_calls = tool_calls + 1, updated_at = ? WHERE id = ?", (now_iso(), task_id))
    return int(row["id"])


def finish_tool_call(call_id: int, status: str, duration_ms: float, result: Optional[Dict[str, Any]] = None, error: Optional[str] = None) -> None:
    with connect() as conn:
        conn.execute(
            """
            UPDATE tool_calls
            SET status = ?, finished_at = ?, duration_ms = ?, result_json = ?, error = ?
            WHERE id = ?
            """,
            (
                status,
                now_iso(),
                round(duration_ms, 3),
                json.dumps(result, ensure_ascii=False, sort_keys=True) if result is not None else None,
                error,
                call_id,
            ),
        )


def task_stats() -> Dict[str, Any]:
    with connect() as conn:
        total = conn.execute("SELECT COUNT(*) AS c FROM tasks").fetchone()["c"]
        completed = conn.execute("SELECT COUNT(*) AS c FROM tasks WHERE status = 'completed'").fetchone()["c"]
        waiting = conn.execute("SELECT COUNT(*) AS c FROM tasks WHERE status = 'waiting_approval'").fetchone()["c"]
        calls = conn.execute("SELECT COUNT(*) AS c FROM tool_calls").fetchone()["c"]
    return {"tasks": total, "completed": completed, "waiting_approval": waiting, "tool_calls": calls}


def get_media_cache(input_sha256: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute(
            "SELECT * FROM media_cache WHERE input_sha256 = ?", (input_sha256,)
        ).fetchone()
    if row is None:
        return None
    return {
        "inspection": json.loads(row["inspection_json"]),
        "faces": json.loads(row["faces_json"]),
        "created_at": row["created_at"],
    }


def put_media_cache(input_sha256: str, inspection: Dict[str, Any], faces: Dict[str, Any]) -> None:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO media_cache (input_sha256, inspection_json, faces_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(input_sha256) DO UPDATE SET
                inspection_json=excluded.inspection_json,
                faces_json=excluded.faces_json,
                created_at=excluded.created_at
            """,
            (
                input_sha256,
                json.dumps(inspection, ensure_ascii=False, sort_keys=True),
                json.dumps(faces, ensure_ascii=False, sort_keys=True),
                now_iso(),
            ),
        )


def create_session(session_id: str, task_id: Optional[str] = None) -> Dict[str, Any]:
    now = now_iso()
    with connect() as conn:
        conn.execute(
            "INSERT INTO sessions (id, created_at, updated_at, status, task_id) VALUES (?, ?, ?, 'active', ?)",
            (session_id, now, now, task_id),
        )
    return {"id": session_id, "created_at": now, "updated_at": now, "status": "active", "task_id": task_id}


def get_session(session_id: str) -> Optional[Dict[str, Any]]:
    with connect() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return row_to_dict(row)


def list_sessions(limit: int = 50) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute("SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
    return [dict(row) for row in rows]


def update_session(session_id: str, **fields: Any) -> None:
    if not fields:
        return
    fields["updated_at"] = now_iso()
    assignments = ", ".join(f"{key} = ?" for key in fields)
    with connect() as conn:
        conn.execute(
            f"UPDATE sessions SET {assignments} WHERE id = ?",  # nosec: internal keys only
            (*fields.values(), session_id),
        )


def insert_message(
    session_id: str,
    role: str,
    content: str,
    tool_call_id: Optional[str] = None,
    token_count: Optional[int] = None,
) -> int:
    now = now_iso()
    with connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO messages (session_id, role, content, tool_call_id, created_at, token_count)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (session_id, role, content, tool_call_id, now, token_count),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, session_id))
        return int(cursor.lastrowid)


def get_session_messages(session_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM (SELECT * FROM messages WHERE session_id = ? ORDER BY id DESC LIMIT ?) ORDER BY id ASC",
            (session_id, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def insert_agent_step(
    task_id: str,
    step_number: int,
    agent_name: str,
    action_type: str,
    content: str,
    duration_ms: Optional[float] = None,
) -> int:
    with connect() as conn:
        cursor = conn.execute(
            """
            INSERT INTO agent_steps (task_id, step_number, agent_name, action_type, content, created_at, duration_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (task_id, step_number, agent_name, action_type, content, now_iso(), duration_ms),
        )
        return int(cursor.lastrowid)


def list_agent_steps(task_id: str) -> List[Dict[str, Any]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM agent_steps WHERE task_id = ? ORDER BY step_number ASC, id ASC",
            (task_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_kv(key: str, default: Any = None) -> Any:
    with connect() as conn:
        row = conn.execute("SELECT value_json FROM kv WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value_json"])
    except json.JSONDecodeError:
        return default


def set_kv(key: str, value: Any) -> None:
    with connect() as conn:
        conn.execute(
            """
            INSERT INTO kv (key, value_json, updated_at) VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
            """,
            (key, json.dumps(value, ensure_ascii=False, sort_keys=True), now_iso()),
        )
