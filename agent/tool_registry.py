from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from app import db
from app.config import TOOL_TIMEOUT_SECONDS
from .policy import ExecutionPolicy, PolicyViolation


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolResult:
    call_id: str
    name: str
    ok: bool
    output: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    cached: bool = False
    duration_ms: float = 0.0

    def to_message_content(self) -> str:
        payload: Dict[str, Any] = {"ok": self.ok, "tool": self.name}
        if self.output is not None:
            payload["result"] = self.output
        if self.error is not None:
            payload["error"] = self.error
        return json.dumps(payload, ensure_ascii=False)


@dataclass
class ToolDefinition:
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable[..., Dict[str, Any]]
    requires_approval: bool = False
    read_only: bool = True
    is_write_tool: bool = False
    source: str = "builtin"  # builtin | mcp


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _tool_idempotency_key(name: str, args: Dict[str, Any]) -> str:
    material = json.dumps(
        {"tool": name, "args": _jsonable(args)},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


class ToolRegistry:
    """Unified schema-driven tool registry with policy enforcement, caching, and budget tracking."""

    def __init__(self, policy: Optional[ExecutionPolicy] = None) -> None:
        self._tools: Dict[str, ToolDefinition] = {}
        self.policy = policy or ExecutionPolicy()

    def register(self, tool: ToolDefinition) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[ToolDefinition]:
        return self._tools.get(name)

    def list_names(self) -> List[str]:
        return list(self._tools.keys())

    def schemas(self, allowed_names: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
        allow = set(allowed_names) if allowed_names is not None else None
        result = []
        for name, tool in self._tools.items():
            if allow is not None and name not in allow:
                continue
            result.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
            )
        return result

    async def execute(
        self,
        task_id: str,
        call: ToolCall,
        agent_allowed_tools: Optional[Iterable[str]] = None,
        require_read_before_write: bool = True,
        use_cache: bool = True,
    ) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(call_id=call.id, name=call.name, ok=False, error=f"未知工具：{call.name}")

        task = db.get_task(task_id)
        if task is None:
            return ToolResult(call_id=call.id, name=call.name, ok=False, error="任务不存在")
        if task.get("cancel_requested") or task.get("status") == "cancelled":
            return ToolResult(call_id=call.id, name=call.name, ok=False, error="用户已取消任务")

        try:
            self.policy.validate_tool_call(
                tool_name=tool.name,
                arguments=call.arguments,
                agent_allowed_tools=agent_allowed_tools,
                require_read_before_write=require_read_before_write,
                is_write_tool=tool.is_write_tool,
                used_calls=int(task["tool_calls"]),
                tool_budget=int(task["tool_budget"]),
            )
        except (PolicyViolation, ValueError) as exc:
            db.emit_event(
                task_id,
                "policy_rejected",
                f"策略拦截工具调用：{tool.name}",
                {"tool": tool.name, "reason": str(exc)},
            )
            return ToolResult(call_id=call.id, name=call.name, ok=False, error=f"策略拦截：{exc}")

        key = _tool_idempotency_key(tool.name, call.arguments)
        if use_cache:
            cached = db.get_cached_tool_call(task_id, key)
            if cached:
                db.emit_event(
                    task_id,
                    "tool_cache_hit",
                    f"复用工具结果：{tool.name}",
                    {"tool": tool.name, "idempotency_key": key[:12]},
                )
                if tool.read_only and "path" in call.arguments:
                    self.policy.mark_read(call.arguments["path"])
                return ToolResult(
                    call_id=call.id,
                    name=tool.name,
                    ok=True,
                    output=cached["result"],
                    cached=True,
                )

        safe_args = _jsonable(call.arguments)
        call_id = db.start_tool_call(task_id, tool.name, key, safe_args)
        db.emit_event(task_id, "tool_started", f"开始执行工具：{tool.name}", {"tool": tool.name, "args": safe_args})
        started = time.perf_counter()
        try:
            output = await asyncio.wait_for(
                asyncio.to_thread(tool.function, **call.arguments),
                timeout=TOOL_TIMEOUT_SECONDS,
            )
            output = _jsonable(output)
            duration_ms = (time.perf_counter() - started) * 1000
            db.finish_tool_call(call_id, "completed", duration_ms, result=output)
            db.emit_event(
                task_id,
                "tool_completed",
                f"工具完成：{tool.name}",
                {"tool": tool.name, "duration_ms": round(duration_ms, 2)},
            )
            if tool.read_only and "path" in call.arguments:
                self.policy.mark_read(call.arguments["path"])
            if tool.is_write_tool and "destination" in call.arguments:
                # Newly produced output file is safe to inspect/protect in subsequent steps
                self.policy.mark_read(call.arguments["destination"])
            return ToolResult(
                call_id=call.id,
                name=tool.name,
                ok=True,
                output=output,
                duration_ms=round(duration_ms, 2),
            )
        except Exception as exc:
            duration_ms = (time.perf_counter() - started) * 1000
            db.finish_tool_call(call_id, "failed", duration_ms, error=f"{type(exc).__name__}: {exc}")
            db.emit_event(
                task_id,
                "tool_failed",
                f"工具失败：{tool.name}",
                {"tool": tool.name, "error": str(exc)},
            )
            return ToolResult(
                call_id=call.id,
                name=tool.name,
                ok=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=round(duration_ms, 2),
            )
