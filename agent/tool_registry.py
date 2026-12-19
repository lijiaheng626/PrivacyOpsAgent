from __future__ import annotations

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from app import db
from app.config import TOOL_TIMEOUT_SECONDS, WORKSPACES_DIR
from tools.common import assert_workspace_path, file_sha256
from .policy import ExecutionPolicy, PolicyViolation

_PATH_ARG_KEYS = ("path", "source", "destination", "original", "protected")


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
    llm_output: Optional[Dict[str, Any]] = None

    def to_message_content(self) -> str:
        payload: Dict[str, Any] = {"ok": self.ok, "tool": self.name}
        visible_output = self.llm_output if self.llm_output is not None else self.output
        if visible_output is not None:
            payload["result"] = visible_output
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


def resolve_task_path(task_id: str, raw_path: str | Path) -> Path:
    """Resolve virtual task-relative paths inside workspaces/<task_id>/ and block escapes."""
    p = Path(raw_path)
    task_root = (WORKSPACES_DIR / task_id).resolve()
    if not p.is_absolute():
        resolved = (task_root / p).resolve()
        if resolved != task_root and task_root not in resolved.parents:
            raise PolicyViolation("路径越界：相对路径不能逃逸当前任务工作区")
        return assert_workspace_path(resolved)
    return assert_workspace_path(p)


def sanitize_for_model(task_id: str, value: Any) -> Any:
    """Strip host filesystem prefixes before tool outputs enter LLM context."""
    task_root_str = str((WORKSPACES_DIR / task_id).resolve())
    ws_root_str = str(WORKSPACES_DIR.resolve())

    def _clean(item: Any) -> Any:
        if isinstance(item, Path):
            item = str(item)
        if isinstance(item, str):
            if item == task_root_str:
                return "."
            if item.startswith(task_root_str + "/"):
                return item[len(task_root_str) + 1 :]
            if ws_root_str in item:
                return item.replace(ws_root_str, "<workspace>")
            return item
        if isinstance(item, dict):
            return {str(k): _clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [_clean(v) for v in item]
        return item

    return _clean(value)


def _attach_artifact_binding(tool_name: str, resolved_args: Dict[str, Any], output: Any) -> Any:
    """Bind mutating and verification tool receipts to canonical paths and SHA-256 digests."""
    if not isinstance(output, dict):
        return output
    enriched = dict(output)
    if tool_name in {"strip_metadata", "prepare_private_copy", "apply_face_protection"}:
        src = resolved_args.get("source")
        dst = resolved_args.get("destination")
        if src:
            enriched.setdefault("source_path", str(src))
            if "source_sha256" not in enriched and Path(src).is_file():
                enriched["source_sha256"] = file_sha256(Path(src))
        if dst:
            enriched.setdefault("output_path", str(dst))
            if "output_sha256" not in enriched and Path(dst).is_file():
                enriched["output_sha256"] = file_sha256(Path(dst))
    elif tool_name == "verify_privacy":
        orig = resolved_args.get("original")
        prot = resolved_args.get("protected")
        if orig:
            enriched.setdefault("original_path", str(orig))
            if "original_sha256" not in enriched and Path(orig).is_file():
                enriched["original_sha256"] = file_sha256(Path(orig))
        if prot:
            enriched.setdefault("protected_path", str(prot))
            if "protected_sha256" not in enriched and Path(prot).is_file():
                enriched["protected_sha256"] = file_sha256(Path(prot))
    return enriched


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

        resolved_args = dict(call.arguments)
        try:
            for key in _PATH_ARG_KEYS:
                if key in resolved_args and resolved_args[key] is not None:
                    resolved_args[key] = str(resolve_task_path(task_id, resolved_args[key]))
            self.policy.validate_tool_call(
                tool_name=tool.name,
                arguments=resolved_args,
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

        key = _tool_idempotency_key(tool.name, resolved_args)
        if use_cache:
            cached = db.get_cached_tool_call(task_id, key)
            if cached:
                db.emit_event(
                    task_id,
                    "tool_cache_hit",
                    f"复用工具结果：{tool.name}",
                    {"tool": tool.name, "idempotency_key": key[:12]},
                )
                if tool.read_only and "path" in resolved_args:
                    self.policy.mark_read(resolved_args["path"])
                if tool.is_write_tool and "destination" in resolved_args:
                    self.policy.mark_read(resolved_args["destination"])
                cached_out = _attach_artifact_binding(tool.name, resolved_args, cached["result"])
                return ToolResult(
                    call_id=call.id,
                    name=tool.name,
                    ok=True,
                    output=cached_out,
                    cached=True,
                    llm_output=sanitize_for_model(task_id, cached_out),
                )

        safe_args = _jsonable(resolved_args)
        call_id = db.start_tool_call(task_id, tool.name, key, safe_args)
        db.emit_event(task_id, "tool_started", f"开始执行工具：{tool.name}", {"tool": tool.name, "args": safe_args})
        started = time.perf_counter()
        try:
            output = await asyncio.wait_for(
                asyncio.to_thread(tool.function, **resolved_args),
                timeout=TOOL_TIMEOUT_SECONDS,
            )
            output = _attach_artifact_binding(tool.name, resolved_args, _jsonable(output))
            duration_ms = (time.perf_counter() - started) * 1000
            db.finish_tool_call(call_id, "completed", duration_ms, result=output)
            db.emit_event(
                task_id,
                "tool_completed",
                f"工具完成：{tool.name}",
                {"tool": tool.name, "duration_ms": round(duration_ms, 2)},
            )
            if tool.read_only and "path" in resolved_args:
                self.policy.mark_read(resolved_args["path"])
            if tool.is_write_tool and "destination" in resolved_args:
                # Newly produced output file is safe to inspect/protect in subsequent steps
                self.policy.mark_read(resolved_args["destination"])
            return ToolResult(
                call_id=call.id,
                name=tool.name,
                ok=True,
                output=output,
                duration_ms=round(duration_ms, 2),
                llm_output=sanitize_for_model(task_id, output),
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
