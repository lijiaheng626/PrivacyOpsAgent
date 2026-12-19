from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

from app import db
from .checkpoint import CheckpointStore
from .context import ContextManager
from .model_client import BaseModelClient
from .tool_registry import ToolRegistry, ToolResult


class MaxStepsExceeded(RuntimeError):
    """Raised when an Agent fails to converge within max_steps."""


def _extract_json_object(text: str) -> Dict[str, Any]:
    """Parse a JSON object from model output, tolerating surrounding markdown fences."""
    raw = (text or "").strip()
    if not raw:
        return {}
    try:
        candidate = json.loads(raw)
        if isinstance(candidate, dict):
            return candidate
    except (json.JSONDecodeError, TypeError):
        pass

    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S | re.I)
    if fence:
        try:
            candidate = json.loads(fence.group(1))
            if isinstance(candidate, dict):
                return candidate
        except (json.JSONDecodeError, TypeError):
            pass

    start, end = raw.find("{"), raw.rfind("}")
    if 0 <= start < end:
        try:
            candidate = json.loads(raw[start : end + 1])
            if isinstance(candidate, dict):
                return candidate
        except (json.JSONDecodeError, TypeError):
            pass
    return {}


@dataclass
class AgentResult:
    agent_name: str
    status: str  # completed | needs_clarification | failed
    content: str
    parsed: Dict[str, Any] = field(default_factory=dict)
    steps_used: int = 0
    tool_results: List[ToolResult] = field(default_factory=list)
    model_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    llm_latency_ms: float = 0.0
    model_source: str = "rules-agent"


class AgentRuntime:
    """ReAct-style Agent loop with context budget control, telemetry, and step-level checkpoints."""

    def __init__(
        self,
        model_client: BaseModelClient,
        tool_registry: ToolRegistry,
        context_manager: ContextManager,
        checkpoint_store: Optional[CheckpointStore] = None,
        max_steps: int = 12,
    ) -> None:
        self.model = model_client
        self.tools = tool_registry
        self.context = context_manager
        self.checkpoints = checkpoint_store or CheckpointStore()
        self.max_steps = max_steps

    async def run(
        self,
        task_id: str,
        agent_name: str,
        system_prompt: str,
        task_context: Dict[str, Any],
        allowed_tools: Iterable[str],
        session_id: Optional[str] = None,
        extra_user_prompt: Optional[str] = None,
        memory_context: str = "",
        skill_catalog: str = "",
        use_cache: bool = True,
        require_read_before_write: bool = True,
        resume_messages: Optional[List[Dict[str, Any]]] = None,
        checkpoint_phase: Optional[str] = None,
        extra_checkpoint_state: Optional[Dict[str, Any]] = None,
    ) -> AgentResult:
        allowed_list = list(allowed_tools)
        if resume_messages is not None:
            messages = list(resume_messages)
        else:
            messages = self.context.build_messages(
                agent_tag=agent_name,
                system_prompt=system_prompt,
                task_context=task_context,
                session_id=session_id,
                extra_user_prompt=extra_user_prompt,
                memory_context=memory_context,
                skill_catalog=skill_catalog,
            )

        tool_schemas = self.tools.schemas(allowed_list)
        collected_results: List[ToolResult] = []
        existing_steps = len(db.list_agent_steps(task_id))

        model_calls = 0
        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        llm_latency_ms = 0.0
        model_source = "rules-agent"

        for step_idx in range(1, self.max_steps + 1):
            step_num = existing_steps + step_idx

            # Pre-flight context budget check & compaction
            decision = self.context.prepare_step(messages, session_id=session_id)
            messages = decision.messages
            if decision.compacted:
                db.insert_agent_step(
                    task_id=task_id,
                    step_number=step_num,
                    agent_name=agent_name,
                    action_type="context_compacted",
                    content=json.dumps(
                        {
                            "stage": decision.compaction_stage,
                            "estimated_tokens": decision.estimated_tokens,
                            "dropped_messages": decision.dropped_messages,
                            "summary_updated": decision.summary_updated,
                        },
                        ensure_ascii=False,
                    ),
                )

            # Save step boundary checkpoint
            self.checkpoints.save(
                run_id=task_id,
                session_id=session_id,
                sequence=step_num,
                state={
                    "phase": checkpoint_phase or agent_name,
                    "agent_name": agent_name,
                    "step_number": step_num,
                    "messages": messages,
                    **(extra_checkpoint_state or {}),
                },
            )

            started = time.perf_counter()
            response = await self.model.chat(
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
                tool_choice="auto",
            )
            think_ms = round((time.perf_counter() - started) * 1000, 2)

            model_calls += 1
            llm_latency_ms += float(response.latency_ms or think_ms)
            model_source = response.source or model_source
            if isinstance(response.usage, dict):
                pt = int(response.usage.get("prompt_tokens") or 0)
                ct = int(response.usage.get("completion_tokens") or 0)
                tt = int(response.usage.get("total_tokens") or (pt + ct))
                prompt_tokens += pt
                completion_tokens += ct
                total_tokens += tt

            if response.tool_calls:
                assistant_msg: Dict[str, Any] = {
                    "role": "assistant",
                    "content": response.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in response.tool_calls
                    ],
                }
                messages.append(assistant_msg)
                db.insert_agent_step(
                    task_id=task_id,
                    step_number=step_num,
                    agent_name=agent_name,
                    action_type="tool_call",
                    content=json.dumps(
                        [{"tool": tc.name, "args": tc.arguments} for tc in response.tool_calls],
                        ensure_ascii=False,
                    ),
                    duration_ms=think_ms,
                )

                for tc in response.tool_calls:
                    result = await self.tools.execute(
                        task_id=task_id,
                        call=tc,
                        agent_allowed_tools=allowed_list,
                        require_read_before_write=require_read_before_write,
                        use_cache=use_cache,
                    )
                    collected_results.append(result)
                    tool_msg_content = result.to_message_content()
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_msg_content,
                        }
                    )
                    db.insert_agent_step(
                        task_id=task_id,
                        step_number=step_num,
                        agent_name=agent_name,
                        action_type="tool_result",
                        content=tool_msg_content,
                        duration_ms=result.duration_ms,
                    )
                continue

            parsed = _extract_json_object(response.content)
            status = "needs_clarification" if parsed.get("status") == "needs_clarification" else "completed"
            db.insert_agent_step(
                task_id=task_id,
                step_number=step_num,
                agent_name=agent_name,
                action_type="clarification" if status == "needs_clarification" else "final",
                content=response.content,
                duration_ms=think_ms,
            )
            return AgentResult(
                agent_name=agent_name,
                status=status,
                content=response.content,
                parsed=parsed,
                steps_used=step_idx,
                tool_results=collected_results,
                model_calls=model_calls,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                llm_latency_ms=round(llm_latency_ms, 2),
                model_source=model_source,
            )

        raise MaxStepsExceeded(f"Agent {agent_name} 在 {self.max_steps} 步内未收敛")
