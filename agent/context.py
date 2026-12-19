from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from app import db


class TokenEstimator:
    """Fast heuristic token estimator for pre-flight context budget enforcement."""

    @staticmethod
    def count_text(text: Optional[str]) -> int:
        if not text:
            return 0
        ascii_count = sum(1 for ch in text if ord(ch) < 128)
        non_ascii = len(text) - ascii_count
        return max(1, ascii_count // 4 + non_ascii + 4)

    def count_message(self, message: Dict[str, Any]) -> int:
        total = 6 + self.count_text(str(message.get("content") or ""))
        if message.get("tool_calls"):
            total += self.count_text(json.dumps(message["tool_calls"], ensure_ascii=False))
        return total

    def count_messages(self, messages: List[Dict[str, Any]]) -> int:
        return sum(self.count_message(m) for m in messages) + 8


@dataclass(frozen=True)
class ContextDecision:
    messages: List[Dict[str, Any]]
    estimated_tokens: int
    max_input_tokens: int
    compacted: bool
    summary_updated: bool
    dropped_messages: int
    compaction_stage: str = "none"


class ContextManager:
    """Three-tier hierarchical context manager with token budget control and rolling summary."""

    def __init__(
        self,
        history_limit: int = 20,
        tool_result_chars: int = 6_000,
        max_input_tokens: int = 24_000,
    ) -> None:
        self.history_limit = history_limit
        self.tool_result_chars = tool_result_chars
        self.max_input_tokens = max_input_tokens
        self.estimator = TokenEstimator()

    def build_messages(
        self,
        agent_tag: str,
        system_prompt: str,
        task_context: Dict[str, Any],
        session_id: Optional[str] = None,
        extra_user_prompt: Optional[str] = None,
        memory_context: str = "",
        skill_catalog: str = "",
    ) -> List[Dict[str, Any]]:
        l1_parts = [f"[AGENT:{agent_tag.upper()}]\n{system_prompt}"]
        if memory_context.strip():
            l1_parts.append("[APPROVED_MEMORIES]\n" + memory_context.strip())
        if skill_catalog.strip():
            l1_parts.append("[APPROVED_SKILLS]\n" + skill_catalog.strip())
        if session_id:
            saved_summary = db.get_kv(f"conversation_summary:{session_id}")
            if isinstance(saved_summary, dict) and saved_summary.get("summary"):
                l1_parts.append("[ROLLING_SUMMARY]\n" + str(saved_summary["summary"]))

        messages: List[Dict[str, Any]] = [
            # L1: System-level role, boundaries, approved long-term memories, and distilled skills
            {
                "role": "system",
                "content": "\n\n".join(l1_parts),
            },
            # L2: Task-level structured context (workspace paths, current plan, retry overrides)
            {
                "role": "system",
                "content": "[TASK_CONTEXT]\n" + json.dumps(task_context, ensure_ascii=False),
            },
        ]

        # L3: Session conversation history with sliding window
        if session_id:
            history = db.get_session_messages(session_id, limit=self.history_limit)
            for row in history:
                role = row["role"]
                if role in {"user", "assistant"}:
                    messages.append({"role": role, "content": row["content"]})

        if extra_user_prompt:
            messages.append({"role": "user", "content": extra_user_prompt})

        return messages

    def prepare_step(
        self,
        messages: List[Dict[str, Any]],
        *,
        session_id: Optional[str] = None,
        max_input_tokens: Optional[int] = None,
        tool_result_chars: Optional[int] = None,
    ) -> ContextDecision:
        """Trim oversized tool outputs and compact older rounds if estimated tokens exceed budget."""
        budget = max_input_tokens or self.max_input_tokens
        char_limit = tool_result_chars or self.tool_result_chars

        system_head = [m for m in messages if m.get("role") == "system"]
        non_system = [m for m in messages if m.get("role") != "system"]

        # Stage 1: Compact oversized tool results
        reduced: List[Dict[str, Any]] = []
        tool_trimmed = False
        for msg in non_system:
            if msg.get("role") == "tool" and len(str(msg.get("content") or "")) > char_limit:
                content = str(msg["content"])
                head = content[: char_limit // 2]
                tail = content[-(char_limit // 3) :]
                compacted_msg = {
                    **msg,
                    "content": f"{head}\n...[tool output trimmed: {len(content)} chars]...\n{tail}",
                }
                reduced.append(compacted_msg)
                tool_trimmed = True
            else:
                reduced.append(dict(msg))

        candidate = [*system_head, *reduced]
        est = self.estimator.count_messages(candidate)
        if est <= budget:
            return ContextDecision(
                messages=candidate,
                estimated_tokens=est,
                max_input_tokens=budget,
                compacted=tool_trimmed,
                summary_updated=False,
                dropped_messages=0,
                compaction_stage="tool_results" if tool_trimmed else "none",
            )

        # Stage 2: Rolling summary of older messages while keeping the most recent turns
        keep_count = min(len(reduced), 4)
        older = reduced[:-keep_count] if keep_count else reduced
        recent = reduced[-keep_count:] if keep_count else []

        summary_lines = []
        for item in older:
            role = item.get("role", "msg")
            snippet = str(item.get("content") or "").replace("\n", " ")[:120]
            if snippet:
                summary_lines.append(f"- {role}: {snippet}")
        max_summary_chars = max(80, budget // 2)
        summary_text = "\n".join(summary_lines)[-max_summary_chars:]

        if session_id and summary_text:
            db.set_kv(
                f"conversation_summary:{session_id}",
                {"summary": summary_text, "covered_messages": len(older), "updated_at": db.now_iso()},
            )

        updated_head = list(system_head)
        if summary_text:
            summary_block = {"role": "system", "content": f"[ROLLING_SUMMARY]\n{summary_text}"}
            updated_head.append(summary_block)

        compacted = [*updated_head, *recent]
        # Stage 3: Drop oldest kept non-system messages if still above budget
        dropped = len(older)
        while len(recent) > 1 and self.estimator.count_messages(compacted) > budget:
            recent = recent[1:]
            dropped += 1
            compacted = [*updated_head, *recent]

        return ContextDecision(
            messages=compacted,
            estimated_tokens=self.estimator.count_messages(compacted),
            max_input_tokens=budget,
            compacted=True,
            summary_updated=bool(summary_text),
            dropped_messages=dropped,
            compaction_stage="rolling_summary",
        )

    @staticmethod
    def save_turn(
        session_id: Optional[str],
        role: str,
        content: str,
        tool_call_id: Optional[str] = None,
    ) -> None:
        if not session_id:
            return
        db.insert_message(
            session_id=session_id,
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            token_count=max(1, len(content) // 4),
        )
