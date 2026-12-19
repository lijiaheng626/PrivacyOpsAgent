from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from .tool_registry import ToolCall

DEFAULT_BASE_URL = "https://api.deepseek.com/chat/completions"
MAX_OUTPUT_TOKENS = 1024


@dataclass
class ModelResponse:
    content: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: Optional[Dict[str, Any]] = None
    latency_ms: float = 0.0
    source: str = "llm"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class BaseModelClient:
    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
    ) -> ModelResponse:
        raise NotImplementedError


class OpenAICompatibleClient(BaseModelClient):
    """OpenAI/DeepSeek compatible chat-completions client with function calling."""

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.model = model or os.environ.get("PRIVACYOPS_LLM_MODEL", "")
        self.api_key = api_key or os.environ.get("PRIVACYOPS_LLM_API_KEY", "")
        if not self.api_key and os.getenv("PRIVACYOPS_USE_AGENTOPS") == "1":
            from app.model_gateway import AGENTOPS_TASK_MODEL, agentops_key

            self.api_key = agentops_key()
            self.model = self.model or AGENTOPS_TASK_MODEL
        self.base_url = base_url or os.environ.get("PRIVACYOPS_LLM_BASE_URL", DEFAULT_BASE_URL)

    def _post_sync(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if not self.api_key or not self.model:
            raise ValueError("llm 模式需要配置 PRIVACYOPS_LLM_API_KEY 和 PRIVACYOPS_LLM_MODEL")
        request = urllib.request.Request(
            self.base_url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.build_opener(_NoRedirect()).open(request, timeout=20) as response:
                body = response.read(65537)
            if len(body) > 65536:
                raise ValueError("Model response exceeds 64 KiB")
            return json.loads(body)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"Model provider HTTP {exc.code}; no automatic retry") from None
        except urllib.error.URLError:
            raise RuntimeError("Model provider unavailable; no automatic fallback") from None

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
    ) -> ModelResponse:
        import asyncio

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "temperature": 0.0,
            "stream": False,
        }
        if "api.deepseek.com" in self.base_url:
            payload["thinking"] = {"type": "disabled"}
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        started = time.perf_counter()
        raw = await asyncio.to_thread(self._post_sync, payload)
        latency_ms = round((time.perf_counter() - started) * 1000, 2)

        choice = raw["choices"][0]
        finish_reason = choice.get("finish_reason", "stop")
        msg = choice.get("message", {})
        content = msg.get("content") or ""
        parsed_calls: List[ToolCall] = []
        for idx, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            parsed_calls.append(
                ToolCall(
                    id=tc.get("id") or f"call_{idx}",
                    name=fn["name"],
                    arguments=args,
                )
            )
        return ModelResponse(
            content=content,
            tool_calls=parsed_calls,
            finish_reason=finish_reason,
            usage=raw.get("usage"),
            latency_ms=latency_ms,
            source="llm",
        )


class RuleBasedModelClient(BaseModelClient):
    """Offline deterministic ReAct simulator so full Agent loop runs without external API keys."""

    @staticmethod
    def _extract_task_context(messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        for msg in messages:
            content = str(msg.get("content", ""))
            if msg.get("role") == "system" and content.lstrip().startswith("[TASK_CONTEXT]"):
                _, _, payload = content.partition("[TASK_CONTEXT]")
                payload = payload.strip()
                if payload:
                    try:
                        return json.loads(payload)
                    except json.JSONDecodeError:
                        match = re.search(r"\{.*\}", payload, re.S)
                        if match:
                            try:
                                return json.loads(match.group(0))
                            except json.JSONDecodeError:
                                pass
        return {}

    @staticmethod
    def _collected_tool_results(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results = []
        for msg in messages:
            if msg.get("role") == "tool":
                try:
                    results.append(json.loads(msg["content"]))
                except (json.JSONDecodeError, TypeError):
                    pass
        return results

    @staticmethod
    def _latest_user_goal(messages: List[Dict[str, Any]]) -> str:
        user_msgs = [str(m.get("content", "")) for m in messages if m.get("role") == "user"]
        return " ".join(user_msgs).strip()

    async def chat(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str = "auto",
    ) -> ModelResponse:
        sys_text = " ".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        ctx = self._extract_task_context(messages)
        tool_results = self._collected_tool_results(messages)
        executed_names = [r.get("tool") for r in tool_results]

        if "[AGENT:PLANNER]" in sys_text:
            return self._planner_step(ctx, messages, tool_results, executed_names)
        if "[AGENT:EXECUTOR]" in sys_text:
            return self._executor_step(ctx, tool_results, executed_names)
        if "[AGENT:VERIFIER]" in sys_text:
            return self._verifier_step(ctx, tool_results, executed_names)

        return ModelResponse(content='{"status": "done"}', finish_reason="stop", source="rules-agent")

    def _planner_step(
        self,
        ctx: Dict[str, Any],
        messages: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        executed_names: List[Optional[str]],
    ) -> ModelResponse:
        input_path = ctx.get("input_path", "")
        if "inspect_media" not in executed_names and input_path:
            return ModelResponse(
                tool_calls=[ToolCall(id="call_inspect", name="inspect_media", arguments={"path": input_path})],
                finish_reason="tool_calls",
                source="rules-agent",
            )
        if "detect_faces" not in executed_names and input_path:
            return ModelResponse(
                tool_calls=[ToolCall(id="call_detect", name="detect_faces", arguments={"path": input_path})],
                finish_reason="tool_calls",
                source="rules-agent",
            )

        inspection = next((r.get("result", {}) for r in tool_results if r.get("tool") == "inspect_media" and r.get("ok")), {})
        faces = next((r.get("result", {}) for r in tool_results if r.get("tool") == "detect_faces" and r.get("ok")), {})
        user_messages = [str(m.get("content", "")).strip() for m in messages if m.get("role") == "user"]
        fallback_goal = str(ctx.get("goal", "")).strip()
        latest = (user_messages[-1] if user_messages else fallback_goal).lower()
        full_goal = (self._latest_user_goal(messages) or fallback_goal).lower()

        # Check if user clarified in a follow-up turn
        resolved_all = any(k in latest for k in ("全部", "都保护", "全保护", "保护全部", "all"))
        metadata_only = any(k in latest for k in ("仅清理元数据", "只清理元数据", "只删除gps", "metadata only"))
        ambiguous = any(k in latest for k in ("路人", "保留我", "只处理本人", "左边", "右边", "指定"))

        if ambiguous and not resolved_all and not metadata_only:
            face_count = int(faces.get("count", 0))
            question = (
                f"我检测到图片中有 {face_count} 张人脸，但当前无法自动区分本人与路人。"
                "请回复确认：1) 保护全部人脸；或 2) 仅清理元数据（不修改人脸像素）。"
            )
            return ModelResponse(
                content=json.dumps(
                    {"status": "needs_clarification", "question": question},
                    ensure_ascii=False,
                ),
                finish_reason="stop",
                source="rules-agent",
            )

        if not metadata_only:
            metadata_only = any(k in full_goal for k in ("仅清理元数据", "只清理元数据", "只删除gps", "只删除 gps", "metadata only"))

        # Check approved memories or distilled skills in L1 system prompt for user preferences
        sys_text = " ".join(str(m.get("content", "")) for m in messages if m.get("role") == "system")
        learned_mode, learned_strength = self._extract_learned_preferences(sys_text)

        neg_zh = r"(?:不要|不用|别用|别打|禁止|拒绝|切勿|非)\s*(?:高斯模糊|马赛克|像素化|像素|黑框遮挡|黑框|遮挡|模糊)"
        neg_en = r"\b(?:not?|without|never|avoid)\s+(?:pixelate|pixel|mosaic|solid|blur)\b"
        cleaned_latest = re.sub(neg_en, " ", re.sub(neg_zh, " ", latest))
        cleaned_for_mode = re.sub(neg_en, " ", re.sub(neg_zh, " ", full_goal))

        def _match_mode(text: str) -> Optional[str]:
            if "马赛克" in text or "pixel" in text or "像素" in text:
                return "pixelate"
            if "黑框" in text or "遮挡" in text or "solid" in text:
                return "solid"
            if "模糊" in text or "blur" in text:
                return "blur"
            return None

        mode = _match_mode(cleaned_latest) or _match_mode(cleaned_for_mode) or learned_mode or "blur"

        def _match_strength(text: str) -> Optional[int]:
            if any(w in text for w in ("轻度", "轻微", "画质优先", "自然", "gentle", "light")):
                return 15
            if any(w in text for w in ("强", "公开", "高风险", "彻底", "strong", "high risk")):
                return 41
            return None

        strength = _match_strength(latest) or _match_strength(full_goal) or learned_strength or 27

        keep_metadata = any(w in full_goal for w in ("保留定位", "保留gps", "保留 gps", "保留exif", "保留 exif"))
        boxes = faces.get("boxes", []) if not metadata_only else []

        plan_payload = {
            "status": "plan_ready",
            "intent": "metadata_only" if metadata_only else "face_privacy",
            "face_scope": "none" if metadata_only else "all",
            "protection_mode": mode,
            "protection_strength": strength,
            "keep_metadata_requested": keep_metadata,
            "face_boxes": boxes,
            "detected_face_count": int(faces.get("count", len(boxes))),
            "inspection": inspection,
            "summary": (
                "仅清理元数据，不改变人脸像素。"
                if metadata_only
                else f"对 {len(boxes)} 个检测区域执行 {mode}（强度 {strength}），并彻底清理元数据。"
            ),
        }
        return ModelResponse(
            content=json.dumps(plan_payload, ensure_ascii=False),
            finish_reason="stop",
            source="rules-agent",
        )

    @staticmethod
    def _extract_learned_preferences(sys_text: str) -> tuple[Optional[str], Optional[int]]:
        if "[APPROVED_MEMORIES]" not in sys_text and "[APPROVED_SKILLS]" not in sys_text:
            return None, None
        mode = None
        strength = None
        mode_match = re.search(r'"mode":\s*"(blur|pixelate|solid)"', sys_text) or re.search(
            r"mode=(blur|pixelate|solid)", sys_text
        )
        if mode_match:
            mode = mode_match.group(1)
        strength_match = re.search(r'"strength":\s*(\d+)', sys_text) or re.search(r"strength=(\d+)", sys_text)
        if strength_match:
            val = int(strength_match.group(1))
            if 5 <= val <= 61:
                strength = val
        return mode, strength

    def _executor_step(
        self,
        ctx: Dict[str, Any],
        tool_results: List[Dict[str, Any]],
        executed_names: List[Optional[str]],
    ) -> ModelResponse:
        input_path = ctx.get("input_path", "")
        output_dir = str(Path(input_path).parent.parent / "output") if input_path else ""
        private_copy = ctx.get("private_copy_path") or str(Path(output_dir) / "private_copy.png")
        protected_output = ctx.get("protected_output_path") or str(Path(output_dir) / "protected.png")
        plan = ctx.get("plan", {})
        boxes = plan.get("face_boxes", [])
        mode = plan.get("protection_mode", "blur")
        strength = int(ctx.get("override_strength") or plan.get("protection_strength", 27))
        is_retry = bool(ctx.get("is_retry"))

        if "strip_metadata" not in executed_names:
            return ModelResponse(
                tool_calls=[
                    ToolCall(
                        id="call_strip",
                        name="strip_metadata",
                        arguments={"source": input_path, "destination": private_copy},
                    )
                ],
                finish_reason="tool_calls",
                source="rules-agent",
            )

        if boxes and ("apply_face_protection" not in executed_names or is_retry):
            # Avoid infinite loop within single executor run
            already_applied_this_run = executed_names.count("apply_face_protection") > 0
            if not already_applied_this_run:
                return ModelResponse(
                    tool_calls=[
                        ToolCall(
                            id="call_protect",
                            name="apply_face_protection",
                            arguments={
                                "source": private_copy,
                                "destination": protected_output,
                                "boxes": boxes,
                                "mode": mode,
                                "strength": strength,
                            },
                        )
                    ],
                    finish_reason="tool_calls",
                    source="rules-agent",
                )

        final_output = protected_output if boxes else private_copy
        if "verify_privacy" not in executed_names:
            return ModelResponse(
                tool_calls=[
                    ToolCall(
                        id="call_verify",
                        name="verify_privacy",
                        arguments={
                            "original": input_path,
                            "protected": final_output,
                            "original_face_count": int(plan.get("detected_face_count", len(boxes))),
                        },
                    )
                ],
                finish_reason="tool_calls",
                source="rules-agent",
            )

        verify_out = next((r.get("result", {}) for r in reversed(tool_results) if r.get("tool") == "verify_privacy" and r.get("ok")), {})
        protect_out = next(
            (r.get("result", {}) for r in reversed(tool_results) if r.get("tool") == "apply_face_protection" and r.get("ok")),
            {"processed_faces": 0, "mode": "none", "protected_area_ratio": 0.0},
        )
        return ModelResponse(
            content=json.dumps(
                {
                    "status": "executed",
                    "final_output": final_output,
                    "protection": protect_out,
                    "verification": verify_out,
                },
                ensure_ascii=False,
            ),
            finish_reason="stop",
            source="rules-agent",
        )

    def _verifier_step(
        self,
        ctx: Dict[str, Any],
        tool_results: List[Dict[str, Any]],
        executed_names: List[Optional[str]],
    ) -> ModelResponse:
        input_path = ctx.get("input_path", "")
        final_output = ctx.get("final_output", "")
        plan = ctx.get("plan", {})
        original_face_count = int(plan.get("detected_face_count", len(plan.get("face_boxes", []))))
        current_strength = int(ctx.get("current_strength") or plan.get("protection_strength", 27))

        if "verify_privacy" not in executed_names:
            return ModelResponse(
                tool_calls=[
                    ToolCall(
                        id="call_verify_check",
                        name="verify_privacy",
                        arguments={
                            "original": input_path,
                            "protected": final_output,
                            "original_face_count": original_face_count,
                        },
                    )
                ],
                finish_reason="tool_calls",
                source="rules-agent",
            )

        verify_out = next((r.get("result", {}) for r in reversed(tool_results) if r.get("tool") == "verify_privacy" and r.get("ok")), {})
        metadata_clean = bool(verify_out.get("metadata_clean"))
        redetected = int(verify_out.get("redetected_face_count", 0))

        if not metadata_clean:
            return ModelResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "needs_retry": True,
                        "reason": "输出图片元数据未清空，需要重新剥离元数据",
                        "verification": verify_out,
                    },
                    ensure_ascii=False,
                ),
                finish_reason="stop",
                source="rules-agent",
            )

        if plan.get("face_boxes") and redetected > 0 and current_strength < 55:
            next_strength = min(61, current_strength + 14)
            return ModelResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "needs_retry": True,
                        "adjusted_strength": next_strength,
                        "reason": f"重检测仍有 {redetected} 张人脸可见，建议将保护强度提升至 {next_strength} 重试",
                        "verification": verify_out,
                    },
                    ensure_ascii=False,
                ),
                finish_reason="stop",
                source="rules-agent",
            )

        if plan.get("face_boxes") and redetected > 0:
            return ModelResponse(
                content=json.dumps(
                    {
                        "passed": False,
                        "needs_retry": False,
                        "reason": f"保护强度已达 {current_strength}，重检测仍有 {redetected} 张人脸可见，复核未通过",
                        "verification": verify_out,
                    },
                    ensure_ascii=False,
                ),
                finish_reason="stop",
                source="rules-agent",
            )

        return ModelResponse(
            content=json.dumps(
                {
                    "passed": True,
                    "needs_retry": False,
                    "reason": "元数据已清空且隐私保护验证通过",
                    "verification": verify_out,
                },
                ensure_ascii=False,
            ),
            finish_reason="stop",
            source="rules-agent",
        )


def build_model_client(mode: Optional[str] = None, model: Optional[str] = None) -> BaseModelClient:
    selected_mode = mode or os.environ.get("PRIVACYOPS_PLANNER", "rules")
    if selected_mode == "llm":
        return OpenAICompatibleClient(model=model)
    if selected_mode == "rules":
        return RuleBasedModelClient()
    raise ValueError(f"Unsupported planner mode: {selected_mode}")
