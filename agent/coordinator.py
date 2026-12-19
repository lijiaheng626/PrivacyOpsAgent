from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from app import db
from app.config import WORKSPACES_DIR
from app.planning_v2 import admit_plan
from tools.common import file_sha256
from .agents import EXECUTOR_SPEC, PLANNER_SPEC, VERIFIER_SPEC
from .checkpoint import CheckpointStore
from .context import ContextManager
from .memory import MemoryService
from .model_client import BaseModelClient, build_model_client
from .policy import ExecutionPolicy, PolicyViolation
from .runtime import AgentResult, AgentRuntime
from .skill_learning import SkillLearningService
from .tool_defs import create_default_registry
from .tool_registry import ToolCall, ToolRegistry, resolve_task_path


class VerificationFailedError(RuntimeError):
    """Raised when final Verifier checks fail after exhausting bounded retries."""


def _relative_task_path(task_id: str, path_str: str) -> str:
    task_root = (WORKSPACES_DIR / task_id).resolve()
    resolved = Path(path_str).resolve()
    try:
        return resolved.relative_to(task_root).as_posix()
    except ValueError:
        return Path(path_str).name


def _empty_telemetry(source: str = "rules-agent") -> Dict[str, Any]:
    return {
        "model_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "llm_latency_ms": 0.0,
        "source": source,
    }


def _add_telemetry(bucket: Dict[str, Any], result: AgentResult) -> Dict[str, Any]:
    bucket["model_calls"] = int(bucket.get("model_calls", 0)) + result.model_calls
    bucket["prompt_tokens"] = int(bucket.get("prompt_tokens", 0)) + result.prompt_tokens
    bucket["completion_tokens"] = int(bucket.get("completion_tokens", 0)) + result.completion_tokens
    bucket["total_tokens"] = int(bucket.get("total_tokens", 0)) + result.total_tokens
    bucket["llm_latency_ms"] = round(float(bucket.get("llm_latency_ms", 0.0)) + result.llm_latency_ms, 2)
    bucket["source"] = result.model_source or bucket.get("source", "rules-agent")
    return bucket


def _latest_tool_output(result: Optional[AgentResult], tool_name: str) -> Optional[Dict[str, Any]]:
    if result is None:
        return None
    for item in reversed(result.tool_results):
        if item.name == tool_name and item.ok and isinstance(item.output, dict):
            return item.output
    return None


def _latest_tool_output_multi(results: list[AgentResult], *tool_names: str) -> Optional[Dict[str, Any]]:
    names = set(tool_names)
    for result in reversed(results):
        for item in reversed(result.tool_results):
            if item.name in names and item.ok and isinstance(item.output, dict):
                return item.output
    return None


class CoordinatorAgent:
    """Top-level orchestrator with fail-closed verification, checkpoints, memory, and skill evolution."""

    def __init__(
        self,
        model_client: Optional[BaseModelClient] = None,
        registry: Optional[ToolRegistry] = None,
        context_manager: Optional[ContextManager] = None,
        checkpoint_store: Optional[CheckpointStore] = None,
        memory_service: Optional[MemoryService] = None,
        skill_learning: Optional[SkillLearningService] = None,
        max_retries: int = 1,
    ) -> None:
        self.policy = ExecutionPolicy()
        self.registry = registry or create_default_registry(policy=self.policy)
        self.context = context_manager or ContextManager()
        self.checkpoints = checkpoint_store or CheckpointStore()
        self.memory = memory_service or MemoryService()
        self.skill_learning = skill_learning or SkillLearningService()
        self.model = model_client or build_model_client()
        self.runtime = AgentRuntime(
            model_client=self.model,
            tool_registry=self.registry,
            context_manager=self.context,
            checkpoint_store=self.checkpoints,
        )
        self.max_retries = max_retries

    async def plan_turn(self, task_id: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        task = db.get_task(task_id)
        if task is None:
            raise RuntimeError("任务不存在")

        db.update_task(task_id, status="analyzing", error=None)
        recalled_memories = self.memory.render_recall_context(task["goal"])
        skill_catalog = self.skill_learning.skill_catalog()

        db.emit_event(
            task_id,
            "agent_planning_started",
            "Planner Agent 开始分析图片并规划任务",
            {
                "session_id": session_id,
                "memories_recalled": bool(recalled_memories),
                "skills_injected": bool(skill_catalog),
            },
        )

        # Pass only a virtual task-relative path so host filesystem paths never leave the machine.
        rel_input = _relative_task_path(task_id, task["input_path"])
        task_ctx = {
            "task_id": task_id,
            "goal": task["goal"],
            "input_path": rel_input,
            "input_sha256": task["input_sha256"][:16],
        }

        planner_result = await self.runtime.run(
            task_id=task_id,
            agent_name=PLANNER_SPEC.name,
            system_prompt=PLANNER_SPEC.system_prompt,
            task_context=task_ctx,
            allowed_tools=PLANNER_SPEC.allowed_tools,
            session_id=session_id,
            extra_user_prompt=None if session_id else task["goal"],
            memory_context=recalled_memories,
            skill_catalog=skill_catalog,
            checkpoint_phase="planning",
        )
        planner_telemetry = _add_telemetry(_empty_telemetry(planner_result.model_source), planner_result)

        if planner_result.status == "needs_clarification":
            question = planner_result.parsed.get("question") or planner_result.content
            db.update_task(task_id, status="needs_clarification")
            db.emit_event(
                task_id,
                "clarification_requested",
                "Planner Agent 请求用户进一步澄清",
                {"question": question, "telemetry": planner_telemetry},
            )
            self.context.save_turn(session_id, "assistant", question)
            return {
                "status": "needs_clarification",
                "question": question,
                "task_id": task_id,
                "telemetry": planner_telemetry,
            }

        parsed = planner_result.parsed
        inspection = _latest_tool_output(planner_result, "inspect_media") or {}
        faces = _latest_tool_output(planner_result, "detect_faces") or {}

        intent = parsed.get("intent", "face_privacy")
        if intent not in {"face_privacy", "metadata_only"}:
            intent = "face_privacy"

        mode = parsed.get("protection_mode", "blur")
        if mode not in {"blur", "pixelate", "solid"}:
            mode = "blur"

        try:
            strength = int(parsed.get("protection_strength", 27))
        except (TypeError, ValueError):
            strength = 27
        strength = max(5, min(61, strength))

        all_boxes = [list(map(int, b)) for b in faces.get("boxes", [])]
        boxes = all_boxes if intent == "face_privacy" else []
        keep_requested = bool(parsed.get("keep_metadata_requested", False))

        has_metadata = bool(inspection.get("metadata", {}).get("exif_count"))
        has_gps = bool(inspection.get("metadata", {}).get("has_gps"))
        risk_level = "high" if has_gps or len(boxes) >= 3 else "medium" if boxes or has_metadata else "low"

        action_names = ["prepare_private_copy"] + (["apply_face_protection"] if boxes else []) + ["verify_privacy", "write_report"]
        assumptions = ["所有修改写入独立副本，不覆盖原图；执行前需要人工确认。"]
        if keep_requested:
            assumptions.append("保留 EXIF/GPS 请求被服务端策略覆盖；仍将清理元数据，需用户确认。")
        if intent == "metadata_only":
            assumptions.append("本任务只清理元数据，不改变人脸像素；不提供人脸隐私保护。")
        elif not boxes:
            assumptions.append("未检测到人脸不代表无人脸；结果只能作为去元数据副本，不承诺人脸防护。")
        if recalled_memories or skill_catalog:
            assumptions.append("规划参考了已审核的长期记忆或自学习 Skill（仅影响模式/强度偏好，不放宽安全边界）。")

        limitations = [
            "OpenCV 内置级联检测器不等同于身份识别模型，侧脸、遮挡和弱光场景可能漏检。",
            "验证阶段的‘可检测性下降’只是代理指标，不能宣称抵抗所有人脸识别系统。",
        ]

        plan = {
            "version": "3.2-verified-agent",
            "intent": intent,
            "summary": parsed.get("summary") or f"对 {len(boxes)} 个检测区域执行 {mode}，清理元数据。",
            "risk_level": risk_level,
            "protection_mode": mode,
            "protection_strength": strength,
            "remove_metadata": True,
            "face_boxes": boxes,
            "detected_face_count": len(all_boxes),
            "actions": [
                {
                    "order": idx,
                    "tool": name,
                    "requires_approval": True,
                    "reason": "由 Planner Agent 规划并通过服务端策略校验",
                }
                for idx, name in enumerate(action_names, 1)
            ],
            "assumptions": assumptions,
            "limitations": limitations,
            "estimated_tool_calls": len(action_names),
            "planner": {
                "source": f"{os.environ.get('PRIVACYOPS_PLANNER', 'rules')}-react-agent",
                "steps": planner_result.steps_used,
                "memories_recalled": bool(recalled_memories),
                "skills_injected": bool(skill_catalog),
                "telemetry": planner_telemetry,
            },
        }

        fresh_task = db.get_task(task_id) or task
        admit_plan(plan, int(fresh_task["tool_calls"]), int(fresh_task["tool_budget"]))

        db.create_approval(str(uuid.uuid4()), task_id)
        db.update_task(task_id, status="waiting_approval", plan_json=plan)
        self.checkpoints.save(
            run_id=task_id,
            session_id=session_id,
            sequence=len(db.list_agent_steps(task_id)),
            state={
                "phase": "waiting_approval",
                "current_strength": strength,
                "attempt": 0,
                "is_retry": False,
            },
        )
        db.emit_event(
            task_id,
            "plan_ready",
            "Planner Agent 完成规划，等待人工确认",
            {
                "risk_level": risk_level,
                "faces": len(boxes),
                "estimated_tool_calls": len(action_names),
            },
        )
        summary_msg = f"计划已生成：{plan['summary']}（风险等级：{risk_level}，预计工具调用 {len(action_names)} 次）。请确认批准或拒绝执行。"
        self.context.save_turn(session_id, "assistant", summary_msg)
        return {"status": "waiting_approval", "plan": plan, "task_id": task_id, "telemetry": planner_telemetry}

    async def execute_approved(
        self,
        task_id: str,
        session_id: Optional[str] = None,
        *,
        resume_state: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        task = db.get_task(task_id)
        if task is None:
            raise RuntimeError("任务不存在")
        approval = db.get_approval(task_id)
        if not approval or approval["status"] != "approved":
            raise PermissionError("执行计划尚未获得人工批准")
        plan = task.get("plan")
        if not plan:
            raise RuntimeError("任务缺少结构化计划")

        self.policy.mark_read(task["input_path"])

        db.update_task(task_id, status="running", error=None)
        if resume_state:
            db.emit_event(
                task_id,
                "checkpoint_resumed",
                "从检查点恢复多 Agent 执行",
                {"resumed_phase": resume_state.get("phase"), "attempt": resume_state.get("attempt", 0)},
            )
        else:
            db.emit_event(
                task_id,
                "execution_started",
                "审批通过，Coordinator 调度 Executor Agent 开始执行",
                {"approved_note": approval.get("note", "")},
            )

        task_dir = WORKSPACES_DIR / task_id
        output_dir = task_dir / "output"
        private_copy = output_dir / "private_copy.png"
        protected_output = output_dir / "protected.png"
        report_path = output_dir / "report.md"

        rel_input = _relative_task_path(task_id, task["input_path"])
        rel_private_copy = "output/private_copy.png"
        rel_protected = "output/protected.png"
        default_rel_final = rel_protected if plan["face_boxes"] else rel_private_copy

        canonical_input = Path(task["input_path"]).resolve()
        canonical_private_copy = private_copy.resolve()
        canonical_protected = protected_output.resolve()
        requires_face_protection = bool(plan.get("face_boxes"))
        expected_final_path = canonical_protected if requires_face_protection else canonical_private_copy
        expected_rel_final = rel_protected if requires_face_protection else rel_private_copy

        start_attempt = int((resume_state or {}).get("attempt", 0))
        current_strength = int((resume_state or {}).get("current_strength") or plan["protection_strength"])
        is_retry = bool((resume_state or {}).get("is_retry", False))
        retries_used = start_attempt if is_retry else 0
        exec_runs: list[AgentResult] = []
        exec_result: Optional[AgentResult] = None
        verify_result: Optional[AgentResult] = None
        exec_telemetry = _empty_telemetry()
        verify_telemetry = _empty_telemetry()

        # Backend deterministically determines the canonical deliverable path; model output cannot override it.
        final_output = expected_final_path
        rel_final = expected_rel_final
        model_path_mismatch = False

        for attempt in range(start_attempt, self.max_retries + 1):
            extra_cp = {
                "attempt": attempt,
                "current_strength": current_strength,
                "is_retry": is_retry,
                "final_output": rel_final,
            }
            exec_ctx = {
                "task_id": task_id,
                "input_path": rel_input,
                "private_copy_path": rel_private_copy,
                "protected_output_path": rel_protected,
                "plan": plan,
                "override_strength": current_strength,
                "is_retry": is_retry,
            }
            exec_result = await self.runtime.run(
                task_id=task_id,
                agent_name=EXECUTOR_SPEC.name,
                system_prompt=EXECUTOR_SPEC.system_prompt,
                task_context=exec_ctx,
                allowed_tools=EXECUTOR_SPEC.allowed_tools,
                session_id=None,
                use_cache=not is_retry,
                checkpoint_phase="executing",
                extra_checkpoint_state=extra_cp,
            )
            exec_runs.append(exec_result)
            _add_telemetry(exec_telemetry, exec_result)

            # Check whether the model claimed a deliverable path different from the canonical backend path.
            declared_raw = exec_result.parsed.get("final_output")
            if declared_raw:
                try:
                    resolved_declared = resolve_task_path(task_id, str(declared_raw))
                    model_path_mismatch = resolved_declared != expected_final_path
                except (PolicyViolation, ValueError):
                    model_path_mismatch = True
            else:
                model_path_mismatch = False

            verify_ctx = {
                "task_id": task_id,
                "input_path": rel_input,
                "final_output": expected_rel_final,
                "plan": plan,
                "current_strength": current_strength,
            }
            verify_result = await self.runtime.run(
                task_id=task_id,
                agent_name=VERIFIER_SPEC.name,
                system_prompt=VERIFIER_SPEC.system_prompt,
                task_context=verify_ctx,
                allowed_tools=VERIFIER_SPEC.allowed_tools,
                session_id=None,
                use_cache=False,
                checkpoint_phase="verifying",
                extra_checkpoint_state={**extra_cp, "final_output": expected_rel_final},
            )
            _add_telemetry(verify_telemetry, verify_result)

            v_parsed = verify_result.parsed
            if v_parsed.get("needs_retry") and attempt < self.max_retries:
                next_strength = int(v_parsed.get("adjusted_strength") or min(61, current_strength + 14))
                next_strength = max(current_strength, min(61, next_strength))
                reason = v_parsed.get("reason", "Verifier 建议提升保护强度重试")
                db.emit_event(
                    task_id,
                    "agent_replan_triggered",
                    f"Verifier 触发重试：{reason}",
                    {"attempt": attempt + 1, "old_strength": current_strength, "new_strength": next_strength},
                )
                current_strength = next_strength
                is_retry = True
                retries_used = attempt + 1
                self.checkpoints.save(
                    run_id=task_id,
                    session_id=session_id,
                    sequence=len(db.list_agent_steps(task_id)),
                    state={
                        "phase": "retrying",
                        "attempt": attempt + 1,
                        "current_strength": current_strength,
                        "is_retry": True,
                        "final_output": expected_rel_final,
                    },
                )
                continue
            break

        # Strict Fail-Closed provenance binding:
        # input -> strip_metadata -> (apply_face_protection) -> verify_privacy -> on-disk deliverable.
        strip_receipt = _latest_tool_output_multi(exec_runs, "strip_metadata", "prepare_private_copy")
        trusted_protection = _latest_tool_output(exec_result, "apply_face_protection")
        trusted_verification = _latest_tool_output(verify_result, "verify_privacy")

        strip_chain_ok = (
            isinstance(strip_receipt, dict)
            and Path(str(strip_receipt.get("source_path", ""))).resolve() == canonical_input
            and strip_receipt.get("source_sha256") == task["input_sha256"]
            and Path(str(strip_receipt.get("output_path", ""))).resolve() == canonical_private_copy
            and bool(strip_receipt.get("output_sha256"))
        )

        if requires_face_protection:
            protect_chain_ok = (
                strip_chain_ok
                and isinstance(trusted_protection, dict)
                and Path(str(trusted_protection.get("source_path", ""))).resolve() == canonical_private_copy
                and trusted_protection.get("source_sha256") == strip_receipt.get("output_sha256")
                and Path(str(trusted_protection.get("output_path", ""))).resolve() == canonical_protected
                and int(trusted_protection.get("processed_faces", -1)) == len(plan["face_boxes"])
                and trusted_protection.get("mode") == plan.get("protection_mode")
                and int(trusted_protection.get("strength", -1)) == current_strength
                and bool(trusted_protection.get("output_sha256"))
            )
            expected_output_sha256 = trusted_protection.get("output_sha256") if protect_chain_ok else None
        else:
            protect_chain_ok = strip_chain_ok
            expected_output_sha256 = strip_receipt.get("output_sha256") if strip_chain_ok else None

        has_verification_receipt = isinstance(trusted_verification, dict)
        verify_binding_ok = (
            has_verification_receipt
            and bool(expected_output_sha256)
            and Path(str(trusted_verification.get("original_path", ""))).resolve() == canonical_input
            and trusted_verification.get("original_sha256") == task["input_sha256"]
            and Path(str(trusted_verification.get("protected_path", ""))).resolve() == expected_final_path
            and trusted_verification.get("protected_sha256") == expected_output_sha256
        )

        output_exists = expected_final_path.is_file() and canonical_input.is_file()
        live_input_sha256 = file_sha256(canonical_input) if output_exists else ""
        live_output_sha256 = file_sha256(expected_final_path) if output_exists else ""
        disk_integrity_ok = (
            output_exists
            and live_input_sha256 == task["input_sha256"]
            and live_output_sha256 == expected_output_sha256
        )

        verification = trusted_verification or {}
        v_parsed = verify_result.parsed if verify_result else {}
        metadata_ok = has_verification_receipt and bool(verification.get("metadata_clean"))
        redetected_count = int(verification.get("redetected_face_count", 0)) if has_verification_receipt else -1
        faces_ok = has_verification_receipt and ((not requires_face_protection) or (redetected_count == 0))
        verifier_passed = (v_parsed.get("passed") is True) and (not v_parsed.get("needs_retry"))

        # Fail-closed gate: never publish outputs or stage Memory/Skill candidates if any binding or check fails.
        if not (
            (not model_path_mismatch)
            and protect_chain_ok
            and verify_binding_ok
            and disk_integrity_ok
            and metadata_ok
            and faces_ok
            and verifier_passed
        ):
            if model_path_mismatch:
                fail_reason = "模型声明的交付文件路径与后端受控输出路径不一致"
            elif not protect_chain_ok:
                fail_reason = "处理工具回执链路不完整或与批准计划/哈希不匹配"
            elif not has_verification_receipt:
                fail_reason = "缺少可信的 Verifier 复核工具回执（verify_privacy 未成功返回）"
            elif not verify_binding_ok:
                fail_reason = "Verifier 复核的文件路径或 SHA-256 与处理产物不一致"
            elif not disk_integrity_ok:
                fail_reason = "交付文件在落盘校验时缺失或内容哈希已发生变化"
            elif not metadata_ok:
                fail_reason = v_parsed.get("reason") or "输出图片元数据未清空"
            elif not faces_ok:
                fail_reason = v_parsed.get("reason") or f"重试耗尽后仍检测到 {redetected_count} 张残留人脸"
            else:
                fail_reason = v_parsed.get("reason") or "Verifier 最终复核未通过"

            db.update_task(
                task_id,
                status="failed",
                error=f"VerificationFailedError: {fail_reason}",
                output_path=None,
                report_path=None,
                result_json=None,
            )
            self.checkpoints.save(
                run_id=task_id,
                session_id=session_id,
                sequence=len(db.list_agent_steps(task_id)),
                state={
                    "phase": "failed",
                    "attempt": retries_used,
                    "current_strength": current_strength,
                    "error": fail_reason,
                },
            )
            db.emit_event(
                task_id,
                "verification_failed",
                f"最终隐私复核未通过：{fail_reason}",
                {"retries": retries_used, "verification": verification},
            )
            self.context.save_turn(
                session_id,
                "assistant",
                f"隐私复核未通过（已重试 {retries_used} 次）：{fail_reason}。已拦截未达标输出，不会生成记忆或技能候选。",
            )
            raise VerificationFailedError(fail_reason)

        final_output = expected_final_path
        protection = trusted_protection or {
            "processed_faces": 0,
            "mode": "none",
            "protected_area_ratio": 0.0,
        }

        planner_telemetry = plan.get("planner", {}).get("telemetry") or _empty_telemetry()
        by_agent = {
            "planner": planner_telemetry,
            "executor": exec_telemetry,
            "verifier": verify_telemetry,
        }
        telemetry = {
            "by_agent": by_agent,
            "total_model_calls": sum(int(b.get("model_calls", 0)) for b in by_agent.values()),
            "total_prompt_tokens": sum(int(b.get("prompt_tokens", 0)) for b in by_agent.values()),
            "total_completion_tokens": sum(int(b.get("completion_tokens", 0)) for b in by_agent.values()),
            "total_tokens": sum(int(b.get("total_tokens", 0)) for b in by_agent.values()),
            "total_llm_latency_ms": round(sum(float(b.get("llm_latency_ms", 0.0)) for b in by_agent.values()), 2),
        }

        result: Dict[str, Any] = {
            "output_name": final_output.name,
            "metadata_removed": True,
            "protection": protection,
            "verification": verification,
            "retries": retries_used,
            "telemetry": telemetry,
            "evidence": {
                "input_sha256": task["input_sha256"],
                "output_sha256": live_output_sha256,
                "planner": plan.get("planner"),
                "detector": "OpenCV Haar frontal+profile",
            },
        }

        await self.registry.execute(
            task_id=task_id,
            call=ToolCall(
                id="call_report",
                name="write_report",
                arguments={
                    "path": report_path,
                    "task_id": task_id,
                    "goal": task["goal"],
                    "plan": plan,
                    "result": result,
                },
            ),
            require_read_before_write=False,
        )

        db.update_task(
            task_id,
            status="completed",
            output_path=str(final_output),
            report_path=str(report_path),
            result_json=result,
        )
        self.checkpoints.save(
            run_id=task_id,
            session_id=session_id,
            sequence=len(db.list_agent_steps(task_id)),
            state={"phase": "completed", "attempt": retries_used, "current_strength": current_strength},
        )

        # Controlled post-task evolution: stage candidate memory + skill candidate ONLY after verified success.
        fresh_task = db.get_task(task_id) or task
        mem_candidate = self.memory.propose_from_task(task_id, fresh_task, result)
        skill_candidate = self.skill_learning.learn_from_task(task_id)

        evolution_info = {
            "memory_candidate_id": mem_candidate["id"] if mem_candidate else None,
            "skill_candidate_id": skill_candidate["id"] if skill_candidate else None,
            "skill_candidate_status": skill_candidate["status"] if skill_candidate else None,
            "skill_success_count": skill_candidate["success_count"] if skill_candidate else None,
        }
        result["evolution"] = evolution_info
        db.update_task(task_id, result_json=result)

        db.emit_event(
            task_id,
            "task_completed",
            "多 Agent 隐私处理与验证完成",
            {
                "output": final_output.name,
                "proxy_metric": verification.get("face_detectability_reduction"),
                "retries": result["retries"],
                "telemetry": telemetry,
                "evolution": evolution_info,
            },
        )

        done_msg = (
            f"处理完成！已输出 `{final_output.name}`，元数据已清空，"
            f"处理人脸 {protection.get('processed_faces', 0)} 张，"
            f"可检测性下降 {round(float(verification.get('face_detectability_reduction', 0)) * 100)}%。"
        )
        if mem_candidate or skill_candidate:
            done_msg += " 系统已提炼自进化记忆/Skill 候选，可在下方治理面板审核后生效。"
        self.context.save_turn(session_id, "assistant", done_msg)
        return {"status": "completed", "result": result, "task_id": task_id}

    async def resume_from_checkpoint(self, task_id: str) -> Dict[str, Any]:
        """Resume an interrupted or failed task from its latest persisted checkpoint."""
        checkpoint = self.checkpoints.get(task_id)
        if checkpoint is None:
            raise ValueError("该任务没有可恢复的检查点")
        task = db.get_task(task_id)
        if task is None:
            raise RuntimeError("任务不存在")
        if task["status"] == "completed":
            return {"status": "completed", "task_id": task_id, "resumed": False}

        state = checkpoint["state"]
        session_id = checkpoint.get("session_id")
        phase = state.get("phase")

        if phase in {"executing", "verifying", "retrying"} or task.get("plan"):
            approval = db.get_approval(task_id)
            if approval and approval["status"] == "approved":
                return await self.execute_approved(task_id, session_id=session_id, resume_state=state)

        return await self.plan_turn(task_id, session_id=session_id)
