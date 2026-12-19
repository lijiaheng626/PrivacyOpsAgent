from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional
import uuid

from app import db
from app.config import WORKSPACES_DIR
from app.planning_v2 import admit_plan
from .agents import EXECUTOR_SPEC, PLANNER_SPEC, VERIFIER_SPEC
from .checkpoint import CheckpointStore
from .context import ContextManager
from .memory import MemoryService
from .model_client import BaseModelClient, build_model_client
from .policy import ExecutionPolicy
from .runtime import AgentRuntime
from .skill_learning import SkillLearningService
from .tool_defs import create_default_registry
from .tool_registry import ToolCall, ToolRegistry


class CoordinatorAgent:
    """Top-level orchestrator with long-task checkpoints, controlled memory, and skill evolution."""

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

        task_ctx = {
            "task_id": task_id,
            "goal": task["goal"],
            "input_path": task["input_path"],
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

        if planner_result.status == "needs_clarification":
            question = planner_result.parsed.get("question") or planner_result.content
            db.update_task(task_id, status="needs_clarification")
            db.emit_event(
                task_id,
                "clarification_requested",
                "Planner Agent 请求用户进一步澄清",
                {"question": question},
            )
            self.context.save_turn(session_id, "assistant", question)
            return {"status": "needs_clarification", "question": question, "task_id": task_id}

        parsed = planner_result.parsed
        inspection = next(
            (r.output for r in planner_result.tool_results if r.name == "inspect_media" and r.ok and r.output),
            {},
        )
        faces = next(
            (r.output for r in planner_result.tool_results if r.name == "detect_faces" and r.ok and r.output),
            {},
        )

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
            "version": "3.1-evolving-agent",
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
        return {"status": "waiting_approval", "plan": plan, "task_id": task_id}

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

        start_attempt = int((resume_state or {}).get("attempt", 0))
        current_strength = int((resume_state or {}).get("current_strength") or plan["protection_strength"])
        is_retry = bool((resume_state or {}).get("is_retry", False))
        exec_result = None
        verify_result = None
        final_output = Path((resume_state or {}).get("final_output") or (protected_output if plan["face_boxes"] else private_copy))

        for attempt in range(start_attempt, self.max_retries + 1):
            extra_cp = {
                "attempt": attempt,
                "current_strength": current_strength,
                "is_retry": is_retry,
                "final_output": str(final_output),
            }
            exec_ctx = {
                "task_id": task_id,
                "input_path": task["input_path"],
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

            final_output = Path(exec_result.parsed.get("final_output") or (protected_output if plan["face_boxes"] else private_copy))
            verify_ctx = {
                "task_id": task_id,
                "input_path": task["input_path"],
                "final_output": str(final_output),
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
                extra_checkpoint_state={**extra_cp, "final_output": str(final_output)},
            )

            v_parsed = verify_result.parsed
            if v_parsed.get("needs_retry") and attempt < self.max_retries:
                next_strength = int(v_parsed.get("adjusted_strength") or min(61, current_strength + 14))
                reason = v_parsed.get("reason", "Verifier 建议提升保护强度重试")
                db.emit_event(
                    task_id,
                    "agent_replan_triggered",
                    f"Verifier 触发重试：{reason}",
                    {"attempt": attempt + 1, "old_strength": current_strength, "new_strength": next_strength},
                )
                current_strength = next_strength
                is_retry = True
                self.checkpoints.save(
                    run_id=task_id,
                    session_id=session_id,
                    sequence=len(db.list_agent_steps(task_id)),
                    state={
                        "phase": "retrying",
                        "attempt": attempt + 1,
                        "current_strength": current_strength,
                        "is_retry": True,
                        "final_output": str(final_output),
                    },
                )
                continue
            break

        verification = (verify_result.parsed.get("verification") if verify_result else None) or (
            exec_result.parsed.get("verification") if exec_result else {}
        )
        if not verification.get("metadata_clean"):
            raise RuntimeError("Verification failed: output metadata was not removed")

        protection = (exec_result.parsed.get("protection") if exec_result else None) or {
            "processed_faces": 0,
            "mode": "none",
            "protected_area_ratio": 0.0,
        }
        result = {
            "output_name": final_output.name,
            "metadata_removed": True,
            "protection": protection,
            "verification": verification,
            "retries": 1 if is_retry else 0,
            "evidence": {
                "input_sha256": task["input_sha256"],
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
            state={"phase": "completed", "attempt": 0, "current_strength": current_strength},
        )

        # Controlled post-task evolution: stage candidate memory + skill candidate (require review before active use)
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
