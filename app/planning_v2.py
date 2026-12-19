"""Untrusted intent proposal -> deterministic policy compiler -> approval-ready plan."""
from __future__ import annotations

import os

from .planner import build_plan
from .model_gateway import AGENTOPS_TASK_MODEL, IntentProposal, propose

PLANNER_REVISION = "privacy-intent-policy-v2.1"

class ClarificationRequired(ValueError):
    pass


def planner_settings() -> dict:
    if os.getenv("PRIVACYOPS_USE_AGENTOPS") == "1":
        # Task-only bridge. Multi-agent conversations use a different, richer context.
        return {"mode": "llm", "model": os.getenv("PRIVACYOPS_LLM_MODEL") or AGENTOPS_TASK_MODEL,
                "revision": PLANNER_REVISION}
    mode = os.environ.get("PRIVACYOPS_PLANNER", "rules")
    if mode not in {"rules", "llm"}:
        raise ValueError("PRIVACYOPS_PLANNER must be rules or llm")
    return {"mode": mode, "model": os.environ.get("PRIVACYOPS_LLM_MODEL", "") if mode == "llm" else "",
            "revision": PLANNER_REVISION}


def compile_plan(proposal: IntentProposal, inspection: dict, faces: dict, receipt: dict) -> dict:
    if proposal.face_scope == "selection_required":
        raise ClarificationRequired("当前无法辨认本人或路人，请明确同意保护全部人脸，或选择仅清理元数据后重新提交。")
    expected_scope = "none" if proposal.intent == "metadata_only" else "all"
    if proposal.face_scope != expected_scope:
        raise ValueError("Intent and face scope disagree")
    all_boxes = faces.get("boxes", [])
    if len(all_boxes) > 100:
        raise ValueError("Too many detected faces")
    for box in all_boxes:
        if (len(box) != 4 or any(type(value) is not int for value in box)
                or min(box[:2]) < 0 or min(box[2:]) <= 0):
            raise ValueError("Invalid detector observation")
    # Model cannot supply coordinates, tool names, paths, approval flags or risk labels.
    plan = build_plan("", inspection, faces)
    boxes = [list(box) for box in all_boxes] if proposal.intent == "face_privacy" else []
    names = ["prepare_private_copy"] + (["apply_face_protection"] if boxes else []) + ["verify_privacy", "write_report"]
    assumptions = ["所有修改写入独立副本，不覆盖原图；执行前需要人工确认。"]
    if proposal.keep_metadata:
        assumptions.append("保留 EXIF/GPS 请求被服务端策略覆盖；仍将清理元数据，需用户确认。")
    if proposal.intent == "metadata_only":
        assumptions.append("本任务只清理元数据，不改变人脸像素；不提供人脸隐私保护。")
    elif not boxes:
        assumptions.append("未检测到人脸不代表无人脸；结果只能作为去元数据副本，不承诺人脸防护。")
    plan.update({
        "version": "2.1", "intent": proposal.intent,
        "summary": ("仅清理元数据，不改变人脸像素。" if proposal.intent == "metadata_only" else
                    f"对 {len(boxes)} 个检测区域执行 {proposal.mode}，清理元数据；不保证身份不可识别。"),
        "protection_mode": proposal.mode,
        "protection_strength": proposal.strength, "face_boxes": boxes,
        "detected_face_count": len(all_boxes), "remove_metadata": True,
        "actions": [{"order": index, "tool": name, "requires_approval": True,
                     "reason": "服务端白名单编译；整个计划经审批后执行"}
                    for index, name in enumerate(names, 1)],
        "assumptions": assumptions, "estimated_tool_calls": len(names),
        "planner": receipt, "proposal": proposal.model_dump(),
    })
    return plan


def create_plan(goal: str, inspection: dict, faces: dict, mode: str, model: str = "",
                revision: str = PLANNER_REVISION) -> dict:
    if revision != PLANNER_REVISION:
        raise ValueError("Unsupported planner revision")
    if mode == "llm":
        proposal, receipt = propose(goal, inspection, faces, model)
    elif mode == "rules":
        # Offline demonstration is labelled; not a silent LLM fallback.
        legacy = build_plan(goal, inspection, faces)
        metadata_only = any(text in goal.lower() for text in ("仅清理元数据", "只删除gps", "只删除 gps", "metadata only"))
        selected = any(text in goal.lower() for text in ("只处理路人", "只保护路人", "保留我", "只处理本人"))
        proposal = IntentProposal(
            intent="metadata_only" if metadata_only else "face_privacy",
            face_scope="selection_required" if selected else "none" if metadata_only else "all",
            mode=legacy["protection_mode"], strength=legacy["protection_strength"],
            keep_metadata=any("保留元数据" in item for item in legacy["assumptions"]),
            explanation="离线规则演示计划（未调用大模型）；请在审批前检查意图是否正确。",
        )
        receipt = {"source": "rules-demo", "model": None, "usage": None, "prompt_version": None}
    else:
        raise ValueError("Unsupported planner mode")
    return compile_plan(proposal, inspection, faces, receipt)


def admit_plan(plan: dict, used_calls: int, tool_budget: int) -> None:
    expected = ["prepare_private_copy"] + (["apply_face_protection"] if plan["face_boxes"] else []) + ["verify_privacy", "write_report"]
    if [action["tool"] for action in plan["actions"]] != expected or not plan["remove_metadata"]:
        raise ValueError("Plan violates execution policy")
    if int(plan["estimated_tool_calls"]) != len(expected):
        raise ValueError("Plan tool estimate disagrees with compiled graph")
    if used_calls + len(expected) > tool_budget:
        raise ValueError(f"Insufficient tool budget before approval: {used_calls}+{len(expected)}>{tool_budget}")
