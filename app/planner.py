from __future__ import annotations

from typing import Any, Dict, List

from .schemas import ActionPlan


def build_plan(goal: str, inspection: Dict[str, Any], faces: Dict[str, Any]) -> Dict[str, Any]:
    """Build a deterministic, typed plan that can later be replaced by an LLM planner.

    The policy layer remains deterministic even when an LLM is added: the planner may
    propose actions, but it cannot disable immutable privacy and file-safety rules.
    """
    normalized = goal.strip().lower()

    if any(word in normalized for word in ("马赛克", "像素", "pixel")):
        mode = "pixelate"
    elif any(word in normalized for word in ("黑框", "遮挡", "solid")):
        mode = "solid"
    else:
        mode = "blur"

    if any(word in normalized for word in ("轻度", "轻微", "画质优先", "自然")):
        strength = 15
    elif any(word in normalized for word in ("强", "公开", "高风险", "彻底")):
        strength = 41
    else:
        strength = 27

    face_boxes: List[List[int]] = [list(map(int, box)) for box in faces.get("boxes", [])]
    has_metadata = bool(inspection.get("metadata", {}).get("exif_count"))
    has_gps = bool(inspection.get("metadata", {}).get("has_gps"))
    requested_keep_metadata = any(
        word in normalized for word in ("保留定位", "保留gps", "保留 gps", "保留exif", "保留 exif")
    )

    risk_level = "high" if has_gps or len(face_boxes) >= 3 else "medium" if face_boxes or has_metadata else "low"
    actions = [
        {
            "order": 1,
            "tool": "prepare_private_copy",
            "reason": "创建不可逆修改前的隔离副本，并删除 EXIF/GPS",
            "requires_approval": True,
        }
    ]
    if face_boxes:
        actions.append(
            {
                "order": 2,
                "tool": "apply_face_protection",
                "reason": f"检测到 {len(face_boxes)} 张人脸，采用 {mode} 方式处理",
                "requires_approval": True,
            }
        )
    actions.extend(
        [
            {
                "order": len(actions) + 1,
                "tool": "verify_privacy",
                "reason": "重新检测处理结果并计算可复现的代理指标",
                "requires_approval": False,
            },
            {
                "order": len(actions) + 2,
                "tool": "write_report",
                "reason": "生成执行证据和边界说明",
                "requires_approval": False,
            },
        ]
    )

    assumptions = [
        "当前版本无法可靠区分本人和路人，因此默认保护检测到的全部人脸。",
        "所有媒体修改均写入独立任务目录，不覆盖原图。",
    ]
    if requested_keep_metadata:
        assumptions.append("用户提出保留元数据，但本地安全策略不可被 Agent 覆盖，仍会删除 EXIF/GPS。")
    if not face_boxes:
        assumptions.append("未检测到正脸或侧脸；仍会输出去元数据副本，并在报告中标记漏检风险。")

    limitations = [
        "OpenCV 内置级联检测器不等同于身份识别模型，侧脸、遮挡和弱光场景可能漏检。",
        "验证阶段的‘可检测性下降’只是代理指标，不能宣称抵抗所有人脸识别系统。",
        "未下载训练数据集，也未训练个性化对抗扰动模型。",
    ]

    plan = ActionPlan(
        summary=f"保护检测到的 {len(face_boxes)} 张人脸，清理图像元数据，并输出审计报告。",
        risk_level=risk_level,
        protection_mode=mode,
        protection_strength=strength,
        remove_metadata=True,
        face_boxes=face_boxes,
        actions=actions,
        assumptions=assumptions,
        limitations=limitations,
        estimated_tool_calls=3 + (1 if face_boxes else 0),
    )
    return plan.model_dump()
