from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .common import assert_workspace_path


def write_report(path: Path, task_id: str, goal: str, plan: Dict[str, Any], result: Dict[str, Any]) -> Dict[str, Any]:
    path = assert_workspace_path(Path(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = result.get("verification", {})
    lines = [
        "# PrivacyOps Agent 执行报告",
        "",
        f"- 任务 ID：`{task_id}`",
        f"- 用户目标：{goal}",
        f"- 风险等级：{plan.get('risk_level')}",
        f"- 保护方式：{plan.get('protection_mode')}",
        f"- 检测人脸数：{len(plan.get('face_boxes', []))}",
        f"- 输出文件：`{result.get('output_name')}`",
        "",
        "## 验证指标",
        "",
        f"- 处理后重新检测人脸数：{metrics.get('redetected_face_count')}",
        f"- 可检测性下降代理值：{metrics.get('face_detectability_reduction')}",
        f"- 全图平均变化比例：{metrics.get('mean_visual_change')}",
        "",
        "## 安全边界",
        "",
    ]
    lines.extend(f"- {item}" for item in plan.get("limitations", []))
    lines.extend(
        [
            "",
            "> 本报告中的检测变化是工程代理指标，不能解释为对所有人脸识别系统的确定防护率。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return {"report_path": str(path), "bytes": path.stat().st_size}
