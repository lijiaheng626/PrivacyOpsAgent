from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set

from tools.common import assert_workspace_path


class PolicyViolation(ValueError):
    """Raised when an Agent tool call or plan violates deterministic security policy."""


@dataclass
class ExecutionPolicy:
    """Deterministic guardrails that an LLM Agent cannot bypass."""

    allowed_tools: Optional[Set[str]] = None
    max_strength: int = 61
    min_strength: int = 5
    max_faces: int = 100
    enforce_metadata_removal: bool = True
    read_before_write_paths: Set[str] = field(default_factory=set)

    def mark_read(self, path: str | Path) -> None:
        resolved = str(assert_workspace_path(Path(path)))
        self.read_before_write_paths.add(resolved)

    def validate_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        agent_allowed_tools: Optional[Iterable[str]] = None,
        require_read_before_write: bool = False,
        is_write_tool: bool = False,
        used_calls: int = 0,
        tool_budget: int = 15,
    ) -> None:
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            raise PolicyViolation(f"工具不在全局白名单内：{tool_name}")
        if agent_allowed_tools is not None and tool_name not in set(agent_allowed_tools):
            raise PolicyViolation(f"当前 Agent 无权调用工具：{tool_name}")
        if used_calls >= tool_budget:
            raise PolicyViolation(f"工具调用预算已耗尽：{used_calls}/{tool_budget}")

        # Validate workspace paths for any path-like arguments
        for key in ("path", "source", "destination", "original", "protected"):
            if key in arguments and arguments[key] is not None:
                assert_workspace_path(Path(arguments[key]))

        # Enforce read-before-write when configured on mutating media tools
        if is_write_tool and require_read_before_write and "source" in arguments:
            src = str(assert_workspace_path(Path(arguments["source"])))
            if src not in self.read_before_write_paths:
                raise PolicyViolation(f"违反 read-before-write 约束：写入前未检查源文件 {Path(src).name}")

        # Validate protection parameters
        if tool_name == "apply_face_protection":
            mode = arguments.get("mode")
            if mode not in {"blur", "pixelate", "solid"}:
                raise PolicyViolation(f"非法保护模式：{mode}")
            strength = arguments.get("strength")
            if type(strength) is not int or not (self.min_strength <= strength <= self.max_strength):
                raise PolicyViolation(f"保护强度越界：{strength}（允许 {self.min_strength}..{self.max_strength}）")
            boxes = arguments.get("boxes", [])
            if len(boxes) > self.max_faces:
                raise PolicyViolation(f"人脸区域数量超限：{len(boxes)} > {self.max_faces}")
            for box in boxes:
                if (
                    not isinstance(box, (list, tuple))
                    or len(box) != 4
                    or any(type(v) is not int for v in box)
                    or min(box[:2]) < 0
                    or min(box[2:]) <= 0
                ):
                    raise PolicyViolation(f"非法边界框坐标：{box}")

        # Prevent source overwrite
        if "source" in arguments and "destination" in arguments:
            src = assert_workspace_path(Path(arguments["source"]))
            dst = assert_workspace_path(Path(arguments["destination"]))
            if src == dst:
                raise PolicyViolation("安全策略禁止覆盖原图或同路径写入")
