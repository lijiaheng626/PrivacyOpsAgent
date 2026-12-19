from __future__ import annotations

from typing import Optional

from tools import (
    apply_face_protection,
    detect_faces,
    inspect_media,
    prepare_private_copy,
    strip_metadata,
    verify_privacy,
    write_report,
)
from .policy import ExecutionPolicy
from .tool_registry import ToolDefinition, ToolRegistry


def create_default_registry(policy: Optional[ExecutionPolicy] = None) -> ToolRegistry:
    registry = ToolRegistry(policy=policy)

    registry.register(
        ToolDefinition(
            name="inspect_media",
            description="检查图片格式、分辨率及 EXIF/GPS 敏感元数据字段，不修改原图。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "工作区内的输入图片路径"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            function=inspect_media,
            requires_approval=False,
            read_only=True,
            is_write_tool=False,
        )
    )

    registry.register(
        ToolDefinition(
            name="detect_faces",
            description="使用 OpenCV Haar 检测图片中的正脸与侧脸区域坐标 [x, y, w, h]。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "工作区内的图片路径"},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
            function=detect_faces,
            requires_approval=False,
            read_only=True,
            is_write_tool=False,
        )
    )

    registry.register(
        ToolDefinition(
            name="strip_metadata",
            description="创建隔离的 PNG 副本并彻底剥离 EXIF/GPS 元数据，不覆盖原图。",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "源图片路径"},
                    "destination": {"type": "string", "description": "输出副本路径"},
                },
                "required": ["source", "destination"],
                "additionalProperties": False,
            },
            function=strip_metadata,
            requires_approval=True,
            read_only=False,
            is_write_tool=True,
        )
    )

    registry.register(
        ToolDefinition(
            name="prepare_private_copy",
            description="strip_metadata 的兼容别名：创建去元数据隔离副本。",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "destination": {"type": "string"},
                },
                "required": ["source", "destination"],
                "additionalProperties": False,
            },
            function=prepare_private_copy,
            requires_approval=True,
            read_only=False,
            is_write_tool=True,
        )
    )

    registry.register(
        ToolDefinition(
            name="apply_face_protection",
            description="对指定人脸边界框执行模糊(blur)、马赛克(pixelate)或黑框遮挡(solid)。",
            parameters={
                "type": "object",
                "properties": {
                    "source": {"type": "string", "description": "输入图片路径"},
                    "destination": {"type": "string", "description": "输出图片路径"},
                    "boxes": {
                        "type": "array",
                        "items": {
                            "type": "array",
                            "items": {"type": "integer"},
                            "minItems": 4,
                            "maxItems": 4,
                        },
                    },
                    "mode": {"type": "string", "enum": ["blur", "pixelate", "solid"]},
                    "strength": {"type": "integer", "minimum": 5, "maximum": 61},
                },
                "required": ["source", "destination", "boxes", "mode", "strength"],
                "additionalProperties": False,
            },
            function=apply_face_protection,
            requires_approval=True,
            read_only=False,
            is_write_tool=True,
        )
    )

    registry.register(
        ToolDefinition(
            name="verify_privacy",
            description="验证输出图片元数据是否清空、重新检测人脸数及可检测性下降代理指标。",
            parameters={
                "type": "object",
                "properties": {
                    "original": {"type": "string", "description": "原图路径"},
                    "protected": {"type": "string", "description": "处理后图片路径"},
                    "original_face_count": {"type": "integer", "minimum": 0},
                },
                "required": ["original", "protected", "original_face_count"],
                "additionalProperties": False,
            },
            function=verify_privacy,
            requires_approval=False,
            read_only=True,
            is_write_tool=False,
        )
    )

    registry.register(
        ToolDefinition(
            name="write_report",
            description="将处理计划、验证指标和安全边界写入 Markdown 审计报告。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "报告输出路径"},
                    "task_id": {"type": "string"},
                    "goal": {"type": "string"},
                    "plan": {"type": "object"},
                    "result": {"type": "object"},
                },
                "required": ["path", "task_id", "goal", "plan", "result"],
                "additionalProperties": False,
            },
            function=write_report,
            requires_approval=False,
            read_only=False,
            is_write_tool=False,
        )
    )

    return registry
