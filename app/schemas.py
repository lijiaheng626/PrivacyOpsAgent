from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


TaskStatus = Literal[
    "analyzing",
    "needs_clarification",
    "waiting_approval",
    "queued",
    "running",
    "completed",
    "failed",
    "rejected",
    "cancelled",
]


class DecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]
    note: str = Field(default="", max_length=500)


class ActionPlan(BaseModel):
    version: str = "1.0"
    summary: str
    risk_level: Literal["low", "medium", "high"]
    protection_mode: Literal["blur", "pixelate", "solid"]
    protection_strength: int = Field(ge=5, le=61)
    remove_metadata: bool
    face_boxes: List[List[int]]
    actions: List[Dict[str, Any]]
    assumptions: List[str]
    limitations: List[str]
    estimated_tool_calls: int = Field(ge=1, le=20)


class BenchmarkResult(BaseModel):
    created_at: str
    total_cases: int
    passed_cases: int
    pass_rate: float
    duration_ms: float
    cases: List[Dict[str, Any]]
    notes: List[str]


class TaskView(BaseModel):
    id: str
    created_at: str
    updated_at: str
    status: TaskStatus
    goal: str
    input_name: str
    input_sha256: str
    plan: Optional[Dict[str, Any]] = None
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    tool_budget: int
    tool_calls: int
    approval: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = []
    calls: List[Dict[str, Any]] = []


class MemoryCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    summary: str = Field(..., min_length=1, max_length=300)
    content: str = Field(..., min_length=1, max_length=4000)
    applicability: str = Field(default="privacy_workflow", max_length=200)
    preferences: Dict[str, Any] = Field(default_factory=dict)


class EvolutionReviewRequest(BaseModel):
    reviewer: str = Field(..., min_length=1, max_length=100)
    checks: Dict[str, bool] = Field(
        default_factory=lambda: {
            "relevance": True,
            "source": True,
            "applicability": True,
            "sensitive_information": True,
            "prompt_injection": True,
        }
    )


class QuarantineRequest(BaseModel):
    reason: str = Field(..., min_length=1, max_length=300)


class SkillToggleRequest(BaseModel):
    enabled: bool
