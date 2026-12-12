"""Structured Pydantic contracts for Level 15 Adaptive Processing Engine & Routing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

ADAPTIVE_ENGINE_VERSION = "adaptive-engine-v1.0.0"

AdaptivePipelineRoute = Literal[
    "scientific_fits",
    "photographic",
    "confirmation_required",
    "rejected",
]


class RecommendedOperation(BaseModel):
    """Single quality-backed operation suggestion with explicit benefits, risks, and support status."""

    operation_id: str
    label: str
    explanation: str
    evidence: list[str] = Field(default_factory=list)
    expected_benefit: str
    risk_or_limitation: str
    supported: bool = True
    requires_confirmation: bool = False
    recommended_enabled: bool = False
    suggested_params: dict[str, Any] = Field(default_factory=dict)


class AdaptiveDecision(BaseModel):
    """Explainable, format-safe Level 15 routing & processing recommendation preview."""

    decision_id: str
    upload_id: str
    engine_version: str = ADAPTIVE_ENGINE_VERSION

    effective_category: str
    auto_classification: str
    classification_confidence: float
    classification_overridden: bool = False

    detected_format: str
    actual_pipeline_kind: Literal["scientific_fits", "photographic"]
    selected_pipeline: AdaptivePipelineRoute
    pipeline_label: str
    routing_rationale: str
    format_precedence_applied: bool = False

    quality_available: bool = True
    quality_summary: str = ""
    heuristic_score: float | str | None = None
    missing_metric_keys: list[str] = Field(default_factory=list)

    recommended_operations: list[RecommendedOperation] = Field(default_factory=list)
    suggested_process_config: dict[str, Any] = Field(default_factory=dict)
    supported_operations: list[str] = Field(default_factory=list)
    unsupported_operations: list[str] = Field(default_factory=list)
    operations_requiring_confirmation: list[str] = Field(default_factory=list)

    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)

    requires_confirmation: bool = False
    confirmation_reasons: list[str] = Field(default_factory=list)
    confirmed_by_user: bool = False
    confirmed_pipeline: AdaptivePipelineRoute | None = None
    confirmed_at_utc: str | None = None
    confirmation_note: str | None = None
    execution_allowed: bool = True

    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class AdaptiveConfirmRequest(BaseModel):
    """Explicit user confirmation before executing a guarded adaptive plan."""

    confirm: bool = True
    selected_pipeline: Literal["scientific_fits", "photographic"] | None = None
    acknowledged_warnings: bool = True
    note: str | None = Field(default=None, max_length=240)
