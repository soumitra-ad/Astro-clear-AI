"""Structured Pydantic/dataclass schemas for Level 14 astronomical image quality analysis."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

ANALYZER_VERSION = "quality-analyzer-v1.0.0"

MetricSeverity = Literal["good", "needs_attention", "poor", "not_measurable"]
ConfidenceLevel = Literal["high", "medium", "low", "unavailable"]
AnalysisType = Literal["scientific_fits", "photographic"]
RecommendationPriority = Literal["high", "medium", "low", "info"]


class QualityMetric(BaseModel):
    """Single explainable quality measurement with documented method and thresholds."""

    key: str
    name: str
    applicable: bool = True
    value: float | str | None = "NOT_AVAILABLE"
    numeric_value: float | None = None
    unit: str = "NOT_AVAILABLE"
    severity: MetricSeverity = "not_measurable"
    thresholds: str = ""
    method: str = ""
    sample_count: int | None = None
    confidence: ConfidenceLevel = "unavailable"
    interpretation: str = ""


class HeuristicScoreBreakdown(BaseModel):
    """Transparent heuristic sub-score aggregation; never treated as calibrated ground truth."""

    applicable: bool = True
    score_0_to_100: float | str = "NOT_AVAILABLE"
    assessment_band: MetricSeverity = "not_measurable"
    formula: str
    weights: dict[str, float] = Field(default_factory=dict)
    evaluated_metric_keys: list[str] = Field(default_factory=list)
    missing_metric_keys: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Internal heuristic assessment summarizing measured indicators; not a scientifically "
        "calibrated grade, SNR guarantee, or reference-based PSNR/SSIM metric."
    )


class QualityRecommendation(BaseModel):
    """Evidence-backed advisory recommendation before enhancement (never auto-executed)."""

    id: str
    priority: RecommendationPriority
    title: str
    rationale: str
    suggested_action: str


class QualityReport(BaseModel):
    """Complete pre-enhancement quality report returned by Level 14 analyzer."""

    analysis_id: str
    upload_id: str
    image_category: str
    analysis_type: AnalysisType
    overall_assessment: str
    heuristic_score: HeuristicScoreBreakdown
    metrics: list[QualityMetric] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    detected_issues: list[str] = Field(default_factory=list)
    recommendations: list[QualityRecommendation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "medium"
    limitations: list[str] = Field(default_factory=list)
    analyzer_version: str = ANALYZER_VERSION
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    runtime_ms: float = 0.0
    memory_estimate_mb: float = 0.0
