"""Extensible Level 13 astronomical image classification contracts and pipeline routing."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


CLASSIFIER_VERSION = "rule-engine-v1.0.0"
CONFIDENCE_BASIS = "rule_based_heuristic_not_calibrated_probability"


class ImageCategory(str, Enum):
    """Extensible astronomical & photographic image categories (Level 13)."""

    FITS_TELESCOPE = "FITS_TELESCOPE"
    PROCESSED_TELESCOPE = "PROCESSED_TELESCOPE"
    MOBILE_ASTROPHOTOGRAPHY = "MOBILE_ASTROPHOTOGRAPHY"
    MOON_PLANETARY = "MOON_PLANETARY"
    DEEP_SKY = "DEEP_SKY"
    UNSUPPORTED_NON_ASTRONOMICAL = "UNSUPPORTED_NON_ASTRONOMICAL"
    UNKNOWN_REVIEW_REQUIRED = "UNKNOWN_REVIEW_REQUIRED"


class SuggestedPipeline(str, Enum):
    """Level 15 routing advisory labels derived from image category and format evidence."""

    SCIENTIFIC_FITS = "scientific_fits_pipeline"
    PHOTOGRAPHIC_ENHANCEMENT = "photographic_enhancement_pipeline"
    USER_CONFIRMATION = "user_confirmation_required"
    UNSUPPORTED = "unsupported"


def recommend_pipeline(
    category: ImageCategory,
    header_summary: dict[str, Any] | None = None,
) -> tuple[SuggestedPipeline, str]:
    """Map classification category + Level 12 ingestion metadata to Level 15 pipeline advice."""
    summary = header_summary or {}
    pipeline_kind = summary.get("pipeline_kind")

    if category == ImageCategory.FITS_TELESCOPE:
        if pipeline_kind == "photographic":
            return (
                SuggestedPipeline.USER_CONFIRMATION,
                "FITS_TELESCOPE selected for a photographic file; confirm category before running calibration.",
            )
        return (
            SuggestedPipeline.SCIENTIFIC_FITS,
            "Route to existing scientific FITS calibration, background extraction, and trail pipeline (Pipeline A).",
        )

    if category == ImageCategory.PROCESSED_TELESCOPE:
        return (
            SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT,
            "Route to photographic enhancement pipeline without FITS master calibration (Pipeline B).",
        )

    if category == ImageCategory.MOBILE_ASTROPHOTOGRAPHY:
        return (
            SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT,
            "Route to photographic enhancement pipeline tailored for smartphone night captures (Pipeline B).",
        )

    if category == ImageCategory.MOON_PLANETARY:
        return (
            SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT,
            "Route to photographic enhancement pipeline initially (planetary/lunar handling without deep-sky FITS assumptions).",
        )

    if category == ImageCategory.DEEP_SKY:
        if pipeline_kind == "scientific_fits":
            return (
                SuggestedPipeline.SCIENTIFIC_FITS,
                "Linear scientific FITS evidence detected for deep-sky target; route to scientific FITS pipeline (Pipeline A).",
            )
        return (
            SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT,
            "Photographic deep-sky capture detected (TIFF/PNG/JPEG); route to photographic enhancement pipeline (Pipeline B).",
        )

    if category == ImageCategory.UNSUPPORTED_NON_ASTRONOMICAL:
        return (
            SuggestedPipeline.UNSUPPORTED,
            "Image appears non-astronomical or unsupported; do not run astrophotography enhancement without user override.",
        )

    return (
        SuggestedPipeline.USER_CONFIRMATION,
        "Insufficient or ambiguous metadata/visual evidence; confirm category before selecting a processing pipeline.",
    )


@dataclass
class ClassificationResult:
    """Deterministic automatic classification outcome with calibrated rule confidence."""

    classification: ImageCategory
    confidence: float
    evidence: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    requires_user_confirmation: bool = False
    suggested_pipeline: SuggestedPipeline = SuggestedPipeline.USER_CONFIRMATION
    classifier_version: str = CLASSIFIER_VERSION
    confidence_basis: str = CONFIDENCE_BASIS
    pipeline_rationale: str = ""
    visual_cues_used: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["classification"] = self.classification.value
        payload["suggested_pipeline"] = self.suggested_pipeline.value
        return payload


@dataclass
class UserClassificationOverride:
    """Recorded manual override preserving provenance alongside original auto classification."""

    selected_classification: ImageCategory
    override_reason: str | None = None
    overridden_at_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_classification": self.selected_classification.value,
            "override_reason": self.override_reason,
            "overridden_at_utc": self.overridden_at_utc,
        }


def build_classification_envelope(
    auto_result: dict[str, Any],
    override_record: dict[str, Any] | None,
    header_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine automatic classification with optional manual override without mutating original."""
    if override_record:
        sel_cat = ImageCategory(override_record["selected_classification"])
        eff_pipe, eff_rationale = recommend_pipeline(sel_cat, header_summary)
        return {
            "classification": sel_cat.value,
            "confidence": auto_result["confidence"],
            "confidence_basis": auto_result.get("confidence_basis", CONFIDENCE_BASIS),
            "evidence": auto_result["evidence"],
            "warnings": auto_result["warnings"],
            "requires_user_confirmation": False,
            "suggested_pipeline": eff_pipe.value,
            "pipeline_rationale": eff_rationale,
            "classifier_version": auto_result.get("classifier_version", CLASSIFIER_VERSION),
            "visual_cues_used": auto_result.get("visual_cues_used", {}),
            "overridden": True,
            "original_classification": auto_result,
            "user_override": override_record,
        }

    return {
        **auto_result,
        "overridden": False,
        "original_classification": auto_result,
        "user_override": None,
    }
