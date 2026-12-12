"""Deterministic, format-precedent routing rules for Level 15 Adaptive Processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from app.adaptive.models import AdaptivePipelineRoute


@dataclass(frozen=True)
class RoutingOutcome:
    """Resolved target pipeline route, confirmation flags, and safety notes."""

    selected_pipeline: AdaptivePipelineRoute
    pipeline_label: str
    routing_rationale: str
    format_precedence_applied: bool
    requires_confirmation: bool
    confirmation_reasons: list[str]
    warnings: list[str]
    execution_allowed: bool


_PIPELINE_LABELS: dict[AdaptivePipelineRoute, str] = {
    "scientific_fits": "Pipeline A — Scientific FITS Pipeline",
    "photographic": "Pipeline B — Photographic Enhancement Pipeline",
    "confirmation_required": "User Confirmation Required Before Routing",
    "rejected": "Rejected — Unsupported for Astronomical Processing",
}


def resolve_pipeline_route(
    *,
    effective_category: str,
    actual_pipeline_kind: Literal["scientific_fits", "photographic"],
    detected_format: str,
    header_valid: bool,
    classification_confidence: float,
    classification_overridden: bool,
    quality_available: bool,
    missing_metric_keys: list[str],
) -> RoutingOutcome:
    """Resolve safe pipeline route honoring actual decoded file format over category guesses."""
    warnings: list[str] = []
    confirm_reasons: list[str] = []
    format_precedence_applied = False

    # 1. Hard rejection for structurally invalid inputs or non-astronomical frames
    if not header_valid:
        return RoutingOutcome(
            selected_pipeline="rejected",
            pipeline_label=_PIPELINE_LABELS["rejected"],
            routing_rationale=(
                f"Preflight validation failed for uploaded {detected_format} file; processing is blocked."
            ),
            format_precedence_applied=True,
            requires_confirmation=False,
            confirmation_reasons=[],
            warnings=["Uploaded image did not pass structural preflight checks."],
            execution_allowed=False,
        )

    if effective_category == "UNSUPPORTED_NON_ASTRONOMICAL":
        return RoutingOutcome(
            selected_pipeline="rejected",
            pipeline_label=_PIPELINE_LABELS["rejected"],
            routing_rationale=(
                "Image is classified as unsupported or non-astronomical; neither Scientific FITS nor "
                "Photographic astrophotography pipelines should run on non-astronomical scenes unless "
                "re-classified via explicit category override."
            ),
            format_precedence_applied=False,
            requires_confirmation=False,
            confirmation_reasons=[],
            warnings=[
                "Unsupported/non-astronomical content detected. Re-classify manually only if this is genuine astronomical data."
            ],
            execution_allowed=False,
        )

    # 2. Unknown / review required always requests user confirmation before processing
    if effective_category == "UNKNOWN_REVIEW_REQUIRED":
        confirm_reasons.append(
            "Classification is UNKNOWN_REVIEW_REQUIRED due to ambiguous metadata or visual evidence."
        )
        warnings.append(
            f"Verify whether this {detected_format} frame represents deep-sky, planetary, or calibration/test data before running processing."
        )
        return RoutingOutcome(
            selected_pipeline="confirmation_required",
            pipeline_label=_PIPELINE_LABELS["confirmation_required"],
            routing_rationale=(
                "Insufficient evidence to route automatically; confirm target image type or safe format pipeline "
                f"({'Scientific FITS' if actual_pipeline_kind == 'scientific_fits' else 'Photographic'})."
            ),
            format_precedence_applied=False,
            requires_confirmation=True,
            confirmation_reasons=confirm_reasons,
            warnings=warnings,
            execution_allowed=False,
        )

    # 3. Map explicit categories with strict actual-file-format precedence guard
    route: AdaptivePipelineRoute
    rationale: str

    if effective_category == "FITS_TELESCOPE":
        if actual_pipeline_kind == "scientific_fits":
            route = "scientific_fits"
            rationale = (
                "Verified FITS sensor container classified as scientific telescope data; routed to Pipeline A "
                "(linear FITS calibration, background extraction, and Bayer-aware trail restoration)."
            )
        else:
            # CRITICAL SAFETY: Photographic JPEG/PNG/TIFF must NEVER enter FITS calibration
            route = "photographic"
            format_precedence_applied = True
            warnings.append(
                f"Actual file format ({detected_format}) is photographic, overriding FITS_TELESCOPE selection: "
                "FITS bias/dark/flat calibration is blocked to preserve tonal integrity."
            )
            confirm_reasons.append(
                f"Category 'FITS_TELESCOPE' conflicts with photographic {detected_format} file; confirm Photographic Pipeline."
            )
            rationale = (
                f"Format precedence enforced: {detected_format} is pre-debayered/tone-mapped and cannot enter "
                "Pipeline A FITS calibration; safely routed to Pipeline B (Photographic)."
            )

    elif effective_category == "DEEP_SKY":
        if actual_pipeline_kind == "scientific_fits":
            route = "scientific_fits"
            rationale = (
                "Deep-sky target in scientific FITS format; routed to Pipeline A for linear preservation, "
                "nebula-safe background extraction, and optional calibration."
            )
        else:
            route = "photographic"
            rationale = (
                f"Deep-sky target in photographic {detected_format} format; routed to Pipeline B "
                "(background extraction & trail inspection without FITS master calibration)."
            )

    elif effective_category in (
        "PROCESSED_TELESCOPE",
        "MOBILE_ASTROPHOTOGRAPHY",
        "MOON_PLANETARY",
    ):
        if actual_pipeline_kind == "photographic":
            route = "photographic"
            if effective_category == "MOON_PLANETARY":
                rationale = (
                    f"Moon/planetary capture ({detected_format}) routed to Pipeline B Photographic handling; "
                    "deep-sky FITS calibration and background subtraction assumptions are disabled."
                )
            elif effective_category == "MOBILE_ASTROPHOTOGRAPHY":
                rationale = (
                    f"Mobile astrophotography capture ({detected_format}) routed to Pipeline B Photographic "
                    "enhancement with tone-mapped noise and gradient guidance."
                )
            else:
                rationale = (
                    f"Already-processed telescope photo ({detected_format}) routed to Pipeline B Photographic "
                    "enhancement without re-running raw FITS sensor calibration."
                )
        else:
            # Edge case: FITS file overridden to processed/planetary/mobile category
            route = "scientific_fits"
            format_precedence_applied = True
            warnings.append(
                f"File is linear {detected_format} (FITS) despite photographic category '{effective_category}'; "
                "routed via linear FITS path to preserve negative/floating-point values."
            )
            confirm_reasons.append(
                f"Category '{effective_category}' on a FITS file needs confirmation before processing."
            )
            rationale = (
                "Format precedence enforced: FITS container retained on linear scientific FITS path without forced calibration."
            )

    else:
        confirm_reasons.append(f"Unrecognized category '{effective_category}' requires review.")
        return RoutingOutcome(
            selected_pipeline="confirmation_required",
            pipeline_label=_PIPELINE_LABELS["confirmation_required"],
            routing_rationale="Custom or unrecognized image category requires explicit user confirmation.",
            format_precedence_applied=False,
            requires_confirmation=True,
            confirmation_reasons=confirm_reasons,
            warnings=warnings,
            execution_allowed=False,
        )

    # 4. Low confidence or missing quality context prompts cautious confirmation
    if classification_confidence < 0.65 and not classification_overridden:
        confirm_reasons.append(
            f"Rule-based classification confidence is low ({classification_confidence:.2f} < 0.65)."
        )
        warnings.append(
            "Low classification confidence: confirm target category and chosen pipeline before processing."
        )

    if not quality_available:
        confirm_reasons.append(
            "Level 14 quality diagnostics were unavailable; review parameters manually before proceeding."
        )
        warnings.append("Quality report unavailable; conservative default settings are suggested.")
    elif len(missing_metric_keys) >= 4:
        warnings.append(
            f"Several quality indicators were not measurable ({', '.join(missing_metric_keys)}); recommendations are partial."
        )

    requires_conf = len(confirm_reasons) > 0
    return RoutingOutcome(
        selected_pipeline=route,
        pipeline_label=_PIPELINE_LABELS[route],
        routing_rationale=rationale,
        format_precedence_applied=format_precedence_applied,
        requires_confirmation=requires_conf,
        confirmation_reasons=confirm_reasons,
        warnings=warnings,
        execution_allowed=(not requires_conf),
    )
