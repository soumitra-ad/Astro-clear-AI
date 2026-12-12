"""Service helpers for validating and applying user confirmations on AdaptiveDecisions."""

from __future__ import annotations

from datetime import datetime, timezone

from app.adaptive.models import AdaptiveConfirmRequest, AdaptiveDecision
from app.security import sanitize_error_text


class AdaptiveRoutingConflictError(ValueError):
    """Raised when confirmation conflicts with safety rules (e.g. FITS pipeline on JPEG)."""


def apply_adaptive_confirmation(
    decision: AdaptiveDecision,
    req: AdaptiveConfirmRequest,
) -> AdaptiveDecision:
    """Apply explicit user confirmation while preserving immutable format safety rules."""
    if decision.selected_pipeline == "rejected":
        raise AdaptiveRoutingConflictError(
            "Unsupported or structurally invalid frames are rejected and cannot be confirmed for processing. "
            "Override the classification category first only if this is verified astronomical data."
        )

    if not req.confirm:
        updated = decision.model_copy(
            update={
                "confirmed_by_user": False,
                "confirmed_pipeline": None,
                "confirmed_at_utc": None,
                "confirmation_note": sanitize_error_text(req.note.strip())[:240]
                if req.note and req.note.strip()
                else None,
                "execution_allowed": not decision.requires_confirmation,
            }
        )
        return updated

    if decision.requires_confirmation and not req.acknowledged_warnings:
        raise AdaptiveRoutingConflictError(
            "Please acknowledge routing warnings and limitations before confirming execution."
        )

    target = req.selected_pipeline or decision.actual_pipeline_kind

    # CRITICAL FORMAT PRECEDENCE: photographic files can NEVER be confirmed for scientific_fits
    if target == "scientific_fits" and decision.actual_pipeline_kind != "scientific_fits":
        raise AdaptiveRoutingConflictError(
            f"Format precedence forbids running Scientific FITS Pipeline on photographic {decision.detected_format} data. "
            "Confirm Photographic Pipeline instead."
        )

    if target not in ("scientific_fits", "photographic"):
        raise AdaptiveRoutingConflictError("Confirmed target pipeline must be 'scientific_fits' or 'photographic'.")

    next_label = (
        "Pipeline A — Scientific FITS Pipeline (Confirmed)"
        if target == "scientific_fits"
        else "Pipeline B — Photographic Enhancement Pipeline (Confirmed)"
    )

    next_cfg = dict(decision.suggested_process_config)
    next_cfg["enable_calibration"] = bool(
        target == "scientific_fits" and next_cfg.get("enable_calibration", False)
    )
    next_cfg["tiny_unet_allowed"] = bool(
        target == "scientific_fits" and next_cfg.get("tiny_unet_allowed", False)
    )
    next_cfg["execution_permitted"] = True

    cleaned_note = (
        sanitize_error_text(req.note.strip())[:240] if req.note and req.note.strip() else None
    )
    return decision.model_copy(
        update={
            "selected_pipeline": target,
            "pipeline_label": next_label,
            "confirmed_by_user": True,
            "confirmed_pipeline": target,
            "confirmed_at_utc": datetime.now(timezone.utc).isoformat(),
            "confirmation_note": cleaned_note,
            "suggested_process_config": next_cfg,
            "execution_allowed": True,
        }
    )
