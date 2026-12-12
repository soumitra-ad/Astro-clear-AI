"""Level 15 Adaptive Decision Engine combining Level 12-14 outputs safely."""

from __future__ import annotations

import uuid
from typing import Any, Literal

from app.adaptive.models import ADAPTIVE_ENGINE_VERSION, AdaptiveDecision
from app.adaptive.recommendations import build_adaptive_operations
from app.adaptive.router import resolve_pipeline_route


def evaluate_adaptive_decision(
    *,
    upload_id: str,
    header_summary: dict[str, Any],
    classification_envelope: dict[str, Any],
    quality_report: dict[str, Any] | None,
    tiny_unet_available: bool,
    decision_id: str | None = None,
) -> AdaptiveDecision:
    """Produce an explainable, non-executing Level 15 adaptive routing & recommendation preview."""
    summary = header_summary or {}
    cls_env = classification_envelope or {}

    actual_raw = str(summary.get("pipeline_kind") or "scientific_fits").lower()
    actual_kind: Literal["scientific_fits", "photographic"] = (
        "photographic" if actual_raw == "photographic" else "scientific_fits"
    )
    detected_format = str(summary.get("detected_format") or ("FITS" if actual_kind == "scientific_fits" else "JPEG")).upper()
    header_valid = bool(summary.get("valid", True))

    effective_category = str(cls_env.get("classification") or "UNKNOWN_REVIEW_REQUIRED")
    orig_cls = cls_env.get("original_classification") or {}
    auto_category = str(orig_cls.get("classification") or effective_category)
    conf = float(cls_env.get("confidence") if cls_env.get("confidence") is not None else 0.5)
    overridden = bool(cls_env.get("overridden", False))

    q_available = quality_report is not None
    heuristic_score = None
    missing_keys: list[str] = []
    quality_summary = "Quality diagnostics have not been computed yet."
    limitations: list[str] = [
        "Adaptive recommendations are advisory and require your selection before any image modification executes.",
    ]

    if quality_report is not None:
        hs = quality_report.get("heuristic_score") or {}
        heuristic_score = hs.get("score_0_to_100")
        missing_keys = [str(k) for k in (hs.get("missing_metric_keys") or [])]
        quality_summary = str(quality_report.get("overall_assessment") or "Quality analysis completed.")
        for lim in quality_report.get("limitations") or []:
            if str(lim) not in limitations:
                limitations.append(str(lim))

    routing = resolve_pipeline_route(
        effective_category=effective_category,
        actual_pipeline_kind=actual_kind,
        detected_format=detected_format,
        header_valid=header_valid,
        classification_confidence=conf,
        classification_overridden=overridden,
        quality_available=q_available,
        missing_metric_keys=missing_keys,
    )

    ops, suggested_cfg, supported_ops, unsupported_ops, op_warnings = build_adaptive_operations(
        selected_pipeline=routing.selected_pipeline,
        actual_pipeline_kind=actual_kind,
        effective_category=effective_category,
        quality_report=quality_report,
        header_summary=summary,
        tiny_unet_available=tiny_unet_available,
    )

    all_warnings: list[str] = []
    for w in [*routing.warnings, *op_warnings, *(cls_env.get("warnings") or []), *((quality_report or {}).get("warnings") or [])]:
        ws = str(w)
        if ws and ws not in all_warnings:
            all_warnings.append(ws)

    # Operations flagged requires_confirmation (e.g. harmonic trail inpainting) add transparent confirmation notes if not already blocked
    confirm_reasons = list(routing.confirmation_reasons)
    requires_conf = routing.requires_confirmation
    if any(op.requires_confirmation and op.recommended_enabled for op in ops):
        confirm_reasons.append(
            "Trail removal or optional pixel modification is suggested; verify masked regions before running."
        )
        requires_conf = True

    execution_allowed = (
        routing.selected_pipeline in ("scientific_fits", "photographic")
        and not requires_conf
    )

    return AdaptiveDecision(
        decision_id=decision_id or uuid.uuid4().hex[:16],
        upload_id=upload_id,
        engine_version=ADAPTIVE_ENGINE_VERSION,
        effective_category=effective_category,
        auto_classification=auto_category,
        classification_confidence=conf,
        classification_overridden=overridden,
        detected_format=detected_format,
        actual_pipeline_kind=actual_kind,
        selected_pipeline=routing.selected_pipeline,
        pipeline_label=routing.pipeline_label,
        routing_rationale=routing.routing_rationale,
        format_precedence_applied=routing.format_precedence_applied,
        quality_available=q_available,
        quality_summary=quality_summary,
        heuristic_score=heuristic_score,
        missing_metric_keys=missing_keys,
        recommended_operations=ops,
        suggested_process_config=suggested_cfg,
        supported_operations=supported_ops,
        unsupported_operations=unsupported_ops,
        operations_requiring_confirmation=[op.operation_id for op in ops if op.requires_confirmation],
        warnings=all_warnings,
        limitations=limitations,
        requires_confirmation=requires_conf,
        confirmation_reasons=confirm_reasons,
        confirmed_by_user=False,
        confirmed_pipeline=None,
        confirmed_at_utc=None,
        execution_allowed=execution_allowed,
    )
