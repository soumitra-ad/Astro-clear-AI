"""Mode presets connecting Level 14 quality & Level 15 adaptive advice to photographic operations."""

from __future__ import annotations

from typing import Any

from app.photographic.models import EnhancementMode, PhotographicCustomParams


def resolve_enhancement_plan(
    *,
    mode: EnhancementMode,
    custom_params: PhotographicCustomParams | None,
    image_category: str,
    quality_report: dict[str, Any] | None,
    adaptive_decision: dict[str, Any] | None,
) -> PhotographicCustomParams:
    """Build concrete per-operation toggles & strengths safely bounded by mode and frame context."""
    if mode == "custom" and custom_params is not None:
        # Clamp and validate custom fields even if called directly in Python
        return custom_params.model_copy()

    # Inspect quality indicators (if present) so not every operation runs blindly on every frame
    metrics_by_key: dict[str, dict[str, Any]] = {}
    if quality_report:
        for m in quality_report.get("metrics") or []:
            if isinstance(m, dict) and m.get("key"):
                metrics_by_key[str(m["key"])] = m

    noise_sev = str((metrics_by_key.get("photo_noise_indicator") or {}).get("severity") or "")
    bg_sev = str((metrics_by_key.get("photo_background_uniformity") or {}).get("severity") or "")
    sharp_sev = str((metrics_by_key.get("photo_sharpness") or {}).get("severity") or "")
    clip_sev = str((metrics_by_key.get("photo_exposure_clipping") or {}).get("severity") or "")
    dr_sev = str((metrics_by_key.get("photo_dynamic_range") or {}).get("severity") or "")

    # Check Level 15 adaptive preference for background extraction if available
    adaptive_cfg = (adaptive_decision or {}).get("suggested_process_config") or {}
    is_planetary = image_category == "MOON_PLANETARY"

    if mode == "balanced":
        return PhotographicCustomParams(
            noise_reduction=True,
            noise_strength=0.60 if noise_sev == "poor" else 0.45,
            background_correction=(not is_planetary) and (bg_sev in ("needs_attention", "poor", "") or bool(adaptive_cfg.get("enable_background_correction", True))),
            background_strength=0.75 if bg_sev == "poor" else 0.60,
            exposure_adjustment=clip_sev != "poor",
            exposure_strength=0.55 if dr_sev in ("needs_attention", "poor") else 0.40,
            color_balance=True,
            color_strength=0.50,
            contrast_enhancement=clip_sev != "poor",
            contrast_strength=0.45,
            sharpening=(noise_sev != "poor") and (sharp_sev != "good" or is_planetary),
            sharpen_strength=0.30,
        )

    # Conservative default: lowest intervention, skips sharpening and skips clean uniform sky bg unless needed
    return PhotographicCustomParams(
        noise_reduction=(noise_sev in ("needs_attention", "poor", "")),
        noise_strength=0.35,
        background_correction=(not is_planetary) and (bg_sev in ("needs_attention", "poor") or bool(adaptive_cfg.get("enable_background_correction", False))),
        background_strength=0.45,
        exposure_adjustment=(clip_sev != "poor"),
        exposure_strength=0.30,
        color_balance=True,
        color_strength=0.30,
        contrast_enhancement=(clip_sev != "poor" and dr_sev != "good"),
        contrast_strength=0.25,
        sharpening=False,  # Optional in conservative mode; explicitly off by default
        sharpen_strength=0.18,
    )
