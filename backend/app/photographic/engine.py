"""Orchestrator for Level 16 Photographic Image Enhancement Engine."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from app.ingestion.models import NormalizedImage
from app.photographic.io_utils import extract_preserved_alpha
from app.photographic.models import (
    AppliedOperationRecord,
    EnhancementMode,
    PhotographicCustomParams,
    PhotographicEnhancementResult,
    SkippedOperationRecord,
)
from app.photographic.operations import (
    adjust_photographic_exposure,
    balance_photographic_color,
    correct_photographic_background,
    enhance_photographic_contrast,
    reduce_noise_photographic,
    sharpen_photographic_conservative,
)
from app.photographic.presets import resolve_enhancement_plan
from app.processing.trails import detect_and_mask_trails, inpaint_trail_mask


def enhance_photographic_image(
    norm_img: NormalizedImage,
    *,
    source_path: Path,
    mode: EnhancementMode = "conservative",
    custom_params: PhotographicCustomParams | None = None,
    image_category: str = "UNKNOWN_REVIEW_REQUIRED",
    quality_report: dict[str, Any] | None = None,
    adaptive_decision: dict[str, Any] | None = None,
    enable_trail_detection: bool = False,
    enable_trail_removal: bool = False,
    trail_snr_thresh: float = 3.8,
    cancel_check: Callable[[], None] | None = None,
) -> PhotographicEnhancementResult:
    """Apply conservative, bounded, non-destructive photographic enhancement preserving dimensions & alpha."""
    if norm_img.pipeline_kind != "photographic":
        raise ValueError("Level 16 photographic enhancer handles only JPEG, PNG, and TIFF images (never FITS).")

    def _tick_cancel() -> None:
        if cancel_check is not None:
            cancel_check()

    t0 = time.perf_counter()
    alpha = extract_preserved_alpha(source_path, norm_img)
    plan = resolve_enhancement_plan(
        mode=mode,
        custom_params=custom_params,
        image_category=image_category,
        quality_report=quality_report,
        adaptive_decision=adaptive_decision,
    )

    applied: list[AppliedOperationRecord] = []
    skipped: list[SkippedOperationRecord] = []
    warnings: list[str] = []

    if norm_img.bit_depth == 8:
        warnings.append("8-bit source depth restricts extreme shadow recovery without minor tonal banding.")
    if image_category == "MOON_PLANETARY":
        warnings.append("Moon/planetary capture detected: sky-background subtraction disabled to protect bright surface signal.")

    try:
        current = np.clip(norm_img.data.astype(np.float32, copy=True), 0.0, 1.0)
        bg_model: np.ndarray | None = None
        trail_mask: np.ndarray | None = None
        recon_regions: list[dict[str, Any]] = []
        recon_count = 0
        recon_pct = 0.0

        # 1. Optional Trail Detection & Harmonic Repair (if explicitly requested and not planetary)
        _tick_cancel()
        if enable_trail_detection:
            if image_category in ("MOON_PLANETARY", "UNSUPPORTED_NON_ASTRONOMICAL"):
                skipped.append(
                    SkippedOperationRecord(
                        operation_id="trail_removal",
                        label="Trail Detection & Removal",
                        reason=f"Skipped on {image_category} to avoid misclassifying surface rims/craters as trails.",
                    )
                )
            else:
                td = detect_and_mask_trails(current, is_bayer=False, snr_thresh=trail_snr_thresh)
                trail_mask = td.mask_full
                if enable_trail_removal and td.trail_detected:
                    tr = inpaint_trail_mask(
                        current,
                        td.mask_full,
                        is_bayer=False,
                        n_iters=90,
                        candidates=td.candidates,
                    )
                    current = np.clip(tr.restored_image, 0.0, 1.0).astype(np.float32)
                    recon_regions = list(tr.reconstructed_regions)
                    recon_count = int(tr.reconstructed_pixel_count)
                    recon_pct = float(tr.reconstructed_pct)
                    applied.append(
                        AppliedOperationRecord(
                            operation_id="trail_removal",
                            label="Harmonic Trail Repair",
                            reason=f"Repaired {td.trail_count} detected streak candidate(s) strictly inside masked ribbons.",
                            parameters={"snr_thresh": trail_snr_thresh, "reconstructed_px": recon_count},
                        )
                    )
                    warnings.append(
                        f"Reconstructed {recon_count} trail pixels ({recon_pct}%) via harmonic interpolation; repaired values are estimates."
                    )
                else:
                    skipped.append(
                        SkippedOperationRecord(
                            operation_id="trail_removal",
                            label="Harmonic Trail Repair",
                            reason="No collinear trail candidates exceeded detection threshold."
                            if not td.trail_detected
                            else "Trail removal toggle disabled; detection mask kept advisory.",
                        )
                    )

        # 2. Sky Background & Illumination Correction
        _tick_cancel()
        if plan.background_correction and plan.background_strength > 0.0:
            next_img, bg_m, bg_params, skip_reason = correct_photographic_background(
                current,
                strength=plan.background_strength,
                image_category=image_category,
            )
            if skip_reason or bg_params is None:
                skipped.append(
                    SkippedOperationRecord(
                        operation_id="background_correction",
                        label="Background & Illumination Correction",
                        reason=skip_reason or "Skipped safely.",
                    )
                )
            else:
                current = next_img
                bg_model = bg_m
                applied.append(
                    AppliedOperationRecord(
                        operation_id="background_correction",
                        label="Background & Illumination Correction",
                        reason="Flattened smooth sky gradient while masking stars and nebulae.",
                        parameters=bg_params,
                    )
                )
        else:
            skipped.append(
                SkippedOperationRecord(
                    operation_id="background_correction",
                    label="Background & Illumination Correction",
                    reason=f"Not enabled for '{mode}' mode or uniform/planetary frame.",
                )
            )

        # 3. Star-Protected Noise Reduction
        _tick_cancel()
        if plan.noise_reduction and plan.noise_strength > 0.0:
            next_img, nr_params = reduce_noise_photographic(current, strength=plan.noise_strength)
            current = next_img
            applied.append(
                AppliedOperationRecord(
                    operation_id="noise_reduction",
                    label="Star-Protected Noise Reduction",
                    reason="Applied conservative edge-preserving smoothing while protecting compact star cores.",
                    parameters=nr_params,
                )
            )
        else:
            skipped.append(
                SkippedOperationRecord(
                    operation_id="noise_reduction",
                    label="Star-Protected Noise Reduction",
                    reason="Disabled by user/preset.",
                )
            )

        # 4. Highlight-Safe Exposure Lift
        _tick_cancel()
        if plan.exposure_adjustment and plan.exposure_strength > 0.0:
            next_img, ex_params, skip_reason = adjust_photographic_exposure(
                current, strength=plan.exposure_strength
            )
            if skip_reason or ex_params is None:
                skipped.append(
                    SkippedOperationRecord(
                        operation_id="exposure_adjustment",
                        label="Highlight-Safe Exposure Adjustment",
                        reason=skip_reason or "Skipped safely.",
                    )
                )
            else:
                current = next_img
                applied.append(
                    AppliedOperationRecord(
                        operation_id="exposure_adjustment",
                        label="Highlight-Safe Exposure Adjustment",
                        reason="Lifted underexposed midtones using highlight-protected compression.",
                        parameters=ex_params,
                    )
                )
        else:
            skipped.append(
                SkippedOperationRecord(
                    operation_id="exposure_adjustment",
                    label="Highlight-Safe Exposure Adjustment",
                    reason="Disabled by user/preset.",
                )
            )

        # 5. Conservative Color Balance
        _tick_cancel()
        if plan.color_balance and plan.color_strength > 0.0:
            next_img, cb_params, skip_reason = balance_photographic_color(
                current,
                strength=plan.color_strength,
                image_category=image_category,
            )
            if skip_reason or cb_params is None:
                skipped.append(
                    SkippedOperationRecord(
                        operation_id="color_balance",
                        label="Conservative Color Balance",
                        reason=skip_reason or "Skipped safely.",
                    )
                )
            else:
                current = next_img
                applied.append(
                    AppliedOperationRecord(
                        operation_id="color_balance",
                        label="Conservative Color Balance",
                        reason="Damped sky/neutral channel balancing without arbitrary nebula hue shifts.",
                        parameters=cb_params,
                    )
                )
        else:
            skipped.append(
                SkippedOperationRecord(
                    operation_id="color_balance",
                    label="Conservative Color Balance",
                    reason="Disabled by user/preset.",
                )
            )

        # 6. Contrast & Dynamic Range
        _tick_cancel()
        if plan.contrast_enhancement and plan.contrast_strength > 0.0:
            next_img, ct_params, skip_reason = enhance_photographic_contrast(
                current, strength=plan.contrast_strength
            )
            if skip_reason or ct_params is None:
                skipped.append(
                    SkippedOperationRecord(
                        operation_id="contrast_enhancement",
                        label="Contrast & Dynamic Range",
                        reason=skip_reason or "Skipped safely.",
                    )
                )
            else:
                current = next_img
                applied.append(
                    AppliedOperationRecord(
                        operation_id="contrast_enhancement",
                        label="Contrast & Dynamic Range",
                        reason="Applied restrained midtone S-curve preserving highlight headroom.",
                        parameters=ct_params,
                    )
                )
        else:
            skipped.append(
                SkippedOperationRecord(
                    operation_id="contrast_enhancement",
                    label="Contrast & Dynamic Range",
                    reason="Not needed or disabled for this frame/mode.",
                )
            )

        # 7. Conservative Halo-Protected Sharpening
        _tick_cancel()
        if plan.sharpening and plan.sharpen_strength > 0.0:
            next_img, sh_params, skip_reason = sharpen_photographic_conservative(
                current, strength=plan.sharpen_strength
            )
            if skip_reason or sh_params is None:
                skipped.append(
                    SkippedOperationRecord(
                        operation_id="sharpening",
                        label="Conservative Luminance Sharpening",
                        reason=skip_reason or "Skipped safely.",
                    )
                )
            else:
                current = next_img
                applied.append(
                    AppliedOperationRecord(
                        operation_id="sharpening",
                        label="Conservative Luminance Sharpening",
                        reason="Noise-gated edge acutance boost (improves perceived crispness without claiming newly recovered physical detail).",
                        parameters=sh_params,
                    )
                )
        else:
            skipped.append(
                SkippedOperationRecord(
                    operation_id="sharpening",
                    label="Conservative Luminance Sharpening",
                    reason=f"Disabled by default in '{mode}' mode to avoid artificial star halos or noise amplification.",
                )
            )

        current = np.clip(current, 0.0, 1.0).astype(np.float32)
        if not np.all(np.isfinite(current)):
            raise ValueError("Enhanced image array produced non-finite pixel values.")
        if current.shape[:2] != (norm_img.height, norm_img.width):
            raise ValueError("Enhanced image dimensions do not match input dimensions.")

    except MemoryError as exc:
        raise RuntimeError(
            "Insufficient memory while applying photographic enhancement; upload a smaller resolution frame."
        ) from exc

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return PhotographicEnhancementResult(
        enhanced_data=current,
        alpha_channel=alpha,
        mode=mode,
        applied_operations=applied,
        skipped_operations=skipped,
        warnings=warnings,
        trail_mask=trail_mask,
        background_model=bg_model,
        reconstructed_regions=recon_regions,
        reconstructed_pixel_count=recon_count,
        reconstructed_pct=recon_pct,
        duration_ms=duration_ms,
        output_validation_passed=True,
    )
