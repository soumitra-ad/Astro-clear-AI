"""Quality-driven, plain-language operation recommendations for Level 15."""

from __future__ import annotations

from typing import Any, Literal

from app.adaptive.models import AdaptivePipelineRoute, RecommendedOperation


def _metric_dict(quality_report: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    if not quality_report:
        return {}
    raw_metrics = quality_report.get("metrics") or []
    return {
        str(m["key"]): m
        for m in raw_metrics
        if isinstance(m, dict) and m.get("key")
    }


def build_adaptive_operations(
    *,
    selected_pipeline: AdaptivePipelineRoute,
    actual_pipeline_kind: Literal["scientific_fits", "photographic"],
    effective_category: str,
    quality_report: dict[str, Any] | None,
    header_summary: dict[str, Any],
    tiny_unet_available: bool,
) -> tuple[list[RecommendedOperation], dict[str, Any], list[str], list[str], list[str]]:
    """Build explainable operations, config preview, support lists, and limitations."""
    metrics = _metric_dict(quality_report)
    ops: list[RecommendedOperation] = []
    supported_ops: list[str] = []
    unsupported_ops: list[str] = []
    extra_warnings: list[str] = []

    is_fits = actual_pipeline_kind == "scientific_fits" and selected_pipeline != "photographic"
    is_planetary = effective_category == "MOON_PLANETARY"

    # Non-destructive safe config preview (denoise_mode ALWAYS defaults to "off")
    suggested_cfg: dict[str, Any] = {
        "enable_calibration": bool(is_fits and selected_pipeline == "scientific_fits"),
        "enable_background_correction": False,
        "background_method": "poly2",
        "enable_trail_detection": False,
        "enable_trail_removal": False,
        "denoise_mode": "off",
        "tiny_unet_allowed": bool(is_fits and tiny_unet_available),
        "execution_permitted": selected_pipeline in ("scientific_fits", "photographic"),
    }

    if selected_pipeline == "rejected":
        unsupported_ops.extend(
            [
                "fits_calibration",
                "background_extraction",
                "trail_removal",
                "denoising",
            ]
        )
        return (
            ops,
            suggested_cfg,
            supported_ops,
            unsupported_ops,
            ["Frame rejected by routing safety policy; no processing parameters generated."],
        )

    # 1. Calibration guidance
    imagetyp = str(header_summary.get("imagetyp") or "").upper()
    is_cal_master = any(k in imagetyp for k in ("BIAS", "DARK", "FLAT"))
    if is_fits:
        if is_cal_master:
            ops.append(
                RecommendedOperation(
                    operation_id="calibration_master_skip",
                    label="Do Not Re-Calibrate a Master Frame",
                    explanation=(
                        f"This FITS frame header indicates a calibration master ({imagetyp}); "
                        "it should be attached as Bias/Dark/Flat rather than processed as a light exposure."
                    ),
                    evidence=[f"IMAGETYP={imagetyp}"],
                    expected_benefit="Prevents corrupting or double-subtracting master calibration frames.",
                    risk_or_limitation="Running light restoration on a master frame produces non-scientific results.",
                    supported=False,
                    requires_confirmation=True,
                    recommended_enabled=False,
                    suggested_params={"enable_calibration": False},
                )
            )
            suggested_cfg["enable_calibration"] = False
            unsupported_ops.append("master_as_light_processing")
        else:
            ops.append(
                RecommendedOperation(
                    operation_id="fits_calibration",
                    label="Scientific Sensor Calibration (Bias / Dark / Flat)",
                    explanation=(
                        "Subtracts camera readout bias and thermal pattern and corrects optical vignetting "
                        "when matching calibration masters are provided."
                    ),
                    evidence=[
                        f"Linear FITS ({header_summary.get('bayerpat') or 'mono/raw'})",
                        "Preserves negative values and unclipped linearity.",
                    ],
                    expected_benefit="Removes sensor pedestal, hot pixels, and uneven lens shading safely.",
                    risk_or_limitation=(
                        "If no matching Bias/Dark/Flat masters are attached, calibration runs conservatively or yields UNCALIBRATED."
                    ),
                    supported=True,
                    requires_confirmation=False,
                    recommended_enabled=True,
                    suggested_params={"enable_calibration": True, "repair_hot_pixels": True},
                )
            )
            supported_ops.append("fits_calibration")
    else:
        ops.append(
            RecommendedOperation(
                operation_id="fits_calibration_blocked",
                label="FITS Sensor Calibration (Not Applicable)",
                explanation=(
                    "Photographic JPEG, PNG, and TIFF images are already tone-mapped and demosaiced, so raw "
                    "telescope Bias/Dark/Flat calibration does not apply and is strictly blocked."
                ),
                evidence=[f"Detected format: {header_summary.get('detected_format', 'Photographic')}"],
                expected_benefit="Prevents invalid linear division or pedestal artifacts on stretched photos.",
                risk_or_limitation="Cannot retroactively remove fixed-pattern sensor glow from compressed photos.",
                supported=False,
                requires_confirmation=False,
                recommended_enabled=False,
                suggested_params={"enable_calibration": False},
            )
        )
        unsupported_ops.append("fits_calibration")

    # 2. Background Gradient Extraction
    bg_m = metrics.get("background_uniformity") or metrics.get("photo_background_uniformity")
    if bg_m:
        bg_sev = bg_m.get("severity")
        bg_app = bool(bg_m.get("applicable"))
        if is_planetary or not bg_app:
            ops.append(
                RecommendedOperation(
                    operation_id="background_extraction",
                    label="Sky Background Gradient Correction (Skipped)",
                    explanation=(
                        "Skipped because insufficient unobstructed dark sky is present (typical for full-frame "
                        "Moon, planets, or dense bright targets)."
                    ),
                    evidence=[str(bg_m.get("interpretation") or "Sky uniformity not measurable.")],
                    expected_benefit="Avoids subtracting bright planetary/lunar detail as artificial background.",
                    risk_or_limitation="Running sky subtraction without dark-sky samples risks darkening bright targets.",
                    supported=True,
                    requires_confirmation=True,
                    recommended_enabled=False,
                    suggested_params={"enable_background_correction": False},
                )
            )
            supported_ops.append("background_extraction")
        elif bg_sev in ("needs_attention", "poor"):
            suggested_cfg["enable_background_correction"] = True
            ops.append(
                RecommendedOperation(
                    operation_id="background_extraction",
                    label="Sky-Protected Background Gradient Correction",
                    explanation=(
                        "Measured uneven sky brightness across the frame (such as light pollution or optical "
                        "vignetting); smooth 2D polynomial modeling evens the sky while masking stars and nebulae."
                    ),
                    evidence=[f"{bg_m.get('name')}: {bg_m.get('value')} {bg_m.get('unit')} ({bg_sev})"],
                    expected_benefit="Improves background flatness without touching faint nebula structures.",
                    risk_or_limitation="Aggressive RBF models on very wide nebulae can slightly attenuate outer faint halos; poly2 is preferred.",
                    supported=True,
                    requires_confirmation=False,
                    recommended_enabled=True,
                    suggested_params={"enable_background_correction": True, "background_method": "poly2"},
                )
            )
            supported_ops.append("background_extraction")
        else:
            suggested_cfg["enable_background_correction"] = bool(is_fits)
            ops.append(
                RecommendedOperation(
                    operation_id="background_extraction",
                    label="Background Gradient Check (Uniform Sky)",
                    explanation=(
                        "Measured sky background is already reasonably uniform; light poly2 extraction is optional "
                        "to establish a consistent sky baseline."
                    ),
                    evidence=[f"{bg_m.get('name')}: {bg_m.get('value')} {bg_m.get('unit')} ({bg_sev})"],
                    expected_benefit="Normalizes minor optical tilt safely while keeping stars masked.",
                    risk_or_limitation="Minimal effect when sky gradient is already below threshold.",
                    supported=True,
                    requires_confirmation=False,
                    recommended_enabled=bool(is_fits),
                    suggested_params={"enable_background_correction": bool(is_fits), "background_method": "poly2"},
                )
            )
            supported_ops.append("background_extraction")
    else:
        supported_ops.append("background_extraction")

    # 3. Satellite / Aircraft Trail Detection & Repair (plus tracking elongation distinction)
    tr_m = metrics.get("trail_indicators") or metrics.get("photo_trail_indicator")
    el_m = metrics.get("star_elongation")
    if tr_m and tr_m.get("applicable") and isinstance(tr_m.get("numeric_value"), (int, float)) and tr_m["numeric_value"] >= 1:
        suggested_cfg["enable_trail_detection"] = True
        suggested_cfg["enable_trail_removal"] = True
        ops.append(
            RecommendedOperation(
                operation_id="trail_inspection_removal",
                label="Inspect & Repair Satellite/Aircraft Trails",
                explanation=(
                    "Linear streaks resembling satellite or aircraft passes were detected; harmonic repair fills "
                    "only the masked streak pixels cleanly while leaving every surrounding star and pixel bit-identical."
                ),
                evidence=[str(tr_m.get("interpretation") or f"Detected {int(tr_m['numeric_value'])} streak(s)")],
                expected_benefit="Removes bright linear streaks without blurring nearby stars or background noise.",
                risk_or_limitation=(
                    "Reconstructed trail pixels are mathematically interpolated estimates, not original astronomical signal."
                ),
                supported=True,
                requires_confirmation=True,
                recommended_enabled=True,
                suggested_params={"enable_trail_detection": True, "enable_trail_removal": True},
            )
        )
        supported_ops.append("trail_inspection_removal")
    else:
        suggested_cfg["enable_trail_detection"] = bool(is_fits and not is_planetary)
        suggested_cfg["enable_trail_removal"] = False
        supported_ops.append("trail_inspection_removal")

    if el_m and el_m.get("applicable") and el_m.get("severity") in ("needs_attention", "poor"):
        ops.append(
            RecommendedOperation(
                operation_id="star_elongation_notice",
                label="Tracking / Star Elongation Inspection (Advisory)",
                explanation=(
                    "Isolated stars appear elongated, usually caused by mount tracking drift, wind, or optical tilt "
                    "rather than satellite trails."
                ),
                evidence=[f"{el_m.get('name')}: {el_m.get('value')} ({el_m.get('sample_count')} stars)"],
                expected_benefit="Helps separate mount-tracking blur from removable linear streaks.",
                risk_or_limitation=(
                    "Automated trail removal ignores elliptical stars, and AstroClear AI does not warp or re-round elongated stars."
                ),
                supported=False,
                requires_confirmation=False,
                recommended_enabled=False,
                suggested_params={},
            )
        )
        unsupported_ops.append("star_shape_deconvolution")

    # 4. Conservative Noise Reduction (denoise_mode stays "off" by default!)
    noise_m = metrics.get("background_noise") or metrics.get("photo_noise_indicator")
    if noise_m and noise_m.get("applicable") and noise_m.get("severity") in ("needs_attention", "poor"):
        if is_fits and tiny_unet_available:
            option_note = "Optional: Classical Bilateral or verified Tiny U-Net AI (fits Bayer RGGB mosaics)."
        else:
            option_note = "Optional: Classical Bilateral smoothing (Tiny U-Net AI applies strictly to linear RGGB FITS with verified checkpoint)."
        ops.append(
            RecommendedOperation(
                operation_id="noise_reduction",
                label="Optional Conservative Noise Reduction (Keep Off for Photometry)",
                explanation=(
                    "Measured high-frequency background grain is elevated. Denoising remains Off by default for "
                    f"scientific fidelity; if noise visually obscures faint framing, you may inspect an optional denoiser. {option_note}"
                ),
                evidence=[f"{noise_m.get('name')}: {noise_m.get('value')} {noise_m.get('unit')} ({noise_m.get('severity')})"],
                expected_benefit="Reduces stochastic sky background grain in single exposures.",
                risk_or_limitation=(
                    "Both Classical Bilateral (~1.5% faint-star shift) and Tiny U-Net (~4-5% faint-star attenuation) alter brightness measurements; leave Off if doing photometry."
                ),
                supported=True,
                requires_confirmation=True,
                recommended_enabled=False,  # Safe default stays OFF until user confirms
                suggested_params={"denoise_mode": "off"},
            )
        )
        extra_warnings.append(
            "Elevated noise measured, but denoising remains 'off' by default until explicitly selected/confirmed due to faint-star attenuation risk."
        )
    else:
        ops.append(
            RecommendedOperation(
                operation_id="noise_reduction",
                label="Keep Denoising Off (Nominal Noise)",
                explanation="Measured background noise is within normal single-frame limits; keeping denoising Off preserves original star flux.",
                evidence=[
                    f"{noise_m.get('name')}: {noise_m.get('value')} {noise_m.get('unit')}"
                    if noise_m
                    else "Noise indicator not elevated."
                ],
                expected_benefit="Zero smoothing loss on faint point sources or subtle nebula filaments.",
                risk_or_limitation="Single raw frames naturally contain minor shot/read noise unless multi-frame stacked.",
                supported=True,
                requires_confirmation=False,
                recommended_enabled=False,
                suggested_params={"denoise_mode": "off"},
            )
        )
    supported_ops.append("classical_bilateral_denoising")
    if is_fits and tiny_unet_available:
        supported_ops.append("tiny_unet_ai_denoising")
    else:
        unsupported_ops.append("tiny_unet_ai_denoising")

    # 5. Optical Softness / Sharpness Limitation
    sharp_m = metrics.get("star_sharpness_fwhm") or metrics.get("photo_sharpness")
    if sharp_m and sharp_m.get("applicable") and sharp_m.get("severity") in ("needs_attention", "poor"):
        ops.append(
            RecommendedOperation(
                operation_id="sharpness_limitation_notice",
                label="Optical Focus / Softness Limitation (Sharpening Not Applied)",
                explanation=(
                    "Stars or fine edges show noticeable optical blur or atmospheric seeing softness. AstroClear AI "
                    "does not apply aggressive AI deconvolution or unsharp masking."
                ),
                evidence=[f"{sharp_m.get('name')}: {sharp_m.get('value')} {sharp_m.get('unit')} ({sharp_m.get('severity')})"],
                expected_benefit="Prevents dark ringing halos around stars or hallucinated surface detail.",
                risk_or_limitation="True lost resolution from misfocus or seeing blur cannot be reliably restored by software.",
                supported=False,
                requires_confirmation=False,
                recommended_enabled=False,
                suggested_params={},
            )
        )
        unsupported_ops.append("ai_sharpening_deconvolution")

    # 6. Highlight Clipping Warning
    clip_m = metrics.get("exposure_clipping") or metrics.get("photo_exposure_clipping")
    if clip_m and clip_m.get("applicable") and clip_m.get("severity") in ("needs_attention", "poor"):
        ops.append(
            RecommendedOperation(
                operation_id="highlight_clipping_notice",
                label="Irrecoverable Highlight Saturation Warning",
                explanation=(
                    "Bright pixels hit the sensor or tone ceiling and are permanently clipped flat; no restoration stage "
                    "can recover truncated bright star cores or overexposed regions."
                ),
                evidence=[f"{clip_m.get('name')}: {clip_m.get('value')}% clipped"],
                expected_benefit="Sets realistic expectations and avoids over-stretching clipped regions.",
                risk_or_limitation="Saturated pixel values lost during exposure cannot be recovered by post-processing.",
                supported=False,
                requires_confirmation=False,
                recommended_enabled=False,
                suggested_params={},
            )
        )
        extra_warnings.append(
            f"Highlight clipping ({clip_m.get('value')}%) permanently lost detail that cannot be reconstructed."
        )

    return ops, suggested_cfg, supported_ops, unsupported_ops, extra_warnings
