"""Transparent heuristic scoring and evidence-driven recommendations (Level 14)."""

from __future__ import annotations

from typing import Any

from app.quality.models import (
    AnalysisType,
    HeuristicScoreBreakdown,
    MetricSeverity,
    QualityMetric,
    QualityRecommendation,
)

SCIENTIFIC_WEIGHTS: dict[str, float] = {
    "background_noise": 0.20,
    "background_uniformity": 0.20,
    "star_sharpness_fwhm": 0.22,
    "star_elongation": 0.18,
    "exposure_clipping": 0.12,
    "trail_indicators": 0.08,
}

PHOTOGRAPHIC_WEIGHTS: dict[str, float] = {
    "photo_noise_indicator": 0.20,
    "photo_sharpness": 0.25,
    "photo_background_uniformity": 0.18,
    "photo_exposure_clipping": 0.15,
    "photo_dynamic_range": 0.12,
    "photo_trail_indicator": 0.10,
}


def _score_scientific_metric(m: QualityMetric) -> float | None:
    if not m.applicable or m.numeric_value is None or m.severity == "not_measurable":
        return None
    v = float(m.numeric_value)
    if m.key == "background_noise":
        # Linear piecewise decay: <=0.002 -> 100, 0.005 -> 60, >=0.012 -> 10
        if v <= 0.002:
            return 95.0
        if v >= 0.012:
            return 15.0
        return 95.0 - ((v - 0.002) / 0.010) * 80.0
    if m.key == "background_uniformity":
        # gradient SNR: <=0.5 -> 95, >=3.5 -> 15
        if v <= 0.5:
            return 95.0
        if v >= 3.5:
            return 15.0
        return 95.0 - ((v - 0.5) / 3.0) * 80.0
    if m.key == "star_sharpness_fwhm":
        if v <= 3.5:
            return 95.0
        if v >= 9.0:
            return 15.0
        return 95.0 - ((v - 3.5) / 5.5) * 80.0
    if m.key == "star_elongation":
        if v <= 1.15:
            return 95.0
        if v >= 1.85:
            return 15.0
        return 95.0 - ((v - 1.15) / 0.70) * 80.0
    if m.key == "exposure_clipping":
        if v <= 0.2:
            return 95.0
        if v >= 5.0:
            return 15.0
        return 95.0 - ((v - 0.2) / 4.8) * 80.0
    if m.key == "trail_indicators":
        return 95.0 if v == 0 else (55.0 if m.severity == "needs_attention" else 25.0)
    return None


def _score_photographic_metric(m: QualityMetric) -> float | None:
    if not m.applicable or m.numeric_value is None or m.severity == "not_measurable":
        return None
    v = float(m.numeric_value)
    if m.key == "photo_noise_indicator":
        if v <= 0.006:
            return 95.0
        if v >= 0.030:
            return 15.0
        return 95.0 - ((v - 0.006) / 0.024) * 80.0
    if m.key == "photo_sharpness":
        if v >= 0.35:
            return 95.0
        if v <= 0.10:
            return 15.0
        return 15.0 + ((v - 0.10) / 0.25) * 80.0
    if m.key == "photo_background_uniformity":
        if v <= 0.03:
            return 95.0
        if v >= 0.18:
            return 15.0
        return 95.0 - ((v - 0.03) / 0.15) * 80.0
    if m.key == "photo_exposure_clipping":
        if v <= 0.5:
            return 95.0
        if v >= 8.0:
            return 15.0
        return 95.0 - ((v - 0.5) / 7.5) * 80.0
    if m.key == "photo_dynamic_range":
        if v >= 0.45:
            return 95.0
        if v <= 0.10:
            return 20.0
        return 20.0 + ((v - 0.10) / 0.35) * 75.0
    if m.key == "photo_trail_indicator":
        return 95.0 if v == 0 else (55.0 if m.severity == "needs_attention" else 25.0)
    return None


def compute_heuristic_score(
    analysis_type: AnalysisType,
    metrics: list[QualityMetric],
) -> HeuristicScoreBreakdown:
    """Compute weighted re-normalized sub-score strictly from measurable metrics."""
    weights = SCIENTIFIC_WEIGHTS if analysis_type == "scientific_fits" else PHOTOGRAPHIC_WEIGHTS
    scorer = _score_scientific_metric if analysis_type == "scientific_fits" else _score_photographic_metric

    by_key = {m.key: m for m in metrics}
    evaluated: list[str] = []
    missing: list[str] = []
    weight_sum = 0.0
    weighted_val = 0.0

    for key, w in weights.items():
        metric = by_key.get(key)
        sub_score = scorer(metric) if metric is not None else None
        if sub_score is None:
            missing.append(key)
        else:
            evaluated.append(key)
            weight_sum += w
            weighted_val += w * sub_score

    formula_text = (
        "sum(weight_i * subscore_i) / sum(weight_i) over measurable metrics only "
        "(missing/NOT_AVAILABLE metrics are excluded rather than zero-filled)."
    )

    if weight_sum < 0.40 or not evaluated:
        return HeuristicScoreBreakdown(
            applicable=False,
            score_0_to_100="NOT_AVAILABLE",
            assessment_band="not_measurable",
            formula=formula_text,
            weights=weights,
            evaluated_metric_keys=evaluated,
            missing_metric_keys=missing,
        )

    score = round(min(98.0, max(5.0, weighted_val / weight_sum)), 1)
    band: MetricSeverity = (
        "good" if score >= 75.0 else ("needs_attention" if score >= 50.0 else "poor")
    )
    return HeuristicScoreBreakdown(
        applicable=True,
        score_0_to_100=score,
        assessment_band=band,
        formula=formula_text,
        weights=weights,
        evaluated_metric_keys=evaluated,
        missing_metric_keys=missing,
    )


def build_recommendations(
    *,
    analysis_type: AnalysisType,
    image_category: str,
    metrics: list[QualityMetric],
    warnings: list[str],
    header_summary: dict[str, Any],
) -> tuple[list[QualityRecommendation], list[str]]:
    """Derive non-executing advisory recommendations strictly from measured evidence."""
    recs: list[QualityRecommendation] = []
    issues: list[str] = []
    by_key = {m.key: m for m in metrics}

    if image_category == "UNSUPPORTED_NON_ASTRONOMICAL":
        issues.append("Image classified as non-astronomical or unsupported for astrophotography processing.")
        recs.append(
            QualityRecommendation(
                id="unsupported_review",
                priority="high",
                title="Confirm Image Relevance Before Processing",
                rationale="Classification indicates bright/non-dark-sky framing or invalid input.",
                suggested_action="Verify file identity or manually override category only if genuine astronomical data.",
            )
        )
        return recs, issues

    # Background variation / gradient
    bg_m = by_key.get("background_uniformity") or by_key.get("photo_background_uniformity")
    if bg_m and bg_m.severity in ("needs_attention", "poor"):
        issues.append(f"Spatial sky background variation elevated ({bg_m.value} {bg_m.unit}).")
        recs.append(
            QualityRecommendation(
                id="background_gradient",
                priority="high" if bg_m.severity == "poor" else "medium",
                title="Apply Sky-Protected Background Extraction",
                rationale=f"Measured {bg_m.name} indicates uneven illumination or light-pollution gradient ({bg_m.value} {bg_m.unit}).",
                suggested_action="Enable Background Correction (poly2/poly3) with star/nebula exclusion masking.",
            )
        )

    # High noise
    n_m = by_key.get("background_noise") or by_key.get("photo_noise_indicator")
    if n_m and n_m.severity in ("needs_attention", "poor"):
        issues.append(f"Elevated high-frequency background noise ({n_m.value} {n_m.unit}).")
        recs.append(
            QualityRecommendation(
                id="noise_reduction",
                priority="high" if n_m.severity == "poor" else "medium",
                title="Consider Stacking or Conservative Noise Reduction",
                rationale=f"Measured high-frequency dispersion is elevated ({n_m.value} {n_m.unit}).",
                suggested_action=(
                    "Stack multiple registered sub-exposures where available, or optionally test Classical Bilateral / Tiny U-Net AI with faint-star photometric caution."
                    if analysis_type == "scientific_fits"
                    else "Prefer multi-frame stacking if raw captures exist, or inspect optional Classical Bilateral filtering."
                ),
            )
        )

    # Star elongation
    e_m = by_key.get("star_elongation")
    if e_m and e_m.severity in ("needs_attention", "poor"):
        issues.append(f"Elongated stellar profiles detected (median axis ratio {e_m.value}).")
        recs.append(
            QualityRecommendation(
                id="star_elongation_check",
                priority="high" if e_m.severity == "poor" else "medium",
                title="Inspect Tracking, Guiding, or Motion Blur",
                rationale=f"Isolated star profiles show median major/minor elongation of {e_m.value} ({e_m.sample_count} stars).",
                suggested_action="Check mount polar alignment, autoguiding errors, or shutter speed; standard denoising cannot circularize optical trailing.",
            )
        )

    # Sharpness / FWHM blur
    s_m = by_key.get("star_sharpness_fwhm") or by_key.get("photo_sharpness")
    if s_m and s_m.severity in ("needs_attention", "poor"):
        issues.append(f"Soft focus or optical blur indicated ({s_m.name}: {s_m.value} {s_m.unit}).")
        recs.append(
            QualityRecommendation(
                id="blur_warning",
                priority="high" if s_m.severity == "poor" else "medium",
                title="Focus / Seeing Softness Caution",
                rationale=f"{s_m.name} measured {s_m.value} {s_m.unit}.",
                suggested_action="Note that mathematical sharpening cannot reliably reconstruct missing true detail without risking halos or synthetic structure.",
            )
        )

    # Exposure & clipping
    c_m = by_key.get("exposure_clipping") or by_key.get("photo_exposure_clipping")
    if c_m and c_m.severity in ("needs_attention", "poor"):
        issues.append(f"Pixel saturation / highlight clipping detected ({c_m.value}%).")
        recs.append(
            QualityRecommendation(
                id="clipping_warning",
                priority="high" if c_m.severity == "poor" else "medium",
                title="Highlight Clipping Cannot Be Recovered",
                rationale=f"{c_m.value}% of pixels hit near-saturation ceiling.",
                suggested_action="Saturated star cores and highlight data are permanently truncated; reduce exposure/gain on future captures.",
            )
        )

    # Trail indicators
    t_m = by_key.get("trail_indicators") or by_key.get("photo_trail_indicator")
    if t_m and t_m.applicable and isinstance(t_m.numeric_value, (int, float)) and t_m.numeric_value >= 1:
        issues.append(f"Detected {int(t_m.numeric_value)} linear satellite/aircraft trail candidate(s).")
        recs.append(
            QualityRecommendation(
                id="trail_inspection",
                priority="high" if t_m.severity == "poor" else "medium",
                title="Inspect With Trail Detection & Harmonic Repair",
                rationale=t_m.interpretation,
                suggested_action="Enable Trail Detection & Removal to mask linear streaks cleanly while preserving unmasked pixels.",
            )
        )

    # Uncalibrated FITS reminder (if scientific light frame)
    if analysis_type == "scientific_fits":
        imagetyp = str(header_summary.get("imagetyp") or "").upper()
        if "BIAS" not in imagetyp and "DARK" not in imagetyp and "FLAT" not in imagetyp:
            recs.append(
                QualityRecommendation(
                    id="fits_calibration_note",
                    priority="info",
                    title="Supply Compatible Calibration Masters If Available",
                    rationale="Raw telescope light frames retain bias pedestal, optical vignetting, and isolated hot pixels.",
                    suggested_action="Attach matched Bias/Dark/Flat FITS masters when running the scientific pipeline.",
                )
            )

    if not recs:
        recs.append(
            QualityRecommendation(
                id="frame_baseline_clean",
                priority="info",
                title="Baseline Quality Indicators Within Normal Range",
                rationale="Measured background noise, uniformity, sharpness, and clipping metrics are nominal.",
                suggested_action="Proceed to standard background extraction and keep optional denoising disabled (Off) for photometric preservation.",
            )
        )

    return recs, issues
