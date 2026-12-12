"""Path B: Photographic image quality analysis (TIFF/JPEG/PNG) distinct from scientific FITS photometry."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from app.config import settings
from app.ingestion.photographic import load_photographic_image
from app.processing.background import build_star_and_nebula_mask
from app.processing.stars import estimate_background_noise
from app.processing.trails import detect_and_mask_trails
from app.quality.models import ConfidenceLevel, MetricSeverity, QualityMetric
from app.quality.scientific import _measure_isolated_stars_fwhm_and_elongation


def _luminance_from_normalized(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        return arr.astype(np.float32, copy=False)
    if arr.ndim == 3 and arr.shape[2] >= 3:
        return (
            0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        ).astype(np.float32)
    return arr[..., 0].astype(np.float32, copy=False)


def _measure_edge_sharpness(lum: np.ndarray) -> tuple[float, int]:
    """Compute local-contrast-normalized focus sharpness using spatial Laplacian + Sobel peak ratios."""
    if lum.shape[0] < 16 or lum.shape[1] < 16:
        return 0.0, 0
    # Sobel/Laplacian energy normalized by signal excess above local background floor
    lap = np.abs(ndimage.laplace(lum))
    gx = ndimage.sobel(lum, axis=1) / 8.0
    gy = ndimage.sobel(lum, axis=0) / 8.0
    grad = np.hypot(gx, gy)

    bg_floor = float(np.percentile(lum, 25.0))
    excess = np.maximum(lum - bg_floor, 0.0)
    peak_amp = max(float(np.percentile(excess, 99.8)), 0.05)

    # Focus energy over pixels showing meaningful structure (> 15% of active excess amplitude)
    active = excess >= max(0.15 * peak_amp, 0.025)
    n_active = int(np.count_nonzero(active))
    if n_active >= 16:
        top_grad = float(np.percentile(grad[active], 95.0))
        top_lap = float(np.percentile(lap[active], 95.0))
        sharp_score = (1.6 * top_grad + 0.55 * top_lap) / peak_amp
    else:
        p995 = float(np.percentile(excess, 99.5))
        sharp_score = (1.6 * float(np.percentile(grad, 99.5)) + 0.55 * float(np.percentile(lap, 99.5))) / max(p995, 0.08)

    return round(min(max(sharp_score, 0.0), 2.5), 4), int(lum.size)


def analyze_photographic_image(
    path: Path,
    header_summary: dict[str, Any],
    image_category: str,
) -> tuple[list[QualityMetric], list[str], list[str], str]:
    """Analyze photographic JPEG/PNG/TIFF quality without applying FITS calibration assumptions."""
    metrics: list[QualityMetric] = []
    warnings: list[str] = []
    limitations: list[str] = [
        "Photographic JPEG/PNG/TIFF analysis reflects tone-mapped display luminance, not linear scientific sensor ADU counts or electrons.",
        "In-camera JPEG compression, sharpening, and noise reduction can mask sensor noise or alter faint point sources.",
    ]

    fmt = str(header_summary.get("detected_format") or "JPEG").upper()
    if fmt not in ("TIFF", "JPEG", "PNG"):
        fmt = "JPEG"
    ext = str(header_summary.get("extension") or path.suffix.lower() or ".jpg")

    norm = load_photographic_image(
        path,
        expected_format=fmt,  # type: ignore[arg-type]
        extension=ext,
        max_pixels=settings.max_image_pixels,
    )

    arr = norm.data
    full_h, full_w = int(norm.height), int(norm.width)

    # Bound working array size for memory and responsive analysis
    max_dim = max(full_h, full_w)
    stride = 1 if max_dim <= 1536 else max(2, int(math.ceil(max_dim / 1536.0)))
    sub_arr = arr[::stride, ::stride] if stride > 1 else arr
    if stride > 1:
        limitations.append(
            f"Memory-bounded strided analysis (stride={stride}, working resolution {sub_arr.shape[1]}x{sub_arr.shape[0]})."
        )

    lum = np.clip(_luminance_from_normalized(sub_arr), 0.0, 1.0)
    if not np.all(np.isfinite(lum)):
        raise ValueError("Photographic luminance array contains non-finite values.")

    if norm.bit_depth == 8:
        limitations.append("8-bit source quantization (0-255 levels) limits subtle dark-sky gradient precision.")

    # Decide if frame has predominantly dark sky vs full-frame bright target (Moon/daylight)
    frame_median = float(np.median(lum))
    source_mask = build_star_and_nebula_mask(lum, star_snr=3.5, dilate_px=4)
    sky_fraction = float(np.mean(~source_mask))
    is_non_dark_target = image_category in ("MOON_PLANETARY", "UNSUPPORTED_NON_ASTRONOMICAL") or frame_median > 0.35

    # 1. Noise Indicator (high-frequency sky/flat dispersion outside edges)
    sky_pixels = lum[~source_mask]
    if sky_pixels.size >= 256 and sky_fraction >= 0.15 and not is_non_dark_target:
        bg_med, bg_mad, bg_hf = estimate_background_noise(np.where(~source_mask, lum, float(np.median(sky_pixels))))
        noise_val = round(bg_hf, 6)
        noise_conf: ConfidenceLevel = "medium" if norm.bit_depth > 8 else "low"
        noise_method = "High-frequency Laplacian MAD over non-source dark sky pixels (not equivalent to scientific FITS noise)."
    else:
        # Smooth-patch fallback via local 5x5 std minimum quantile for bright/full-frame photographic scenes
        local_mean = ndimage.uniform_filter(lum, size=5, mode="mirror")
        local_sq = ndimage.uniform_filter(lum * lum, size=5, mode="mirror")
        local_std = np.sqrt(np.maximum(local_sq - local_mean * local_mean, 0.0))
        grad_mag = np.hypot(ndimage.sobel(lum, axis=1), ndimage.sobel(lum, axis=0))
        flat_mask = grad_mag <= np.percentile(grad_mag, 35.0)
        flat_vals = local_std[flat_mask] if np.count_nonzero(flat_mask) >= 64 else local_std.ravel()
        noise_val = round(float(np.median(flat_vals)), 6)
        noise_conf = "low"
        noise_method = "Smooth-region 5x5 local dispersion quantile (approximate photographic noise indicator only)."

    n_sev: MetricSeverity = (
        "good" if noise_val <= 0.008 else ("needs_attention" if noise_val <= 0.020 else "poor")
    )
    metrics.append(
        QualityMetric(
            key="photo_noise_indicator",
            name="Photographic Noise Indicator",
            applicable=True,
            value=noise_val,
            numeric_value=noise_val,
            unit="norm. luminance dispersion",
            severity=n_sev,
            thresholds="<=0.008 good | 0.008-0.020 attention | >0.020 poor",
            method=noise_method,
            sample_count=int(sky_pixels.size if sky_pixels.size >= 256 else lum.size),
            confidence=noise_conf,
            interpretation=f"High-frequency photographic luminance dispersion={noise_val:.5f} (JPEG/NR may alter true sensor grain).",
        )
    )

    # 2. Sharpness & Blur
    sharp_score, sharp_n = _measure_edge_sharpness(lum)
    fwhm_note = ""
    if not is_non_dark_target:
        fwhms, _, cand_count, iso_count = _measure_isolated_stars_fwhm_and_elongation(
            lum,
            res_scale=float(stride),
            sat_level=0.96,
            snr_thresh=6.0,
        )
        if len(fwhms) >= 3:
            fwhm_note = f" (isolated point FWHM median {float(np.median(fwhms)):.2f} px across {len(fwhms)} points)."
    else:
        cand_count, iso_count = 0, 0

    s_sev: MetricSeverity = (
        "good" if sharp_score >= 0.30 else ("needs_attention" if sharp_score >= 0.16 else "poor")
    )
    metrics.append(
        QualityMetric(
            key="photo_sharpness",
            name="Sharpness & Focus Indicator",
            applicable=True,
            value=sharp_score,
            numeric_value=sharp_score,
            unit="edge-contrast index",
            severity=s_sev,
            thresholds=">=0.30 good | 0.16-0.30 attention | <0.16 poor",
            method="Contrast-normalized 99th-percentile Laplacian + Sobel gradient sharpness index.",
            sample_count=sharp_n,
            confidence="medium",
            interpretation=(
                f"Focus sharpness index={sharp_score:.3f}{fwhm_note}"
                if sharp_score >= 0.16
                else f"Low edge-contrast sharpness={sharp_score:.3f} indicates soft focus, optical diffraction, or motion blur{fwhm_note}"
            ),
        )
    )

    # 3. Illumination & Background Uniformity
    if image_category == "UNSUPPORTED_NON_ASTRONOMICAL" or (sky_fraction < 0.20 and frame_median > 0.30):
        metrics.append(
            QualityMetric(
                key="photo_background_uniformity",
                name="Illumination / Sky Uniformity",
                applicable=False,
                value="NOT_AVAILABLE",
                numeric_value=None,
                unit="NOT_AVAILABLE",
                severity="not_measurable",
                thresholds="<=0.035 good | 0.035-0.110 attention | >0.110 poor",
                method="8x8 tile sky-background span requires >=20% dark-sky background.",
                confidence="unavailable",
                interpretation="Insufficient unobstructed dark sky (<20%) to separate sky gradient from foreground/planetary subject.",
            )
        )
    else:
        gh, gw = lum.shape
        bh, bw = max(gh // 8, 4), max(gw // 8, 4)
        tile_meds: list[float] = []
        for ty in range(8):
            y0, y1 = ty * bh, (gh if ty == 7 else (ty + 1) * bh)
            for tx in range(8):
                x0, x1 = tx * bw, (gw if tx == 7 else (tx + 1) * bw)
                t_sky = lum[y0:y1, x0:x1][~source_mask[y0:y1, x0:x1]]
                if t_sky.size >= 16:
                    tile_meds.append(float(np.median(t_sky)))
        if len(tile_meds) >= 12:
            t_arr = np.asarray(tile_meds, dtype=np.float64)
            grad_span = round(float(np.percentile(t_arr, 95.0) - np.percentile(t_arr, 5.0)), 4)
            u_sev: MetricSeverity = (
                "good" if grad_span <= 0.035 else ("needs_attention" if grad_span <= 0.11 else "poor")
            )
            metrics.append(
                QualityMetric(
                    key="photo_background_uniformity",
                    name="Illumination / Sky Uniformity",
                    applicable=True,
                    value=grad_span,
                    numeric_value=grad_span,
                    unit="norm. P5-P95 tile span",
                    severity=u_sev,
                    thresholds="<=0.035 good | 0.035-0.110 attention | >0.110 poor",
                    method="P5-to-P95 spatial background variation across valid dark-sky tiles.",
                    sample_count=len(tile_meds),
                    confidence="medium",
                    interpretation=f"Spatial background variation span={grad_span:.4f} across {len(tile_meds)}/64 sky tiles.",
                )
            )
        else:
            metrics.append(
                QualityMetric(
                    key="photo_background_uniformity",
                    name="Illumination / Sky Uniformity",
                    applicable=False,
                    value="NOT_AVAILABLE",
                    numeric_value=None,
                    unit="NOT_AVAILABLE",
                    severity="not_measurable",
                    thresholds="<=0.035 good | 0.035-0.110 attention | >0.110 poor",
                    method="8x8 tile sky-background span.",
                    confidence="unavailable",
                    interpretation="Fewer than 12 unobstructed dark-sky tiles available for uniformity modeling.",
                )
            )

    # 4. Exposure & Clipping
    if sub_arr.ndim == 3 and sub_arr.shape[2] >= 3:
        chan_max = np.max(sub_arr[..., :3], axis=2)
    else:
        chan_max = lum
    highlight_clip_pct = round(100.0 * float(np.mean(chan_max >= 0.99)), 3)
    shadow_crush_pct = round(100.0 * float(np.mean(lum <= 0.005)), 3)
    c_sev: MetricSeverity = (
        "good" if highlight_clip_pct <= 0.5 else ("needs_attention" if highlight_clip_pct <= 3.0 else "poor")
    )
    if highlight_clip_pct > 3.0:
        warnings.append(f"Highlight clipping affects {highlight_clip_pct:.2f}% of pixels; saturated highlights cannot be recovered.")
    metrics.append(
        QualityMetric(
            key="photo_exposure_clipping",
            name="Exposure & Highlight Clipping",
            applicable=True,
            value=highlight_clip_pct,
            numeric_value=highlight_clip_pct,
            unit="%",
            severity=c_sev,
            thresholds="<=0.5% clipped good | 0.5-3.0% attention | >3.0% poor",
            method="Channel-maximum highlight saturation fraction (>=0.99 normalized ceiling).",
            sample_count=int(lum.size),
            confidence="high",
            interpretation=f"Highlight clipping (>=0.99)={highlight_clip_pct:.3f}%, deep-shadow <=0.005={shadow_crush_pct:.2f}%.",
        )
    )

    # 5. Contrast & Dynamic Range
    p05, p995 = np.percentile(lum, [5.0, 99.5])
    dr_span = round(float(max(0.0, p995 - p05)), 4)
    dr_sev: MetricSeverity = (
        "good" if dr_span >= 0.40 else ("needs_attention" if dr_span >= 0.18 else "poor")
    )
    metrics.append(
        QualityMetric(
            key="photo_dynamic_range",
            name="Contrast & Dynamic Range",
            applicable=True,
            value=dr_span,
            numeric_value=dr_span,
            unit="norm. P5-P99.5 span",
            severity=dr_sev,
            thresholds=">=0.40 good | 0.18-0.40 attention | <0.18 poor",
            method="Luminance P99.5 minus P5 tonal spread in normalized [0, 1] space.",
            sample_count=int(lum.size),
            confidence="high",
            interpretation=f"Usable normalized contrast span={dr_span:.3f} (P5={p05:.3f}, P99.5={p995:.3f}).",
        )
    )

    # 6. Star-like Structure Visibility (guarded against bright planetary/daylight scenes)
    if is_non_dark_target:
        metrics.append(
            QualityMetric(
                key="photo_star_visibility",
                name="Star-Like Structure Visibility",
                applicable=False,
                value="NOT_AVAILABLE",
                numeric_value=None,
                unit="NOT_AVAILABLE",
                severity="not_measurable",
                method="Compact point-source detection on dark-sky astronomical frames only.",
                confidence="unavailable",
                interpretation=(
                    "Disabled on lunar/planetary or non-astronomical bright framing to avoid misclassifying surface craters or highlights as stars."
                ),
            )
        )
    else:
        vis_sev: MetricSeverity = (
            "good" if cand_count >= 12 else ("needs_attention" if cand_count >= 3 else "poor")
        )
        metrics.append(
            QualityMetric(
                key="photo_star_visibility",
                name="Star-Like Structure Visibility",
                applicable=True,
                value=cand_count,
                numeric_value=float(cand_count),
                unit="candidates",
                severity=vis_sev,
                thresholds=">=12 candidates good | 3-11 attention | <3 poor",
                method="6-sigma compact point peak count on photographic luminance (JPEG artifacts/hot pixels possible).",
                sample_count=cand_count,
                confidence="low" if norm.bit_depth == 8 else "medium",
                interpretation=f"{cand_count} compact star-like point(s) detected ({iso_count} isolated). Tone curves and JPEG sharpening affect point profiles.",
            )
        )

    # 7. Trail-like Structure Indicators
    diag_px = math.hypot(sub_arr.shape[0], sub_arr.shape[1])
    if is_non_dark_target or diag_px < 250.0:
        metrics.append(
            QualityMetric(
                key="photo_trail_indicator",
                name="Trail-Like Linear Streak Indicator",
                applicable=False,
                value="NOT_AVAILABLE",
                numeric_value=None,
                unit="NOT_AVAILABLE",
                severity="not_measurable",
                method="Conservative linear streak screening requires dark-sky frame with >=250 px diagonal.",
                confidence="unavailable",
                interpretation="Not evaluated on bright lunar/planetary targets or compact thumbnails <250 px diagonal.",
            )
        )
    else:
        tr = detect_and_mask_trails(lum.astype(np.float32), is_bayer=False)
        t_cnt = int(tr.trail_count)
        t_conf = float(tr.max_confidence)
        t_sev: MetricSeverity = (
            "good" if t_cnt == 0 else ("needs_attention" if t_conf < 0.75 else "poor")
        )
        metrics.append(
            QualityMetric(
                key="photo_trail_indicator",
                name="Trail-Like Linear Streak Indicator",
                applicable=True,
                value=t_cnt,
                numeric_value=float(t_cnt),
                unit="streaks",
                severity=t_sev,
                thresholds="0 streaks good | >=1 low-conf attention | >=1 high-conf poor",
                method="Conservative multi-scale linear ridge indicator on photographic luminance.",
                sample_count=t_cnt,
                confidence="medium" if t_cnt == 0 or t_conf >= 0.75 else "low",
                interpretation=(
                    "No prominent linear trail-like streaks detected."
                    if t_cnt == 0
                    else f"{t_cnt} linear trail-like streak candidate(s) indicated (confidence={t_conf:.2f})."
                ),
            )
        )

    overall_conf = "medium" if norm.bit_depth > 8 and not is_non_dark_target else "low"
    return metrics, warnings, limitations, overall_conf
