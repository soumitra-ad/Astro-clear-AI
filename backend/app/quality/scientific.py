"""Path A: Scientific FITS quality analysis reusing Level 3-4 validated primitives."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy import ndimage

from app.processing.background import build_star_and_nebula_mask
from app.processing.bayer import split_rggb_bayer
from app.processing.stars import estimate_background_noise
from app.processing.trails import detect_and_mask_trails
from app.quality.models import ConfidenceLevel, MetricSeverity, QualityMetric


def _measure_isolated_stars_fwhm_and_elongation(
    plane: np.ndarray,
    *,
    res_scale: float,
    sat_level: float,
    snr_thresh: float = 6.0,
) -> tuple[list[float], list[float], int, int]:
    """Measure isolated unsaturated star FWHM & axis elongation excluding edge/blended sources."""
    bg_med, bg_mad, bg_hf = estimate_background_noise(plane)
    noise_ref = max(bg_hf, 1e-6)
    thresh = bg_med + snr_thresh * noise_ref

    local_bg = ndimage.uniform_filter(plane, size=31, mode="mirror")
    excess = plane - np.minimum(local_bg, bg_med + 2.0 * bg_mad)
    mask = (plane > thresh) & (excess > snr_thresh * noise_ref)

    labeled, n_comp = ndimage.label(mask)
    if n_comp == 0:
        return [], [], 0, 0

    h, w = plane.shape
    margin = 4
    fwhms: list[float] = []
    elongations: list[float] = []
    candidate_count = 0

    slices = ndimage.find_objects(labeled)
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        y0, y1 = slc[0].start, slc[0].stop
        x0, x1 = slc[1].start, slc[1].stop
        sub_lbl = labeled[slc] == idx
        area = int(np.count_nonzero(sub_lbl))
        if area < 3 or area > 400:
            continue
        candidate_count += 1

        # Exclude edge-touching stars
        if y0 < margin or x0 < margin or y1 > (h - margin) or x1 > (w - margin):
            continue

        patch = plane[slc]
        # Exclude saturated or near-saturated profiles
        if float(np.max(patch[sub_lbl])) >= sat_level:
            continue

        # Local sky annulus exclusion check for isolated non-blended profiles
        py0, py1 = max(0, y0 - 4), min(h, y1 + 4)
        px0, px1 = max(0, x0 - 4), min(w, x1 + 4)
        ann_lbl = labeled[py0:py1, px0:px1]
        # Reject blended components where another distinct source sits inside immediate 4-px halo
        other_sources = (ann_lbl != 0) & (ann_lbl != idx)
        if np.any(other_sources):
            continue

        ann_vals = plane[py0:py1, px0:px1][ann_lbl == 0]
        local_sky = float(np.median(ann_vals)) if ann_vals.size >= 8 else bg_med

        sub_vals = np.maximum(patch - local_sky, 0.0) * sub_lbl
        flux = float(np.sum(sub_vals))
        if flux <= 0.0:
            continue

        yy, xx = np.indices(sub_vals.shape, dtype=np.float64)
        cy = float(np.sum(yy * sub_vals) / flux)
        cx = float(np.sum(xx * sub_vals) / flux)
        dy = (yy - cy) * res_scale
        dx = (xx - cx) * res_scale

        m_yy = float(np.sum((dy**2) * sub_vals) / flux)
        m_xx = float(np.sum((dx**2) * sub_vals) / flux)
        m_xy = float(np.sum((dx * dy) * sub_vals) / flux)

        sigma_r = math.sqrt(max(0.25, 0.5 * (m_xx + m_yy)))
        fwhm = 2.3548 * sigma_r
        fwhms.append(fwhm)

        # Eigenvalues of 2x2 second-moment tensor -> axis ratio >= 1.0
        trace = m_xx + m_yy
        det_term = math.sqrt(max(0.0, (m_xx - m_yy) ** 2 + 4.0 * (m_xy**2)))
        lam1 = 0.5 * (trace + det_term)
        lam2 = 0.5 * (trace - det_term)
        if lam2 > 0.08 and area >= 4:
            elong = math.sqrt(max(1.0, lam1 / lam2))
            elongations.append(min(elong, 10.0))

    return fwhms, elongations, candidate_count, len(fwhms)


def _open_fits_bounded(path: Path) -> tuple[np.ndarray, fits.Header, int]:
    """Open primary FITS HDU using memmap when safe, falling back to memmap=False on BZERO/BSCALE."""
    try:
        with fits.open(path, memmap=True) as hdul:
            if len(hdul) == 0 or hdul[0].data is None:
                raise ValueError("FITS primary HDU contains no pixel data.")
            hdr = hdul[0].header.copy()
            raw = np.asarray(hdul[0].data)
            bitpix = int(hdr.get("BITPIX", 0))
            return raw, hdr, bitpix
    except ValueError:
        with fits.open(path, memmap=False) as hdul:
            if len(hdul) == 0 or hdul[0].data is None:
                raise ValueError("FITS primary HDU contains no pixel data.")
            hdr = hdul[0].header.copy()
            raw = np.asarray(hdul[0].data)
            bitpix = int(hdr.get("BITPIX", 0))
            return raw, hdr, bitpix


def analyze_scientific_fits(
    path: Path,
    header_summary: dict[str, Any],
) -> tuple[list[QualityMetric], list[str], list[str], str]:
    """Analyze linear scientific FITS data without altering or duplicating Level 4 processing."""
    metrics: list[QualityMetric] = []
    warnings: list[str] = []
    limitations: list[str] = [
        "Quality metrics describe single-frame pixel statistics and isolated source profiles, not calibrated astrophysical photometry.",
    ]

    bayerpat = str(header_summary.get("bayerpat") or "").strip() or "RGGB"
    has_bayer = bool(header_summary.get("bayerpat"))
    imagetyp = str(header_summary.get("imagetyp") or "").upper()
    is_cal_master = any(k in imagetyp for k in ("BIAS", "DARK", "FLAT"))

    raw, _hdr, bitpix = _open_fits_bounded(path)
    raw_slice = raw[0] if raw.ndim == 3 else raw
    full_h, full_w = int(raw_slice.shape[0]), int(raw_slice.shape[1])

    # Keep Bayer mosaic intact on <=4096px frames; stride 2 only if huge
    stride = 1 if max(full_h, full_w) <= 4096 else 2
    if stride > 1:
        limitations.append(f"Dimensions >4096 px analyzed at {stride}x stride to keep RAM bounded.")
    sub = np.asarray(raw_slice[::stride, ::stride], dtype=np.float32)

    if np.issubdtype(raw.dtype, np.integer) and bitpix == 16:
        sub = sub / 65536.0
    elif np.issubdtype(raw.dtype, np.integer) and bitpix == 8:
        sub = sub / 256.0

    # Release raw mmap/unscaled view promptly after strided float32 slice is materialized
    del raw, raw_slice

    # Handle unnormalized arbitrary float FITS range safely
    p99_raw = float(np.percentile(sub, 99.5))
    if bitpix < 0 and p99_raw > 2.0:
        sat_level = max(p99_raw * 1.05, 65000.0)
        warnings.append("Floating-point FITS exceeds [0, 1] unit normalization; clipping threshold scaled conservatively.")
    else:
        sat_level = 0.995

    neg_frac_pct = round(float(np.mean(sub < 0.0) * 100.0), 4)
    sat_frac_pct = round(float(np.mean(sub >= sat_level) * 100.0), 4)
    near_sat_pct = round(float(np.mean(sub >= 0.90 * sat_level) * 100.0), 4)

    if has_bayer and stride == 1 and sub.shape[0] >= 8 and sub.shape[1] >= 8:
        planes = split_rggb_bayer(sub, bayerpat=bayerpat)
        plane = (0.5 * (planes["G1"] + planes["G2"])).astype(np.float32)
        res_scale = 2.0
    else:
        plane = sub
        res_scale = float(stride)

    # 1. Background noise separated cleanly from stars & nebulae
    source_mask = build_star_and_nebula_mask(plane)
    sky_mask = ~source_mask
    sky_vals = plane[sky_mask]
    sky_fraction = float(sky_vals.size) / float(plane.size)

    _, _, hf_full = estimate_background_noise(plane)
    if sky_fraction >= 0.08 and sky_vals.size >= 256:
        sky_med = float(np.median(sky_vals))
        sky_mad = float(np.median(np.abs(sky_vals - sky_med))) * 1.4826
        # Compute HF Laplacian noise masking source neighbors so extended nebula never inflates sigma_HF
        valid_c = sky_mask[1:-1, 1:-1] & sky_mask[:-2, 1:-1] & sky_mask[2:, 1:-1] & sky_mask[1:-1, :-2] & sky_mask[1:-1, 2:]
        if np.count_nonzero(valid_c) >= 200:
            lap = (
                4.0 * plane[1:-1, 1:-1]
                - plane[:-2, 1:-1]
                - plane[2:, 1:-1]
                - plane[1:-1, :-2]
                - plane[1:-1, 2:]
            ) / math.sqrt(20.0)
            lap_sky = lap[valid_c]
            lap_med = float(np.median(lap_sky))
            bg_hf = float(np.median(np.abs(lap_sky - lap_med))) * 1.4826
        else:
            bg_hf = hf_full

        noise_sev: MetricSeverity = (
            "good" if bg_hf < 0.0025 else ("needs_attention" if bg_hf <= 0.0075 else "poor")
        )
        metrics.append(
            QualityMetric(
                key="background_noise",
                name="Sky Background Noise",
                applicable=True,
                value=round(bg_hf, 6),
                numeric_value=round(bg_hf, 6),
                unit="normalized_ADU_sigma",
                severity=noise_sev,
                thresholds="<0.0025 good | 0.0025-0.0075 attention | >0.0075 poor",
                method="5-tap normalized Laplacian MAD restricted strictly to unmasked sky pixels (~source_mask).",
                sample_count=int(sky_vals.size),
                confidence="high" if sky_fraction >= 0.35 else "medium",
                interpretation=f"Sky HF sigma={bg_hf:.6f}, sky MAD={sky_mad:.6f} across {sky_fraction * 100:.1f}% unmasked sky pixels.",
            )
        )
    else:
        bg_hf = hf_full
        sky_mad = 0.0
        warnings.append("Less than 8% unmasked background sky pixels; background noise could not be reliably separated from bright structure.")
        metrics.append(
            QualityMetric(
                key="background_noise",
                name="Sky Background Noise",
                applicable=False,
                value="NOT_AVAILABLE",
                numeric_value=None,
                unit="NOT_AVAILABLE",
                severity="not_measurable",
                thresholds="<0.0025 good | 0.0025-0.0075 attention | >0.0075 poor",
                method="Source-masked Laplacian MAD on unmasked sky pixels.",
                sample_count=int(sky_vals.size),
                confidence="unavailable",
                interpretation="Insufficient unmasked sky area (<8%) to separate background from extended structure.",
            )
        )

    # 2. Background spatial uniformity across 8x8 tiles excluding stars/nebulae
    gh, gw = 8, 8
    th, tw = max(plane.shape[0] // gh, 1), max(plane.shape[1] // gw, 1)
    tile_meds: list[float] = []
    for gy in range(gh):
        y0, y1 = gy * th, (plane.shape[0] if gy == gh - 1 else (gy + 1) * th)
        for gx in range(gw):
            x0, x1 = gx * tw, (plane.shape[1] if gx == gw - 1 else (gx + 1) * tw)
            t_sky = plane[y0:y1, x0:x1][sky_mask[y0:y1, x0:x1]]
            if t_sky.size >= 0.25 * (y1 - y0) * (x1 - x0) and t_sky.size >= 16:
                tile_meds.append(float(np.median(t_sky)))

    if len(tile_meds) >= 8 and sky_mad > 1e-8:
        grad_ptp = float(np.percentile(tile_meds, 95) - np.percentile(tile_meds, 5))
        grad_snr = grad_ptp / max(sky_mad, 1e-6)
        unif_sev: MetricSeverity = (
            "good" if grad_snr < 0.75 else ("needs_attention" if grad_snr <= 2.0 else "poor")
        )
        metrics.append(
            QualityMetric(
                key="background_uniformity",
                name="Background Uniformity (Gradient SNR)",
                applicable=True,
                value=round(grad_snr, 3),
                numeric_value=round(grad_snr, 3),
                unit="SNR",
                severity=unif_sev,
                thresholds="<0.75 good | 0.75-2.0 attention | >2.0 poor",
                method="8x8 tile sky-median spread (P95 - P05) divided by unmasked sky MAD across source-free tiles.",
                sample_count=len(tile_meds),
                confidence="high" if len(tile_meds) >= 24 else "medium",
                interpretation=f"Spatial background span={grad_ptp:.5f} across {len(tile_meds)}/64 unmasked sky tiles (SNR={grad_snr:.2f}).",
            )
        )
    else:
        metrics.append(
            QualityMetric(
                key="background_uniformity",
                name="Background Uniformity (Gradient SNR)",
                applicable=False,
                value="NOT_AVAILABLE",
                numeric_value=None,
                unit="NOT_AVAILABLE",
                severity="not_measurable",
                thresholds="<0.75 good | 0.75-2.0 attention | >2.0 poor",
                method="8x8 tile sky-median spread / unmasked sky MAD.",
                sample_count=len(tile_meds),
                confidence="unavailable",
                interpretation="Fewer than 8 source-free background tiles available.",
            )
        )

    # 3 & 4. Star Sharpness (FWHM) & Elongation (not applicable on calibration bias/dark/flat masters)
    if is_cal_master:
        for k, nm in (("star_sharpness_fwhm", "Star Sharpness (FWHM)"), ("star_elongation", "Star Elongation (Axis Ratio)")):
            metrics.append(
                QualityMetric(
                    key=k,
                    name=nm,
                    applicable=False,
                    value="NOT_AVAILABLE",
                    numeric_value=None,
                    unit="NOT_AVAILABLE",
                    severity="not_measurable",
                    method="Not applicable to calibration masters (Bias/Dark/Flat).",
                    confidence="unavailable",
                    interpretation=f"IMAGETYP='{imagetyp}' represents a calibration frame rather than a stellar exposure.",
                )
            )
        cand_count = 0
        iso_count = 0
    else:
        fwhms, elongations, cand_count, iso_count = _measure_isolated_stars_fwhm_and_elongation(
            plane,
            res_scale=res_scale,
            sat_level=sat_level,
        )
        if len(fwhms) >= 3:
            med_fwhm = round(float(np.median(fwhms)), 3)
            iqr_lo = round(float(np.percentile(fwhms, 25)), 2)
            iqr_hi = round(float(np.percentile(fwhms, 75)), 2)
            fwhm_sev: MetricSeverity = (
                "good" if med_fwhm <= 4.5 else ("needs_attention" if med_fwhm <= 7.0 else "poor")
            )
            fwhm_conf: ConfidenceLevel = "high" if len(fwhms) >= 15 else ("medium" if len(fwhms) >= 6 else "low")
            metrics.append(
                QualityMetric(
                    key="star_sharpness_fwhm",
                    name="Star Sharpness (FWHM)",
                    applicable=True,
                    value=med_fwhm,
                    numeric_value=med_fwhm,
                    unit="px",
                    severity=fwhm_sev,
                    thresholds="<=4.5 px good | 4.5-7.0 px attention | >7.0 px poor",
                    method="2.3548 * second-moment radial sigma on isolated, unsaturated, non-edge stellar profiles.",
                    sample_count=len(fwhms),
                    confidence=fwhm_conf,
                    interpretation=f"Median FWHM={med_fwhm:.2f} px (IQR {iqr_lo}-{iqr_hi} px) over {len(fwhms)} isolated stars.",
                )
            )
        else:
            warnings.append("Too few isolated unsaturated non-edge stars (<3) to measure reliable FWHM.")
            metrics.append(
                QualityMetric(
                    key="star_sharpness_fwhm",
                    name="Star Sharpness (FWHM)",
                    applicable=False,
                    value="NOT_AVAILABLE",
                    numeric_value=None,
                    unit="NOT_AVAILABLE",
                    severity="not_measurable",
                    thresholds="<=4.5 px good | 4.5-7.0 px attention | >7.0 px poor",
                    method="Second-moment FWHM on >=3 isolated unsaturated stars.",
                    sample_count=len(fwhms),
                    confidence="unavailable",
                    interpretation=f"Only {len(fwhms)} isolated unsaturated star(s) detected; insufficient sample for reliable FWHM.",
                )
            )

        if len(elongations) >= 5:
            med_elong = round(float(np.median(elongations)), 3)
            el_sev: MetricSeverity = (
                "good" if med_elong <= 1.25 else ("needs_attention" if med_elong <= 1.55 else "poor")
            )
            el_conf: ConfidenceLevel = "high" if len(elongations) >= 15 else ("medium" if len(elongations) >= 8 else "low")
            metrics.append(
                QualityMetric(
                    key="star_elongation",
                    name="Star Elongation (Axis Ratio)",
                    applicable=True,
                    value=med_elong,
                    numeric_value=med_elong,
                    unit="ratio",
                    severity=el_sev,
                    thresholds="<=1.25 good | 1.25-1.55 attention | >1.55 poor",
                    method="sqrt(lambda1 / lambda2) of 2x2 second-moment flux covariance on isolated >=4 px star cores (min 5 stars).",
                    sample_count=len(elongations),
                    confidence=el_conf,
                    interpretation=f"Median axis ratio={med_elong:.2f} across {len(elongations)} stars (1.0 = circular).",
                )
            )
        else:
            metrics.append(
                QualityMetric(
                    key="star_elongation",
                    name="Star Elongation (Axis Ratio)",
                    applicable=False,
                    value="NOT_AVAILABLE",
                    numeric_value=None,
                    unit="NOT_AVAILABLE",
                    severity="not_measurable",
                    thresholds="<=1.25 good | 1.25-1.55 attention | >1.55 poor",
                    method="Covariance eigenvalue ratio on >=5 isolated star cores.",
                    sample_count=len(elongations),
                    confidence="unavailable",
                    interpretation=f"Sample count ({len(elongations)} < 5) too small to interpret star tracking elongation reliably.",
                )
            )

    # 5. Exposure & Clipping (preserving negative floats)
    clip_sev: MetricSeverity = (
        "good" if sat_frac_pct < 0.5 else ("needs_attention" if sat_frac_pct <= 2.5 else "poor")
    )
    metrics.append(
        QualityMetric(
            key="exposure_clipping",
            name="Exposure Clipping & Negatives",
            applicable=True,
            value=sat_frac_pct,
            numeric_value=sat_frac_pct,
            unit="%",
            severity=clip_sev,
            thresholds="<0.5% saturated good | 0.5-2.5% attention | >2.5% poor",
            method="Direct histogram fraction above saturation ceiling without altering negative linear excursions.",
            sample_count=int(sub.size),
            confidence="high",
            interpretation=f"Saturated={sat_frac_pct:.3f}%, near-saturated(>90%)={near_sat_pct:.3f}%, negative(<0)={neg_frac_pct:.3f}%.",
        )
    )

    # 6. Trail Indicators (reuse validated Level 4 detector strictly without modification)
    diag_full = math.hypot(full_h, full_w)
    if is_cal_master or diag_full < 250.0:
        metrics.append(
            QualityMetric(
                key="trail_indicators",
                name="Satellite / Aircraft Trail Indicators",
                applicable=False,
                value="NOT_AVAILABLE",
                numeric_value=None,
                unit="NOT_AVAILABLE",
                severity="not_measurable",
                method="Reuses Level 4 detect_and_mask_trails (requires light frame diagonal >= 250 px).",
                confidence="unavailable",
                interpretation="Calibration master or frame smaller than Level 4 240-px minimum streak length.",
            )
        )
    else:
        tr = detect_and_mask_trails(
            sub,
            is_bayer=(has_bayer and stride == 1),
            bayerpat=bayerpat,
            min_length_px=(240.0 if stride == 1 else max(120.0, 240.0 / float(stride))),
        )
        t_cnt = int(tr.trail_count)
        t_conf = float(tr.max_confidence)
        t_sev: MetricSeverity = (
            "good" if t_cnt == 0 else ("needs_attention" if t_conf < 0.75 else "poor")
        )
        metrics.append(
            QualityMetric(
                key="trail_indicators",
                name="Satellite / Aircraft Trail Indicators",
                applicable=True,
                value=t_cnt,
                numeric_value=float(t_cnt),
                unit="trails",
                severity=t_sev,
                thresholds="0 trails good | >=1 low-conf(<0.75) attention | >=1 conf>=0.75 poor",
                method="Reused Level 4 high-pass 2x2 ridge detection, spike exclusion, and collinear segment merging.",
                sample_count=t_cnt,
                confidence="high" if t_cnt == 0 or t_conf >= 0.75 else "medium",
                interpretation=(
                    "No collinear trail candidates above detection threshold."
                    if t_cnt == 0
                    else f"{t_cnt} linear trail candidate(s) detected (max confidence={t_conf:.2f}, ~{tr.masked_pct:.3f}% area)."
                ),
            )
        )

    # 7. Star Visibility (density of compact point candidates; explicitly cautious)
    if is_cal_master:
        metrics.append(
            QualityMetric(
                key="star_visibility",
                name="Star Candidate Visibility",
                applicable=False,
                value="NOT_AVAILABLE",
                numeric_value=None,
                unit="NOT_AVAILABLE",
                severity="not_measurable",
                method="Not applicable to calibration masters.",
                confidence="unavailable",
                interpretation="Calibration masters contain zero intentional stellar sources.",
            )
        )
    else:
        mpix = max((full_h * full_w) / 1_000_000.0, 1e-4)
        density = round(cand_count / mpix, 1)
        vis_sev: MetricSeverity = (
            "good" if cand_count >= 15 else ("needs_attention" if cand_count >= 3 else "poor")
        )
        metrics.append(
            QualityMetric(
                key="star_visibility",
                name="Star Candidate Visibility",
                applicable=True,
                value=cand_count,
                numeric_value=float(cand_count),
                unit="candidates",
                severity=vis_sev,
                thresholds=">=15 candidates good | 3-14 attention | <3 poor",
                method="Local 6-sigma compact peak count (note: uncalibrated frames may include hot pixels or HII knots).",
                sample_count=cand_count,
                confidence="medium" if cand_count >= 5 else "low",
                interpretation=f"{cand_count} compact source candidate(s) (~{density:.1f}/MP; {iso_count} isolated for FWHM). Not every detection is verified stellar.",
            )
        )

    return metrics, warnings, limitations, ("high" if (sky_fraction >= 0.25 and (is_cal_master or cand_count >= 6)) else "medium")
