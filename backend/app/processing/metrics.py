"""Quantitative star, fixed-aperture photometry, background, and extended-source preservation metrics."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from app.processing.background import build_star_and_nebula_mask, measure_plane_gradient
from app.processing.bayer import split_rggb_bayer
from app.processing.stars import detect_stars, estimate_background_noise


@dataclass
class FixedApertureSummary:
    """Identical-coordinate, identical-radius circular aperture photometry comparison."""

    matched_sources: int
    unmatched_before_sources: int
    unmatched_after_new_sources: int
    edge_truncated_count: int
    saturated_or_invalid_count: int
    invalid_measurement_count: int
    fixed_thresh_value: float
    fixed_thresh_star_count_before: int
    fixed_thresh_star_count_after: int
    flux_ratio_median: float | None
    flux_ratio_mean: float | None
    median_flux_change_pct: float | None
    flux_ratio_uncertainty: float | None
    faint_star_flux_ratio: float | None
    medium_star_flux_ratio: float | None
    bright_star_flux_ratio: float | None
    p10_flux_ratio: float | None
    p25_flux_ratio: float | None
    p75_flux_ratio: float | None
    p90_flux_ratio: float | None
    matched_before_fluxes: list[float] = field(default_factory=list)
    matched_after_fluxes: list[float] = field(default_factory=list)


@dataclass
class PreservationMetrics:
    """Before-and-after scientific fidelity metrics across restoration stages."""

    star_count_before: int
    star_count_after: int
    matched_star_count: int
    median_star_flux_ratio: float | None
    faint_star_flux_ratio: float | None
    fwhm_before_px: float
    fwhm_after_px: float
    bg_median_before: float
    bg_median_after: float
    bg_noise_mad_before: float
    bg_noise_mad_after: float
    bg_noise_hf_before: float
    bg_noise_hf_after: float
    gradient_ptp_before: float
    gradient_ptp_after: float
    gradient_snr_before: float
    gradient_snr_after: float
    extended_source_flux_ratio: float | None
    reconstructed_pixel_count: int
    reconstructed_pct: float
    negative_pixel_count_before: int
    negative_pixel_count_after: int
    unmatched_star_count: int = 0
    medium_star_flux_ratio: float | None = None
    bright_star_flux_ratio: float | None = None
    flux_ratio_uncertainty: float | None = None
    invalid_aperture_count: int = 0
    fixed_threshold_star_count_after: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _analysis_plane(img: np.ndarray, is_bayer: bool, bayerpat: str) -> np.ndarray:
    if img.ndim == 2 and is_bayer:
        return split_rggb_bayer(img, bayerpat=bayerpat)["G1"].astype(np.float32)
    if img.ndim == 2:
        return img.astype(np.float32)
    if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[1] > 16:
        return img[1].astype(np.float32)
    if img.ndim == 3:
        return img[..., 1].astype(np.float32)
    raise ValueError(f"Unsupported image shape for metrics: {img.shape}")


def _luminance_plane_and_scale(
    img: np.ndarray,
    is_bayer: bool,
    bayerpat: str,
) -> tuple[np.ndarray, float]:
    if img.ndim == 2 and is_bayer:
        planes = split_rggb_bayer(img, bayerpat=bayerpat)
        lum = 0.5 * (planes["G1"].astype(np.float32) + planes["G2"].astype(np.float32))
        return lum.astype(np.float32), 2.0
    if img.ndim == 2:
        return img.astype(np.float32), 1.0
    if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[1] > 16:
        return (0.2126 * img[0] + 0.7152 * img[1] + 0.0722 * img[2]).astype(np.float32), 1.0
    if img.ndim == 3:
        return (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]).astype(np.float32), 1.0
    raise ValueError(f"Unsupported image shape for luminance photometry: {img.shape}")


def _fixed_circular_aperture_flux(
    plane: np.ndarray,
    cy: float,
    cx: float,
    r_ap: float = 3.0,
    r_in: float = 5.0,
    r_out: float = 8.0,
    sat_level: float = 0.995,
) -> tuple[float | None, str]:
    """Integrate sky-subtracted flux inside a fixed circular aperture; flags edge & invalid cases."""
    h, w = plane.shape
    iy_min = int(math.floor(cy - r_out))
    iy_max = int(math.ceil(cy + r_out)) + 1
    ix_min = int(math.floor(cx - r_out))
    ix_max = int(math.ceil(cx + r_out)) + 1
    if iy_min < 0 or ix_min < 0 or iy_max > h or ix_max > w:
        return None, "edge_truncated"

    yy, xx = np.ogrid[iy_min:iy_max, ix_min:ix_max]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    ap_mask = dist2 <= (r_ap**2)
    ann_mask = (dist2 >= (r_in**2)) & (dist2 <= (r_out**2))
    if not np.any(ap_mask) or np.count_nonzero(ann_mask) < 8:
        return None, "edge_truncated"

    patch = plane[iy_min:iy_max, ix_min:ix_max]
    ap_vals = patch[ap_mask]
    ann_vals = patch[ann_mask]
    if not np.all(np.isfinite(ap_vals)) or not np.any(np.isfinite(ann_vals)):
        return None, "non_finite"
    if np.any(ap_vals >= sat_level):
        return None, "saturated"

    fin_ann = ann_vals[np.isfinite(ann_vals)]
    if fin_ann.size < 8:
        return None, "non_finite"

    local_sky = float(np.median(fin_ann))
    flux = float(np.sum(ap_vals - local_sky))
    if flux <= 0.0:
        return flux, "non_positive"
    return flux, "ok"


def _detect_fixed_threshold_coords(
    plane: np.ndarray,
    fixed_thresh: float,
    fixed_excess_thresh: float,
    bg_med_ref: float,
    bg_mad_ref: float,
    sat_level: float = 0.995,
    min_area: int = 3,
    max_area: int = 500,
) -> list[tuple[float, float]]:
    local_bg = ndimage.uniform_filter(plane, size=31, mode="mirror")
    excess = plane - np.minimum(local_bg, bg_med_ref + 2.0 * bg_mad_ref)
    mask = (plane > fixed_thresh) & (excess > fixed_excess_thresh) & (plane < sat_level)
    labeled, n_comp = ndimage.label(mask)
    if n_comp == 0:
        return []
    slices = ndimage.find_objects(labeled)
    coords: list[tuple[float, float]] = []
    for idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub = labeled[slc] == idx
        area = int(np.count_nonzero(sub))
        if area < min_area or area > max_area:
            continue
        vals = np.maximum(plane[slc] - fixed_thresh, 1e-9) * sub
        s = float(np.sum(vals))
        if s <= 0.0 or not math.isfinite(s):
            continue
        yy, xx = np.indices(vals.shape)
        cy = float(np.sum(yy * vals) / s + slc[0].start)
        cx = float(np.sum(xx * vals) / s + slc[1].start)
        coords.append((cy, cx))
    return coords


def measure_fixed_aperture_series(
    before_img: np.ndarray,
    after_img: np.ndarray,
    is_bayer: bool = True,
    bayerpat: str = "RGGB",
    snr_thresh: float = 6.0,
    r_ap_sub: float = 3.0,
    r_in_sub: float = 5.0,
    r_out_sub: float = 8.0,
    sat_level: float = 0.995,
    max_stars_eval: int = 1200,
    baseline_shift_compensated: bool = False,
) -> FixedApertureSummary:
    """Measure matched-coordinate fixed-aperture star photometry before and after processing."""
    lum_b, res_scale = _luminance_plane_and_scale(before_img, is_bayer=is_bayer, bayerpat=bayerpat)
    lum_a, _ = _luminance_plane_and_scale(after_img, is_bayer=is_bayer, bayerpat=bayerpat)

    med_b, mad_b, hf_b = estimate_background_noise(lum_b)
    fixed_excess = snr_thresh * max(hf_b, 1e-6)
    fixed_thresh = med_b + fixed_excess

    coords_b = _detect_fixed_threshold_coords(
        lum_b, fixed_thresh, fixed_excess, med_b, mad_b, sat_level=sat_level
    )
    if baseline_shift_compensated:
        med_a, _, _ = estimate_background_noise(lum_a)
        after_thresh = med_a + fixed_excess
        coords_a = _detect_fixed_threshold_coords(
            lum_a, after_thresh, fixed_excess, med_a, mad_b, sat_level=sat_level
        )
    else:
        coords_a = _detect_fixed_threshold_coords(
            lum_a, fixed_thresh, fixed_excess, med_b, mad_b, sat_level=sat_level
        )

    unmatched_after = 0
    if coords_a:
        if not coords_b:
            unmatched_after = len(coords_a)
        else:
            cb_arr = np.array(coords_b, dtype=np.float32)
            for ay, ax in coords_a:
                if float(np.min((cb_arr[:, 0] - ay) ** 2 + (cb_arr[:, 1] - ax) ** 2)) > 4.0:
                    unmatched_after += 1

    edge_trunc = 0
    sat_or_invalid = 0
    non_pos = 0
    before_fluxes: list[float] = []
    after_fluxes: list[float] = []
    ratios: list[float] = []

    step = max(1, len(coords_b) // max_stars_eval) if len(coords_b) > max_stars_eval else 1
    eval_coords = coords_b[::step]
    unmatched_before = 0
    ca_arr = np.array(coords_a, dtype=np.float32) if coords_a else None

    for cy, cx in eval_coords:
        if ca_arr is None or float(np.min((ca_arr[:, 0] - cy) ** 2 + (ca_arr[:, 1] - cx) ** 2)) > 4.0:
            unmatched_before += 1
        fb, sb = _fixed_circular_aperture_flux(
            lum_b, cy, cx, r_ap=r_ap_sub, r_in=r_in_sub, r_out=r_out_sub, sat_level=sat_level
        )
        fa, sa = _fixed_circular_aperture_flux(
            lum_a, cy, cx, r_ap=r_ap_sub, r_in=r_in_sub, r_out=r_out_sub, sat_level=sat_level
        )
        if sb == "edge_truncated" or sa == "edge_truncated":
            edge_trunc += 1
            continue
        if sb in ("non_finite", "saturated") or sa in ("non_finite", "saturated"):
            sat_or_invalid += 1
            continue
        if fb is None or fa is None or sb == "non_positive" or sa == "non_positive" or fb <= 1e-4:
            non_pos += 1
            continue
        before_fluxes.append(round(fb, 6))
        after_fluxes.append(round(fa, 6))
        ratios.append(fa / fb)

    invalid_total = edge_trunc + sat_or_invalid + non_pos

    faint_r: float | None = None
    medium_r: float | None = None
    bright_r: float | None = None
    uncert: float | None = None
    med_r: float | None = None
    mean_r: float | None = None
    med_chg_pct: float | None = None
    p10_r = p25_r = p75_r = p90_r = None

    if ratios:
        r_arr = np.array(ratios, dtype=np.float32)
        fb_arr = np.array(before_fluxes, dtype=np.float32)
        med_r = round(float(np.median(r_arr)), 4)
        mean_r = round(float(np.mean(r_arr)), 4)
        med_chg_pct = round((med_r - 1.0) * 100.0, 3)
        mad_r = float(np.median(np.abs(r_arr - float(np.median(r_arr))))) * 1.4826
        uncert = round(mad_r / math.sqrt(float(r_arr.size)), 5)

        p10_r = round(float(np.percentile(r_arr, 10)), 4)
        p25_r = round(float(np.percentile(r_arr, 25)), 4)
        p75_r = round(float(np.percentile(r_arr, 75)), 4)
        p90_r = round(float(np.percentile(r_arr, 90)), 4)

        q25 = float(np.percentile(fb_arr, 25))
        q75 = float(np.percentile(fb_arr, 75))
        f_mask = fb_arr <= q25
        m_mask = (fb_arr > q25) & (fb_arr < q75)
        b_mask = fb_arr >= q75
        if np.any(f_mask):
            faint_r = round(float(np.median(r_arr[f_mask])), 4)
        if np.any(m_mask):
            medium_r = round(float(np.median(r_arr[m_mask])), 4)
        if np.any(b_mask):
            bright_r = round(float(np.median(r_arr[b_mask])), 4)

    return FixedApertureSummary(
        matched_sources=len(ratios),
        unmatched_before_sources=unmatched_before,
        unmatched_after_new_sources=unmatched_after,
        edge_truncated_count=edge_trunc,
        saturated_or_invalid_count=sat_or_invalid,
        invalid_measurement_count=invalid_total,
        fixed_thresh_value=round(fixed_thresh, 6),
        fixed_thresh_star_count_before=len(coords_b),
        fixed_thresh_star_count_after=len(coords_a),
        flux_ratio_median=med_r,
        flux_ratio_mean=mean_r,
        median_flux_change_pct=med_chg_pct,
        flux_ratio_uncertainty=uncert,
        faint_star_flux_ratio=faint_r,
        medium_star_flux_ratio=medium_r,
        bright_star_flux_ratio=bright_r,
        p10_flux_ratio=p10_r,
        p25_flux_ratio=p25_r,
        p75_flux_ratio=p75_r,
        p90_flux_ratio=p90_r,
        matched_before_fluxes=before_fluxes,
        matched_after_fluxes=after_fluxes,
    )


def _coarse_sky_surface(plane: np.ndarray) -> np.ndarray:
    """Estimate smooth local 8x8 15th-percentile sky surface for unbiased flux comparison."""
    h, w = plane.shape
    bh, bw = max(h // 8, 1), max(w // 8, 1)
    sh, sw = min(8, h // bh), min(8, w // bw)
    cropped = plane[: sh * bh, : sw * bw].reshape(sh, bh, sw, bw)
    block_low = np.percentile(cropped, 15, axis=(1, 3)).astype(np.float32)
    coarse = ndimage.zoom(block_low, (bh, bw), order=1)
    sky = np.full(plane.shape, float(np.median(block_low)), dtype=np.float32)
    sky[: coarse.shape[0], : coarse.shape[1]] = coarse
    return sky


def compute_preservation_metrics(
    before_img: np.ndarray,
    after_img: np.ndarray,
    is_bayer: bool = True,
    bayerpat: str = "RGGB",
    reconstructed_mask: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
) -> PreservationMetrics:
    """Measure star, fixed-aperture flux, FWHM, noise, gradient, and reconstruction counts."""
    pl_b = _analysis_plane(before_img, is_bayer=is_bayer, bayerpat=bayerpat)
    pl_a = _analysis_plane(after_img, is_bayer=is_bayer, bayerpat=bayerpat)

    med_b, mad_b, hf_b = estimate_background_noise(pl_b)
    med_a, mad_a, hf_a = estimate_background_noise(pl_a)

    excl = source_mask if source_mask is not None else build_star_and_nebula_mask(pl_b)
    grad_ptp_b, grad_snr_b = measure_plane_gradient(pl_b, excl_mask=excl)
    grad_ptp_a, grad_snr_a = measure_plane_gradient(pl_a, excl_mask=excl)

    st_b = detect_stars(before_img, bayerpat=bayerpat, max_stars_recorded=4000)
    st_a = detect_stars(after_img, bayerpat=bayerpat, max_stars_recorded=4000)

    # Fixed-coordinate, fixed-circular-aperture photometry eliminates dynamic-footprint inflation
    fixed = measure_fixed_aperture_series(
        before_img=before_img,
        after_img=after_img,
        is_bayer=is_bayer,
        bayerpat=bayerpat,
    )

    # Extended-source sky-subtracted flux preservation relative to smooth local sky baseline
    sky_surf_b = _coarse_sky_surface(pl_b)
    sky_surf_a = _coarse_sky_surface(pl_a)
    obj_mask = (pl_b - sky_surf_b) > (4.0 * max(hf_b, 1e-6))
    if reconstructed_mask is not None and np.any(reconstructed_mask):
        if before_img.ndim == 2 and is_bayer:
            m_g1 = split_rggb_bayer(reconstructed_mask.astype(np.uint8), bayerpat=bayerpat)["G1"] > 0
            obj_mask &= ~m_g1
        elif obj_mask.shape == reconstructed_mask.shape:
            obj_mask &= ~reconstructed_mask

    ext_ratio: float | None = None
    if np.any(obj_mask):
        flux_b = float(np.sum(pl_b[obj_mask] - sky_surf_b[obj_mask]))
        flux_a = float(np.sum(pl_a[obj_mask] - sky_surf_a[obj_mask]))
        if abs(flux_b) > 1e-4:
            ext_ratio = round(flux_a / flux_b, 4)

    rec_cnt = int(np.count_nonzero(reconstructed_mask)) if reconstructed_mask is not None else 0
    rec_pct = round(rec_cnt * 100.0 / float(before_img.size), 5) if before_img.size else 0.0

    return PreservationMetrics(
        star_count_before=st_b.star_count,
        star_count_after=st_a.star_count,
        matched_star_count=fixed.matched_sources,
        median_star_flux_ratio=fixed.flux_ratio_median,
        faint_star_flux_ratio=fixed.faint_star_flux_ratio,
        fwhm_before_px=st_b.median_fwhm_px,
        fwhm_after_px=st_a.median_fwhm_px,
        bg_median_before=round(med_b, 6),
        bg_median_after=round(med_a, 6),
        bg_noise_mad_before=round(mad_b, 6),
        bg_noise_mad_after=round(mad_a, 6),
        bg_noise_hf_before=round(hf_b, 6),
        bg_noise_hf_after=round(hf_a, 6),
        gradient_ptp_before=grad_ptp_b,
        gradient_ptp_after=grad_ptp_a,
        gradient_snr_before=grad_snr_b,
        gradient_snr_after=grad_snr_a,
        extended_source_flux_ratio=ext_ratio,
        reconstructed_pixel_count=rec_cnt,
        reconstructed_pct=rec_pct,
        negative_pixel_count_before=int(np.count_nonzero(before_img < 0.0)),
        negative_pixel_count_after=int(np.count_nonzero(after_img < 0.0)),
        unmatched_star_count=fixed.unmatched_before_sources,
        medium_star_flux_ratio=fixed.medium_star_flux_ratio,
        bright_star_flux_ratio=fixed.bright_star_flux_ratio,
        flux_ratio_uncertainty=fixed.flux_ratio_uncertainty,
        invalid_aperture_count=fixed.invalid_measurement_count,
        fixed_threshold_star_count_after=fixed.fixed_thresh_star_count_after,
    )
