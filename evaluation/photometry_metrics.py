"""Fixed-threshold and fixed-aperture astronomical photometry evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from app.processing.bayer import split_rggb_bayer
from app.processing.stars import detect_stars, estimate_background_noise


@dataclass
class FixedPhotometryResult:
    """Photometric comparison free of dynamic-threshold / dynamic-footprint artifacts."""

    dynamic_star_count_before: int
    dynamic_star_count_after: int
    dynamic_flux_ratio_median: float | None
    fixed_thresh_value: float
    fixed_thresh_star_count_before: int
    fixed_thresh_star_count_after: int
    fixed_thresh_new_detections: int
    fixed_aperture_matched_count: int
    fixed_aperture_flux_ratio_median: float | None
    fixed_aperture_flux_ratio_mean: float | None
    fixed_aperture_faint_ratio: float | None
    fixed_aperture_bright_ratio: float | None
    fixed_aperture_p10_ratio: float | None
    fixed_aperture_p90_ratio: float | None
    matched_before_fluxes: list[float]
    matched_after_fluxes: list[float]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep raw scatter arrays compact/optional in CSV summaries
        return d


def _g1_g2_luminance(img: np.ndarray, bayerpat: str = "RGGB") -> np.ndarray:
    if img.ndim == 2:
        planes = split_rggb_bayer(img, bayerpat=bayerpat)
        return (0.5 * (planes["G1"].astype(np.float32) + planes["G2"].astype(np.float32))).astype(np.float32)
    if img.ndim == 3 and img.shape[0] == 3:
        return (0.2126 * img[0] + 0.7152 * img[1] + 0.0722 * img[2]).astype(np.float32)
    if img.ndim == 3 and img.shape[2] == 3:
        return (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]).astype(np.float32)
    raise ValueError(f"Unsupported image shape: {img.shape}")


def _circular_aperture_flux(
    plane: np.ndarray,
    cy: float,
    cx: float,
    r_ap: float = 3.0,
    r_in: float = 5.0,
    r_out: float = 8.0,
) -> float | None:
    """Integrate sky-subtracted flux inside a fixed circular aperture centered at (cy, cx)."""
    h, w = plane.shape
    ri = int(np.ceil(r_out)) + 1
    y0 = max(0, int(round(cy)) - ri)
    y1 = min(h, int(round(cy)) + ri + 1)
    x0 = max(0, int(round(cx)) - ri)
    x1 = min(w, int(round(cx)) + ri + 1)
    if y1 - y0 < 5 or x1 - x0 < 5:
        return None

    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    ap_mask = dist2 <= (r_ap**2)
    ann_mask = (dist2 >= (r_in**2)) & (dist2 <= (r_out**2))
    if not np.any(ap_mask) or np.count_nonzero(ann_mask) < 8:
        return None

    patch = plane[y0:y1, x0:x1]
    local_sky = float(np.median(patch[ann_mask]))
    flux = float(np.sum(patch[ap_mask] - local_sky))
    return flux


def _count_above_fixed_threshold(
    plane: np.ndarray,
    fixed_thresh: float,
    fixed_excess_thresh: float,
    bg_med_ref: float,
    bg_mad_ref: float,
    sat_level: float = 0.995,
    min_area: int = 3,
    max_area: int = 500,
) -> tuple[int, list[tuple[float, float]]]:
    local_bg = ndimage.uniform_filter(plane, size=31, mode="mirror")
    excess = plane - np.minimum(local_bg, bg_med_ref + 2.0 * bg_mad_ref)
    mask = (plane > fixed_thresh) & (excess > fixed_excess_thresh) & (plane < sat_level)
    labeled, n_comp = ndimage.label(mask)
    if n_comp == 0:
        return 0, []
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
        yy, xx = np.indices(vals.shape)
        s = float(np.sum(vals))
        cy = float(np.sum(yy * vals) / s + slc[0].start)
        cx = float(np.sum(xx * vals) / s + slc[1].start)
        coords.append((cy, cx))
    return len(coords), coords


def evaluate_fixed_photometry(
    before_img: np.ndarray,
    after_img: np.ndarray,
    bayerpat: str = "RGGB",
    snr_thresh: float = 6.0,
    max_stars_eval: int = 600,
    baseline_shift_compensated: bool = False,
) -> FixedPhotometryResult:
    """Compare before/after star counts and fluxes using BOTH dynamic and fixed thresholds/apertures."""
    # 1. Existing dynamic-threshold behavior (to quantify the Level 8 finding accurately)
    st_dyn_b = detect_stars(before_img, bayerpat=bayerpat, snr_thresh=snr_thresh, max_stars_recorded=4000)
    st_dyn_a = detect_stars(after_img, bayerpat=bayerpat, snr_thresh=snr_thresh, max_stars_recorded=4000)

    dyn_ratios: list[float] = []
    if st_dyn_b.star_count > 0 and st_dyn_a.star_count > 0:
        a_coords = np.array(st_dyn_a.centroids_yx, dtype=np.float32)
        a_flux = np.array(st_dyn_a.fluxes, dtype=np.float32)
        for (ry, rx), rf in zip(st_dyn_b.centroids_yx, st_dyn_b.fluxes):
            if rf <= 0:
                continue
            d2 = (a_coords[:, 0] - ry) ** 2 + (a_coords[:, 1] - rx) ** 2
            j = int(np.argmin(d2))
            if d2[j] <= 6.25:
                dyn_ratios.append(float(a_flux[j] / rf))

    # 2. Fixed-threshold detection & identical circular-aperture photometry on G1/G2 luminance
    lum_b = _g1_g2_luminance(before_img, bayerpat=bayerpat)
    lum_a = _g1_g2_luminance(after_img, bayerpat=bayerpat)
    med_b, mad_b, hf_b = estimate_background_noise(lum_b)
    fixed_excess = snr_thresh * max(hf_b, 1e-6)
    fixed_thresh = med_b + fixed_excess

    cnt_b, coords_b = _count_above_fixed_threshold(lum_b, fixed_thresh, fixed_excess, med_b, mad_b)
    if baseline_shift_compensated:
        # Used strictly for calibration zero-point shifts (bias subtraction) while holding excess threshold `6 * hf_b` fixed
        med_a, _, _ = estimate_background_noise(lum_a)
        after_thresh = med_a + fixed_excess
        cnt_a, coords_a = _count_above_fixed_threshold(lum_a, after_thresh, fixed_excess, med_a, mad_b)
    else:
        cnt_a, coords_a = _count_above_fixed_threshold(lum_a, fixed_thresh, fixed_excess, med_b, mad_b)

    # Count "new" detections appearing above identical fixed threshold in `after` not matched in `before`
    new_det = 0
    if coords_a:
        if not coords_b:
            new_det = len(coords_a)
        else:
            cb_arr = np.array(coords_b, dtype=np.float32)
            for ay, ax in coords_a:
                if np.min((cb_arr[:, 0] - ay) ** 2 + (cb_arr[:, 1] - ax) ** 2) > 4.0:
                    new_det += 1

    # Measure fixed circular aperture (r=3.0 subgrid px = 6 px full Bayer diameter) flux at exact before coords
    before_fluxes: list[float] = []
    after_fluxes: list[float] = []
    ratios: list[float] = []

    step = max(1, len(coords_b) // max_stars_eval) if len(coords_b) > max_stars_eval else 1
    for cy, cx in coords_b[::step]:
        fb = _circular_aperture_flux(lum_b, cy, cx, r_ap=3.0, r_in=5.0, r_out=8.0)
        fa = _circular_aperture_flux(lum_a, cy, cx, r_ap=3.0, r_in=5.0, r_out=8.0)
        if fb is not None and fa is not None and fb > 1e-4:
            before_fluxes.append(round(fb, 6))
            after_fluxes.append(round(fa, 6))
            ratios.append(fa / fb)

    faint_ratio: float | None = None
    bright_ratio: float | None = None
    if ratios:
        fb_arr = np.array(before_fluxes, dtype=np.float32)
        r_arr = np.array(ratios, dtype=np.float32)
        q25 = float(np.percentile(fb_arr, 25))
        q75 = float(np.percentile(fb_arr, 75))
        faint_mask = fb_arr <= q25
        bright_mask = fb_arr >= q75
        if np.any(faint_mask):
            faint_ratio = round(float(np.median(r_arr[faint_mask])), 4)
        if np.any(bright_mask):
            bright_ratio = round(float(np.median(r_arr[bright_mask])), 4)

    return FixedPhotometryResult(
        dynamic_star_count_before=st_dyn_b.star_count,
        dynamic_star_count_after=st_dyn_a.star_count,
        dynamic_flux_ratio_median=round(float(np.median(dyn_ratios)), 4) if dyn_ratios else None,
        fixed_thresh_value=round(fixed_thresh, 6),
        fixed_thresh_star_count_before=cnt_b,
        fixed_thresh_star_count_after=cnt_a,
        fixed_thresh_new_detections=new_det,
        fixed_aperture_matched_count=len(ratios),
        fixed_aperture_flux_ratio_median=round(float(np.median(ratios)), 4) if ratios else None,
        fixed_aperture_flux_ratio_mean=round(float(np.mean(ratios)), 4) if ratios else None,
        fixed_aperture_faint_ratio=faint_ratio,
        fixed_aperture_bright_ratio=bright_ratio,
        fixed_aperture_p10_ratio=round(float(np.percentile(ratios, 10)), 4) if ratios else None,
        fixed_aperture_p90_ratio=round(float(np.percentile(ratios, 90)), 4) if ratios else None,
        matched_before_fluxes=before_fluxes,
        matched_after_fluxes=after_fluxes,
    )
