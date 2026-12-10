"""Quantitative star, background, and extended-source preservation metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from app.processing.background import build_star_and_nebula_mask, measure_plane_gradient
from app.processing.bayer import split_rggb_bayer
from app.processing.stars import detect_stars, estimate_background_noise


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
    """Measure star, FWHM, noise, gradient, extended-source flux, and reconstruction counts."""
    pl_b = _analysis_plane(before_img, is_bayer=is_bayer, bayerpat=bayerpat)
    pl_a = _analysis_plane(after_img, is_bayer=is_bayer, bayerpat=bayerpat)

    med_b, mad_b, hf_b = estimate_background_noise(pl_b)
    med_a, mad_a, hf_a = estimate_background_noise(pl_a)

    excl = source_mask if source_mask is not None else build_star_and_nebula_mask(pl_b)
    grad_ptp_b, grad_snr_b = measure_plane_gradient(pl_b, excl_mask=excl)
    grad_ptp_a, grad_snr_a = measure_plane_gradient(pl_a, excl_mask=excl)

    st_b = detect_stars(before_img, bayerpat=bayerpat, max_stars_recorded=4000)
    st_a = detect_stars(after_img, bayerpat=bayerpat, max_stars_recorded=4000)

    # Spatial star matching (fast bucketed search by rounded grid cell)
    matched_ratios: list[float] = []
    faint_ratios: list[float] = []
    if st_b.star_count > 0 and st_a.star_count > 0:
        a_coords = np.array(st_a.centroids_yx, dtype=np.float32)
        a_flux = np.array(st_a.fluxes, dtype=np.float32)
        med_flux_b = float(np.median(st_b.fluxes))
        for (ry, rx), rf in zip(st_b.centroids_yx, st_b.fluxes):
            if rf <= 0.0:
                continue
            d2 = (a_coords[:, 0] - ry) ** 2 + (a_coords[:, 1] - rx) ** 2
            idx = int(np.argmin(d2))
            if d2[idx] <= 6.25:  # <= 2.5 px
                ratio = float(a_flux[idx] / rf)
                matched_ratios.append(ratio)
                if rf <= med_flux_b:
                    faint_ratios.append(ratio)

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
        matched_star_count=len(matched_ratios),
        median_star_flux_ratio=round(float(np.median(matched_ratios)), 4) if matched_ratios else None,
        faint_star_flux_ratio=round(float(np.median(faint_ratios)), 4) if faint_ratios else None,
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
    )
