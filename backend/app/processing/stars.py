"""Star detection and noise quality metrics for astronomical frames."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from app.processing.bayer import split_rggb_bayer


@dataclass
class StarDetectionResult:
    """Quality-assessment output from non-mutating star detection."""

    star_count: int
    median_fwhm_px: float
    bg_median: float
    bg_noise_mad: float
    bg_noise_hf: float
    saturated_pixel_count: int
    centroids_yx: list[tuple[float, float]]
    fluxes: list[float]


def estimate_background_noise(plane2d: np.ndarray) -> tuple[float, float, float]:
    """Estimate sky median, MAD dispersion, and high-frequency Laplacian noise on a 2D plane."""
    p32 = plane2d.astype(np.float32, copy=False)
    bg_med = float(np.median(p32))
    bg_mad = float(np.median(np.abs(p32 - bg_med))) * 1.4826

    lap = (
        4.0 * p32[1:-1, 1:-1]
        - p32[:-2, 1:-1]
        - p32[2:, 1:-1]
        - p32[1:-1, :-2]
        - p32[1:-1, 2:]
    ) / math.sqrt(20.0)
    lap_med = float(np.median(lap))
    bg_hf = float(np.median(np.abs(lap - lap_med))) * 1.4826
    return bg_med, bg_mad, bg_hf


def _extract_luminance_plane(img: np.ndarray, bayerpat: str = "RGGB") -> tuple[np.ndarray, float]:
    """Return a 2D plane for star analysis and pixel-scale multiplier to full resolution."""
    if img.ndim == 2:
        planes = split_rggb_bayer(img, bayerpat=bayerpat)
        # Average G1/G2 on sub-grid (half-resolution -> scale FWHM by 2.0)
        return 0.5 * (planes["G1"].astype(np.float32) + planes["G2"].astype(np.float32)), 2.0
    if img.ndim == 3 and img.shape[0] == 3:
        lum = (0.2126 * img[0] + 0.7152 * img[1] + 0.0722 * img[2]).astype(np.float32)
        return lum, 1.0
    if img.ndim == 3 and img.shape[2] == 3:
        lum = (0.2126 * img[:, :, 0] + 0.7152 * img[:, :, 1] + 0.0722 * img[:, :, 2]).astype(np.float32)
        return lum, 1.0
    raise ValueError(f"Unsupported image shape for star detection: {img.shape}")


def detect_stars(
    img: np.ndarray,
    bayerpat: str = "RGGB",
    snr_thresh: float = 6.0,
    min_area: int = 3,
    max_area: int = 500,
    sat_level: float = 0.995,
    max_stars_recorded: int = 500,
) -> StarDetectionResult:
    """Detect non-saturated stellar sources and measure flux and median FWHM."""
    plane, res_scale = _extract_luminance_plane(img, bayerpat=bayerpat)
    bg_med, bg_mad, bg_hf = estimate_background_noise(plane)

    sat_count = int(np.count_nonzero(img >= sat_level))
    noise_ref = max(bg_hf, 1e-6)
    thresh = bg_med + snr_thresh * noise_ref

    # Local high-pass baseline suppresses smooth nebula/gradient bias when thresholding stars
    local_bg = ndimage.uniform_filter(plane, size=31, mode="mirror")
    excess = plane - np.minimum(local_bg, bg_med + 2.0 * bg_mad)
    mask = (plane > thresh) & (excess > snr_thresh * noise_ref) & (plane < sat_level)

    labeled, n_comp = ndimage.label(mask)
    centroids: list[tuple[float, float]] = []
    fluxes: list[float] = []
    fwhms: list[float] = []

    if n_comp > 0:
        slices = ndimage.find_objects(labeled)
        for idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub_lbl = labeled[slc] == idx
            area = int(np.count_nonzero(sub_lbl))
            if area < min_area or area > max_area:
                continue

            # Local sky annulus around bounding box so smooth sky gradients do not bias star flux
            py0 = max(0, slc[0].start - 4)
            py1 = min(plane.shape[0], slc[0].stop + 4)
            px0 = max(0, slc[1].start - 4)
            px1 = min(plane.shape[1], slc[1].stop + 4)
            ann_vals = plane[py0:py1, px0:px1][labeled[py0:py1, px0:px1] == 0]
            local_sky = float(np.median(ann_vals)) if ann_vals.size >= 8 else bg_med

            sub_vals = np.maximum(plane[slc] - local_sky, 0.0) * sub_lbl
            flux = float(np.sum(sub_vals))
            if flux <= 0.0:
                continue

            yy, xx = np.indices(sub_vals.shape)
            cy = float(np.sum(yy * sub_vals) / flux + slc[0].start) * res_scale
            cx = float(np.sum(xx * sub_vals) / flux + slc[1].start) * res_scale

            # Second-moment Gaussian-equivalent FWHM
            var_y = float(np.sum(((yy + slc[0].start) * res_scale - cy) ** 2 * sub_vals) / flux)
            var_x = float(np.sum(((xx + slc[1].start) * res_scale - cx) ** 2 * sub_vals) / flux)
            sigma_r = math.sqrt(max(0.25, 0.5 * (var_x + var_y)))
            fwhm = 2.3548 * sigma_r

            centroids.append((round(cy, 2), round(cx, 2)))
            fluxes.append(round(flux, 5))
            fwhms.append(fwhm)

    star_count = len(fluxes)
    median_fwhm = round(float(np.median(fwhms)), 3) if fwhms else 0.0

    # Sort recorded lists by flux descending up to cap
    if star_count > max_stars_recorded:
        order = np.argsort(fluxes)[::-1][:max_stars_recorded]
        centroids = [centroids[i] for i in order]
        fluxes = [fluxes[i] for i in order]

    return StarDetectionResult(
        star_count=star_count,
        median_fwhm_px=median_fwhm,
        bg_median=round(bg_med, 6),
        bg_noise_mad=round(bg_mad, 6),
        bg_noise_hf=round(bg_hf, 6),
        saturated_pixel_count=sat_count,
        centroids_yx=centroids,
        fluxes=fluxes,
    )
