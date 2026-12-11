"""Level 10 background gradient extraction evaluation."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from app.processing.background import (
    correct_background,
    measure_plane_gradient,
)
from app.processing.bayer import split_rggb_bayer
from app.processing.metrics import compute_preservation_metrics
from app.processing.stars import estimate_background_noise
from photometry_metrics import evaluate_fixed_photometry


@dataclass
class BackgroundEvalRow:
    split: str
    target: str
    frame_name: str
    method: str
    bg_median_before: float
    bg_median_after: float
    bg_mad_before: float
    bg_mad_after: float
    bg_hf_before: float
    bg_hf_after: float
    gradient_ptp_before: float
    gradient_ptp_after: float
    gradient_snr_before: float
    gradient_snr_after: float
    sky_uniformity_std_before: float
    sky_uniformity_std_after: float
    fixed_flux_ratio: float | None
    fixed_faint_flux_ratio: float | None
    extended_source_flux_ratio: float | None
    sky_pixel_hf_ratio: float
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sky_tile_uniformity(plane: np.ndarray, excl_mask: np.ndarray) -> float:
    """Standard deviation of 6x6 block medians across unmasked sky pixels."""
    h, w = plane.shape
    bh, bw = max(h // 6, 1), max(w // 6, 1)
    tile_meds: list[float] = []
    for r in range(6):
        for c in range(6):
            y0, y1 = r * bh, min(h, (r + 1) * bh)
            x0, x1 = c * bw, min(w, (c + 1) * bw)
            sub_m = ~excl_mask[y0:y1, x0:x1]
            if np.count_nonzero(sub_m) >= 64:
                tile_meds.append(float(np.median(plane[y0:y1, x0:x1][sub_m])))
    return round(float(np.std(tile_meds)), 6) if len(tile_meds) >= 4 else 0.0


def evaluate_background_correction(
    calibrated_img: np.ndarray,
    bayerpat: str,
    split: str,
    target: str,
    frame_name: str,
    method: str = "poly2",
) -> BackgroundEvalRow:
    """Evaluate background gradient flattening without distorting stars or nebulae."""
    t0 = time.perf_counter()
    bg_res = correct_background(
        calibrated_img,
        bayerpat=bayerpat,
        method=method,
        clip_negative=False,
    )
    elapsed = time.perf_counter() - t0

    g1_b = split_rggb_bayer(calibrated_img, bayerpat=bayerpat)["G1"]
    g1_a = split_rggb_bayer(bg_res.corrected, bayerpat=bayerpat)["G1"]
    med_b, mad_b, hf_b = estimate_background_noise(g1_b)
    med_a, mad_a, hf_a = estimate_background_noise(g1_a)

    excl = bg_res.source_mask
    grad_ptp_b, grad_snr_b = measure_plane_gradient(g1_b, excl_mask=excl)
    grad_ptp_a, grad_snr_a = measure_plane_gradient(g1_a, excl_mask=excl)
    uni_b = _sky_tile_uniformity(g1_b, excl)
    uni_a = _sky_tile_uniformity(g1_a, excl)

    pres = compute_preservation_metrics(
        before_img=calibrated_img,
        after_img=bg_res.corrected,
        is_bayer=True,
        bayerpat=bayerpat,
        source_mask=excl,
    )
    phot = evaluate_fixed_photometry(calibrated_img, bg_res.corrected, bayerpat=bayerpat)

    return BackgroundEvalRow(
        split=split,
        target=target,
        frame_name=frame_name,
        method=method,
        bg_median_before=round(med_b, 6),
        bg_median_after=round(med_a, 6),
        bg_mad_before=round(mad_b, 6),
        bg_mad_after=round(mad_a, 6),
        bg_hf_before=round(hf_b, 6),
        bg_hf_after=round(hf_a, 6),
        gradient_ptp_before=round(grad_ptp_b, 6),
        gradient_ptp_after=round(grad_ptp_a, 6),
        gradient_snr_before=round(grad_snr_b, 3),
        gradient_snr_after=round(grad_snr_a, 3),
        sky_uniformity_std_before=uni_b,
        sky_uniformity_std_after=uni_a,
        fixed_flux_ratio=phot.fixed_aperture_flux_ratio_median,
        fixed_faint_flux_ratio=phot.fixed_aperture_faint_ratio,
        extended_source_flux_ratio=pres.extended_source_flux_ratio,
        sky_pixel_hf_ratio=round(hf_a / max(hf_b, 1e-8), 4),
        runtime_s=round(elapsed, 4),
    )
