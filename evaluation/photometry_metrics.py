"""Fixed-threshold and fixed-aperture astronomical photometry evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from app.processing.metrics import measure_fixed_aperture_series
from app.processing.stars import detect_stars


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
    unmatched_before_sources: int
    edge_truncated_count: int
    saturated_or_invalid_count: int
    invalid_measurement_count: int
    fixed_aperture_matched_count: int
    fixed_aperture_flux_ratio_median: float | None
    fixed_aperture_flux_ratio_mean: float | None
    median_flux_change_pct: float | None
    flux_ratio_uncertainty: float | None
    fixed_aperture_faint_ratio: float | None
    fixed_aperture_medium_ratio: float | None
    fixed_aperture_bright_ratio: float | None
    fixed_aperture_p10_ratio: float | None
    fixed_aperture_p25_ratio: float | None
    fixed_aperture_p75_ratio: float | None
    fixed_aperture_p90_ratio: float | None
    matched_before_fluxes: list[float]
    matched_after_fluxes: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_fixed_photometry(
    before_img: np.ndarray,
    after_img: np.ndarray,
    bayerpat: str = "RGGB",
    snr_thresh: float = 6.0,
    max_stars_eval: int = 1200,
    baseline_shift_compensated: bool = False,
) -> FixedPhotometryResult:
    """Compare dynamic detection vs shared fixed-coordinate circular-aperture photometry."""
    # 1. Dynamic connected-footprint behavior (measured explicitly to audit dynamic bias)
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

    # 2. Shared backend fixed-aperture circular photometry
    fixed = measure_fixed_aperture_series(
        before_img=before_img,
        after_img=after_img,
        is_bayer=(before_img.ndim == 2),
        bayerpat=bayerpat,
        snr_thresh=snr_thresh,
        max_stars_eval=max_stars_eval,
        baseline_shift_compensated=baseline_shift_compensated,
    )

    return FixedPhotometryResult(
        dynamic_star_count_before=st_dyn_b.star_count,
        dynamic_star_count_after=st_dyn_a.star_count,
        dynamic_flux_ratio_median=round(float(np.median(dyn_ratios)), 4) if dyn_ratios else None,
        fixed_thresh_value=fixed.fixed_thresh_value,
        fixed_thresh_star_count_before=fixed.fixed_thresh_star_count_before,
        fixed_thresh_star_count_after=fixed.fixed_thresh_star_count_after,
        fixed_thresh_new_detections=fixed.unmatched_after_new_sources,
        unmatched_before_sources=fixed.unmatched_before_sources,
        edge_truncated_count=fixed.edge_truncated_count,
        saturated_or_invalid_count=fixed.saturated_or_invalid_count,
        invalid_measurement_count=fixed.invalid_measurement_count,
        fixed_aperture_matched_count=fixed.matched_sources,
        fixed_aperture_flux_ratio_median=fixed.flux_ratio_median,
        fixed_aperture_flux_ratio_mean=fixed.flux_ratio_mean,
        median_flux_change_pct=fixed.median_flux_change_pct,
        flux_ratio_uncertainty=fixed.flux_ratio_uncertainty,
        fixed_aperture_faint_ratio=fixed.faint_star_flux_ratio,
        fixed_aperture_medium_ratio=fixed.medium_star_flux_ratio,
        fixed_aperture_bright_ratio=fixed.bright_star_flux_ratio,
        fixed_aperture_p10_ratio=fixed.p10_flux_ratio,
        fixed_aperture_p25_ratio=fixed.p25_flux_ratio,
        fixed_aperture_p75_ratio=fixed.p75_flux_ratio,
        fixed_aperture_p90_ratio=fixed.p90_flux_ratio,
        matched_before_fluxes=fixed.matched_before_fluxes,
        matched_after_fluxes=fixed.matched_after_fluxes,
    )
