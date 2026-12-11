"""Level 10 scientific calibration benchmarking module."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.processing import CalibrationEngine, load_fits
from app.processing.bayer import split_rggb_bayer
from app.processing.stars import estimate_background_noise
from photometry_metrics import evaluate_fixed_photometry


@dataclass
class CalibrationEvalRow:
    split: str
    target: str
    frame_name: str
    calibration_status: str
    pedestal_source: str
    pedestal_subtracted: float
    dark_current_subtracted: bool
    flat_applied: bool
    hot_pixel_count: int
    bg_median_before: float
    bg_median_after: float
    bg_std_before: float
    bg_std_after: float
    bg_mad_before: float
    bg_mad_after: float
    bg_hf_before: float
    bg_hf_after: float
    neg_px_before: int
    neg_px_after: int
    fixed_stars_before: int
    fixed_stars_after: int
    fixed_flux_ratio: float | None
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_calibration_frame(
    fits_path: Path,
    split: str,
    target: str,
    engine: CalibrationEngine,
) -> CalibrationEvalRow:
    """Run non-mutating CalibrationEngine evaluation on a single FITS frame."""
    t0 = time.perf_counter()
    raw, hdr, _ = load_fits(fits_path)
    bayerpat = str(hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"
    res = engine.calibrate_array(raw, hdr, strict_incompatible=False, measure_stars=False)
    elapsed = time.perf_counter() - t0

    g1_raw = split_rggb_bayer(raw, bayerpat=bayerpat)["G1"]
    g1_cal = split_rggb_bayer(res.calibrated_bayer, bayerpat=bayerpat)["G1"]
    med_b, mad_b, hf_b = estimate_background_noise(g1_raw)
    med_a, mad_a, hf_a = estimate_background_noise(g1_cal)
    std_b = float(np.std(g1_raw))
    std_a = float(np.std(g1_cal))

    phot = evaluate_fixed_photometry(
        raw, res.calibrated_bayer, bayerpat=bayerpat, baseline_shift_compensated=True
    )
    cal_status = "FULLY_CALIBRATED" if res.audit.dark_current_subtracted else "PARTIALLY_CALIBRATED"

    flat_applied = "flat_correction" in res.audit.applied_steps
    return CalibrationEvalRow(
        split=split,
        target=target,
        frame_name=fits_path.name,
        calibration_status=cal_status,
        pedestal_source=res.audit.pedestal_source,
        pedestal_subtracted=round(float(res.audit.pedestal_subtracted), 6),
        dark_current_subtracted=bool(res.audit.dark_current_subtracted),
        flat_applied=flat_applied,
        hot_pixel_count=int(res.audit.hot_pixel_count),
        bg_median_before=round(med_b, 6),
        bg_median_after=round(med_a, 6),
        bg_std_before=round(std_b, 6),
        bg_std_after=round(std_a, 6),
        bg_mad_before=round(mad_b, 6),
        bg_mad_after=round(mad_a, 6),
        bg_hf_before=round(hf_b, 6),
        bg_hf_after=round(hf_a, 6),
        neg_px_before=int(np.count_nonzero(raw < 0.0)),
        neg_px_after=int(np.count_nonzero(res.calibrated_bayer < 0.0)),
        fixed_stars_before=phot.fixed_thresh_star_count_before,
        fixed_stars_after=phot.fixed_thresh_star_count_after,
        fixed_flux_ratio=phot.fixed_aperture_flux_ratio_median,
        runtime_s=round(elapsed, 4),
    )
