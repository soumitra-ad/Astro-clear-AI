"""Level 10 denoising comparison and photometric artifact investigation module."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from app.processing.bayer import split_rggb_bayer
from app.processing.metrics import compute_preservation_metrics
from app.processing.stars import detect_stars
from app.services.denoiser_service import DenoiseMode, DenoiserService
from photometry_metrics import evaluate_fixed_photometry


@dataclass
class DenoisingEvalRow:
    split: str
    frame_name: str
    mode: str
    bg_mad_before: float
    bg_mad_after: float
    bg_mad_reduction_x: float
    bg_hf_before: float
    bg_hf_after: float
    bg_hf_reduction_x: float
    dynamic_stars_before: int
    dynamic_stars_after: int
    dynamic_flux_ratio: float | None
    fixed_stars_before: int
    fixed_stars_after: int
    fixed_new_detections: int
    unmatched_before_sources: int
    invalid_measurement_count: int
    fixed_matched_count: int
    fixed_flux_ratio_median: float | None
    flux_ratio_uncertainty: float | None
    fixed_faint_ratio: float | None
    fixed_medium_ratio: float | None
    fixed_bright_ratio: float | None
    fixed_p10_ratio: float | None
    fixed_p90_ratio: float | None
    fwhm_before_px: float
    fwhm_after_px: float
    extended_source_flux_ratio: float | None
    runtime_s: float
    peak_tracemalloc_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ReferencePsnrSsimRow:
    benchmark: str
    mode: str
    bg_hf: float
    linear_psnr_db: float
    linear_ssim: float
    asinh_psnr_db: float
    asinh_ssim: float
    fixed_flux_ratio: float | None
    runtime_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_denoiser_on_restored(
    restored_baseline: np.ndarray,
    bayerpat: str,
    split: str,
    frame_name: str,
    mode: DenoiseMode,
    denoiser: DenoiserService,
    reconstructed_mask: np.ndarray | None = None,
    source_mask: np.ndarray | None = None,
) -> tuple[DenoisingEvalRow, np.ndarray]:
    """Run one denoising mode on an identical Level 4 baseline and measure all metrics."""
    tracemalloc.start()
    t0 = time.perf_counter()
    out, _ = denoiser.apply(restored_baseline, mode=mode, bayerpat=bayerpat)
    elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    pres = compute_preservation_metrics(
        before_img=restored_baseline,
        after_img=out,
        is_bayer=True,
        bayerpat=bayerpat,
        reconstructed_mask=reconstructed_mask,
        source_mask=source_mask,
    )
    phot = evaluate_fixed_photometry(restored_baseline, out, bayerpat=bayerpat)

    return (
        DenoisingEvalRow(
            split=split,
            frame_name=frame_name,
            mode=mode,
            bg_mad_before=pres.bg_noise_mad_before,
            bg_mad_after=pres.bg_noise_mad_after,
            bg_mad_reduction_x=round(pres.bg_noise_mad_before / max(pres.bg_noise_mad_after, 1e-8), 3),
            bg_hf_before=pres.bg_noise_hf_before,
            bg_hf_after=pres.bg_noise_hf_after,
            bg_hf_reduction_x=round(pres.bg_noise_hf_before / max(pres.bg_noise_hf_after, 1e-8), 3),
            dynamic_stars_before=phot.dynamic_star_count_before,
            dynamic_stars_after=phot.dynamic_star_count_after,
            dynamic_flux_ratio=phot.dynamic_flux_ratio_median,
            fixed_stars_before=phot.fixed_thresh_star_count_before,
            fixed_stars_after=phot.fixed_thresh_star_count_after,
            fixed_new_detections=phot.fixed_thresh_new_detections,
            unmatched_before_sources=phot.unmatched_before_sources,
            invalid_measurement_count=phot.invalid_measurement_count,
            fixed_matched_count=phot.fixed_aperture_matched_count,
            fixed_flux_ratio_median=phot.fixed_aperture_flux_ratio_median,
            flux_ratio_uncertainty=phot.flux_ratio_uncertainty,
            fixed_faint_ratio=phot.fixed_aperture_faint_ratio,
            fixed_medium_ratio=phot.fixed_aperture_medium_ratio,
            fixed_bright_ratio=phot.fixed_aperture_bright_ratio,
            fixed_p10_ratio=phot.fixed_aperture_p10_ratio,
            fixed_p90_ratio=phot.fixed_aperture_p90_ratio,
            fwhm_before_px=pres.fwhm_before_px,
            fwhm_after_px=pres.fwhm_after_px,
            extended_source_flux_ratio=pres.extended_source_flux_ratio,
            runtime_s=round(elapsed, 4),
            peak_tracemalloc_mb=round(peak_bytes / (1024 * 1024), 2),
        ),
        out,
    )


def evaluate_reference_psnr_ssim(
    benchmark_name: str,
    noisy_bayer: np.ndarray,
    clean_ref_bayer: np.ndarray,
    bayerpat: str,
    mode: DenoiseMode,
    denoiser: DenoiserService,
    interior_margin: int = 128,
) -> ReferencePsnrSsimRow:
    """Compute legitimate PSNR/SSIM ONLY where a valid reference exists (e.g. M33 stack or synthetic ref)."""
    t0 = time.perf_counter()
    denoised, _ = denoiser.apply(noisy_bayer, mode=mode, bayerpat=bayerpat)
    elapsed = time.perf_counter() - t0

    ref_g1 = split_rggb_bayer(clean_ref_bayer, bayerpat=bayerpat)["G1"].astype(np.float64)
    out_g1 = split_rggb_bayer(denoised, bayerpat=bayerpat)["G1"].astype(np.float64)

    if interior_margin > 0 and ref_g1.shape[0] > 3 * interior_margin and ref_g1.shape[1] > 3 * interior_margin:
        m = interior_margin // 2
        ref_g1 = ref_g1[m:-m, m:-m]
        out_g1 = out_g1[m:-m, m:-m]

    # Exclude zeroed alignment border pixels explicitly
    valid_mask = ref_g1 > 0.0
    if not np.all(valid_mask):
        ys, xs = np.where(valid_mask)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        ref_g1 = ref_g1[y0:y1, x0:x1]
        out_g1 = out_g1[y0:y1, x0:x1]

    # Align additive zero-point sky offset cleanly before PSNR/SSIM
    out_g1 = out_g1 - (float(np.median(out_g1)) - float(np.median(ref_g1)))

    # 1. Full linear [0, 1] PSNR/SSIM
    r_lin = np.clip(ref_g1, 0.0, 1.0)
    o_lin = np.clip(out_g1, 0.0, 1.0)
    lin_psnr = float(peak_signal_noise_ratio(r_lin, o_lin, data_range=1.0))
    lin_ssim = float(structural_similarity(r_lin, o_lin, data_range=1.0))

    # 2. Stretched perceptual asinh PSNR/SSIM emphasizing faint background + nebula signal
    med = float(np.median(ref_g1))
    mad = max(float(np.median(np.abs(ref_g1 - med))) * 1.4826, 1e-5)
    r_as = np.arcsinh((ref_g1 - med) / (2.0 * mad))
    o_as = np.arcsinh((out_g1 - med) / (2.0 * mad))
    lo, hi = float(np.percentile(r_as, 0.5)), float(np.percentile(r_as, 99.5))
    dr = max(hi - lo, 1e-4)
    r_as_n = np.clip((r_as - lo) / dr, 0.0, 1.0)
    o_as_n = np.clip((o_as - lo) / dr, 0.0, 1.0)
    as_psnr = float(peak_signal_noise_ratio(r_as_n, o_as_n, data_range=1.0))
    as_ssim = float(structural_similarity(r_as_n, o_as_n, data_range=1.0))

    # Fixed photometry against the noisy baseline
    phot = evaluate_fixed_photometry(noisy_bayer, denoised, bayerpat=bayerpat)
    st_out = detect_stars(denoised, bayerpat=bayerpat, max_stars_recorded=10)

    return ReferencePsnrSsimRow(
        benchmark=benchmark_name,
        mode=mode,
        bg_hf=st_out.bg_noise_hf,
        linear_psnr_db=round(lin_psnr, 3),
        linear_ssim=round(lin_ssim, 5),
        asinh_psnr_db=round(as_psnr, 3),
        asinh_ssim=round(as_ssim, 5),
        fixed_flux_ratio=phot.fixed_aperture_flux_ratio_median,
        runtime_s=round(elapsed, 4),
    )
