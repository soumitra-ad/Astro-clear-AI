"""Level 10 satellite/aircraft trail detection and harmonic inpainting evaluation."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from app.processing.bayer import split_rggb_bayer
from app.processing.trails import detect_and_mask_trails, inpaint_trail_mask
from photometry_metrics import evaluate_fixed_photometry


@dataclass
class SyntheticTrailEvalRow:
    frame_name: str
    scenario: str
    amplitude: float
    gt_trail_pixels: int
    pred_mask_pixels: int
    trails_detected: int
    precision: float
    recall: float
    f1_score: float
    iou: float
    unaffected_bitwise_equal: bool
    psnr_injected_db: float
    psnr_restored_db: float
    ssim_injected: float
    ssim_restored: float
    near_trail_fixed_flux_ratio: float | None
    runtime_detect_s: float
    runtime_inpaint_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RealTrailEvalRow:
    split: str
    frame_name: str
    kind: str  # "clean_control" or "real_trail_proxy"
    trails_detected: int
    confidences: list[float]
    reconstructed_pixel_count: int
    reconstructed_pct: float
    fixed_stars_before: int
    fixed_stars_after: int
    fixed_flux_ratio: float | None
    runtime_detect_s: float
    runtime_inpaint_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_psnr_ssim_g1(ref_img: np.ndarray, test_img: np.ndarray, bayerpat: str) -> tuple[float, float]:
    r_g1 = split_rggb_bayer(ref_img, bayerpat=bayerpat)["G1"].astype(np.float64)
    t_g1 = split_rggb_bayer(test_img, bayerpat=bayerpat)["G1"].astype(np.float64)
    p1, p99 = np.percentile(r_g1, [0.5, 99.9])
    scale = max(float(p99 - p1), 1e-4)
    r_norm = np.clip((r_g1 - p1) / scale, 0.0, 1.0)
    t_norm = np.clip((t_g1 - p1) / scale, 0.0, 1.0)
    psnr = float(peak_signal_noise_ratio(r_norm, t_norm, data_range=1.0))
    ssim = float(structural_similarity(r_norm, t_norm, data_range=1.0))
    return round(psnr, 3), round(ssim, 5)


def inject_synthetic_trail_copy(
    clean_img: np.ndarray,
    seed: int = 42,
    broken: bool = False,
    amplitude: float = 0.045,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(injected_copy, gt_core_mask)` on an in-memory copy without mutating `clean_img`."""
    rng = np.random.default_rng(seed)
    h, w = clean_img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if not broken:
        y0, x0 = float(h * 0.14), float(w * 0.10)
        y1, x1 = float(h * 0.88), float(w * 0.86)
    else:
        y0, x0 = float(h * 0.78), float(w * 0.12)
        y1, x1 = float(h * 0.22), float(w * 0.88)

    dy, dx = y1 - y0, x1 - x0
    length = float(np.hypot(dy, dx))
    ux, uy = dx / length, dy / length
    # Perpendicular distance and longitudinal coordinate
    t = (xx - x0) * ux + (yy - y0) * uy
    d = np.abs((xx - x0) * (-uy) + (yy - y0) * ux)

    in_seg = (t >= 0.0) & (t <= length) & (d <= 4.0)
    if broken:
        gap = (np.abs(t - 0.38 * length) < 70.0) | (np.abs(t - 0.69 * length) < 55.0)
        in_seg &= ~gap

    # Smooth Gaussian ridge profile across width (sigma=1.6 px -> full width ~4 px)
    mod = 1.0 + 0.15 * np.sin(t / 45.0)
    profile = amplitude * mod * np.exp(-(d**2) / (2.0 * 1.6**2))
    trail_signal = np.where(in_seg, profile, 0.0).astype(np.float32)
    trail_signal += rng.normal(0.0, amplitude * 0.04, clean_img.shape).astype(np.float32) * (in_seg.astype(np.float32))

    injected = (clean_img.astype(np.float32) + trail_signal).astype(np.float32)
    gt_core = (np.abs(trail_signal) > (amplitude * 0.20)) & in_seg
    return injected, gt_core


def evaluate_synthetic_trail_injection(
    clean_img: np.ndarray,
    bayerpat: str,
    frame_name: str,
    scenario: str,
    broken: bool,
    amplitude: float,
    seed: int = 42,
) -> tuple[SyntheticTrailEvalRow, np.ndarray, np.ndarray, np.ndarray]:
    """Inject a synthetic trail into a RAM copy and evaluate P/R/F1/IoU and ground-truth PSNR/SSIM."""
    injected, gt_core = inject_synthetic_trail_copy(
        clean_img, seed=seed, broken=broken, amplitude=amplitude
    )
    t0 = time.perf_counter()
    det = detect_and_mask_trails(injected, bayerpat=bayerpat)
    t_det = time.perf_counter() - t0

    t1 = time.perf_counter()
    inp = inpaint_trail_mask(injected, det.mask_full, is_bayer=True, bayerpat=bayerpat)
    t_inp = time.perf_counter() - t1

    pred = det.mask_full > 0
    # Core recall against GT core pixels; padded GT tolerance ribbon (3 px) for fair mask-width precision
    gt_ribbon = ndimage.binary_dilation(gt_core, iterations=3)
    tp_recall = int(np.count_nonzero(pred & gt_core))
    tp_prec = int(np.count_nonzero(pred & gt_ribbon))
    precision = float(tp_prec / max(int(np.count_nonzero(pred)), 1)) if np.any(pred) else 0.0
    recall = float(tp_recall / max(int(np.count_nonzero(gt_core)), 1))
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    iou = float(np.count_nonzero(pred & gt_ribbon) / max(int(np.count_nonzero(pred | gt_core)), 1))

    outside = ~pred
    bitwise_ok = bool(np.array_equal(injected[outside], inp.restored_image[outside]))

    psnr_inj, ssim_inj = _compute_psnr_ssim_g1(clean_img, injected, bayerpat=bayerpat)
    psnr_res, ssim_res = _compute_psnr_ssim_g1(clean_img, inp.restored_image, bayerpat=bayerpat)

    phot = evaluate_fixed_photometry(clean_img, inp.restored_image, bayerpat=bayerpat)

    row = SyntheticTrailEvalRow(
        frame_name=frame_name,
        scenario=scenario,
        amplitude=amplitude,
        gt_trail_pixels=int(np.count_nonzero(gt_core)),
        pred_mask_pixels=int(np.count_nonzero(pred)),
        trails_detected=len(det.candidates),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1_score=round(f1, 4),
        iou=round(iou, 4),
        unaffected_bitwise_equal=bitwise_ok,
        psnr_injected_db=psnr_inj,
        psnr_restored_db=psnr_res,
        ssim_injected=ssim_inj,
        ssim_restored=ssim_res,
        near_trail_fixed_flux_ratio=phot.fixed_aperture_flux_ratio_median,
        runtime_detect_s=round(t_det, 4),
        runtime_inpaint_s=round(t_inp, 4),
    )
    return row, injected, det.mask_full, inp.restored_image


def evaluate_real_trail_frame(
    bg_corrected_img: np.ndarray,
    bayerpat: str,
    split: str,
    frame_name: str,
    kind: str,
) -> RealTrailEvalRow:
    """Evaluate trail detection/restoration on clean real controls (FPR) and trail candidates (proxy)."""
    t0 = time.perf_counter()
    det = detect_and_mask_trails(bg_corrected_img, bayerpat=bayerpat)
    t_det = time.perf_counter() - t0

    t1 = time.perf_counter()
    inp = inpaint_trail_mask(bg_corrected_img, det.mask_full, is_bayer=True, bayerpat=bayerpat)
    t_inp = time.perf_counter() - t1

    phot = evaluate_fixed_photometry(bg_corrected_img, inp.restored_image, bayerpat=bayerpat)
    rec_px = int(inp.reconstructed_pixel_count)
    rec_pct = round(rec_px * 100.0 / float(bg_corrected_img.size), 5)

    return RealTrailEvalRow(
        split=split,
        frame_name=frame_name,
        kind=kind,
        trails_detected=len(det.candidates),
        confidences=[round(float(c.confidence), 4) for c in det.candidates],
        reconstructed_pixel_count=rec_px,
        reconstructed_pct=rec_pct,
        fixed_stars_before=phot.fixed_thresh_star_count_before,
        fixed_stars_after=phot.fixed_thresh_star_count_after,
        fixed_flux_ratio=phot.fixed_aperture_flux_ratio_median,
        runtime_detect_s=round(t_det, 4),
        runtime_inpaint_s=round(t_inp, 4),
    )
