"""Level 10 evaluation framework unit & synthetic integration tests."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parents[2] / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from app.services.denoiser_service import DenoiserService
from denoising_metrics import evaluate_denoiser_on_restored, evaluate_reference_psnr_ssim
from photometry_metrics import evaluate_fixed_photometry
from trail_metrics import evaluate_synthetic_trail_injection


def _make_synthetic_bayer(shape: tuple[int, int] = (256, 256), seed: int = 42, noise_std: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    clean = np.full(shape, 0.04, dtype=np.float32)
    for _ in range(35):
        sy = float(rng.uniform(20, shape[0] - 20))
        sx = float(rng.uniform(20, shape[1] - 20))
        amp = float(rng.uniform(0.05, 0.50))
        clean += (amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.9**2))).astype(np.float32)
    noisy = (clean + rng.normal(0.0, noise_std, shape)).astype(np.float32)
    return clean, noisy


def test_fixed_photometry_detects_dynamic_threshold_bias() -> None:
    """Verify fixed-aperture photometry avoids artificial flux inflation caused by noise smoothing."""
    clean, noisy = _make_synthetic_bayer((256, 256), seed=11, noise_std=0.003)
    # Apply classical bilateral denoising (shrinks bg_hf, keeps aperture star flux ~0.99x)
    denoiser = DenoiserService(Path("nonexistent.pt"))
    den, _ = denoiser.apply(noisy, mode="classical_bilateral", bayerpat="RGGB")

    res = evaluate_fixed_photometry(noisy, den, bayerpat="RGGB")
    assert res.fixed_aperture_matched_count >= 15
    assert res.fixed_aperture_flux_ratio_median is not None
    assert 0.90 <= res.fixed_aperture_flux_ratio_median <= 1.03
    assert clean.shape == noisy.shape


def test_synthetic_trail_injection_metrics_and_bitwise_outside_mask() -> None:
    clean, noisy = _make_synthetic_bayer((512, 512), seed=22, noise_std=0.0012)
    row, injected, pred_mask, restored = evaluate_synthetic_trail_injection(
        noisy,
        bayerpat="RGGB",
        frame_name="synthetic_unit.fits",
        scenario="straight_unit",
        broken=False,
        amplitude=0.045,
        seed=42,
    )
    assert row.trails_detected >= 1
    assert row.recall > 0.85
    assert row.precision > 0.50
    assert row.f1_score > 0.65
    assert row.unaffected_bitwise_equal is True
    assert row.psnr_restored_db > row.psnr_injected_db
    assert injected.shape == restored.shape == pred_mask.shape


def test_denoising_evaluation_and_reference_psnr_ssim(tmp_path: Path) -> None:
    clean, noisy = _make_synthetic_bayer((128, 128), seed=33, noise_std=0.002)
    denoiser = DenoiserService(tmp_path / "missing.pt")

    row_off, _ = evaluate_denoiser_on_restored(
        noisy, bayerpat="RGGB", split="test", frame_name="syn.fits", mode="off", denoiser=denoiser
    )
    row_bilat, _ = evaluate_denoiser_on_restored(
        noisy, bayerpat="RGGB", split="test", frame_name="syn.fits", mode="classical_bilateral", denoiser=denoiser
    )
    assert row_off.fixed_flux_ratio_median == 1.0
    assert row_bilat.bg_hf_after < row_off.bg_hf_after

    ref_row = evaluate_reference_psnr_ssim(
        "unit_ref", noisy_bayer=noisy, clean_ref_bayer=clean, bayerpat="RGGB", mode="classical_bilateral", denoiser=denoiser, interior_margin=8
    )
    assert ref_row.linear_psnr_db > 30.0
    assert 0.8 < ref_row.linear_ssim <= 1.0
