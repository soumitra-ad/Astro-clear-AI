"""Level 5 tests for target-disjoint splits, reversible asinh transforms, and AI denoising."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from app.ml import (
    BayerDenoiser,
    CANONICAL_TARGET_MAP,
    SPLIT_ASSIGNMENT,
    assert_target_disjoint,
    bayer_to_4ch,
    build_model,
    ch4_to_bayer,
    classical_bilateral_bayer,
    decode_bayer_asinh,
    encode_bayer_asinh,
    get_split_files,
)
from app.ml.losses import neighbor2neighbor_loss
from app.processing import (
    AstroClearPipeline,
    CalibrationEngine,
    PipelineConfig,
    compute_preservation_metrics,
    estimate_background_noise,
)

DATASET_ROOT = Path(
    os.environ.get("ASTROCLEAR_DATASET_ROOT", "/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset")
)
CKPT_PATH = Path(__file__).resolve().parents[1] / "checkpoints" / "tiny_unet_bayer_n2n.pt"


def test_target_disjoint_splits_and_no_m33_leakage() -> None:
    assert_target_disjoint()
    assert SPLIT_ASSIGNMENT[CANONICAL_TARGET_MAP["M33"]] == "test"
    assert SPLIT_ASSIGNMENT[CANONICAL_TARGET_MAP["Traingulum"]] == "test"
    assert SPLIT_ASSIGNMENT[CANONICAL_TARGET_MAP["Dumbbell"]] == "test"
    assert SPLIT_ASSIGNMENT[CANONICAL_TARGET_MAP["M27_Dumbbell"]] == "test"

    if (DATASET_ROOT / "M33").is_dir():
        train_files = get_split_files(DATASET_ROOT, "train")
        val_files = get_split_files(DATASET_ROOT, "val")
        test_files = get_split_files(DATASET_ROOT, "test")
        assert len(train_files) == 560
        assert len(val_files) == 200
        assert len(test_files) == 240
        assert len(set(train_files) & set(val_files)) == 0
        assert len(set(train_files) & set(test_files)) == 0
        assert len(set(val_files) & set(test_files)) == 0
        # Ensure M33 Siril .fit duplicates/registered cubes are never included in train/val
        assert all(p.suffix.lower() == ".fits" for p in train_files + val_files + test_files)


def test_bayer_asinh_reversible_roundtrip() -> None:
    rng = np.random.default_rng(11)
    mosaic = rng.normal(0.03, 0.002, (128, 128)).astype(np.float32)
    mosaic[40:45, 40:45] = 0.92  # bright star near saturation

    arr4 = bayer_to_4ch(mosaic, "RGGB")
    z_5ch, meta = encode_bayer_asinh(arr4, "RGGB")
    assert z_5ch.shape == (5, 64, 64)
    assert np.all(np.isfinite(z_5ch))

    rebuilt4 = decode_bayer_asinh(z_5ch[:4], arr4, meta)
    rebuilt_mosaic = ch4_to_bayer(rebuilt4, "RGGB")
    np.testing.assert_allclose(rebuilt_mosaic, mosaic, atol=2e-5)


def test_models_and_neighbor2neighbor_loss_gradients() -> None:
    for arch in ("tiny_unet", "nafnet_lite"):
        model = build_model(arch, width=16)
        x = torch.randn(2, 5, 64, 64)
        out = model(x)
        assert out.shape == (2, 4, 64, 64)
        # Zero-initialized ending layer starts cleanly at identity on channels [:4]
        torch.testing.assert_close(out, x[:, :4], atol=1e-5, rtol=1e-5)

        loss, metrics = neighbor2neighbor_loss(model, x)
        assert torch.isfinite(loss)
        assert metrics["rec"] >= 0.0
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert len(grads) > 0


def test_tiled_bayer_denoiser_checkpoint_roundtrip_and_preservation(tmp_path: Path) -> None:
    rng = np.random.default_rng(77)
    clean = np.full((256, 256), 0.02, dtype=np.float32)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    clean += (0.04 * np.exp(-((yy - 128) ** 2 + (xx - 128) ** 2) / (2 * 16.0**2))).astype(np.float32)
    clean += (0.50 * np.exp(-((yy - 60) ** 2 + (xx - 60) ** 2) / (2 * 2.2**2))).astype(np.float32)
    noisy = (clean + rng.normal(0.0, 0.002, clean.shape)).astype(np.float32)
    snap = noisy.copy()

    # Save an identity-initialized tiny_unet checkpoint safely (weights_only=True compatible)
    model = build_model("tiny_unet", width=16)
    ckpt = tmp_path / "test_unet.pt"
    torch.save(model.state_dict(), ckpt)
    ckpt.with_suffix(".json").write_text('{"arch": "tiny_unet", "width": 16}', encoding="utf-8")

    den = BayerDenoiser(ckpt)
    out = den.denoise_bayer(noisy, bayerpat="RGGB", tile_size=64, overlap=16)
    np.testing.assert_array_equal(noisy, snap)
    assert out.shape == noisy.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, noisy, atol=1e-4)

    # Bilateral baseline also reduces noise cleanly on synthetic input
    bil = classical_bilateral_bayer(noisy, "RGGB", sigma_mult=1.2)
    _, _, hf_in = estimate_background_noise(noisy[::2, 1::2])
    _, _, hf_out = estimate_background_noise(bil[::2, 1::2])
    assert hf_out < hf_in


@pytest.mark.skipif(
    not (CKPT_PATH.is_file() and (DATASET_ROOT / "Calibration_frames").is_dir()),
    reason="Trained checkpoint or dataset root unavailable",
)
def test_trained_tiny_unet_on_heldout_m31_test_frame() -> None:
    cal_dir = DATASET_ROOT / "Calibration_frames"
    cal_eng = CalibrationEngine(
        cal_dir / "Master_Dark.fit",
        cal_dir / "Master_Flat.fit",
        cal_dir / "Master_Bias.fit",
    )
    pipe = AstroClearPipeline(calibrator=cal_eng)
    cfg = PipelineConfig(enable_calibration=True, background_method="poly2", enable_quality_assessment=False)
    m31_fp = sorted((DATASET_ROOT / "M31").glob("*.fits"))[0]
    base = pipe.process_file(m31_fp, cfg).restored_data

    den = BayerDenoiser(CKPT_PATH)
    out = den.denoise_bayer(base, "RGGB")
    metrics = compute_preservation_metrics(base, out, is_bayer=True, bayerpat="RGGB")
    assert metrics.bg_noise_hf_after < metrics.bg_noise_hf_before * 0.75
    assert metrics.bg_noise_mad_after < metrics.bg_noise_mad_before * 0.80
    assert abs(metrics.bg_median_after - metrics.bg_median_before) < 1e-4
    assert metrics.extended_source_flux_ratio is not None
    assert 0.95 <= metrics.extended_source_flux_ratio <= 1.06
