"""Level 4 tests for classical background correction, trail detection/removal, and pipeline."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from app.processing import (
    AstroClearPipeline,
    CalibrationEngine,
    PipelineConfig,
    compute_preservation_metrics,
    correct_background,
    detect_and_mask_trails,
    inpaint_trail_mask,
    load_fits,
    save_fits,
    split_rggb_bayer,
)

DATASET_ROOT = Path(
    os.environ.get("ASTROCLEAR_DATASET_ROOT", "/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset")
)


def _make_header(**overrides: object) -> fits.Header:
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = 256
    hdr["NAXIS2"] = 256
    hdr["XBINNING"] = 1
    hdr["YBINNING"] = 1
    hdr["BAYERPAT"] = "RGGB"
    hdr["INSTRUME"] = "ZWO ASI533MC Pro"
    hdr["GAIN"] = 200
    hdr["OFFSET"] = 70
    hdr["EXPTIME"] = 60.0
    hdr["CCD-TEMP"] = -10.0
    hdr["FOCALLEN"] = 845.0
    hdr["SITELAT"] = 35.33
    for k, v in overrides.items():
        hdr[k] = v
    return hdr


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def test_background_gradient_vignetting_and_extended_nebula_preservation() -> None:
    rng = np.random.default_rng(101)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / float(h) - 0.5
    xn = xx / float(w) - 0.5

    # Smooth sky gradient + radial vignetting + zero-mean read noise
    gradient = 0.04 + 0.03 * xn + 0.02 * yn - 0.015 * (xn**2 + yn**2)
    noise = rng.normal(0.0, 0.0015, (h, w)).astype(np.float32)

    # Extended galaxy/nebula at center + bright and faint stars
    nebula = 0.05 * np.exp(-((yy - 128.0) ** 2 + (xx - 128.0) ** 2) / (2.0 * 24.0**2))
    bright_star = 0.45 * np.exp(-((yy - 45.0) ** 2 + (xx - 55.0) ** 2) / (2.0 * 2.0**2))
    faint_star = 0.015 * np.exp(-((yy - 200.0) ** 2 + (xx - 180.0) ** 2) / (2.0 * 2.0**2))

    raw = (gradient + noise + nebula + bright_star + faint_star).astype(np.float32)
    res = correct_background(raw, is_bayer=True, bayerpat="RGGB", method="poly2", target_pedestal=None, clip_negative=False)

    assert res.background_model.shape == raw.shape
    assert res.post_gradient_snr < res.pre_gradient_snr * 0.25
    assert res.post_gradient_ptp < res.pre_gradient_ptp * 0.25

    metrics = compute_preservation_metrics(
        raw, res.corrected, is_bayer=True, bayerpat="RGGB", source_mask=res.source_mask
    )
    assert metrics.extended_source_flux_ratio is not None
    assert 0.90 <= metrics.extended_source_flux_ratio <= 1.10
    assert metrics.median_star_flux_ratio is not None
    assert 0.92 <= metrics.median_star_flux_ratio <= 1.08

    # Negative-pixel preservation when target_pedestal shifts sky near zero
    res_low = correct_background(raw, is_bayer=True, bayerpat="RGGB", method="poly2", target_pedestal=0.0005, clip_negative=False)
    assert res_low.negative_pixel_count > 0


def test_straight_and_broken_trail_detection_precision_recall_and_inpainting() -> None:
    rng = np.random.default_rng(202)
    h, w = 512, 512
    img = rng.normal(0.04, 0.0012, (h, w)).astype(np.float32)

    # Plant synthetic diagonal trail broken by a crossing star gap near center
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Line from (60, 40) to (450, 430)
    dy, dx = 390.0, 390.0
    norm = np.hypot(dy, dx)
    vy, vx = dy / norm, dx / norm
    t = (yy - 60.0) * vy + (xx - 40.0) * vx
    d_perp = np.abs(-(xx - 40.0) * vy + (yy - 60.0) * vx)
    gt_trail = (t >= 0.0) & (t <= norm) & (d_perp <= 2.2)
    # Break trail around midpoint (simulating crossing star occlusion)
    broken_gap = (t >= 230.0) & (t <= 285.0)
    trail_signal = np.where(gt_trail & (~broken_gap), 0.035 * np.exp(-(d_perp**2) / 2.0), 0.0)
    crossing_star = 0.75 * np.exp(-((yy - 245.0) ** 2 + (xx - 225.0) ** 2) / (2.0 * 3.0**2))
    img = (img + trail_signal + crossing_star).astype(np.float32)

    det = detect_and_mask_trails(img, is_bayer=True, bayerpat="RGGB", snr_thresh=3.8, min_length_px=200.0)
    assert det.trail_detected is True
    assert det.trail_count == 1
    assert det.max_confidence > 0.6

    # Ground-truth trail pixel recall (ribbon covers the thin trail core)
    tp = int(np.count_nonzero(det.mask_full & gt_trail))
    recall = tp / max(1, int(np.count_nonzero(gt_trail)))
    # Ribbon is intentionally padded (half_w=6), so verify ribbon stays strictly along the line
    gt_ribbon = (t >= -10.0) & (t <= norm + 10.0) & (d_perp <= 8.0)
    precision_ribbon = int(np.count_nonzero(det.mask_full & gt_ribbon)) / max(1, det.masked_pixel_count)
    assert recall >= 0.80
    assert precision_ribbon >= 0.90

    # Bayer-aware harmonic inpainting preserves unaffected pixels bit-for-bit
    rem = inpaint_trail_mask(img, det.mask_full, is_bayer=True, bayerpat="RGGB", candidates=det.candidates)
    np.testing.assert_array_equal(rem.restored_image[~det.mask_full], img[~det.mask_full])
    assert rem.reconstructed_pixel_count == det.masked_pixel_count
    assert sum(rem.per_channel_reconstructed_counts.values()) == rem.reconstructed_pixel_count
    assert len(rem.reconstructed_regions) == 1
    # Trail amplitude away from crossing star drops to sky level
    dist_star = np.hypot(yy - 245.0, xx - 225.0)
    non_star_trail = det.mask_full & (dist_star > 20.0)
    assert float(np.median(rem.restored_image[non_star_trail])) == pytest.approx(0.04, abs=0.002)
    assert float(np.percentile(rem.restored_image[non_star_trail], 99)) < 0.046


def test_star_rich_cluster_and_diffraction_spikes_no_false_trails() -> None:
    rng = np.random.default_rng(303)
    h, w = 512, 512
    img = rng.normal(0.03, 0.0012, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Add 250 random cluster stars + 2 bright stars with Newtonian 4-vane diffraction spikes
    for _ in range(250):
        sy = float(rng.uniform(20, h - 20))
        sx = float(rng.uniform(20, w - 20))
        amp = float(rng.uniform(0.03, 0.45))
        img += (amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.8**2))).astype(np.float32)

    # Bright star with short horizontal/vertical diffraction spikes (<= 35 px)
    img += (0.85 * np.exp(-((yy - 256.0) ** 2 + (xx - 256.0) ** 2) / (2.0 * 3.0**2))).astype(np.float32)
    img[255:257, 220:292] += 0.12
    img[220:292, 255:257] += 0.12

    det = detect_and_mask_trails(img, is_bayer=True, bayerpat="RGGB", snr_thresh=3.8, min_length_px=240.0)
    assert det.trail_detected is False
    assert det.trail_count == 0
    assert det.masked_pixel_count == 0


def test_bayer_inpainting_channel_isolation() -> None:
    rng = np.random.default_rng(404)
    img = rng.normal(0.05, 0.001, (64, 64)).astype(np.float32)
    # Distinct baseline levels per Bayer channel to verify zero cross-color bleeding
    img[0::2, 0::2] += 0.05  # R = 0.10
    img[1::2, 1::2] += 0.15  # B = 0.20

    mask = np.zeros((64, 64), dtype=bool)
    mask[28:34, 10:54] = True
    img[mask] = 0.90  # corrupted strip

    rem = inpaint_trail_mask(img, mask, is_bayer=True, bayerpat="RGGB", n_iters=40)
    planes = split_rggb_bayer(rem.restored_image, "RGGB")
    m_planes = split_rggb_bayer(mask.astype(np.uint8), "RGGB")
    assert float(np.median(planes["R"][m_planes["R"] > 0])) == pytest.approx(0.10, abs=0.01)
    assert float(np.median(planes["G1"][m_planes["G1"] > 0])) == pytest.approx(0.05, abs=0.01)
    assert float(np.median(planes["B"][m_planes["B"] > 0])) == pytest.approx(0.20, abs=0.01)


def test_pipeline_stage_toggles_calibration_status_and_outputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(505)
    raw = rng.normal(0.08, 0.0015, (256, 256)).astype(np.float32)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
    raw += (0.02 * (xx / 256.0)).astype(np.float32)
    raw_hdr = _make_header()
    raw_p = save_fits(tmp_path / "raw_sub.fits", raw, raw_hdr)
    raw_hash = _sha256(raw_p)

    # 1. Uncalibrated mode (calibration disabled)
    pipe_uncal = AstroClearPipeline(calibrator=None)
    res_uncal = pipe_uncal.process_file(
        raw_p,
        config=PipelineConfig(enable_calibration=False, enable_trail_detection=False),
        output_dir=tmp_path / "out_uncal",
    )
    assert res_uncal.calibration_status == "UNCALIBRATED"
    assert Path(res_uncal.output_paths["background_model_fits"]).is_file()
    assert Path(res_uncal.output_paths["restored_fits"]).is_file()
    assert Path(res_uncal.output_paths["audit_json"]).is_file()
    assert _sha256(raw_p) == raw_hash

    # 2. Partially calibrated mode (bias + flat without dark)
    bias_p = save_fits(tmp_path / "bias.fit", np.full((256, 256), 0.04, dtype=np.float32), _make_header(EXPTIME=0.000032))
    flat_p = save_fits(tmp_path / "flat.fit", np.full((256, 256), 0.44, dtype=np.float32), _make_header(EXPTIME=0.05))
    cal_eng = CalibrationEngine(master_bias_path=bias_p, master_flat_path=flat_p, repair_hot_pixels=True)
    pipe_part = AstroClearPipeline(calibrator=cal_eng)
    res_part = pipe_part.process_file(raw_p, config=PipelineConfig(enable_background_correction=False, enable_trail_detection=False))
    assert res_part.calibration_status == "PARTIALLY_CALIBRATED"
    # Calibrated data must remain distinct from uncalibrated input
    assert float(np.median(res_part.calibrated_data)) < float(np.median(raw)) - 0.03


@pytest.mark.skipif(not (DATASET_ROOT / "Calibration_frames").is_dir(), reason="Dataset root unavailable")
def test_real_fits_restoration_trails_and_clean_controls(tmp_path: Path) -> None:
    cal_dir = DATASET_ROOT / "Calibration_frames"
    cal_eng = CalibrationEngine(
        master_dark_path=cal_dir / "Master_Dark.fit",
        master_flat_path=cal_dir / "Master_Flat.fit",
        master_bias_path=cal_dir / "Master_Bias.fit",
        dark_mode="auto",
        repair_hot_pixels=True,
    )
    pipe = AstroClearPipeline(calibrator=cal_eng)
    cfg = PipelineConfig(enable_calibration=True, strict_calibration=True, background_method="poly2")

    # 1. Clean frames (including M82 edge-on galaxy & M13 dense cluster) -> 0 false trails
    clean_frames = [
        sorted((DATASET_ROOT / "M101").glob("*.fits"))[0],
        sorted((DATASET_ROOT / "M82").glob("*.fits"))[0],
        sorted((DATASET_ROOT / "M13").glob("*.fits"))[0],
        sorted((DATASET_ROOT / "Lagoon").glob("*.fits"))[0],
    ]
    for fp in clean_frames:
        res = pipe.process_file(fp, config=cfg)
        assert res.calibration_status == "PARTIALLY_CALIBRATED"
        assert res.trail_detection is not None
        assert res.trail_detection.trail_count == 0, f"False trail on clean frame {fp.name}"
        assert res.preservation_metrics is not None
        assert res.preservation_metrics.gradient_snr_after < res.preservation_metrics.gradient_snr_before
        assert res.preservation_metrics.reconstructed_pixel_count == 0

    # 2. Confirmed trail frames: M31_0017 (single trail), M13_0031 (double parallel trails), M82_0014 (trail + galaxy)
    trail_cases = [
        (sorted((DATASET_ROOT / "M31").glob("*.fits"))[17], 1),
        (sorted((DATASET_ROOT / "M13").glob("*.fits"))[31], 2),
        (sorted((DATASET_ROOT / "M82").glob("*.fits"))[14], 1),
    ]
    for fp, min_trails in trail_cases:
        h_before = _sha256(fp)
        out_dir = tmp_path / fp.parent.name
        res = pipe.process_file(fp, config=cfg, output_dir=out_dir)
        assert _sha256(fp) == h_before
        assert res.trail_detection is not None
        assert res.trail_detection.trail_count >= min_trails, f"Missed trail on {fp.name}"
        assert res.trail_removal is not None
        assert res.trail_removal.reconstructed_pixel_count > 0
        # Unaffected pixels in restored_data match post-background image exactly
        bg_corr = res.background_result.corrected
        mask = res.reconstructed_mask
        np.testing.assert_array_equal(res.restored_data[~mask], bg_corr[~mask])
        assert Path(res.output_paths["trail_mask_fits"]).is_file()
        assert Path(res.output_paths["background_model_fits"]).is_file()
        assert Path(res.output_paths["audit_json"]).is_file()
