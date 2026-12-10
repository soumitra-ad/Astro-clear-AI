"""Level 3 unit and real-FITS integration tests for AstroClearAI calibration engine."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from app.processing import (
    CalibrationCompatibilityError,
    CalibrationEngine,
    FitsValidationError,
    check_calibration_compatibility,
    debayer_bilinear,
    detect_and_repair_hot_pixels,
    detect_stars,
    load_fits,
    merge_rggb_bayer,
    prepare_master_flat,
    save_fits,
    split_rggb_bayer,
)

DATASET_ROOT = Path(
    os.environ.get("ASTROCLEAR_DATASET_ROOT", "/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset")
)


def _make_header(**overrides: object) -> fits.Header:
    hdr = fits.Header()
    hdr["NAXIS"] = 2
    hdr["NAXIS1"] = 64
    hdr["NAXIS2"] = 64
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
    hdr["RA"] = 210.802
    hdr["DEC"] = 54.349
    for k, v in overrides.items():
        hdr[k] = v
    return hdr


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def test_bayer_rggb_roundtrip_and_debayer_flux() -> None:
    rng = np.random.default_rng(7)
    mosaic = rng.uniform(0.05, 0.25, (64, 64)).astype(np.float32)
    planes = split_rggb_bayer(mosaic, bayerpat="RGGB")
    assert set(planes.keys()) == {"R", "G1", "G2", "B"}
    assert planes["R"].shape == (32, 32)
    rebuilt = merge_rggb_bayer(planes, bayerpat="RGGB")
    np.testing.assert_array_equal(mosaic, rebuilt)

    # Constant value across Bayer mosaic must debayer to the same flux
    uniform = np.full((32, 32), 0.18, dtype=np.float32)
    rgb = debayer_bilinear(uniform, bayerpat="RGGB")
    assert rgb.shape == (32, 32, 3)
    np.testing.assert_allclose(rgb, 0.18, atol=1e-5)


def test_bias_only_subtraction_numerical(tmp_path: Path) -> None:
    hdr = _make_header()
    bias = np.full((64, 64), 0.04, dtype=np.float32)
    light = np.full((64, 64), 0.15, dtype=np.float32)
    bias_path = save_fits(tmp_path / "bias.fit", bias, _make_header(EXPTIME=0.000032))

    engine = CalibrationEngine(master_bias_path=bias_path, repair_hot_pixels=False)
    res = engine.calibrate_array(light, hdr, measure_stars=False)
    np.testing.assert_allclose(res.calibrated_bayer, 0.11, atol=1e-6)
    assert res.audit.pedestal_subtracted == pytest.approx(0.04, abs=1e-6)


def test_dark_bias_pedestal_never_double_subtracted(tmp_path: Path) -> None:
    hdr = _make_header()
    bias = np.full((64, 64), 0.04, dtype=np.float32)
    # Case A: Master_Dark includes the 0.04 bias pedestal + 0.005 dark signal
    dark_with_bias = np.full((64, 64), 0.045, dtype=np.float32)
    # Matching hot pixels on both dark and light so pixelwise ccdproc dark runs
    hot_coords = [(10, 10), (20, 20), (30, 30), (40, 40)]
    light = np.full((64, 64), 0.15, dtype=np.float32)
    for y, x in hot_coords:
        dark_with_bias[y, x] = 0.50
        light[y, x] = 0.605

    bias_p = save_fits(tmp_path / "bias.fit", bias, _make_header(EXPTIME=0.000032))
    dark_p = save_fits(tmp_path / "dark.fit", dark_with_bias, _make_header(EXPTIME=60.0))

    engine = CalibrationEngine(
        master_dark_path=dark_p,
        master_bias_path=bias_p,
        dark_mode="auto",
        repair_hot_pixels=False,
    )
    res = engine.calibrate_array(light, hdr, measure_stars=False)
    assert res.audit.bias_pedestal_included_in_dark is True
    # 0.15 - 0.045 = 0.105 (NOT 0.15 - 0.04 - 0.045 = 0.065!)
    np.testing.assert_allclose(res.calibrated_bayer[5, 5], 0.105, atol=1e-5)
    np.testing.assert_allclose(res.calibrated_bayer[10, 10], 0.105, atol=1e-5)

    # Case B: Master_Dark already bias-subtracted (median 0.005 vs bias 0.04)
    dark_no_bias = np.full((64, 64), 0.005, dtype=np.float32)
    for y, x in hot_coords:
        dark_no_bias[y, x] = 0.46
    dark_nb_p = save_fits(tmp_path / "dark_nb.fit", dark_no_bias, _make_header(EXPTIME=60.0))

    engine_nb = CalibrationEngine(
        master_dark_path=dark_nb_p,
        master_bias_path=bias_p,
        dark_mode="auto",
        repair_hot_pixels=False,
    )
    res_nb = engine_nb.calibrate_array(light, hdr, measure_stars=False)
    assert res_nb.audit.bias_pedestal_included_in_dark is False
    # 0.15 - 0.04 (bias) - 0.005 (dark) = 0.105
    np.testing.assert_allclose(res_nb.calibrated_bayer[5, 5], 0.105, atol=1e-5)


def test_flat_bias_correction_normalization_and_vignetting_removal(tmp_path: Path) -> None:
    # Build synthetic vignetted flat with bias pedestal 0.04 and asymmetric R/G/B gain
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    vignette = 1.0 - 0.4 * (((yy - 32.0) ** 2 + (xx - 32.0) ** 2) / (32.0**2 * 2.0))
    bias = np.full((64, 64), 0.04, dtype=np.float32)

    flat = np.zeros((64, 64), dtype=np.float32)
    flat[0::2, 0::2] = 0.04 + 0.30 * vignette[0::2, 0::2]  # R
    flat[0::2, 1::2] = 0.04 + 0.50 * vignette[0::2, 1::2]  # G1
    flat[1::2, 0::2] = 0.04 + 0.50 * vignette[1::2, 0::2]  # G2
    flat[1::2, 1::2] = 0.04 + 0.40 * vignette[1::2, 1::2]  # B

    flat_norm, stats = prepare_master_flat(flat, master_bias=bias, bayerpat="RGGB")
    assert stats["bias_subtracted"] is True
    for ch, pl in split_rggb_bayer(flat_norm, "RGGB").items():
        assert float(np.median(pl)) == pytest.approx(1.0, abs=1e-5), f"{ch} median not 1.0"

    # Vignetted light (signal 0.20 * vignette + 0.04 bias) should flatten to uniform per-channel signal
    light = np.zeros((64, 64), dtype=np.float32)
    light[0::2, 0::2] = 0.04 + 0.12 * vignette[0::2, 0::2]
    light[0::2, 1::2] = 0.04 + 0.20 * vignette[0::2, 1::2]
    light[1::2, 0::2] = 0.04 + 0.20 * vignette[1::2, 0::2]
    light[1::2, 1::2] = 0.04 + 0.16 * vignette[1::2, 1::2]

    bias_p = save_fits(tmp_path / "bias.fit", bias, _make_header(EXPTIME=0.000032))
    flat_p = save_fits(tmp_path / "flat.fit", flat, _make_header(EXPTIME=0.05))
    engine = CalibrationEngine(
        master_bias_path=bias_p,
        master_flat_path=flat_p,
        repair_hot_pixels=False,
    )
    res = engine.calibrate_array(light, _make_header(), measure_stars=False)
    cal_planes = split_rggb_bayer(res.calibrated_bayer, "RGGB")
    # Every subplane should now be flat across center and corners (std ~ 0)
    for ch, pl in cal_planes.items():
        assert float(np.std(pl)) < 1e-5, f"{ch} vignetting not removed cleanly"


def test_hot_pixel_repair_preserves_stars() -> None:
    rng = np.random.default_rng(123)
    img = rng.normal(0.05, 0.001, (64, 64)).astype(np.float32)
    # Isolated 1-pixel hot spikes on R(10,10) and B(21,21)
    img[10, 10] = 0.90
    img[21, 21] = 0.85
    # Real star centered around (40,40) spanning multiple same-color neighbors
    yy, xx = np.mgrid[0:64, 0:64]
    star = 0.60 * np.exp(-((yy - 40.0) ** 2 + (xx - 40.0) ** 2) / (2.0 * 2.2**2))
    img += star.astype(np.float32)

    hp = detect_and_repair_hot_pixels(img, bayerpat="RGGB")
    assert hp.mask[10, 10]
    assert hp.mask[21, 21]
    assert hp.repaired_image[10, 10] < 0.07
    assert hp.repaired_image[21, 21] < 0.07
    # Star core must NOT be clipped as hot pixels
    assert not hp.mask[40, 40]
    assert hp.repaired_image[40, 40] > 0.55
    assert hp.repaired_count == 2
    assert hp.per_channel_counts["R"] == 1
    assert hp.per_channel_counts["B"] == 1


def test_incompatible_calibration_rejection_and_missing_files(tmp_path: Path) -> None:
    light_hdr = _make_header()
    bad_gain = _make_header(GAIN=100)
    bad_exp = _make_header(EXPTIME=120.0)
    bad_fl = _make_header(FOCALLEN=1000.0)

    assert not check_calibration_compatibility(light_hdr, bad_gain, "DARK").is_usable
    assert not check_calibration_compatibility(light_hdr, bad_exp, "DARK").is_usable
    assert not check_calibration_compatibility(light_hdr, bad_fl, "FLAT").is_usable

    dark_p = save_fits(tmp_path / "bad_dark.fit", np.full((64, 64), 0.04, dtype=np.float32), bad_exp)
    engine = CalibrationEngine(master_dark_path=dark_p, repair_hot_pixels=False)

    with pytest.raises(CalibrationCompatibilityError, match="EXPTIME mismatch"):
        engine.calibrate_array(np.full((64, 64), 0.1, dtype=np.float32), light_hdr, strict_incompatible=True)

    # Non-strict skips incompatible master and logs limitation instead of forcing calibration
    res = engine.calibrate_array(
        np.full((64, 64), 0.1, dtype=np.float32), light_hdr, strict_incompatible=False, measure_stars=False
    )
    assert any("SKIPPED Master_Dark" in item for item in res.audit.scientific_limitations)
    np.testing.assert_allclose(res.calibrated_bayer, 0.1, atol=1e-6)

    with pytest.raises(FitsValidationError, match="not found"):
        CalibrationEngine(master_dark_path=tmp_path / "missing.fit")


def test_metadata_preservation_and_raw_file_protection(tmp_path: Path) -> None:
    raw_p = save_fits(tmp_path / "raw_light.fits", np.full((32, 32), 0.1, dtype=np.float32), _make_header(OBJECT="M101"))
    with pytest.raises(PermissionError, match="Refusing to overwrite original raw FITS"):
        save_fits(raw_p, np.full((32, 32), 0.2, dtype=np.float32), source_path=raw_p)

    out_p = save_fits(
        tmp_path / "cal_light.fits",
        np.full((32, 32), 0.06, dtype=np.float32),
        _make_header(OBJECT="M101", CALSTAT="CALIBRATED"),
        history_notes=["AstroClear Cal: test step"],
        source_path=raw_p,
    )
    data, hdr, _ = load_fits(out_p)
    assert hdr["OBJECT"] == "M101"
    assert hdr["CALSTAT"] == "CALIBRATED"
    assert any("AstroClear Cal: test step" in str(h) for h in hdr["HISTORY"])
    np.testing.assert_allclose(data, 0.06, atol=1e-6)


@pytest.mark.skipif(not (DATASET_ROOT / "Calibration_frames").is_dir(), reason="Dataset root unavailable")
def test_real_fits_calibration_and_vignetting_improvement(tmp_path: Path) -> None:
    cal_dir = DATASET_ROOT / "Calibration_frames"
    engine = CalibrationEngine(
        master_dark_path=cal_dir / "Master_Dark.fit",
        master_flat_path=cal_dir / "Master_Flat.fit",
        master_bias_path=cal_dir / "Master_Bias.fit",
        dark_mode="auto",
        repair_hot_pixels=True,
    )
    assert engine.bias_in_dark_info["bias_included_in_dark"] is True

    # 1. Lagoon frame: verify vignetting corner-to-center ratio improves after flat correction
    lagoon_raw_path = sorted((DATASET_ROOT / "Lagoon").glob("*.fits"))[0]
    before_sha = _sha256(lagoon_raw_path)
    raw_data, _, _ = load_fits(lagoon_raw_path)

    res_lagoon = engine.calibrate_file(lagoon_raw_path, strict_incompatible=True)
    after_sha = _sha256(lagoon_raw_path)
    assert before_sha == after_sha  # Original raw FITS untouched

    assert res_lagoon.audit.bias_pedestal_included_in_dark is True
    assert res_lagoon.audit.bias_subtracted_from_flat is True
    assert res_lagoon.audit.hot_pixel_count > 0
    assert any("pedestal_safe_dark_subtraction" in s for s in res_lagoon.audit.applied_steps)
    assert any("ccdproc_bayer_normalized_flat_division" in s for s in res_lagoon.audit.applied_steps)

    # Check bottom-right corner / center flatness on G1 subplane
    raw_g1 = split_rggb_bayer(raw_data, "RGGB")["G1"]
    cal_g1 = split_rggb_bayer(res_lagoon.calibrated_bayer, "RGGB")["G1"]
    raw_ratio = float(np.median(raw_g1[-250:, -250:]) / np.median(raw_g1[650:850, 650:850]))
    cal_ratio = float(np.median(cal_g1[-250:, -250:]) / np.median(cal_g1[650:850, 650:850]))
    assert abs(1.0 - cal_ratio) < abs(1.0 - raw_ratio)

    # Star preservation check
    assert res_lagoon.calibrated_star_metrics is not None
    assert res_lagoon.calibrated_star_metrics.star_count > 200

    # Write calibrated FITS to temp path and reload to verify metadata + validity
    out_fits = save_fits(
        tmp_path / "lagoon_cal.fits",
        res_lagoon.calibrated_bayer,
        res_lagoon.header,
        source_path=lagoon_raw_path,
    )
    reloaded, re_hdr, _ = load_fits(out_fits)
    assert re_hdr["CALSTAT"] == "CALIBRATED"
    assert re_hdr["INSTRUME"].strip() == "ZWO ASI533MC Pro"
    np.testing.assert_allclose(reloaded, res_lagoon.calibrated_bayer, atol=1e-6)

    # Check M101 sky corner flatness improves after removing bias pedestal & dividing flat
    m101_path = sorted((DATASET_ROOT / "M101").glob("*.fits"))[0]
    m101_raw, _, _ = load_fits(m101_path)
    res_m101 = engine.calibrate_file(m101_path, strict_incompatible=True, measure_stars=False)
    m101_raw_sub = split_rggb_bayer(m101_raw - res_m101.audit.pedestal_subtracted, "RGGB")["G1"]
    m101_cal_g1 = split_rggb_bayer(res_m101.calibrated_bayer, "RGGB")["G1"]
    raw_corners = [
        float(np.median(s))
        for s in (m101_raw_sub[:250, :250], m101_raw_sub[:250, -250:], m101_raw_sub[-250:, :250], m101_raw_sub[-250:, -250:])
    ]
    cal_corners = [
        float(np.median(s))
        for s in (m101_cal_g1[:250, :250], m101_cal_g1[:250, -250:], m101_cal_g1[-250:, :250], m101_cal_g1[-250:, -250:])
    ]
    assert np.std(cal_corners) / np.mean(cal_corners) < np.std(raw_corners) / np.mean(raw_corners)

    # 2. Iris thermal anomaly check: frame 0000 (+9.8C) warns, frame 0038 (-10.1C) passes temp check
    iris_files = sorted((DATASET_ROOT / "Iris").glob("*.fits"))
    res_warm = engine.calibrate_file(iris_files[0], strict_incompatible=True, measure_stars=False)
    res_cold = engine.calibrate_file(iris_files[38], strict_incompatible=True, measure_stars=False)
    assert res_warm.dark_report.checks["CCD-TEMP"] == "WARN"
    assert res_cold.dark_report.checks["CCD-TEMP"] == "PASS"
