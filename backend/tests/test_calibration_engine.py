"""Level 3 + Focused Scientific Audit tests for AstroClearAI calibration engine."""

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
    assert res.audit.pedestal_source == "pixelwise_bias"
    assert res.audit.dark_current_subtracted is False


def test_dark_bias_pedestal_never_double_subtracted(tmp_path: Path) -> None:
    hdr = _make_header()
    bias = np.full((64, 64), 0.04, dtype=np.float32)
    # Case A: Master_Dark includes 0.04 bias pedestal + 0.005 dark current
    dark_with_bias = np.full((64, 64), 0.045, dtype=np.float32)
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
    assert res.audit.pedestal_source == "pixelwise_dark"
    assert res.audit.dark_current_subtracted is True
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
    assert res_nb.audit.dark_current_subtracted is True
    np.testing.assert_allclose(res_nb.calibrated_bayer[5, 5], 0.105, atol=1e-5)


def test_incompatible_dark_fallback_cases(tmp_path: Path) -> None:
    light_hdr = _make_header(EXPTIME=60.0, **{"CCD-TEMP": -10.0})
    light = np.full((64, 64), 0.15, dtype=np.float32)
    bias = np.full((64, 64), 0.04, dtype=np.float32)
    bias_p = save_fits(tmp_path / "bias.fit", bias, _make_header(EXPTIME=0.000032, **{"CCD-TEMP": 20.0}))
    flat_p = save_fits(tmp_path / "flat.fit", np.full((64, 64), 0.54, dtype=np.float32), _make_header(EXPTIME=0.05))

    # Case 1: Incompatible EXPTIME dark (median 0.25) + valid Master_Bias -> falls back to Master_Bias (0.04)
    bad_exp_dark = save_fits(
        tmp_path / "bad_exp_dark.fit",
        np.full((64, 64), 0.25, dtype=np.float32),
        _make_header(EXPTIME=300.0),
    )
    eng_bias_fallback = CalibrationEngine(
        master_dark_path=bad_exp_dark,
        master_bias_path=bias_p,
        master_flat_path=flat_p,
        repair_hot_pixels=False,
    )
    res1 = eng_bias_fallback.calibrate_array(light, light_hdr, strict_incompatible=False, measure_stars=False)
    assert res1.audit.pedestal_source == "bias_pedestal"
    assert res1.audit.pedestal_subtracted == pytest.approx(0.04, abs=1e-6)
    assert res1.audit.dark_current_subtracted is False
    np.testing.assert_allclose(res1.calibrated_bayer, 0.11, atol=1e-5)

    # Case 2: Thermal mismatch dark (+20C, median 0.25) + valid Master_Bias -> uses Master_Bias (0.04), NOT 0.25!
    warm_dark = save_fits(
        tmp_path / "warm_dark.fit",
        np.full((64, 64), 0.25, dtype=np.float32),
        _make_header(EXPTIME=60.0, **{"CCD-TEMP": 20.0}),
    )
    eng_temp_fallback = CalibrationEngine(
        master_dark_path=warm_dark,
        master_bias_path=bias_p,
        repair_hot_pixels=False,
    )
    res2 = eng_temp_fallback.calibrate_array(light, light_hdr, strict_incompatible=True, measure_stars=False)
    assert res2.audit.pedestal_source == "bias_pedestal"
    assert res2.audit.pedestal_subtracted == pytest.approx(0.04, abs=1e-6)
    assert res2.audit.dark_current_subtracted is False
    np.testing.assert_allclose(res2.calibrated_bayer, 0.11, atol=1e-5)

    # Case 3: Thermal mismatch dark (+20C, median 0.25) and NO Master_Bias -> must NOT subtract 0.25 as bias
    eng_no_bias = CalibrationEngine(
        master_dark_path=warm_dark,
        master_flat_path=flat_p,
        repair_hot_pixels=False,
    )
    with pytest.raises(CalibrationCompatibilityError, match="thermal mismatch"):
        eng_no_bias.calibrate_array(light, light_hdr, strict_incompatible=True, measure_stars=False)

    res3 = eng_no_bias.calibrate_array(light, light_hdr, strict_incompatible=False, measure_stars=False)
    assert res3.audit.pedestal_source == "none"
    assert res3.audit.pedestal_subtracted == 0.0
    assert any("SKIPPED Master_Flat" in s for s in res3.audit.scientific_limitations)
    np.testing.assert_allclose(res3.calibrated_bayer, 0.15, atol=1e-6)

    # Case 4: Matched temp & exposure dark with hot-pixel unit mismatch and NO Master_Bias -> matched_dark_pedestal
    unit_dark = np.full((64, 64), 0.043, dtype=np.float32)
    unit_dark[10, 10] = 0.80  # unshared hot pixel
    unit_dark_p = save_fits(tmp_path / "unit_dark.fit", unit_dark, _make_header(EXPTIME=60.0, **{"CCD-TEMP": -10.0}))
    eng_matched_dark = CalibrationEngine(master_dark_path=unit_dark_p, repair_hot_pixels=False)
    res4 = eng_matched_dark.calibrate_array(light, light_hdr, strict_incompatible=True, measure_stars=False)
    assert res4.audit.pedestal_source == "matched_dark_pedestal"
    assert res4.audit.pedestal_subtracted == pytest.approx(0.043, abs=1e-6)
    assert res4.audit.dark_current_subtracted is True
    np.testing.assert_allclose(res4.calibrated_bayer, 0.107, atol=1e-5)


def test_faint_signal_and_remaining_dark_current_preservation(tmp_path: Path) -> None:
    rng = np.random.default_rng(99)
    bias_val = 0.04
    sky_val = 0.004
    warm_dark_current = 0.0025  # unsubtracted dark current when light is warmer than dark master

    # Sky noise with zero-mean read noise reaching slightly below bias+sky if dark_current=0
    noise = rng.normal(0.0, 0.0025, (64, 64)).astype(np.float32)
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    # Faint extended nebula/star (+0.008 peak)
    faint_signal = (0.008 * np.exp(-((yy - 32.0) ** 2 + (xx - 32.0) ** 2) / (2.0 * 3.0**2))).astype(np.float32)

    bias_p = save_fits(tmp_path / "bias.fit", np.full((64, 64), bias_val, dtype=np.float32), _make_header(EXPTIME=0.000032))
    cold_dark_p = save_fits(
        tmp_path / "cold_dark.fit",
        np.full((64, 64), bias_val + 0.0002, dtype=np.float32),
        _make_header(EXPTIME=60.0, **{"CCD-TEMP": -10.0}),
    )

    # Test 1: Unclipped negative noise preservation on low-sky frame (no dark current)
    low_sky_light = (bias_val + 0.001 + noise + faint_signal).astype(np.float32)
    eng = CalibrationEngine(master_bias_path=bias_p, repair_hot_pixels=True, clip_negative=False)
    res_unclipped = eng.calibrate_array(low_sky_light, _make_header(), measure_stars=False)
    assert res_unclipped.audit.negative_pixel_count > 0
    # Corner sky median stays unbiased around 0.001 (would be biased upward if zero-clipped!)
    assert float(np.median(res_unclipped.calibrated_bayer[:20, :20])) == pytest.approx(0.001, abs=0.0005)
    # Faint signal integrated flux in central 13x13 box is preserved accurately
    expected_flux = float(np.sum(faint_signal[26:39, 26:39]))
    measured_flux = float(np.sum(res_unclipped.calibrated_bayer[26:39, 26:39] - 0.001))
    assert measured_flux == pytest.approx(expected_flux, rel=0.10)

    # Test 2: Warm light (+10C) with cold dark (-10C) + Master_Bias -> uses Master_Bias only, documents dark current
    warm_light = (bias_val + sky_val + warm_dark_current + faint_signal).astype(np.float32)
    warm_hdr = _make_header(**{"CCD-TEMP": 10.0})
    eng_warm = CalibrationEngine(master_dark_path=cold_dark_p, master_bias_path=bias_p, repair_hot_pixels=False)
    res_warm = eng_warm.calibrate_array(warm_light, warm_hdr, measure_stars=False)
    assert res_warm.audit.pedestal_source == "bias_pedestal"
    assert res_warm.audit.dark_current_subtracted is False
    assert any("Dark-current subtraction skipped" in msg for msg in res_warm.audit.scientific_limitations)
    # Sky + remaining dark current = 0.004 + 0.0025 = 0.0065
    np.testing.assert_allclose(res_warm.calibrated_bayer[5, 5], sky_val + warm_dark_current, atol=1e-5)


def test_flat_bias_correction_normalization_and_vignetting_removal(tmp_path: Path) -> None:
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    vignette = 1.0 - 0.4 * (((yy - 32.0) ** 2 + (xx - 32.0) ** 2) / (32.0**2 * 2.0))
    bias = np.full((64, 64), 0.04, dtype=np.float32)

    flat = np.zeros((64, 64), dtype=np.float32)
    flat[0::2, 0::2] = 0.04 + 0.30 * vignette[0::2, 0::2]
    flat[0::2, 1::2] = 0.04 + 0.50 * vignette[0::2, 1::2]
    flat[1::2, 0::2] = 0.04 + 0.50 * vignette[1::2, 0::2]
    flat[1::2, 1::2] = 0.04 + 0.40 * vignette[1::2, 1::2]

    flat_norm, stats = prepare_master_flat(flat, master_bias=bias, bayerpat="RGGB")
    assert stats["bias_subtracted"] is True
    for ch, pl in split_rggb_bayer(flat_norm, "RGGB").items():
        assert float(np.median(pl)) == pytest.approx(1.0, abs=1e-5), f"{ch} median not 1.0"

    light = np.zeros((64, 64), dtype=np.float32)
    light[0::2, 0::2] = 0.04 + 0.12 * vignette[0::2, 0::2]
    light[0::2, 1::2] = 0.04 + 0.20 * vignette[0::2, 1::2]
    light[1::2, 0::2] = 0.04 + 0.20 * vignette[1::2, 0::2]
    light[1::2, 1::2] = 0.04 + 0.16 * vignette[1::2, 1::2]

    bias_p = save_fits(tmp_path / "bias.fit", bias, _make_header(EXPTIME=0.000032))
    flat_p = save_fits(tmp_path / "flat.fit", flat, _make_header(EXPTIME=0.05))
    engine = CalibrationEngine(master_bias_path=bias_p, master_flat_path=flat_p, repair_hot_pixels=False)
    res = engine.calibrate_array(light, _make_header(), measure_stars=False)
    for ch, pl in split_rggb_bayer(res.calibrated_bayer, "RGGB").items():
        assert float(np.std(pl)) < 1e-5, f"{ch} vignetting not removed cleanly"


def test_hot_pixel_repair_preserves_stars() -> None:
    rng = np.random.default_rng(123)
    img = rng.normal(0.05, 0.001, (64, 64)).astype(np.float32)
    img[10, 10] = 0.90
    img[21, 21] = 0.85
    yy, xx = np.mgrid[0:64, 0:64]
    star = 0.60 * np.exp(-((yy - 40.0) ** 2 + (xx - 40.0) ** 2) / (2.0 * 2.2**2))
    img += star.astype(np.float32)

    hp = detect_and_repair_hot_pixels(img, bayerpat="RGGB")
    assert hp.mask[10, 10]
    assert hp.mask[21, 21]
    assert hp.repaired_image[10, 10] < 0.07
    assert hp.repaired_image[21, 21] < 0.07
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

    # 1. Lagoon frame: bias_pedestal fallback (0.042512) + hot pixels + normalized flat
    lagoon_raw_path = sorted((DATASET_ROOT / "Lagoon").glob("*.fits"))[0]
    before_sha = _sha256(lagoon_raw_path)
    raw_data, _, _ = load_fits(lagoon_raw_path)

    res_lagoon = engine.calibrate_file(lagoon_raw_path, strict_incompatible=True)
    assert _sha256(lagoon_raw_path) == before_sha

    assert res_lagoon.audit.pedestal_source == "bias_pedestal"
    assert res_lagoon.audit.pedestal_subtracted == pytest.approx(0.042512, abs=1e-4)
    assert res_lagoon.audit.dark_current_subtracted is False
    assert res_lagoon.audit.bias_subtracted_from_flat is True
    assert res_lagoon.audit.hot_pixel_count > 0
    assert any("validated_bias_pedestal_subtraction" in s for s in res_lagoon.audit.applied_steps)
    assert any("ccdproc_bayer_normalized_flat_division" in s for s in res_lagoon.audit.applied_steps)

    raw_g1 = split_rggb_bayer(raw_data, "RGGB")["G1"]
    cal_g1 = split_rggb_bayer(res_lagoon.calibrated_bayer, "RGGB")["G1"]
    raw_ratio = float(np.median(raw_g1[-250:, -250:]) / np.median(raw_g1[650:850, 650:850]))
    cal_ratio = float(np.median(cal_g1[-250:, -250:]) / np.median(cal_g1[650:850, 650:850]))
    assert abs(1.0 - cal_ratio) < abs(1.0 - raw_ratio)
    assert res_lagoon.calibrated_star_metrics is not None
    assert res_lagoon.calibrated_star_metrics.star_count > 200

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

    # 2. M101 corner flatness improves & unclipped signed float preserves cold-noise tail
    m101_path = sorted((DATASET_ROOT / "M101").glob("*.fits"))[0]
    m101_raw, _, _ = load_fits(m101_path)
    res_m101 = engine.calibrate_file(m101_path, strict_incompatible=True, measure_stars=False)
    assert res_m101.audit.negative_pixel_count > 0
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

    # 3. Iris thermal check: frame 0000 (+9.8C) warns, frame 0038 (-10.1C) passes temp check
    iris_files = sorted((DATASET_ROOT / "Iris").glob("*.fits"))
    res_warm = engine.calibrate_file(iris_files[0], strict_incompatible=True, measure_stars=False)
    res_cold = engine.calibrate_file(iris_files[38], strict_incompatible=True, measure_stars=False)
    assert res_warm.dark_report.checks["CCD-TEMP"] == "WARN"
    assert res_cold.dark_report.checks["CCD-TEMP"] == "PASS"
