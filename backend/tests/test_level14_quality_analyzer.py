"""Level 14 tests: Astronomical Image Quality Analyzer (Scientific FITS + Photographic + API)."""

from __future__ import annotations

import asyncio
import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app
from app.quality import (
    ANALYZER_VERSION,
    PHOTOGRAPHIC_WEIGHTS,
    SCIENTIFIC_WEIGHTS,
    QualityMetric,
    analyze_image_quality,
    compute_heuristic_score,
)


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        env="development",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "missing_ckpt.pt",
        max_upload_mb=32,
        max_combined_upload_mb=32,
        max_image_width=4096,
        max_image_height=4096,
        max_image_pixels=4096 * 4096,
        max_processing_memory_mb=1024,
        rate_limit_per_minute=200,
    )
    return TestClient(create_app(cfg))


def _write_fits(
    path: Path,
    data: np.ndarray,
    *,
    bayerpat: str = "RGGB",
    imagetyp: str = "LIGHT",
    exptime: float = 60.0,
) -> Path:
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    hdr["BAYERPAT"] = bayerpat
    hdr["IMAGETYP"] = imagetyp
    hdr["EXPTIME"] = exptime
    fits.PrimaryHDU(data=data.astype(np.float32), header=hdr).writeto(path, overwrite=True)
    return path


def _fits_bytes(data: np.ndarray, **hdr_overrides: object) -> bytes:
    hdr = fits.Header()
    for k, v in hdr_overrides.items():
        hdr[k] = v
    buf = io.BytesIO()
    fits.PrimaryHDU(data=data.astype(np.float32), header=hdr).writeto(buf)
    return buf.getvalue()


def _synthetic_fits_starfield(
    *,
    h: int = 320,
    w: int = 320,
    bg: float = 0.04,
    noise_std: float = 0.0018,
    sigma_x: float = 2.0,
    sigma_y: float = 2.0,
    gradient: float = 0.0,
    nebula_amp: float = 0.0,
    trail_amp: float = 0.0,
    saturate_frac: float = 0.0,
    neg_count: int = 0,
    seed: int = 42,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    arr = rng.normal(bg, noise_std, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if gradient > 0.0:
        arr += (gradient * (xx / float(w) + 0.4 * yy / float(h))).astype(np.float32)

    if nebula_amp > 0.0:
        arr += (
            nebula_amp
            * np.exp(-((yy - h * 0.52) ** 2 + (xx - w * 0.48) ** 2) / (2 * 28.0**2))
        ).astype(np.float32)

    # 12 well-separated stars placed safely inside Bayer grid & margin
    star_coords = [
        (36, 44),
        (44, 150),
        (52, 260),
        (100, 72),
        (110, 212),
        (150, 128),
        (170, 274),
        (206, 54),
        (220, 174),
        (254, 248),
        (274, 98),
        (280, 210),
    ]
    for sy, sx in star_coords:
        profile = 0.55 * np.exp(
            -(((xx - sx) ** 2) / (2.0 * sigma_x**2) + ((yy - sy) ** 2) / (2.0 * sigma_y**2))
        )
        arr += profile.astype(np.float32)

    if trail_amp > 0.0:
        # Clean diagonal linear trail crossing frame (>= 240 px length)
        d = np.abs(0.75 * xx - yy + 45.0) / np.hypot(0.75, 1.0)
        in_span = (xx >= 20) & (xx <= w - 20)
        arr += np.where(in_span, trail_amp * np.exp(-(d**2) / (2.0 * 1.4**2)), 0.0).astype(
            np.float32
        )

    if saturate_frac > 0.0:
        n_sat = int(arr.size * saturate_frac)
        arr.ravel()[:n_sat] = 1.0

    if neg_count > 0:
        arr[4:4 + neg_count, 4] = -0.015

    return arr


def _metric_map(report) -> dict[str, QualityMetric]:
    return {m.key: m for m in report.metrics}


def test_clean_synthetic_starfield_fits(tmp_path: Path) -> None:
    arr = _synthetic_fits_starfield()
    p = _write_fits(tmp_path / "clean.fits", arr)
    before_hash = hashlib.sha256(p.read_bytes()).hexdigest()

    report = analyze_image_quality(
        p,
        upload_id="u" * 32,
        header_summary={
            "pipeline_kind": "scientific_fits",
            "detected_format": "FITS",
            "width": 320,
            "height": 320,
            "bayerpat": "RGGB",
            "imagetyp": "LIGHT",
            "exptime": 60.0,
        },
        image_category="FITS_TELESCOPE",
    )

    assert hashlib.sha256(p.read_bytes()).hexdigest() == before_hash
    assert report.analysis_type == "scientific_fits"
    assert report.analyzer_version == ANALYZER_VERSION
    assert report.heuristic_score.applicable is True
    assert isinstance(report.heuristic_score.score_0_to_100, float)
    assert report.heuristic_score.score_0_to_100 >= 75.0
    assert report.heuristic_score.weights == SCIENTIFIC_WEIGHTS

    m = _metric_map(report)
    assert m["background_noise"].severity == "good"
    assert m["background_uniformity"].severity == "good"
    assert m["star_sharpness_fwhm"].applicable is True
    assert m["star_elongation"].applicable is True
    assert m["star_elongation"].numeric_value is not None and m["star_elongation"].numeric_value <= 1.25
    assert m["trail_indicators"].numeric_value == 0.0


def test_noisy_fits_increases_noise_metric(tmp_path: Path) -> None:
    clean_p = _write_fits(tmp_path / "clean.fits", _synthetic_fits_starfield(noise_std=0.0018))
    noisy_p = _write_fits(tmp_path / "noisy.fits", _synthetic_fits_starfield(noise_std=0.015))
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 320, "height": 320, "bayerpat": "RGGB"}

    r_clean = analyze_image_quality(clean_p, upload_id="a" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    r_noisy = analyze_image_quality(noisy_p, upload_id="b" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")

    m_clean = _metric_map(r_clean)
    m_noisy = _metric_map(r_noisy)
    assert m_noisy["background_noise"].numeric_value > m_clean["background_noise"].numeric_value * 3.0
    assert m_noisy["background_noise"].severity == "poor"
    assert r_noisy.heuristic_score.score_0_to_100 < r_clean.heuristic_score.score_0_to_100
    assert any(rec.id == "noise_reduction" for rec in r_noisy.recommendations)


def test_blurred_stars_increase_fwhm_and_drop_photo_sharpness(tmp_path: Path) -> None:
    sharp_p = _write_fits(tmp_path / "sharp.fits", _synthetic_fits_starfield(sigma_x=1.8, sigma_y=1.8))
    blur_p = _write_fits(tmp_path / "blur.fits", _synthetic_fits_starfield(sigma_x=5.0, sigma_y=5.0))
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 320, "height": 320, "bayerpat": "RGGB"}

    r_sharp = analyze_image_quality(sharp_p, upload_id="a" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    r_blur = analyze_image_quality(blur_p, upload_id="b" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")

    m_sharp = _metric_map(r_sharp)
    m_blur = _metric_map(r_blur)
    assert m_blur["star_sharpness_fwhm"].numeric_value > m_sharp["star_sharpness_fwhm"].numeric_value
    assert m_blur["star_sharpness_fwhm"].severity in ("needs_attention", "poor")
    assert any(rec.id == "blur_warning" for rec in r_blur.recommendations)

    # Photographic equivalent check
    sharp_jpg = tmp_path / "sharp.jpg"
    blur_jpg = tmp_path / "blur.jpg"
    Image.fromarray(np.clip(_synthetic_fits_starfield(sigma_x=1.4, sigma_y=1.4) * 255.0, 0, 255).astype(np.uint8)).convert("RGB").save(sharp_jpg, quality=92)
    Image.fromarray(np.clip(_synthetic_fits_starfield(sigma_x=5.0, sigma_y=5.0) * 255.0, 0, 255).astype(np.uint8)).convert("RGB").save(blur_jpg, quality=92)
    p_hdr = {"pipeline_kind": "photographic", "detected_format": "JPEG", "extension": ".jpg", "width": 320, "height": 320}

    rp_sharp = analyze_image_quality(sharp_jpg, upload_id="c" * 32, header_summary=p_hdr, image_category="DEEP_SKY")
    rp_blur = analyze_image_quality(blur_jpg, upload_id="d" * 32, header_summary=p_hdr, image_category="DEEP_SKY")
    assert _metric_map(rp_blur)["photo_sharpness"].numeric_value < _metric_map(rp_sharp)["photo_sharpness"].numeric_value


def test_elongated_stars_raise_axis_ratio_and_warning(tmp_path: Path) -> None:
    arr = _synthetic_fits_starfield(sigma_x=5.0, sigma_y=1.8)
    p = _write_fits(tmp_path / "elongated.fits", arr)
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 320, "height": 320, "bayerpat": "RGGB"}

    report = analyze_image_quality(p, upload_id="e" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    m = _metric_map(report)
    assert m["star_elongation"].applicable is True
    assert m["star_elongation"].numeric_value >= 1.4
    assert m["star_elongation"].severity in ("needs_attention", "poor")
    assert any(rec.id == "star_elongation_check" for rec in report.recommendations)


def test_gradient_background_raises_uniformity_and_recommendation(tmp_path: Path) -> None:
    arr = _synthetic_fits_starfield(gradient=0.08)
    p = _write_fits(tmp_path / "gradient.fits", arr)
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 320, "height": 320, "bayerpat": "RGGB"}

    report = analyze_image_quality(p, upload_id="f" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    m = _metric_map(report)
    assert m["background_uniformity"].numeric_value > 2.0
    assert m["background_uniformity"].severity == "poor"
    assert any(rec.id == "background_gradient" for rec in report.recommendations)


def test_saturated_image_clipping_and_negative_preservation(tmp_path: Path) -> None:
    arr = _synthetic_fits_starfield(saturate_frac=0.05, neg_count=12)
    p = _write_fits(tmp_path / "sat_neg.fits", arr)
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 320, "height": 320, "bayerpat": "RGGB"}

    report = analyze_image_quality(p, upload_id="g" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    m = _metric_map(report)
    assert m["exposure_clipping"].numeric_value >= 4.0
    assert m["exposure_clipping"].severity == "poor"
    assert "negative(<0)=" in m["exposure_clipping"].interpretation
    assert "0.000%" not in m["exposure_clipping"].interpretation.split("negative(<0)=")[1]
    assert any(rec.id == "clipping_warning" for rec in report.recommendations)


def test_synthetic_trail_triggers_trail_indicator_and_recommendation(tmp_path: Path) -> None:
    arr = _synthetic_fits_starfield(h=420, w=420, trail_amp=0.14)
    p = _write_fits(tmp_path / "trail.fits", arr)
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 420, "height": 420, "bayerpat": "RGGB"}

    report = analyze_image_quality(p, upload_id="h" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    m = _metric_map(report)
    assert m["trail_indicators"].applicable is True
    assert m["trail_indicators"].numeric_value >= 1.0
    assert any(rec.id == "trail_inspection" for rec in report.recommendations)


def test_extended_nebula_excluded_from_sky_noise_mask(tmp_path: Path) -> None:
    clean_p = _write_fits(tmp_path / "clean.fits", _synthetic_fits_starfield(nebula_amp=0.0))
    neb_p = _write_fits(tmp_path / "nebula.fits", _synthetic_fits_starfield(nebula_amp=0.18))
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 320, "height": 320, "bayerpat": "RGGB"}

    r_clean = analyze_image_quality(clean_p, upload_id="a" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    r_neb = analyze_image_quality(neb_p, upload_id="b" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")

    noise_clean = _metric_map(r_clean)["background_noise"].numeric_value
    noise_neb = _metric_map(r_neb)["background_noise"].numeric_value
    assert abs(noise_neb - noise_clean) / max(noise_clean, 1e-6) < 0.25


def test_photographic_mobile_night_and_lunar_handling(tmp_path: Path) -> None:
    arr = _synthetic_fits_starfield(h=300, w=300, bg=0.06, noise_std=0.008)
    rgb = np.stack([arr, arr * 0.95, arr * 0.9], axis=-1)
    night_jpg = tmp_path / "mobile_night.jpg"
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(night_jpg, quality=90)
    hdr = {"pipeline_kind": "photographic", "detected_format": "JPEG", "extension": ".jpg", "width": 300, "height": 300}

    r_mobile = analyze_image_quality(night_jpg, upload_id="i" * 32, header_summary=hdr, image_category="MOBILE_ASTROPHOTOGRAPHY")
    assert r_mobile.analysis_type == "photographic"
    assert r_mobile.heuristic_score.weights == PHOTOGRAPHIC_WEIGHTS
    assert not any(rec.id == "fits_calibration_note" for rec in r_mobile.recommendations)

    # Lunar bright surface -> star visibility disabled cleanly (NOT_AVAILABLE, never silent 0)
    lunar_arr = np.full((300, 300, 3), 180, dtype=np.uint8)
    lunar_jpg = tmp_path / "moon.jpg"
    Image.fromarray(lunar_arr).save(lunar_jpg, quality=92)
    r_lunar = analyze_image_quality(lunar_jpg, upload_id="j" * 32, header_summary=hdr, image_category="MOON_PLANETARY")
    ml = _metric_map(r_lunar)
    assert ml["photo_star_visibility"].applicable is False
    assert ml["photo_star_visibility"].value == "NOT_AVAILABLE"
    assert ml["photo_star_visibility"].numeric_value is None


def test_insufficient_stars_and_missing_metric_scoring(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    blank = rng.normal(0.04, 0.0015, size=(200, 200)).astype(np.float32)
    p = _write_fits(tmp_path / "blank.fits", blank)
    hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 200, "height": 200, "bayerpat": "RGGB"}

    report = analyze_image_quality(p, upload_id="k" * 32, header_summary=hdr, image_category="FITS_TELESCOPE")
    m = _metric_map(report)
    assert m["star_sharpness_fwhm"].value == "NOT_AVAILABLE"
    assert m["star_elongation"].value == "NOT_AVAILABLE"
    assert "star_sharpness_fwhm" in report.heuristic_score.missing_metric_keys
    assert "star_elongation" in report.heuristic_score.missing_metric_keys

    # Too few measurable metrics (<0.40 weight) -> overall heuristic score NOT_AVAILABLE
    sparse = [
        QualityMetric(key="exposure_clipping", name="Clip", applicable=True, value=0.1, numeric_value=0.1, unit="%", severity="good"),
    ]
    sparse_score = compute_heuristic_score("scientific_fits", sparse)
    assert sparse_score.applicable is False
    assert sparse_score.score_0_to_100 == "NOT_AVAILABLE"


def test_api_quality_endpoint_ownership_security_dedup_and_override(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    raw = _fits_bytes(_synthetic_fits_starfield(), BAYERPAT="RGGB", IMAGETYP="LIGHT", EXPTIME=60.0)
    up = client.post(
        "/api/v1/upload",
        data={"role": "light"},
        files={"file": ("m13_test.fits", raw, "application/fits")},
    )
    assert up.status_code == 201, up.text
    uid = up.json()["upload_id"]
    tok = up.json()["owner_token"]

    # Unauthorized requests must fail cleanly
    assert client.get(f"/api/v1/quality/{uid}").status_code == 401
    assert client.get(f"/api/v1/quality/{uid}", headers={"X-AstroClear-Token": "wrong_token_000000"}).status_code == 403

    # Capabilities exposes quality_analyzer metadata
    caps = client.get("/api/v1/capabilities")
    assert caps.status_code == 200
    assert caps.json()["quality_analyzer"]["version"] == ANALYZER_VERSION

    # Authorized quality fetch works cleanly
    q_res = client.get(f"/api/v1/quality/{uid}", headers={"X-AstroClear-Token": tok})
    assert q_res.status_code == 200, q_res.text
    q_data = q_res.json()
    assert q_data["upload_id"] == uid
    assert q_data["analysis_type"] == "scientific_fits"
    assert len(q_data["metrics"]) == 7

    # Classification override invalidates cached quality report and updates category
    ov = client.put(
        f"/api/v1/classify/{uid}/override",
        headers={"X-AstroClear-Token": tok},
        json={"classification": "DEEP_SKY", "reason": "Confirmed target"},
    )
    assert ov.status_code == 200
    q2 = client.post(f"/api/v1/quality/{uid}?refresh=true", headers={"X-AstroClear-Token": tok})
    assert q2.status_code == 200
    assert q2.json()["image_category"] == "DEEP_SKY"

    # Single-flight deduplication guard test on JobManager
    jm = client.app.state.job_manager
    calls = 0

    async def _concurrent_check():
        return await asyncio.gather(
            jm.analyze_upload_quality(uid, tok, refresh=False),
            jm.analyze_upload_quality(uid, tok, refresh=False),
        )

    r1, r2 = asyncio.run(_concurrent_check())
    assert r1["analysis_id"] == r2["analysis_id"]


def test_real_permitted_fits_m13_read_only() -> None:
    sample = Path(
        "/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset/M13/2026-06-23_02-58-16__-10.00_60.00s_0000.fits"
    )
    if not sample.is_file():
        pytest.skip("Real M13 validation FITS not present on host.")

    before_sha = hashlib.sha256(sample.read_bytes()).hexdigest()
    report = analyze_image_quality(
        sample,
        upload_id="r" * 32,
        header_summary={
            "pipeline_kind": "scientific_fits",
            "detected_format": "FITS",
            "width": 3008,
            "height": 3008,
            "bayerpat": "RGGB",
            "imagetyp": "LIGHT",
            "exptime": 60.0,
            "estimated_processing_ram_bytes": 180 * 1024 * 1024,
        },
        image_category="FITS_TELESCOPE",
    )
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == before_sha
    assert report.analysis_type == "scientific_fits"
    assert report.heuristic_score.applicable is True
    m = _metric_map(report)
    assert m["star_visibility"].numeric_value > 15
    assert m["star_sharpness_fwhm"].applicable is True
