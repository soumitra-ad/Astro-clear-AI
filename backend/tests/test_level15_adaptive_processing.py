"""Level 15 tests: Adaptive Processing Engine, Format-Safe Routing, Confirmations & Security."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
import tifffile
from astropy.io import fits
from fastapi.testclient import TestClient
from PIL import Image

from app.adaptive import (
    ADAPTIVE_ENGINE_VERSION,
    AdaptiveConfirmRequest,
    apply_adaptive_confirmation,
    evaluate_adaptive_decision,
)
from app.config import Settings
from app.main import create_app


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


def _fits_bytes(data: np.ndarray, **hdr_overrides: object) -> bytes:
    hdr = fits.Header()
    hdr["SIMPLE"] = True
    hdr["BITPIX"] = -32
    hdr["NAXIS"] = 2
    for k, v in hdr_overrides.items():
        hdr[k] = v
    buf = io.BytesIO()
    fits.PrimaryHDU(data=data.astype(np.float32), header=hdr).writeto(buf)
    return buf.getvalue()


def _starfield(h: int = 240, w: int = 240, bg: float = 0.04, noise: float = 0.002) -> np.ndarray:
    rng = np.random.default_rng(15)
    arr = rng.normal(bg, noise, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for sy, sx in ((36, 44), (48, 160), (96, 84), (112, 190), (156, 60), (174, 150), (204, 110), (210, 200)):
        arr += (0.65 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.8**2))).astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def _jpg_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    rgb = np.stack([arr, arr * 0.95, arr * 0.9], axis=-1) if arr.ndim == 2 else arr
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    rgb = np.stack([arr, arr * 0.95, arr * 0.9], axis=-1) if arr.ndim == 2 else arr
    Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _tiff16_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    rgb = np.stack([arr, arr * 0.95, arr * 0.9], axis=-1) if arr.ndim == 2 else arr
    tifffile.imwrite(buf, np.clip(rgb * 65535.0, 0, 65535).astype(np.uint16))
    return buf.getvalue()


def test_routing_table_across_all_categories_and_formats() -> None:
    fits_hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "valid": True, "bayerpat": "RGGB"}
    photo_hdr = {"pipeline_kind": "photographic", "detected_format": "JPEG", "valid": True}
    tiff_hdr = {"pipeline_kind": "photographic", "detected_format": "TIFF", "valid": True}

    cases = [
        ("FITS_TELESCOPE", fits_hdr, "scientific_fits", True),
        ("DEEP_SKY", fits_hdr, "scientific_fits", True),
        ("DEEP_SKY", photo_hdr, "photographic", True),
        ("DEEP_SKY", tiff_hdr, "photographic", True),
        ("PROCESSED_TELESCOPE", photo_hdr, "photographic", True),
        ("MOBILE_ASTROPHOTOGRAPHY", photo_hdr, "photographic", True),
        ("MOON_PLANETARY", photo_hdr, "photographic", True),
        ("UNKNOWN_REVIEW_REQUIRED", photo_hdr, "confirmation_required", False),
        ("UNSUPPORTED_NON_ASTRONOMICAL", photo_hdr, "rejected", False),
        ("UNSUPPORTED_NON_ASTRONOMICAL", fits_hdr, "rejected", False),
    ]
    for category, hdr, expected_route, expected_exec in cases:
        dec = evaluate_adaptive_decision(
            upload_id="u" * 32,
            header_summary=hdr,
            classification_envelope={"classification": category, "confidence": 0.85, "overridden": False},
            quality_report={"overall_assessment": "OK", "heuristic_score": {"score_0_to_100": 85.0, "missing_metric_keys": []}, "metrics": []},
            tiny_unet_available=False,
        )
        assert dec.selected_pipeline == expected_route, f"{category} + {hdr['detected_format']}"
        assert dec.execution_allowed is expected_exec
        assert dec.suggested_process_config["denoise_mode"] == "off"


def test_format_precedence_blocks_photographic_override_to_fits_calibration() -> None:
    photo_hdr = {"pipeline_kind": "photographic", "detected_format": "PNG", "valid": True}
    dec = evaluate_adaptive_decision(
        upload_id="p" * 32,
        header_summary=photo_hdr,
        classification_envelope={"classification": "FITS_TELESCOPE", "confidence": 0.90, "overridden": True},
        quality_report={"overall_assessment": "OK", "heuristic_score": {"score_0_to_100": 80.0, "missing_metric_keys": []}, "metrics": []},
        tiny_unet_available=True,
    )
    assert dec.actual_pipeline_kind == "photographic"
    assert dec.selected_pipeline == "photographic"
    assert dec.format_precedence_applied is True
    assert dec.requires_confirmation is True
    assert dec.suggested_process_config["enable_calibration"] is False
    assert dec.suggested_process_config["tiny_unet_allowed"] is False

    # Attempting to confirm scientific_fits on photographic data MUST fail
    with pytest.raises(Exception):
        apply_adaptive_confirmation(
            dec,
            AdaptiveConfirmRequest(confirm=True, selected_pipeline="scientific_fits", acknowledged_warnings=True),
        )

    # Confirming photographic succeeds cleanly while keeping calibration off
    confirmed = apply_adaptive_confirmation(
        dec,
        AdaptiveConfirmRequest(confirm=True, selected_pipeline="photographic", acknowledged_warnings=True),
    )
    assert confirmed.confirmed_by_user is True
    assert confirmed.selected_pipeline == "photographic"
    assert confirmed.suggested_process_config["enable_calibration"] is False


def test_quality_recommendations_cover_noise_bg_trails_blur_clipping_and_missing() -> None:
    fits_hdr = {"pipeline_kind": "scientific_fits", "detected_format": "FITS", "valid": True, "bayerpat": "RGGB"}
    q_rep = {
        "overall_assessment": "Multiple issues detected.",
        "heuristic_score": {"score_0_to_100": 42.0, "missing_metric_keys": ["star_elongation"]},
        "metrics": [
            {"key": "background_noise", "name": "Sky Background Noise", "applicable": True, "value": 0.012, "unit": "sigma", "severity": "poor"},
            {"key": "background_uniformity", "name": "Background Uniformity", "applicable": True, "value": 3.4, "unit": "SNR", "severity": "poor"},
            {"key": "trail_indicators", "name": "Trail Indicators", "applicable": True, "value": 2.0, "numeric_value": 2.0, "unit": "trails", "severity": "poor", "interpretation": "2 streaks found"},
            {"key": "star_sharpness_fwhm", "name": "Star Sharpness", "applicable": True, "value": 8.1, "unit": "px", "severity": "poor"},
            {"key": "exposure_clipping", "name": "Exposure Clipping", "applicable": True, "value": 4.2, "unit": "%", "severity": "poor"},
            {"key": "star_elongation", "name": "Star Elongation", "applicable": False, "value": "NOT_AVAILABLE", "unit": "NOT_AVAILABLE", "severity": "not_measurable"},
        ],
    }

    dec = evaluate_adaptive_decision(
        upload_id="q" * 32,
        header_summary=fits_hdr,
        classification_envelope={"classification": "FITS_TELESCOPE", "confidence": 0.90, "overridden": False},
        quality_report=q_rep,
        tiny_unet_available=True,
    )
    op_map = {op.operation_id: op for op in dec.recommended_operations}
    assert op_map["background_extraction"].recommended_enabled is True
    assert op_map["trail_inspection_removal"].recommended_enabled is True
    assert op_map["trail_inspection_removal"].requires_confirmation is True
    # Safety default: even with poor noise, denoising remains off by default until user opts in!
    assert op_map["noise_reduction"].recommended_enabled is False
    assert dec.suggested_process_config["denoise_mode"] == "off"
    assert op_map["sharpness_limitation_notice"].supported is False
    assert op_map["highlight_clipping_notice"].supported is False
    assert "trail_inspection_removal" in dec.operations_requiring_confirmation
    assert "noise_reduction" in dec.operations_requiring_confirmation
    assert dec.requires_confirmation is True  # Because trail reconstruction modifies pixels

    # Missing quality report or low classification confidence MUST trigger requires_confirmation
    low_conf = evaluate_adaptive_decision(
        upload_id="l" * 32,
        header_summary=fits_hdr,
        classification_envelope={"classification": "FITS_TELESCOPE", "confidence": 0.45, "overridden": False},
        quality_report=None,
        tiny_unet_available=False,
    )
    assert low_conf.quality_available is False
    assert low_conf.requires_confirmation is True
    assert low_conf.execution_allowed is False


def test_api_adaptive_workflow_no_auto_exec_confirmation_and_security(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # 1. Verify all supported formats upload cleanly + adaptive preview creates ZERO jobs
    formats_payloads = [
        ("light.fits", _fits_bytes(_starfield(), BAYERPAT="RGGB", IMAGETYP="LIGHT"), "application/fits", "scientific_fits"),
        ("light.fit", _fits_bytes(_starfield(), BAYERPAT="RGGB", IMAGETYP="LIGHT"), "application/fits", "scientific_fits"),
        ("light.fts", _fits_bytes(_starfield(), BAYERPAT="RGGB", IMAGETYP="LIGHT"), "application/fits", "scientific_fits"),
        ("photo.jpg", _jpg_bytes(_starfield()), "image/jpeg", "photographic"),
        ("photo.png", _png_bytes(_starfield()), "image/png", "photographic"),
        ("photo.tiff", _tiff16_bytes(_starfield()), "image/tiff", "photographic"),
    ]
    for fname, blob, mime, expected_kind in formats_payloads:
        up = client.post("/api/v1/upload", data={"role": "light"}, files={"file": (fname, blob, mime)})
        assert up.status_code == 201, up.text
        uid = up.json()["upload_id"]
        tok = up.json()["owner_token"]

        # Ownership enforcement
        assert client.get(f"/api/v1/adaptive/{uid}").status_code == 401
        assert client.get(f"/api/v1/adaptive/{uid}", headers={"X-AstroClear-Token": "invalid_tok_123456"}).status_code == 403

        ad = client.get(f"/api/v1/adaptive/{uid}", headers={"X-AstroClear-Token": tok})
        assert ad.status_code == 200, ad.text
        body = ad.json()
        assert body["actual_pipeline_kind"] == expected_kind
        assert body["engine_version"] == ADAPTIVE_ENGINE_VERSION

    # Crucially, adaptive previews executed ZERO background processing jobs
    assert len(client.app.state.job_manager._jobs) == 0

    # Capabilities advertises adaptive_engine
    caps = client.get("/api/v1/capabilities")
    assert caps.status_code == 200
    assert caps.json()["adaptive_engine"]["version"] == ADAPTIVE_ENGINE_VERSION

    # 2. Ambiguous image -> blocked under enforce_adaptive_confirmation until confirmed!
    ambig_jpg = _jpg_bytes(np.full((240, 240), 0.08, dtype=np.float32))
    up_amb = client.post("/api/v1/upload", data={"role": "light"}, files={"file": ("ambig.jpg", ambig_jpg, "image/jpeg")})
    assert up_amb.status_code == 201
    uid_a = up_amb.json()["upload_id"]
    tok_a = up_amb.json()["owner_token"]

    ad_amb = client.get(f"/api/v1/adaptive/{uid_a}", headers={"X-AstroClear-Token": tok_a}).json()
    assert ad_amb["requires_confirmation"] is True
    assert ad_amb["execution_allowed"] is False

    # Processing with enforce_adaptive_confirmation MUST return 409 before confirmation
    blocked = client.post(
        "/api/v1/process",
        headers={"X-AstroClear-Token": tok_a},
        json={"upload_id": uid_a, "enable_calibration": False, "enforce_adaptive_confirmation": True},
    )
    assert blocked.status_code == 409

    # Trying to confirm FITS pipeline on JPEG MUST fail cleanly (409)
    bad_confirm = client.post(
        f"/api/v1/adaptive/{uid_a}/confirm",
        headers={"X-AstroClear-Token": tok_a},
        json={"confirm": True, "selected_pipeline": "scientific_fits", "acknowledged_warnings": True},
    )
    assert bad_confirm.status_code == 409

    # Confirming photographic succeeds, and now guarded /process returns 202!
    ok_confirm = client.post(
        f"/api/v1/adaptive/{uid_a}/confirm",
        headers={"X-AstroClear-Token": tok_a},
        json={"confirm": True, "selected_pipeline": "photographic", "acknowledged_warnings": True},
    )
    assert ok_confirm.status_code == 200
    assert ok_confirm.json()["confirmed_by_user"] is True
    assert ok_confirm.json()["execution_allowed"] is True

    allowed = client.post(
        "/api/v1/process",
        headers={"X-AstroClear-Token": tok_a},
        json={"upload_id": uid_a, "enable_calibration": False, "enforce_adaptive_confirmation": True},
    )
    assert allowed.status_code == 202

    # 3. Unsupported bright non-astronomical photo MUST be rejected by adaptive & /process!
    bright_jpg = _jpg_bytes(np.full((240, 240, 3), 0.78, dtype=np.float32))
    up_bad = client.post("/api/v1/upload", data={"role": "light"}, files={"file": ("daylight.jpg", bright_jpg, "image/jpeg")})
    assert up_bad.status_code == 201
    uid_b = up_bad.json()["upload_id"]
    tok_b = up_bad.json()["owner_token"]
    ov_bad = client.put(
        f"/api/v1/classify/{uid_b}/override",
        headers={"X-AstroClear-Token": tok_b},
        json={"classification": "UNSUPPORTED_NON_ASTRONOMICAL"},
    )
    assert ov_bad.status_code == 200

    ad_bad = client.get(f"/api/v1/adaptive/{uid_b}", headers={"X-AstroClear-Token": tok_b}).json()
    assert ad_bad["selected_pipeline"] == "rejected"
    assert ad_bad["execution_allowed"] is False

    # Confirming a rejected frame fails cleanly (409), and /process blocks it cleanly (422)
    assert client.post(
        f"/api/v1/adaptive/{uid_b}/confirm",
        headers={"X-AstroClear-Token": tok_b},
        json={"confirm": True, "selected_pipeline": "photographic", "acknowledged_warnings": True},
    ).status_code == 409
    assert client.post(
        "/api/v1/process",
        headers={"X-AstroClear-Token": tok_b},
        json={"upload_id": uid_b, "enable_calibration": False},
    ).status_code == 422


def test_real_permitted_m13_adaptive_decision_read_only(tmp_path: Path) -> None:
    sample = Path(
        "/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset/M13/2026-06-23_02-58-16__-10.00_60.00s_0000.fits"
    )
    if not sample.is_file():
        pytest.skip("Real M13 validation FITS not present on host.")

    before_sha = hashlib.sha256(sample.read_bytes()).hexdigest()
    from app.quality import analyze_image_quality

    hdr = {
        "pipeline_kind": "scientific_fits",
        "detected_format": "FITS",
        "valid": True,
        "width": 3008,
        "height": 3008,
        "bayerpat": "RGGB",
        "imagetyp": "LIGHT",
        "exptime": 60.0,
        "estimated_processing_ram_bytes": 180 * 1024 * 1024,
    }
    q_rep = analyze_image_quality(sample, upload_id="m" * 32, header_summary=hdr, image_category="FITS_TELESCOPE").model_dump()
    dec = evaluate_adaptive_decision(
        upload_id="m" * 32,
        header_summary=hdr,
        classification_envelope={"classification": "FITS_TELESCOPE", "confidence": 0.92, "overridden": False},
        quality_report=q_rep,
        tiny_unet_available=False,
    )
    assert hashlib.sha256(sample.read_bytes()).hexdigest() == before_sha
    assert dec.selected_pipeline == "scientific_fits"
    assert dec.suggested_process_config["denoise_mode"] == "off"
    assert any(op.operation_id == "star_elongation_notice" for op in dec.recommended_operations)
