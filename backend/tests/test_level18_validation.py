"""Level 18 automated validation tests: cross-pipeline safety, FITS/photographic invariants, limits."""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import tifffile
from astropy.io import fits
from fastapi.testclient import TestClient
from PIL import Image

from app.api.schemas import ProcessRequest
from app.config import Settings
from app.ingestion import ingest_image, run_photographic_restoration
from app.main import create_app
from app.photographic import enhance_photographic_image
from app.processing import AstroClearPipeline, PipelineConfig
from app.quality import analyze_image_quality


def _make_client(tmp_path: Path, *, max_ram_mb: int = 1024, max_upload_mb: int = 8) -> TestClient:
    cfg = Settings(
        env="development",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "missing_ckpt.pt",
        max_upload_mb=max_upload_mb,
        max_combined_upload_mb=max_upload_mb,
        max_image_width=4096,
        max_image_height=4096,
        max_image_pixels=4096 * 4096,
        max_processing_memory_mb=max_ram_mb,
        max_daily_jobs_per_user=20,
        rate_limit_per_minute=200,
    )
    return TestClient(create_app(cfg))


def _fits_bytes(arr: np.ndarray, **hdr_overrides: object) -> bytes:
    hdr = fits.Header({"SIMPLE": True, "BITPIX": -32, "NAXIS": 2})
    for k, v in hdr_overrides.items():
        hdr[k] = v
    buf = io.BytesIO()
    fits.PrimaryHDU(data=arr.astype(np.float32), header=hdr).writeto(buf)
    return buf.getvalue()


def _star_scene(h: int = 180, w: int = 180, noise: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(18)
    arr = rng.normal(0.05, noise, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for sy, sx in ((30, 36), (48, 132), (90, 64), (120, 140), (150, 44)):
        arr += (0.60 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.6**2))).astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def _wait_job(client: TestClient, job_id: str, job_token: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    headers = {"X-AstroClear-Token": job_token}
    while time.time() < deadline:
        res = client.get(f"/api/v1/status/{job_id}", headers=headers)
        assert res.status_code == 200
        data = res.json()
        if data["status"] in ("completed", "failed", "cancelled"):
            return data
        time.sleep(0.05)
    raise AssertionError("Timed out polling job.")


def test_cross_pipeline_isolation_fits_vs_photographic_and_overrides(tmp_path: Path) -> None:
    # 1. FITS file CANNOT enter Level 16 photographic enhancer or Pipeline B restoration
    fits_p = tmp_path / "science.fits"
    fits_p.write_bytes(_fits_bytes(_star_scene(), BAYERPAT="RGGB", IMAGETYP="LIGHT", EXPTIME=60.0))
    norm_fits = ingest_image(
        fits_p,
        display_filename="science.fits",
        max_width=2048,
        max_height=2048,
        max_pixels=2048 * 2048,
        max_processing_memory_mb=512,
    )
    with pytest.raises(ValueError, match="photographic|JPEG, PNG, and TIFF"):
        enhance_photographic_image(norm_fits, source_path=fits_p)
    with pytest.raises(ValueError, match="photographic"):
        run_photographic_restoration(norm_fits)

    # 2. JPEG/PNG/TIFF CANNOT enter FITS calibration or Tiny U-Net even if overridden to FITS_TELESCOPE
    with _make_client(tmp_path) as client:
        rgb = np.stack([_star_scene()] * 3, axis=-1)
        jpg_buf = io.BytesIO()
        Image.fromarray(np.round(rgb * 255.0).astype(np.uint8)).save(jpg_buf, format="JPEG", quality=92)
        up = client.post(
            "/api/v1/upload",
            data={"role": "light"},
            files={"file": ("misleading.jpg", jpg_buf.getvalue(), "image/jpeg")},
        )
        assert up.status_code == 201
        uid = up.json()["upload_id"]
        tok = up.json()["owner_token"]

        # Manual override to FITS_TELESCOPE MUST NOT bypass photographic format precedence
        ov = client.put(
            f"/api/v1/classify/{uid}/override",
            headers={"X-AstroClear-Token": tok},
            json={"classification": "FITS_TELESCOPE", "reason": "Test precedence"},
        )
        assert ov.status_code == 200

        ad = client.get(f"/api/v1/adaptive/{uid}", headers={"X-AstroClear-Token": tok}).json()
        assert ad["actual_pipeline_kind"] == "photographic"
        assert ad["selected_pipeline"] == "photographic"
        assert ad["format_precedence_applied"] is True
        assert ad["suggested_process_config"]["enable_calibration"] is False
        assert ad["suggested_process_config"]["tiny_unet_allowed"] is False

        # Confirming scientific_fits MUST fail (409)
        assert (
            client.post(
                f"/api/v1/adaptive/{uid}/confirm",
                headers={"X-AstroClear-Token": tok},
                json={"confirm": True, "selected_pipeline": "scientific_fits", "acknowledged_warnings": True},
            ).status_code
            == 409
        )

        # Calibration endpoint & Tiny U-Net MUST reject photographic uploads (422)
        assert client.post("/api/v1/calibrate", headers={"X-AstroClear-Token": tok}, json={"upload_id": uid}).status_code == 422
        assert (
            client.post(
                "/api/v1/process",
                headers={"X-AstroClear-Token": tok},
                json={"upload_id": uid, "denoise_mode": "tiny_unet_n2n"},
            ).status_code
            == 422
        )

        # Scientific CalibrationEngine must NEVER be instantiated when processing JPEG
        with patch("app.services.job_manager.CalibrationEngine", side_effect=AssertionError("CalibrationEngine forbidden on JPEG")):
            ok_c = client.post(
                f"/api/v1/adaptive/{uid}/confirm",
                headers={"X-AstroClear-Token": tok},
                json={"confirm": True, "selected_pipeline": "photographic", "acknowledged_warnings": True},
            )
            assert ok_c.status_code == 200
            p = client.post(
                "/api/v1/process",
                headers={"X-AstroClear-Token": tok},
                json={"upload_id": uid, "enforce_adaptive_confirmation": True},
            )
            assert p.status_code == 202
            st = _wait_job(client, p.json()["job_id"], p.json()["job_token"])
            assert st["status"] == "completed"


def test_metrics_never_mix_scientific_and_photographic_paths(tmp_path: Path) -> None:
    fits_p = tmp_path / "m_sci.fits"
    fits_p.write_bytes(_fits_bytes(_star_scene(), BAYERPAT="RGGB", IMAGETYP="LIGHT"))
    jpg_p = tmp_path / "m_photo.jpg"
    Image.fromarray(np.round(np.stack([_star_scene()] * 3, axis=-1) * 255.0).astype(np.uint8)).save(jpg_p)

    q_fits = analyze_image_quality(
        fits_p,
        upload_id="a" * 32,
        header_summary={"pipeline_kind": "scientific_fits", "detected_format": "FITS", "width": 180, "height": 180, "bayerpat": "RGGB"},
        image_category="FITS_TELESCOPE",
    )
    q_jpg = analyze_image_quality(
        jpg_p,
        upload_id="b" * 32,
        header_summary={"pipeline_kind": "photographic", "detected_format": "JPEG", "extension": ".jpg", "width": 180, "height": 180},
        image_category="FITS_TELESCOPE",  # Even with conflicting category, format rules keep it photographic!
    )
    assert q_fits.analysis_type == "scientific_fits"
    assert q_jpg.analysis_type == "photographic"
    assert {m.key for m in q_fits.metrics}.isdisjoint({m.key for m in q_jpg.metrics})


def test_unknown_requires_confirmation_unsupported_rejected_and_limits(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_ram_mb=128, max_upload_mb=2) as client:
        # Unknown/ambiguous flat grey PNG must block execution under adaptive confirmation until confirmed
        flat_png = io.BytesIO()
        Image.fromarray(np.full((120, 120, 3), 24, dtype=np.uint8)).save(flat_png, format="PNG")
        r_u1 = client.post("/api/v1/upload", files={"file": ("ambig.png", flat_png.getvalue(), "image/png")})
        assert r_u1.status_code == 201, r_u1.text
        u1 = r_u1.json()
        uid, tok = u1["upload_id"], u1["owner_token"]
        ad = client.get(f"/api/v1/adaptive/{uid}", headers={"X-AstroClear-Token": tok}).json()
        assert ad["requires_confirmation"] is True
        assert (
            client.post(
                "/api/v1/process",
                headers={"X-AstroClear-Token": tok},
                json={"upload_id": uid, "enforce_adaptive_confirmation": True},
            ).status_code
            == 409
        )

        # HEIC / DNG unsupported formats rejected cleanly
        assert client.post("/api/v1/upload", files={"file": ("raw.heic", b"ftypheic" + b"\x00" * 64)}).status_code == 415
        assert client.post("/api/v1/upload", files={"file": ("raw.dng", b"II*\x00" + b"\x00" * 64)}).status_code == 415

        # Memory budget limit rejects oversized dimensions without inflating limits
        big_png = io.BytesIO()
        Image.fromarray(np.zeros((2500, 2500, 3), dtype=np.uint8)).save(big_png, format="PNG")
        assert client.post("/api/v1/upload", files={"file": ("mem_bomb.png", big_png.getvalue(), "image/png")}).status_code in (413, 422)


def test_scientific_fits_preservation_and_default_denoise_off(tmp_path: Path) -> None:
    assert ProcessRequest(upload_id="u" * 32).denoise_mode == "off"
    arr = _star_scene(240, 240, noise=0.003)
    arr[6, 6] = -0.025  # Negative linear float excursion
    p_fits = tmp_path / "neg.fits"
    p_fits.write_bytes(_fits_bytes(arr, BAYERPAT="RGGB", IMAGETYP="LIGHT", EXPTIME=45.0))
    sha0 = hashlib.sha256(p_fits.read_bytes()).hexdigest()

    pipe = AstroClearPipeline()
    raw, hdr, _ = __import__("app.processing", fromlist=["load_fits"]).load_fits(p_fits)
    res = pipe.process_array(
        raw,
        hdr,
        config=PipelineConfig(enable_calibration=False, enable_background_correction=True, enable_trail_detection=False),
        source_path=p_fits,
    )
    assert hashlib.sha256(p_fits.read_bytes()).hexdigest() == sha0
    assert bool(np.any(res.restored_data < 0.0))
    assert str(res.header.get("BAYERPAT")) == "RGGB"
    assert float(res.header.get("EXPTIME")) == pytest.approx(45.0)


def test_level18_validation_artifact_exists_and_excludes_m33() -> None:
    art = Path(__file__).resolve().parents[2] / "evaluation" / "results_level18" / "level18_validation_results.json"
    if not art.is_file():
        pytest.skip("Run evaluation/run_level18_validation.py to materialize Level 18 JSON artifact.")
    data = json.loads(art.read_text(encoding="utf-8"))
    assert data["scientific_fits_validation"]["m33_excluded"] is True
    assert data["scientific_fits_validation"]["default_denoise_mode"] == "off"
    assert data["scientific_fits_validation"]["ground_truth_synthetic"]["metric_type"] == "GROUND_TRUTH_REFERENCE"
    for row in data["scientific_fits_validation"]["permitted_real_fits_proxy"]:
        assert row["metric_type"] == "PROXY_NO_GROUND_TRUTH"
    assert {r["format"] for r in data["photographic_validation"]["format_matrix"]} == {"JPEG", "PNG", "TIFF"}
