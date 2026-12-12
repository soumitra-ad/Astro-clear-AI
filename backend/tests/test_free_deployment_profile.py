"""Tests for Render Free (512 MB) deployment profile and hosted restrictions."""

from __future__ import annotations

import io
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.main import create_app


BACKEND_ROOT = Path(__file__).resolve().parents[1]


def _make_small_fits_bytes(height: int = 128, width: int = 128) -> bytes:
    rng = np.random.default_rng(7)
    data = np.clip(rng.normal(0.05, 0.005, (height, width)), 0.0, 1.0).astype(np.float32)
    hdu = fits.PrimaryHDU(data=data)
    hdu.header["BAYERPAT"] = "RGGB"
    hdu.header["EXPTIME"] = 120.0
    hdu.header["GAIN"] = 100
    hdu.header["CCD-TEMP"] = -10.0
    hdu.header["INSTRUME"] = "ZWO ASI533MC Pro"
    buf = io.BytesIO()
    hdu.writeto(buf)
    return buf.getvalue()


def _make_png_bytes(width: int = 256, height: int = 256) -> bytes:
    rng = np.random.default_rng(19)
    arr = np.clip(rng.normal(24, 6, (height, width, 3)), 0, 255).astype(np.uint8)
    arr[height // 2 - 4 : height // 2 + 4, width // 2 - 4 : width // 2 + 4] = 240
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_free_profile_settings_cap_limits_and_preserve_full_default(tmp_path: Path) -> None:
    full_cfg = Settings(temp_dir=tmp_path / "full")
    assert full_cfg.deployment_profile == "full"
    assert full_cfg.max_upload_mb == 64
    assert full_cfg.max_image_width == 6144
    assert full_cfg.fits_processing_enabled is True
    assert full_cfg.ai_denoising_enabled is True

    free_cfg = Settings(deployment_profile="free", temp_dir=tmp_path / "free")
    assert free_cfg.is_free_profile is True
    assert free_cfg.max_upload_mb == 5
    assert free_cfg.max_combined_upload_mb == 5
    assert free_cfg.max_image_width == 1024
    assert free_cfg.max_image_height == 1024
    assert free_cfg.max_image_pixels == 1024 * 1024
    assert free_cfg.max_processing_memory_mb <= 256
    assert free_cfg.max_active_jobs_per_user == 1
    assert free_cfg.max_concurrent_jobs == 1
    assert free_cfg.uvicorn_workers == 1
    assert free_cfg.job_ttl_seconds <= 1800
    assert free_cfg.fits_processing_enabled is False
    assert free_cfg.ai_denoising_enabled is False


def test_free_profile_startup_skips_torch_and_ccdproc() -> None:
    env = dict(os.environ)
    env["ASTROCLEAR_DEPLOYMENT_PROFILE"] = "free"
    env["PYTHONPATH"] = str(BACKEND_ROOT)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, app.main; "
            "print('TORCH=' + str('torch' in sys.modules)); "
            "print('CCDPROC=' + str('ccdproc' in sys.modules))",
        ],
        cwd=str(BACKEND_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "TORCH=False" in proc.stdout
    assert "CCDPROC=False" in proc.stdout


def test_free_profile_capabilities_and_server_enforced_limits(tmp_path: Path) -> None:
    cfg = Settings(
        deployment_profile="free",
        temp_dir=tmp_path / "tmp_jobs",
        cors_origins="https://astroclear.example.vercel.app",
    )
    with TestClient(create_app(cfg)) as client:
        caps = client.get("/api/v1/capabilities")
        assert caps.status_code == 200
        body = caps.json()
        assert body["deployment_profile"] == "free"
        assert body["limits"]["max_upload_mb"] == 5
        assert body["limits"]["max_image_width"] == 1024
        assert body["limits"]["max_image_height"] == 1024
        assert body["denoise_modes"]["tiny_unet_n2n"]["available"] is False
        hr = body["hosted_restrictions"]
        assert hr["is_free_tier"] is True
        assert hr["fits_processing_enabled"] is False
        assert hr["fits_inspection_enabled"] is True
        assert hr["photographic_enhancement_enabled"] is True
        assert hr["ai_denoising_enabled"] is False
        assert hr["ephemeral_storage"] is True
        assert hr["cold_start_expected"] is True

        # Reject > 5 MB upload on server
        oversized = b"\x89PNG\r\n\x1a\n" + b"0" * (5 * 1024 * 1024 + 1024)
        res_big = client.post(
            "/api/v1/upload",
            files={"file": ("too_big.png", oversized, "image/png")},
            data={"role": "light"},
        )
        assert res_big.status_code == 413

        # Reject > 1024x1024 image dimensions on server
        large_png = _make_png_bytes(width=1100, height=1100)
        res_dims = client.post(
            "/api/v1/upload",
            files={"file": ("too_wide.png", large_png, "image/png")},
            data={"role": "light"},
        )
        assert res_dims.status_code in (413, 422)


def test_free_profile_allows_fits_inspection_but_blocks_fits_jobs(tmp_path: Path) -> None:
    cfg = Settings(
        deployment_profile="free",
        temp_dir=tmp_path / "tmp_jobs",
        cors_origins="https://astroclear.example.vercel.app",
    )
    with TestClient(create_app(cfg)) as client:
        fits_bytes = _make_small_fits_bytes(128, 128)
        up = client.post(
            "/api/v1/upload",
            files={"file": ("M31_sample.fits", fits_bytes, "application/fits")},
            data={"role": "light"},
        )
        assert up.status_code == 201, up.text
        uid = up.json()["upload_id"]
        tok = up.json()["owner_token"]
        headers = {"X-AstroClear-Token": tok}

        meta = client.get(f"/api/v1/metadata/{uid}", headers=headers)
        assert meta.status_code == 200
        assert meta.json()["detected_format"] == "FITS"

        qual = client.post(f"/api/v1/quality/{uid}", headers=headers)
        assert qual.status_code == 200

        proc = client.post(
            "/api/v1/process",
            headers=headers,
            json={"upload_id": uid, "denoise_mode": "off"},
        )
        assert proc.status_code == 422
        assert "free tier" in proc.json()["detail"].lower()

        cal = client.post(
            "/api/v1/calibrate",
            headers=headers,
            json={"upload_id": uid},
        )
        assert cal.status_code == 422


def test_free_profile_photographic_processing_succeeds_and_cleans_temp(tmp_path: Path) -> None:
    cfg = Settings(
        deployment_profile="free",
        temp_dir=tmp_path / "tmp_jobs",
        cors_origins="https://astroclear.example.vercel.app",
    )
    with TestClient(create_app(cfg)) as client:
        png_bytes = _make_png_bytes(width=256, height=256)
        up = client.post(
            "/api/v1/upload",
            files={"file": ("night_sky.png", png_bytes, "image/png")},
            data={"role": "light"},
        )
        assert up.status_code == 201, up.text
        uid = up.json()["upload_id"]
        tok = up.json()["owner_token"]

        sub = client.post(
            "/api/v1/process",
            headers={"X-AstroClear-Token": tok},
            json={"upload_id": uid, "photographic_mode": "conservative"},
        )
        assert sub.status_code == 202, sub.text
        jid = sub.json()["job_id"]
        jtok = sub.json()["job_token"]

        status_data = {}
        for _ in range(40):
            res = client.get(f"/api/v1/status/{jid}", headers={"X-AstroClear-Token": jtok})
            assert res.status_code == 200
            status_data = res.json()
            if status_data["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)

        assert status_data["status"] == "completed", status_data
        dl = client.get(f"/api/v1/download/{jid}/restored.png", headers={"X-AstroClear-Token": jtok})
        assert dl.status_code == 200
        assert not (tmp_path / "tmp_jobs" / "jobs" / jid / "work").exists()
