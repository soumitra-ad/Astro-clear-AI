"""Level 21 end-to-end integration tests verifying the full FITS and Photographic user journeys."""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pytest
import tifffile
from astropy.io import fits
from fastapi.testclient import TestClient
from PIL import Image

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
        max_daily_jobs_per_user=25,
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


def _star_scene(h: int = 240, w: int = 240, noise: float = 0.008) -> np.ndarray:
    rng = np.random.default_rng(21)
    arr = rng.normal(0.05, noise, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    arr += (0.14 * np.exp(-((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2) / (2 * 22.0**2))).astype(np.float32)
    for sy, sx in ((32, 42), (48, 176), (96, 84), (112, 192), (168, 56), (184, 152), (208, 112)):
        arr += (0.65 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.6**2))).astype(np.float32)
    return arr


def _wait_job(client: TestClient, job_id: str, job_token: str, timeout: float = 12.0) -> dict:
    deadline = time.time() + timeout
    headers = {"X-AstroClear-Token": job_token}
    while time.time() < deadline:
        res = client.get(f"/api/v1/status/{job_id}", headers=headers)
        assert res.status_code == 200
        st = res.json()
        if st["status"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out.")


def test_complete_scientific_fits_user_journey(tmp_path: Path) -> None:
    """Upload -> Validate -> Metadata -> Classify -> Quality -> Adaptive -> Confirm -> Process -> Compare -> Download."""
    with _make_client(tmp_path) as client:
        # Health & Capabilities check across all modules
        assert client.get("/health").status_code == 200
        caps = client.get("/api/v1/capabilities").json()
        for section in ("denoise_modes", "classifier", "quality_analyzer", "adaptive_engine", "photographic_engine", "limits"):
            assert section in caps

        arr = _star_scene(noise=0.003)
        arr[6, 6] = -0.03  # Negative residual to prove linear preservation
        raw_fits = _fits_bytes(arr, BAYERPAT="RGGB", IMAGETYP="LIGHT", EXPTIME=60.0, OBJECT="M31")
        orig_sha = hashlib.sha256(raw_fits).hexdigest()

        # 1. Upload & Validate
        up = client.post(
            "/api/v1/upload",
            data={"role": "light"},
            files={"file": ("m31_light.fits", raw_fits, "application/fits")},
        )
        assert up.status_code == 201
        uid, tok = up.json()["upload_id"], up.json()["owner_token"]
        stored_file = Path(client.app.state.job_manager.get_upload(uid, tok).file_path)
        assert hashlib.sha256(stored_file.read_bytes()).hexdigest() == orig_sha

        val = client.post(f"/api/v1/validate/{uid}", headers={"X-AstroClear-Token": tok})
        assert val.status_code == 200 and val.json()["valid"] is True

        # 2. Metadata & Classification (Level 13)
        meta = client.get(f"/api/v1/metadata/{uid}", headers={"X-AstroClear-Token": tok})
        assert meta.status_code == 200
        assert meta.json()["detected_format"] == "FITS"
        cls_env = client.get(f"/api/v1/classify/{uid}", headers={"X-AstroClear-Token": tok}).json()
        assert cls_env["classification"] in ("FITS_TELESCOPE", "DEEP_SKY")

        # 3. Quality Analysis (Level 14)
        qual = client.get(f"/api/v1/quality/{uid}", headers={"X-AstroClear-Token": tok})
        assert qual.status_code == 200
        assert qual.json()["analysis_type"] == "scientific_fits"

        # 4. Adaptive Decision & Confirmation (Level 15)
        dec = client.get(f"/api/v1/adaptive/{uid}", headers={"X-AstroClear-Token": tok}).json()
        assert dec["selected_pipeline"] == "scientific_fits"
        assert dec["suggested_process_config"]["denoise_mode"] == "off"
        if dec["requires_confirmation"]:
            cf = client.post(
                f"/api/v1/adaptive/{uid}/confirm",
                headers={"X-AstroClear-Token": tok},
                json={"confirm": True, "selected_pipeline": "scientific_fits", "acknowledged_warnings": True},
            )
            assert cf.status_code == 200

        # 5. Process & Poll
        proc = client.post(
            "/api/v1/process",
            headers={"X-AstroClear-Token": tok},
            json={
                "upload_id": uid,
                "enable_calibration": False,
                "denoise_mode": "off",
                "enforce_adaptive_confirmation": True,
            },
        )
        assert proc.status_code == 202
        jid, jtok = proc.json()["job_id"], proc.json()["job_token"]
        st = _wait_job(client, jid, jtok)
        assert st["status"] == "completed"
        for artifact in ("restored.fits", "before_preview.png", "after_preview.png", "audit.json"):
            assert artifact in st["available_artifacts"]

        # 6. Compare & Download Outputs
        cmp_res = client.get(f"/api/v1/compare/{jid}", headers={"X-AstroClear-Token": jtok})
        assert cmp_res.status_code == 200
        assert cmp_res.json()["denoising"]["mode"] == "off"

        dl_fits = client.get(f"/api/v1/download/{jid}/restored.fits", headers={"X-AstroClear-Token": jtok})
        assert dl_fits.status_code == 200
        with fits.open(io.BytesIO(dl_fits.content)) as hdul:
            out_arr = hdul[0].data
            assert out_arr.shape == (240, 240)
            assert bool(np.any(out_arr < 0.0))

        dl_before = client.get(f"/api/v1/download/{jid}/before_preview.png", headers={"X-AstroClear-Token": jtok})
        dl_after = client.get(f"/api/v1/download/{jid}/after_preview.png", headers={"X-AstroClear-Token": jtok})
        assert dl_before.status_code == 200 and dl_after.status_code == 200
        with Image.open(io.BytesIO(dl_before.content)) as p_b, Image.open(io.BytesIO(dl_after.content)) as p_a:
            # 240x240 RGGB Bayer packs 2x2 sub-grid into 120x120 RGB web previews
            assert p_b.size == p_a.size == (120, 120)

        # Original stored upload unchanged
        assert hashlib.sha256(stored_file.read_bytes()).hexdigest() == orig_sha


@pytest.mark.parametrize(
    "fname,fmt,mime,expected_artifact",
    [
        ("night_sky.jpg", "JPEG", "image/jpeg", "restored.jpg"),
        ("nebula_alpha.png", "PNG", "image/png", "restored.png"),
        ("cluster_16bit.tiff", "TIFF", "image/tiff", "restored.tiff"),
    ],
)
def test_complete_photographic_user_journey(
    tmp_path: Path,
    fname: str,
    fmt: str,
    mime: str,
    expected_artifact: str,
) -> None:
    """Upload -> Validate -> Metadata -> Classify -> Quality -> Adaptive -> Confirm -> Enhance -> Compare -> Download."""
    with _make_client(tmp_path) as client:
        gray = np.clip(_star_scene(noise=0.015), 0.0, 1.0)
        rgb = np.stack([gray * 1.03, gray * 0.99, gray * 0.95], axis=-1)
        buf = io.BytesIO()
        if fmt == "JPEG":
            Image.fromarray(np.round(rgb * 255.0).astype(np.uint8)).save(buf, format="JPEG", quality=92)
        elif fmt == "PNG":
            rgba = np.dstack([np.round(rgb * 255.0).astype(np.uint8), np.full((240, 240), 230, dtype=np.uint8)])
            Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
        else:
            tifffile.imwrite(buf, np.round(rgb * 65535.0).astype(np.uint16))

        raw_bytes = buf.getvalue()
        orig_sha = hashlib.sha256(raw_bytes).hexdigest()

        up = client.post("/api/v1/upload", data={"role": "light"}, files={"file": (fname, raw_bytes, mime)})
        assert up.status_code == 201
        uid, tok = up.json()["upload_id"], up.json()["owner_token"]
        stored_file = Path(client.app.state.job_manager.get_upload(uid, tok).file_path)

        assert client.post(f"/api/v1/validate/{uid}", headers={"X-AstroClear-Token": tok}).json()["valid"] is True
        assert client.get(f"/api/v1/metadata/{uid}", headers={"X-AstroClear-Token": tok}).json()["pipeline_kind"] == "photographic"
        qual = client.get(f"/api/v1/quality/{uid}", headers={"X-AstroClear-Token": tok}).json()
        assert qual["analysis_type"] == "photographic"

        dec = client.get(f"/api/v1/adaptive/{uid}", headers={"X-AstroClear-Token": tok}).json()
        assert dec["actual_pipeline_kind"] == "photographic"
        if dec["requires_confirmation"]:
            assert (
                client.post(
                    f"/api/v1/adaptive/{uid}/confirm",
                    headers={"X-AstroClear-Token": tok},
                    json={"confirm": True, "selected_pipeline": "photographic", "acknowledged_warnings": True},
                ).status_code
                == 200
            )

        proc = client.post(
            "/api/v1/process",
            headers={"X-AstroClear-Token": tok},
            json={
                "upload_id": uid,
                "photographic_mode": "conservative",
                "enable_calibration": False,
                "enforce_adaptive_confirmation": True,
            },
        )
        assert proc.status_code == 202
        jid, jtok = proc.json()["job_id"], proc.json()["job_token"]
        st = _wait_job(client, jid, jtok)
        assert st["status"] == "completed"
        assert expected_artifact in st["available_artifacts"]

        cmp_data = client.get(f"/api/v1/compare/{jid}", headers={"X-AstroClear-Token": jtok}).json()
        assert cmp_data["pipeline_kind"] == "photographic"
        assert cmp_data["calibration_status"] == "NOT_APPLICABLE"
        assert cmp_data["output_validation_status"] == "VALIDATED"

        dl = client.get(f"/api/v1/download/{jid}/{expected_artifact}", headers={"X-AstroClear-Token": jtok})
        assert dl.status_code == 200
        if fmt == "TIFF":
            with tifffile.TiffFile(io.BytesIO(dl.content)) as tf:
                out_arr = tf.asarray()
                assert out_arr.dtype == np.uint16 and out_arr.shape[:2] == (240, 240)
        else:
            with Image.open(io.BytesIO(dl.content)) as dec_img:
                assert dec_img.size == (240, 240)
                if fmt == "PNG":
                    assert dec_img.mode == "RGBA"

        # Audit JSON & ownership check
        audit = client.get(f"/api/v1/download/{jid}/audit.json", headers={"X-AstroClear-Token": jtok})
        assert audit.status_code == 200
        assert json.loads(audit.text)["processing_mode"] == "conservative"
        assert client.get(f"/api/v1/download/{jid}/{expected_artifact}", headers={"X-AstroClear-Token": "bad_token_123456"}).status_code == 403
        assert hashlib.sha256(stored_file.read_bytes()).hexdigest() == orig_sha


def test_security_cancellation_and_error_clarity(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Unsupported HEIC returns friendly 415 without internal host paths
        r_heic = client.post("/api/v1/upload", files={"file": ("mobile.heic", b"ftypheic" + b"\x00" * 32)})
        assert r_heic.status_code == 415
        assert "/Users/" not in r_heic.text and "Traceback" not in r_heic.text

        # Corrupt JPEG returns readable 400/422 without leaking paths
        r_bad = client.post("/api/v1/upload", files={"file": ("broken.jpg", b"\xff\xd8\xff\xe0bad", "image/jpeg")})
        assert r_bad.status_code in (400, 422)
        assert "/Users/" not in r_bad.text

        # Ownership & cleanup via DELETE /jobs/{job_id}
        raw = _fits_bytes(_star_scene(noise=0.004), BAYERPAT="RGGB", IMAGETYP="LIGHT")
        up = client.post("/api/v1/upload", files={"file": ("ok.fits", raw)}).json()
        uid, tok = up["upload_id"], up["owner_token"]
        assert client.get(f"/api/v1/metadata/{uid}").status_code == 401
        assert client.get(f"/api/v1/metadata/{uid}", headers={"X-AstroClear-Token": "wrong_tok_000000"}).status_code == 403

        proc = client.post("/api/v1/process", headers={"X-AstroClear-Token": tok}, json={"upload_id": uid, "enable_calibration": False}).json()
        jid, jtok = proc["job_id"], proc["job_token"]
        del_r = client.delete(f"/api/v1/jobs/{jid}", headers={"X-AstroClear-Token": jtok})
        assert del_r.status_code == 200
        assert not (tmp_path / "tmp_jobs" / "jobs" / jid).exists()


def test_default_asgi_app_startup_and_routes() -> None:
    """Verify production entrypoint app.main:app boots cleanly with all routes wired."""
    from app.main import app

    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        caps = client.get("/api/v1/capabilities")
        assert caps.status_code == 200
        data = caps.json()
        assert data["photographic_engine"]["default_mode"] == "conservative"
        assert data["adaptive_engine"]["routes"] == [
            "scientific_fits",
            "photographic",
            "confirmation_required",
            "rejected",
        ]
        assert data["classifier"]["version"]
        assert data["quality_analyzer"]["version"]
