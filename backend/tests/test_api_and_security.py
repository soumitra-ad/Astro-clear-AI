"""Level 6 tests for FastAPI endpoints, async jobs, and defense-in-depth security."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from astropy.io import fits
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.ml.models import build_model
from app.processing import load_fits


def _fits_bytes(data: np.ndarray, **hdr_overrides: object) -> bytes:
    hdr = fits.Header()
    hdr["INSTRUME"] = "ZWO ASI533MC Pro"
    hdr["BAYERPAT"] = "RGGB"
    hdr["XBINNING"] = 1
    hdr["YBINNING"] = 1
    hdr["GAIN"] = 200
    hdr["OFFSET"] = 70
    hdr["EXPTIME"] = 60.0
    hdr["CCD-TEMP"] = -10.0
    hdr["FOCALLEN"] = 845.0
    hdr["SITELAT"] = 35.33
    for k, v in hdr_overrides.items():
        hdr[k] = v
    buf = io.BytesIO()
    fits.PrimaryHDU(data=data, header=hdr).writeto(buf)
    return buf.getvalue()


def _synthetic_bayer_frame(shape: tuple[int, int] = (256, 256), with_trail: bool = True) -> np.ndarray:
    rng = np.random.default_rng(17)
    img = rng.normal(0.08, 0.0015, shape).astype(np.float32)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    img += (0.015 * (xx / shape[1])).astype(np.float32)  # gradient
    img += (0.45 * np.exp(-((yy - 80) ** 2 + (xx - 80) ** 2) / (2 * 2.2**2))).astype(np.float32)
    if with_trail:
        d = np.abs((yy - 20) * 0.707 - (xx - 20) * 0.707)
        t = (yy - 20) * 0.707 + (xx - 20) * 0.707
        trail = (t >= 0) & (t <= 280) & (d <= 2.0)
        img += np.where(trail, 0.05 * np.exp(-(d**2) / 2.0), 0.0).astype(np.float32)
    return img


def _make_client(tmp_path: Path, **setting_overrides: object) -> TestClient:
    defaults = {
        "env": "development",
        "temp_dir": tmp_path / "tmp_jobs",
        "checkpoint_path": tmp_path / "missing_ckpt.pt",
        "max_upload_mb": 4,
        "max_image_width": 512,
        "max_image_height": 512,
        "rate_limit_per_minute": 100,
        "job_ttl_seconds": 3600,
    }
    defaults.update(setting_overrides)
    app = create_app(Settings(**defaults))
    return TestClient(app)


def _wait_for_job(client: TestClient, job_id: str, job_token: str, timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        resp = client.get(f"/api/v1/status/{job_id}", headers={"X-AstroClear-Token": job_token})
        assert resp.status_code == 200
        payload = resp.json()
        if payload["status"] in ("completed", "failed", "cancelled"):
            return payload
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_s}s")


def test_security_headers_and_upload_validation_guards(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_upload_mb=1) as client:
        # 1. Malicious filenames rejected (including '..' and backslash traversal;
        # note httpx strips POSIX '/' prefixes client-side, so test raw multipart header too)
        good = _fits_bytes(_synthetic_bayer_frame((64, 64), with_trail=False))
        for bad_name in ("..evil.fits", "sub\\evil.fits", "bad\x00name.fits"):
            r = client.post("/api/v1/upload", files={"file": (bad_name, good, "application/fits")})
            assert r.status_code == 400
        # Send raw multipart header containing '../../etc/passwd.fits' bypassing client normalization
        boundary = "----AstroBoundary"
        raw_body = (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="../../etc/passwd.fits"\r\n'
            f"Content-Type: application/fits\r\n\r\n"
        ).encode("utf-8") + good + f"\r\n--{boundary}--\r\n".encode("utf-8")
        r_trav = client.post(
            "/api/v1/upload",
            content=raw_body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        assert r_trav.status_code == 400

        # 2. Disallowed extension rejected
        r_ext = client.post("/api/v1/upload", files={"file": ("image.png", good, "image/png")})
        assert r_ext.status_code == 415

        # 3. Non-FITS content disguised as .fits rejected by magic byte check
        r_fake = client.post("/api/v1/upload", files={"file": ("fake.fits", b"\x89PNG\r\n\x1a\n" + b"0" * 3000)})
        assert r_fake.status_code == 400
        assert "SIMPLE" in r_fake.json()["detail"]

        # 4. NaN pixels rejected
        nan_arr = _synthetic_bayer_frame((64, 64), with_trail=False)
        nan_arr[5, 5] = np.nan
        r_nan = client.post("/api/v1/upload", files={"file": ("nan.fits", _fits_bytes(nan_arr))})
        assert r_nan.status_code == 422

        # 5. Oversized dimensions rejected (> 512x512 limit, uint8 keeps size < 1 MB)
        big_dim = _fits_bytes(np.zeros((600, 600), dtype=np.uint8))
        r_dim = client.post("/api/v1/upload", files={"file": ("big_dim.fits", big_dim)})
        assert r_dim.status_code == 422

        # 6. Oversized byte payload rejected (> 1 MB streaming cap)
        over_bytes = b"SIMPLE  = " + b" " * (1024 * 1024 + 5000)
        r_big = client.post("/api/v1/upload", files={"file": ("huge.fits", over_bytes)})
        assert r_big.status_code == 413

        # 7. Direct transient validate endpoint leaves no stored file behind
        r_val = client.post("/api/v1/validate", files={"file": ("ok.fits", good)})
        assert r_val.status_code == 200
        assert r_val.json()["valid"] is True
        assert list((tmp_path / "tmp_jobs" / "uploads").iterdir()) == []

        # 8. Security headers present
        h = r_val.headers
        assert h.get("x-content-type-options") == "nosniff"
        assert h.get("x-frame-options") == "DENY"
        assert h.get("referrer-policy") == "no-referrer"
        assert h.get("cache-control") == "no-store"
        assert h.get("content-security-policy") == "default-src 'none'"


def test_ownership_isolation_and_download_permissions(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        raw = _fits_bytes(_synthetic_bayer_frame((256, 256), with_trail=True))
        up = client.post("/api/v1/upload", files={"file": ("light.fits", raw)})
        assert up.status_code == 201
        uid = up.json()["upload_id"]
        tok = up.json()["owner_token"]

        # Missing or wrong token blocked on metadata/validate/process
        assert client.get(f"/api/v1/metadata/{uid}").status_code == 401
        assert client.get(f"/api/v1/metadata/{uid}", headers={"X-AstroClear-Token": "wrong"}).status_code == 403
        assert client.post(f"/api/v1/validate/{uid}", headers={"X-AstroClear-Token": "wrong"}).status_code == 403
        assert client.post("/api/v1/process", json={"upload_id": uid}, headers={"X-AstroClear-Token": "wrong"}).status_code == 403

        # Valid owner retrieves metadata & runs async process
        meta = client.get(f"/api/v1/metadata/{uid}", headers={"X-AstroClear-Token": tok})
        assert meta.status_code == 200
        assert meta.json()["header_summary"]["width"] == 256

        proc = client.post(
            "/api/v1/process",
            json={"upload_id": uid, "enable_calibration": False, "denoise_mode": "off"},
            headers={"X-AstroClear-Token": tok},
        )
        assert proc.status_code == 202
        jid = proc.json()["job_id"]
        jtok = proc.json()["job_token"]

        final_st = _wait_for_job(client, jid, jtok)
        assert final_st["status"] == "completed"
        assert "restored.fits" in final_st["available_artifacts"]
        assert "before_preview.png" in final_st["available_artifacts"]

        # Unauthorized access to status/compare/download blocked
        assert client.get(f"/api/v1/status/{jid}").status_code == 401
        assert client.get(f"/api/v1/status/{jid}", headers={"X-AstroClear-Token": tok}).status_code == 403
        assert client.get(f"/api/v1/compare/{jid}", headers={"X-AstroClear-Token": "wrong"}).status_code == 403
        assert client.get(f"/api/v1/download/{jid}/restored.fits", headers={"X-AstroClear-Token": "wrong"}).status_code == 403

        # Non-allowlisted artifact name rejected even with valid job token
        assert client.get(f"/api/v1/download/{jid}/secret.txt", headers={"X-AstroClear-Token": jtok}).status_code == 400

        # Valid download succeeds and returns valid FITS with attachment header
        dl = client.get(f"/api/v1/download/{jid}/restored.fits", headers={"X-AstroClear-Token": jtok})
        assert dl.status_code == 200
        assert "attachment;" in dl.headers.get("content-disposition", "")
        dl_path = tmp_path / "downloaded.fits"
        dl_path.write_bytes(dl.content)
        arr, hdr, _ = load_fits(dl_path)
        assert arr.shape == (256, 256)
        assert hdr["CALSTAT"] == "UNCALIBRATED"


def test_denoise_modes_and_missing_checkpoint_refusal(tmp_path: Path) -> None:
    raw = _fits_bytes(_synthetic_bayer_frame((256, 256), with_trail=False))

    # 1. Missing checkpoint -> tiny_unet_n2n explicitly rejected (422), never silently substituted
    with _make_client(tmp_path / "no_ckpt") as client:
        caps = client.get("/api/v1/capabilities").json()
        assert caps["denoise_modes"]["off"]["available"] is True
        assert caps["denoise_modes"]["classical_bilateral"]["available"] is True
        assert caps["denoise_modes"]["tiny_unet_n2n"]["available"] is False

        up = client.post("/api/v1/upload", files={"file": ("sub.fits", raw)}).json()
        r_fail = client.post(
            "/api/v1/process",
            json={"upload_id": up["upload_id"], "enable_calibration": False, "denoise_mode": "tiny_unet_n2n"},
            headers={"X-AstroClear-Token": up["owner_token"]},
        )
        assert r_fail.status_code == 422
        assert "Checkpoint not found" in r_fail.json()["detail"]

        # classical_bilateral works cleanly
        r_bil = client.post(
            "/api/v1/process",
            json={"upload_id": up["upload_id"], "enable_calibration": False, "denoise_mode": "classical_bilateral"},
            headers={"X-AstroClear-Token": up["owner_token"]},
        )
        assert r_bil.status_code == 202
        st = _wait_for_job(client, r_bil.json()["job_id"], r_bil.json()["job_token"])
        assert st["status"] == "completed"
        cmp_data = client.get(
            f"/api/v1/compare/{r_bil.json()['job_id']}",
            headers={"X-AstroClear-Token": r_bil.json()["job_token"]},
        ).json()
        assert cmp_data["denoising"]["mode"] == "classical_bilateral"

    # 2. Valid checkpoint -> tiny_unet_n2n succeeds
    ckpt = tmp_path / "tiny_unet_bayer_n2n.pt"
    model = build_model("tiny_unet", width=16)
    torch.save(model.state_dict(), ckpt)
    ckpt.with_suffix(".json").write_text(
        '{"arch": "tiny_unet", "width": 16, "params": 1000, "splits_train_only": true}',
        encoding="utf-8",
    )
    with _make_client(tmp_path / "with_ckpt", checkpoint_path=ckpt) as client_ai:
        assert client_ai.get("/api/v1/capabilities").json()["denoise_modes"]["tiny_unet_n2n"]["available"] is True
        up = client_ai.post("/api/v1/upload", files={"file": ("sub.fits", raw)}).json()
        r_ai = client_ai.post(
            "/api/v1/process",
            json={"upload_id": up["upload_id"], "enable_calibration": False, "denoise_mode": "tiny_unet_n2n"},
            headers={"X-AstroClear-Token": up["owner_token"]},
        )
        assert r_ai.status_code == 202
        st = _wait_for_job(client_ai, r_ai.json()["job_id"], r_ai.json()["job_token"])
        assert st["status"] == "completed"
        cmp_ai = client_ai.get(
            f"/api/v1/compare/{r_ai.json()['job_id']}",
            headers={"X-AstroClear-Token": r_ai.json()["job_token"]},
        ).json()
        assert cmp_ai["denoising"]["mode"] == "tiny_unet_n2n"


def test_calibrate_endpoint_cancellation_ttl_and_rate_limit(tmp_path: Path) -> None:
    with _make_client(tmp_path, rate_limit_per_minute=25) as client:
        bias_bytes = _fits_bytes(np.full((64, 64), 0.04, dtype=np.float32), EXPTIME=0.000032)
        flat_bytes = _fits_bytes(np.full((64, 64), 0.54, dtype=np.float32), EXPTIME=0.05)
        light_bytes = _fits_bytes(np.full((64, 64), 0.14, dtype=np.float32), EXPTIME=60.0)

        u_light = client.post("/api/v1/upload", data={"role": "light"}, files={"file": ("light.fits", light_bytes)}).json()
        tok = u_light["owner_token"]
        u_bias = client.post(
            "/api/v1/upload",
            data={"role": "bias"},
            files={"file": ("bias.fit", bias_bytes)},
            headers={"X-AstroClear-Token": tok},
        ).json()
        u_flat = client.post(
            "/api/v1/upload",
            data={"role": "flat"},
            files={"file": ("flat.fit", flat_bytes)},
            headers={"X-AstroClear-Token": tok},
        ).json()
        u_other = client.post("/api/v1/upload", data={"role": "bias"}, files={"file": ("other.fit", bias_bytes)}).json()

        # Cross-owner master reference blocked
        r_cross = client.post(
            "/api/v1/calibrate",
            json={"upload_id": u_light["upload_id"], "bias_upload_id": u_other["upload_id"]},
            headers={"X-AstroClear-Token": tok},
        )
        assert r_cross.status_code == 403

        # Same-owner /calibrate with bias + flat + light succeeds numerically
        r_cal = client.post(
            "/api/v1/calibrate",
            json={
                "upload_id": u_light["upload_id"],
                "bias_upload_id": u_bias["upload_id"],
                "flat_upload_id": u_flat["upload_id"],
            },
            headers={"X-AstroClear-Token": tok},
        )
        assert r_cal.status_code == 202
        st_cal = _wait_for_job(client, r_cal.json()["job_id"], r_cal.json()["job_token"])
        assert st_cal["status"] == "completed"
        dl_cal = client.get(
            f"/api/v1/download/{r_cal.json()['job_id']}/calibrated.fits",
            headers={"X-AstroClear-Token": r_cal.json()["job_token"]},
        )
        assert dl_cal.status_code == 200
        cal_tmp = tmp_path / "api_cal.fits"
        cal_tmp.write_bytes(dl_cal.content)
        cal_arr, _, _ = load_fits(cal_tmp)
        np.testing.assert_allclose(cal_arr, 0.10, atol=1e-5)

        # Verify job cancellation & temp file purge
        r_proc = client.post(
            "/api/v1/process",
            json={"upload_id": u_light["upload_id"], "enable_calibration": False},
            headers={"X-AstroClear-Token": tok},
        )
        jid = r_proc.json()["job_id"]
        jtok = r_proc.json()["job_token"]
        del_r = client.delete(f"/api/v1/jobs/{jid}", headers={"X-AstroClear-Token": jtok})
        assert del_r.status_code == 200
        assert not (tmp_path / "tmp_jobs" / "jobs" / jid).exists()

        # Expired TTL cleanup removes uploads
        removed = client.app.state.job_manager.cleanup_expired(ttl_seconds=-1)
        assert removed >= 1
        assert client.get(
            f"/api/v1/metadata/{u_light['upload_id']}",
            headers={"X-AstroClear-Token": u_light["owner_token"]},
        ).status_code == 404

        # Rate limiter triggers 429 after exceeding max_per_minute
        hit_429 = False
        for _ in range(30):
            r = client.get(
                f"/api/v1/metadata/{u_light['upload_id']}",
                headers={"X-AstroClear-Token": u_light["owner_token"]},
            )
            if r.status_code == 429:
                hit_429 = True
                break
        assert hit_429
