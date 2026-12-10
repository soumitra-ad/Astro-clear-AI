"""Level 8 E2E integration tests validating frontend-backend API & CORS contract."""

from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
from astropy.io import fits
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def _make_fits(shape: tuple[int, int] = (128, 128), pedestal: float = 0.05) -> bytes:
    rng = np.random.default_rng(7)
    arr = rng.normal(pedestal, 0.001, shape).astype(np.float32)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    arr += (0.5 * np.exp(-((yy - 64) ** 2 + (xx - 64) ** 2) / (2 * 2.0**2))).astype(np.float32)
    hdr = fits.Header()
    hdr["INSTRUME"] = "ZWO ASI533MC Pro"
    hdr["BAYERPAT"] = "RGGB"
    hdr["GAIN"] = 200
    hdr["OFFSET"] = 70
    hdr["EXPTIME"] = 60.0
    hdr["CCD-TEMP"] = -10.0
    buf = io.BytesIO()
    fits.PrimaryHDU(data=arr, header=hdr).writeto(buf)
    return buf.getvalue()


def test_cors_and_full_extension_e2e_contract(tmp_path: Path) -> None:
    cfg = Settings(
        env="development",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "missing.pt",
        max_upload_mb=4,
        max_image_width=512,
        max_image_height=512,
        rate_limit_per_minute=200,
    )
    with TestClient(create_app(cfg)) as client:
        # Both localhost:3000 and 127.0.0.1:3000 must succeed CORS preflight
        for origin in ("http://localhost:3000", "http://127.0.0.1:3000"):
            opt = client.options(
                "/api/v1/upload",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "X-AstroClear-Token",
                },
            )
            assert opt.status_code == 200
            assert opt.headers.get("access-control-allow-origin") == origin

        # Upload Light (.fts) and Bias (.fit) under single session owner token
        light_bytes = _make_fits((128, 128), pedestal=0.06)
        bias_bytes = _make_fits((128, 128), pedestal=0.04)

        r_light = client.post(
            "/api/v1/upload",
            data={"role": "light"},
            files={"file": ("target_sub.fts", light_bytes, "application/fits")},
            headers={"Origin": "http://127.0.0.1:3000"},
        )
        assert r_light.status_code == 201
        owner_token = r_light.json()["owner_token"]
        light_id = r_light.json()["upload_id"]

        r_bias = client.post(
            "/api/v1/upload",
            data={"role": "bias"},
            files={"file": ("master_bias.fit", bias_bytes, "application/fits")},
            headers={"X-AstroClear-Token": owner_token, "Origin": "http://127.0.0.1:3000"},
        )
        assert r_bias.status_code == 201
        assert r_bias.json()["owner_token"] == owner_token
        bias_id = r_bias.json()["upload_id"]

        # Re-validate + fetch metadata
        assert client.post(f"/api/v1/validate/{light_id}", headers={"X-AstroClear-Token": owner_token}).status_code == 200
        meta = client.get(f"/api/v1/metadata/{light_id}", headers={"X-AstroClear-Token": owner_token})
        assert meta.status_code == 200
        assert meta.json()["header_summary"]["bayerpat"] == "RGGB"

        # Submit /calibrate with backend dark_mode='pedestal' matching frontend dropdown
        cal_sub = client.post(
            "/api/v1/calibrate",
            headers={"X-AstroClear-Token": owner_token},
            json={
                "upload_id": light_id,
                "bias_upload_id": bias_id,
                "dark_mode": "pedestal",
                "repair_hot_pixels": True,
                "strict_calibration": False,
            },
        )
        assert cal_sub.status_code == 202
        cal_id = cal_sub.json()["job_id"]
        cal_token = cal_sub.json()["job_token"]

        deadline = time.monotonic() + 10.0
        cal_status = None
        while time.monotonic() < deadline:
            s = client.get(f"/api/v1/status/{cal_id}", headers={"X-AstroClear-Token": cal_token})
            assert s.status_code == 200
            cal_status = s.json()
            if cal_status["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)

        assert cal_status and cal_status["status"] == "completed"
        cmp_res = client.get(f"/api/v1/compare/{cal_id}", headers={"X-AstroClear-Token": cal_token})
        assert cmp_res.status_code == 200
        cmp_json = cmp_res.json()
        assert cmp_json["kind"] == "calibrate"
        assert "pedestal_source" in cmp_json["metrics"]

        # Missing Tiny U-Net checkpoint must fail loudly (422), never substitute silently
        proc_fail = client.post(
            "/api/v1/process",
            headers={"X-AstroClear-Token": owner_token},
            json={"upload_id": light_id, "denoise_mode": "tiny_unet_n2n"},
        )
        assert proc_fail.status_code == 422
