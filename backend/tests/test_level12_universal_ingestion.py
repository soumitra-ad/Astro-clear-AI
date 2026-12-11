"""Level 12 automated tests: universal ingestion, Pipeline A/B split, free-tier limits, and RAM guards."""

from __future__ import annotations

import hashlib
import io
import struct
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from astropy.io import fits
from fastapi.testclient import TestClient
from PIL import Image, ImageCms

from app.config import Settings
from app.ingestion import ingest_image
from app.main import create_app


def _make_client(tmp_path: Path, **overrides: object) -> TestClient:
    defaults = {
        "env": "development",
        "temp_dir": tmp_path / "tmp_jobs",
        "checkpoint_path": tmp_path / "missing_ckpt.pt",
        "max_upload_mb": 4,
        "max_combined_upload_mb": 4,
        "max_files_per_job": 2,
        "max_active_jobs_per_user": 1,
        "max_daily_jobs_per_user": 5,
        "max_image_width": 512,
        "max_image_height": 512,
        "max_image_pixels": 512 * 512,
        "max_processing_memory_mb": 256,
        "rate_limit_per_minute": 200,
        "job_ttl_seconds": 3600,
    }
    defaults.update(overrides)
    return TestClient(create_app(Settings(**defaults)))


def _fits_bytes(data: np.ndarray, **hdr_overrides: object) -> bytes:
    hdr = fits.Header()
    hdr["INSTRUME"] = "ZWO ASI533MC Pro"
    hdr["BAYERPAT"] = "RGGB"
    hdr["GAIN"] = 200
    hdr["OFFSET"] = 70
    hdr["EXPTIME"] = 60.0
    hdr["CCD-TEMP"] = -10.0
    for k, v in hdr_overrides.items():
        hdr[k] = v
    buf = io.BytesIO()
    fits.PrimaryHDU(data=data, header=hdr).writeto(buf)
    return buf.getvalue()


def _jpeg_bytes(width: int = 128, height: int = 96, orientation: int | None = None, with_icc: bool = False) -> bytes:
    rng = np.random.default_rng(11)
    arr = rng.integers(15, 45, size=(height, width, 3), dtype=np.uint8)
    # Bright vertical streak in top-left quadrant prior to orientation tag
    arr[5:20, 10:15, :] = 230
    pil_img = Image.fromarray(arr, mode="RGB")
    exif = pil_img.getexif()
    exif[271] = "TestCamera"
    exif[272] = "AstroPhone"
    exif[34855] = 1600
    if orientation is not None:
        exif[274] = orientation
    kwargs: dict[str, object] = {"format": "JPEG", "quality": 95, "exif": exif.tobytes()}
    if with_icc:
        srgb_profile = ImageCms.createProfile("sRGB")
        kwargs["icc_profile"] = ImageCms.ImageCmsProfile(srgb_profile).tobytes()
    buf = io.BytesIO()
    pil_img.save(buf, **kwargs)
    return buf.getvalue()


def _png_bytes(width: int = 128, height: int = 96, bit16_mono: bool = False) -> bytes:
    buf = io.BytesIO()
    if bit16_mono:
        arr = np.full((height, width), 4096, dtype=np.uint16)
        arr[40:50, 50:60] = 52000
        Image.fromarray(arr).save(buf, format="PNG")
    else:
        arr = np.full((height, width, 3), 24, dtype=np.uint8)
        arr[40:55, 50:65, :] = 220
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _tiff16_rgb_bytes(width: int = 128, height: int = 96) -> bytes:
    arr = np.full((height, width, 3), 5000, dtype=np.uint16)
    arr[20:28, 30:38, :] = 54000
    buf = io.BytesIO()
    tifffile.imwrite(buf, arr)
    return buf.getvalue()


def _wait_job(client: TestClient, job_id: str, job_token: str, timeout_s: float = 15.0) -> dict:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        r = client.get(f"/api/v1/status/{job_id}", headers={"X-AstroClear-Token": job_token})
        assert r.status_code == 200
        payload = r.json()
        if payload["status"] in ("completed", "failed", "cancelled"):
            return payload
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out")


def test_valid_fits_jpeg_png_tiff_uploads_and_bitdepth_preservation(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # 1. Valid FITS upload + negative pixel preservation check
        fits_arr = np.full((64, 64), 0.04, dtype=np.float32)
        fits_arr[3, 3] = -0.0042
        raw_fits = _fits_bytes(fits_arr)
        r_fits = client.post("/api/v1/upload", files={"file": ("sub.fits", raw_fits, "application/fits")})
        assert r_fits.status_code == 201
        d_fits = r_fits.json()
        assert d_fits["pipeline_kind"] == "scientific_fits"
        assert d_fits["detected_format"] == "FITS"
        tok = d_fits["owner_token"]

        stored_fits = client.app.state.job_manager.get_upload(d_fits["upload_id"], tok).file_path
        norm_fits = ingest_image(
            stored_fits,
            display_filename="sub.fits",
            max_width=512,
            max_height=512,
            max_pixels=512 * 512,
            max_processing_memory_mb=256,
        )
        assert norm_fits.linear_preserved is True
        assert float(np.min(norm_fits.data)) < 0.0
        np.testing.assert_allclose(norm_fits.data[3, 3], -0.0042, atol=1e-6)
        # Original uploaded bytes preserved untouched
        assert hashlib.sha256(stored_fits.read_bytes()).hexdigest() == hashlib.sha256(raw_fits).hexdigest()

        # 2. Valid JPEG upload with EXIF camera & ICC profile
        raw_jpg = _jpeg_bytes(width=120, height=80, with_icc=True)
        r_jpg = client.post(
            "/api/v1/upload",
            files={"file": ("night.jpg", raw_jpg, "image/jpeg")},
            headers={"X-AstroClear-Token": tok},
        )
        assert r_jpg.status_code == 201
        d_jpg = r_jpg.json()
        assert d_jpg["pipeline_kind"] == "photographic"
        assert d_jpg["detected_format"] == "JPEG"
        assert d_jpg["header_summary"]["icc_profile_present"] is True
        assert d_jpg["header_summary"]["camera_model"] == "AstroPhone"
        stored_jpg = client.app.state.job_manager.get_upload(d_jpg["upload_id"], tok).file_path
        assert hashlib.sha256(stored_jpg.read_bytes()).hexdigest() == hashlib.sha256(raw_jpg).hexdigest()

        # 3. Valid PNG upload (8-bit RGB + 16-bit grayscale preservation)
        raw_png16 = _png_bytes(width=96, height=72, bit16_mono=True)
        r_png = client.post(
            "/api/v1/upload",
            files={"file": ("stack16.png", raw_png16, "image/png")},
            headers={"X-AstroClear-Token": tok},
        )
        assert r_png.status_code == 201
        d_png = r_png.json()
        assert d_png["detected_format"] == "PNG"
        assert d_png["header_summary"]["bit_depth"] == 16

        # 4. Valid 16-bit RGB TIFF upload without truncating bit depth
        raw_tiff = _tiff16_rgb_bytes(width=128, height=96)
        r_tif = client.post(
            "/api/v1/upload",
            files={"file": ("dss_out.tiff", raw_tiff, "image/tiff")},
            headers={"X-AstroClear-Token": tok},
        )
        assert r_tif.status_code == 201
        d_tif = r_tif.json()
        assert d_tif["detected_format"] == "TIFF"
        assert d_tif["header_summary"]["bit_depth"] == 16
        stored_tif = client.app.state.job_manager.get_upload(d_tif["upload_id"], tok).file_path
        norm_tif = ingest_image(
            stored_tif,
            display_filename="dss_out.tiff",
            max_width=512,
            max_height=512,
            max_pixels=512 * 512,
            max_processing_memory_mb=256,
        )
        assert norm_tif.bit_depth == 16
        assert norm_tif.channels == 3
        np.testing.assert_allclose(norm_tif.data[24, 34, 0], 54000.0 / 65535.0, atol=1e-4)


def test_exif_orientation_handling(tmp_path: Path) -> None:
    # Stored 120x80 with Orientation=6 (90 deg CW -> upright 80x120)
    raw_rot = _jpeg_bytes(width=120, height=80, orientation=6)
    with _make_client(tmp_path) as client:
        r = client.post("/api/v1/upload", files={"file": ("mobile_rot.jpg", raw_rot, "image/jpeg")})
        assert r.status_code == 201
        d = r.json()
        assert d["header_summary"]["width"] == 80
        assert d["header_summary"]["height"] == 120
        assert d["header_summary"]["exif_orientation"] == 6
        assert d["header_summary"]["orientation_corrected"] is True

        stored = client.app.state.job_manager.get_upload(d["upload_id"], d["owner_token"]).file_path
        norm = ingest_image(
            stored,
            display_filename="mobile_rot.jpg",
            max_width=512,
            max_height=512,
            max_pixels=512 * 512,
            max_processing_memory_mb=256,
        )
        assert norm.data.shape == (120, 80, 3)
        assert norm.orientation_corrected is True


def test_two_file_allowed_three_file_and_size_limits_rejected_with_cleanup(tmp_path: Path) -> None:
    # Configure 1 MB individual & combined upload limit
    with _make_client(tmp_path, max_upload_mb=1, max_combined_upload_mb=1) as client:
        small_a = _png_bytes(64, 64)
        small_b = _jpeg_bytes(64, 64)

        # 5. Two-file batch upload succeeds cleanly
        r2 = client.post(
            "/api/v1/upload/batch",
            files=[
                ("files", ("a.png", small_a, "image/png")),
                ("files", ("b.jpg", small_b, "image/jpeg")),
            ],
        )
        assert r2.status_code == 201
        assert len(r2.json()["files"]) == 2
        tok = r2.json()["owner_token"]

        # 6a. Three-file batch upload rejected cleanly (422)
        r3 = client.post(
            "/api/v1/upload/batch",
            files=[
                ("files", ("a.png", small_a, "image/png")),
                ("files", ("b.jpg", small_b, "image/jpeg")),
                ("files", ("c.png", small_a, "image/png")),
            ],
            headers={"X-AstroClear-Token": tok},
        )
        assert r3.status_code == 422
        assert "maximum 2" in r3.json()["detail"].lower()

        # 6b. Three distinct files attached to /process rejected cleanly (422)
        u_fits1 = client.post("/api/v1/upload", files={"file": ("l.fits", _fits_bytes(np.zeros((64, 64), dtype=np.float32)))}, headers={"X-AstroClear-Token": tok}).json()
        u_fits2 = client.post("/api/v1/upload", data={"role": "bias"}, files={"file": ("b.fits", _fits_bytes(np.zeros((64, 64), dtype=np.float32)))}, headers={"X-AstroClear-Token": tok}).json()
        u_fits3 = client.post("/api/v1/upload", data={"role": "flat"}, files={"file": ("f.fits", _fits_bytes(np.ones((64, 64), dtype=np.float32)))}, headers={"X-AstroClear-Token": tok}).json()
        r_proc3 = client.post(
            "/api/v1/process",
            json={
                "upload_id": u_fits1["upload_id"],
                "bias_upload_id": u_fits2["upload_id"],
                "flat_upload_id": u_fits3["upload_id"],
            },
            headers={"X-AstroClear-Token": tok},
        )
        assert r_proc3.status_code == 422
        assert "maximum 2" in r_proc3.json()["detail"].lower()

        # 7. Oversized single file rejection + 18. Cleanup leaves zero leaked temp folders
        uploads_dir = tmp_path / "tmp_jobs" / "uploads"
        before_dirs = set(p.name for p in uploads_dir.iterdir())
        oversize = b"SIMPLE  = " + b" " * (1024 * 1024 + 4096)
        r_over = client.post("/api/v1/upload", files={"file": ("too_big.fits", oversize)})
        assert r_over.status_code == 413
        after_dirs = set(p.name for p in uploads_dir.iterdir())
        assert before_dirs == after_dirs

        # 8. Combined >1 MB across two ~650 KB PNGs rejected cleanly with cleanup
        chunk_img_a = _png_with_min_size(600 * 1024)
        chunk_img_b = _png_with_min_size(600 * 1024)
        r_comb = client.post(
            "/api/v1/upload/batch",
            files=[
                ("files", ("part1.png", chunk_img_a, "image/png")),
                ("files", ("part2.png", chunk_img_b, "image/png")),
            ],
        )
        assert r_comb.status_code == 413
        assert "combined" in r_comb.json()["detail"].lower()
        assert set(p.name for p in uploads_dir.iterdir()) == before_dirs


def _png_with_min_size(target_bytes: int) -> bytes:
    """Create a valid PNG carrying high-entropy random pixels exceeding `target_bytes`."""
    rng = np.random.default_rng(42)
    arr = rng.integers(0, 256, size=(480, 480, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    data = buf.getvalue()
    assert len(data) >= target_bytes, f"Unexpectedly small compressed PNG ({len(data)} < {target_bytes})"
    return data


def test_corrupt_bomb_unsupported_and_memory_budget_rejections(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_image_width=1024, max_image_height=1024, max_image_pixels=1024 * 1024, max_processing_memory_mb=128) as client:
        uploads_dir = tmp_path / "tmp_jobs" / "uploads"

        # 9. Invalid FITS rejected
        r_bad_fits = client.post("/api/v1/upload", files={"file": ("bad.fits", b"NOTAFITS" + b" " * 3000)})
        assert r_bad_fits.status_code == 400

        # 10. Malformed JPEG & PNG rejected cleanly with cleanup
        r_bad_jpg = client.post("/api/v1/upload", files={"file": ("broken.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 64)})
        assert r_bad_jpg.status_code == 422
        r_bad_png = client.post("/api/v1/upload", files={"file": ("broken.png", b"\x89PNG\r\n\x1a\n" + b"corrupt_payload")})
        assert r_bad_png.status_code == 422

        # 11. Excessive dimensions / decompression bomb on compressed PNG (uniform black 2048x2048 fits tiny bytes!)
        bomb_buf = io.BytesIO()
        Image.new("L", (2048, 2048), color=0).save(bomb_buf, format="PNG")
        r_bomb = client.post("/api/v1/upload", files={"file": ("bomb.png", bomb_buf.getvalue())})
        assert r_bomb.status_code == 422
        assert "exceed" in r_bomb.json()["detail"].lower() or "bomb" in r_bomb.json()["detail"].lower()

        # 12. FITS header-first RAM budget guard rejects 3008x3008 FITS (>128 MB working RAM) before pixel allocation
        # Build truncated FITS header claiming NAXIS1=1500, NAXIS2=1500 (still <=1024? Wait: 1500x1500 > 1024, let's test 1000x1000 float32 under 90 MB budget!)
        hdr = fits.Header()
        hdr["SIMPLE"] = True
        hdr["BITPIX"] = -32
        hdr["NAXIS"] = 2
        hdr["NAXIS1"] = 1000
        hdr["NAXIS2"] = 1000
        raw_hdr_bytes = hdr.tostring().encode("ascii")
        pad = (-len(raw_hdr_bytes)) % 2880
        # 1000*1000*4*14 + 48 MB = 101.4 MiB -> allowed vs 128 MB, so let's also test strict 90 MB below:
        with _make_client(tmp_path / "strict_mem", max_image_width=1024, max_image_height=1024, max_image_pixels=1024 * 1024, max_processing_memory_mb=90) as strict_client:
            r_mem = strict_client.post("/api/v1/upload", files={"file": ("tight.fits", raw_hdr_bytes + b" " * pad)})
            assert r_mem.status_code == 422
            assert "memory budget" in r_mem.json()["detail"].lower()

        # 13. Unsupported formats cleanly rejected with helpful message
        for fname in ("iphone.heic", "pixel.heif", "raw_astrophoto.dng", "img.webp", "notes.txt"):
            r_unsup = client.post("/api/v1/upload", files={"file": (fname, b"SIMPLE  = " + b" " * 2880)})
            assert r_unsup.status_code == 415
            assert "<server-path>" not in r_unsup.json()["detail"]

        # DNG TIFF header disguised as .tif rejected via DNGVersion tag 50706
        dng_tif = io.BytesIO()
        tifffile.imwrite(dng_tif, np.zeros((32, 32), dtype=np.uint8), extratags=[(50706, "B", 4, (1, 4, 0, 0), False)])
        r_dng_mask = client.post("/api/v1/upload", files={"file": ("disguised.tif", dng_tif.getvalue())})
        assert r_dng_mask.status_code == 415
        assert "dng" in r_dng_mask.json()["detail"].lower()

        assert list(uploads_dir.iterdir()) == []


def test_photographic_pipeline_never_runs_calibration_and_respects_user_quotas(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_active_jobs_per_user=1, max_daily_jobs_per_user=5) as client:
        # Photographic RGB TIFF with smooth sky gradient + diagonal bright streak
        y, x = np.mgrid[0:128, 0:128].astype(np.float32)
        arr = np.zeros((128, 128, 3), dtype=np.uint16)
        grad = (6000.0 + 3000.0 * (x / 128.0)).astype(np.float32)
        for c in range(3):
            arr[..., c] = np.clip(grad, 0, 65535).astype(np.uint16)
        buf = io.BytesIO()
        tifffile.imwrite(buf, arr)

        up = client.post("/api/v1/upload", files={"file": ("photo_nebula.tiff", buf.getvalue(), "image/tiff")}).json()
        tok = up["owner_token"]
        uid = up["upload_id"]

        # 17a. Photographic image CANNOT enter /api/v1/calibrate or Tiny U-Net
        assert client.post("/api/v1/calibrate", json={"upload_id": uid}, headers={"X-AstroClear-Token": tok}).status_code == 422
        assert client.post(
            "/api/v1/process",
            json={"upload_id": uid, "denoise_mode": "tiny_unet_n2n"},
            headers={"X-AstroClear-Token": tok},
        ).status_code == 422

        # 17b. Photographic /process NEVER initializes CalibrationEngine
        with patch("app.services.job_manager.CalibrationEngine", side_effect=AssertionError("CalibrationEngine must not be called for photographic images")):
            for job_num in range(5):
                r_ok = client.post(
                    "/api/v1/process",
                    json={"upload_id": uid, "denoise_mode": "off"},
                    headers={"X-AstroClear-Token": tok},
                )
                assert r_ok.status_code == 202, f"Job {job_num + 1} failed: {r_ok.text}"
                st = _wait_job(client, r_ok.json()["job_id"], r_ok.json()["job_token"])
                assert st["status"] == "completed"
                if job_num == 0:
                    cmp_data = client.get(
                        f"/api/v1/compare/{r_ok.json()['job_id']}",
                        headers={"X-AstroClear-Token": r_ok.json()["job_token"]},
                    ).json()
                    assert cmp_data["pipeline_kind"] == "photographic"
                    assert cmp_data["calibration_status"] == "NOT_APPLICABLE"
                    assert "restored.tiff" in st["available_artifacts"]
                    assert "restored.png" in st["available_artifacts"]

        # 6th accepted job on same UTC day rejected cleanly by free-tier quota (429)
        r_6th = client.post(
            "/api/v1/process",
            json={"upload_id": uid, "denoise_mode": "off"},
            headers={"X-AstroClear-Token": tok},
        )
        assert r_6th.status_code == 429
        assert "daily quota" in r_6th.json()["detail"].lower()


def test_active_job_concurrency_limit_enforced_per_user(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_active_jobs_per_user=1, max_daily_jobs_per_user=5) as client:
        raw = _fits_bytes(np.full((64, 64), 0.05, dtype=np.float32))
        up = client.post("/api/v1/upload", files={"file": ("sub.fits", raw)}).json()
        tok = up["owner_token"]
        uid = up["upload_id"]

        # Slow down worker briefly so first job remains queued/running when second arrives
        def _slow_sync(*args, **kwargs):
            time.sleep(0.35)
            return None

        with patch.object(client.app.state.job_manager, "_execute_job_sync", side_effect=_slow_sync):
            r1 = client.post("/api/v1/process", json={"upload_id": uid}, headers={"X-AstroClear-Token": tok})
            assert r1.status_code == 202
            r2 = client.post("/api/v1/process", json={"upload_id": uid}, headers={"X-AstroClear-Token": tok})
            assert r2.status_code == 429
            assert "active job limit" in r2.json()["detail"].lower()
            _wait_job(client, r1.json()["job_id"], r1.json()["job_token"])
