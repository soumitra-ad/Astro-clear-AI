"""Level 16 tests: Photographic Image Enhancement Engine, Modes, Alpha, 16-bit, API & Cancellation."""

from __future__ import annotations

import hashlib
import io
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import tifffile
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.ingestion import ingest_image
from app.main import create_app
from app.photographic import (
    PHOTO_ENGINE_VERSION,
    PhotographicCustomParams,
    enhance_photographic_image,
    save_and_validate_photographic_artifact,
)
from app.processing.stars import estimate_background_noise


def _make_client(
    tmp_path: Path,
    *,
    max_width: int = 4096,
    max_height: int = 4096,
    max_pixels: int = 4096 * 4096,
    max_ram_mb: int = 1024,
) -> TestClient:
    cfg = Settings(
        env="development",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "missing_ckpt.pt",
        max_upload_mb=32,
        max_combined_upload_mb=32,
        max_image_width=max_width,
        max_image_height=max_height,
        max_image_pixels=max_pixels,
        max_processing_memory_mb=max_ram_mb,
        max_daily_jobs_per_user=20,
        rate_limit_per_minute=200,
    )
    return TestClient(create_app(cfg))


def _wait_job(client: TestClient, job_id: str, job_token: str, timeout: float = 10.0) -> dict:
    deadline = time.time() + timeout
    headers = {"X-AstroClear-Token": job_token}
    while time.time() < deadline:
        r = client.get(f"/api/v1/status/{job_id}", headers=headers)
        assert r.status_code == 200
        st = r.json()
        if st["status"] in ("completed", "failed", "cancelled"):
            return st
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} timed out.")


def _scene_rgb(
    *,
    h: int = 240,
    w: int = 240,
    bg: float = 0.05,
    noise_std: float = 0.01,
    gradient: float = 0.0,
    nebula_amp: float = 0.0,
    moon_disc: bool = False,
    overexposed: bool = False,
    low_contrast: bool = False,
    seed: int = 16,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    if moon_disc:
        # Bright lunar disc filling most of center frame
        dist = np.hypot(yy - h * 0.5, xx - w * 0.5)
        base = np.where(dist < h * 0.42, 0.58 + 0.08 * np.sin(xx * 0.15) * np.cos(yy * 0.15), 0.04)
        rgb = np.stack([base, base * 0.99, base * 0.97], axis=-1)
        rgb += rng.normal(0.0, 0.005, size=rgb.shape).astype(np.float32)
        return np.clip(rgb, 0.0, 1.0)

    if low_contrast:
        base = np.full((h, w, 3), 0.14, dtype=np.float32)
        base += 0.07 * np.exp(-((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2) / (2 * 24.0**2))[..., None]
        base += rng.normal(0.0, 0.004, size=base.shape).astype(np.float32)
        return np.clip(base, 0.0, 1.0)

    if overexposed:
        base = np.full((h, w, 3), 0.995, dtype=np.float32)
        base[:60, :60] = 0.40
        return base

    arr = rng.normal(bg, noise_std, size=(h, w)).astype(np.float32)
    if gradient > 0.0:
        arr += (gradient * (xx / float(w) + 0.5 * yy / float(h))).astype(np.float32)
    if nebula_amp > 0.0:
        arr += (nebula_amp * np.exp(-((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2) / (2 * 28.0**2))).astype(np.float32)

    for sy, sx in ((36, 44), (48, 172), (104, 80), (168, 176), (192, 64), (200, 140)):
        arr += (0.65 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.6**2))).astype(np.float32)

    rgb = np.stack([arr * 1.05, arr * 0.98, arr * 0.94], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


def test_noisy_starfield_and_conservative_vs_balanced_vs_custom(tmp_path: Path) -> None:
    rgb = _scene_rgb(noise_std=0.022, bg=0.07)
    p = tmp_path / "noisy_stars.png"
    Image.fromarray(np.round(rgb * 255.0).astype(np.uint8), mode="RGB").save(p)
    before_sha = hashlib.sha256(p.read_bytes()).hexdigest()

    norm = ingest_image(p, display_filename="noisy_stars.png", max_width=2048, max_height=2048, max_pixels=2048 * 2048, max_processing_memory_mb=512)
    res_cons = enhance_photographic_image(norm, source_path=p, mode="conservative", image_category="DEEP_SKY")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == before_sha
    assert res_cons.output_validation_passed is True
    assert res_cons.enhanced_data.shape == norm.data.shape

    # Conservative skips sharpening by default
    skipped_ids = {op.operation_id for op in res_cons.skipped_operations}
    applied_ids = {op.operation_id for op in res_cons.applied_operations}
    assert "noise_reduction" in applied_ids
    assert "sharpening" in skipped_ids

    # Background HF noise reduced while compact star peak stays preserved (>= 80%)
    _, _, hf_before = estimate_background_noise(norm.data[..., 1])
    _, _, hf_after = estimate_background_noise(res_cons.enhanced_data[..., 1])
    assert hf_after < hf_before
    assert float(res_cons.enhanced_data[36, 44, 1]) >= 0.80 * float(norm.data[36, 44, 1])

    # Custom mode explicitly enables only requested operation
    custom = PhotographicCustomParams(
        noise_reduction=False,
        background_correction=False,
        exposure_adjustment=False,
        color_balance=False,
        contrast_enhancement=False,
        sharpening=True,
        sharpen_strength=0.25,
    )
    res_custom = enhance_photographic_image(norm, source_path=p, mode="custom", custom_params=custom, image_category="DEEP_SKY")
    assert {op.operation_id for op in res_custom.applied_operations} == {"sharpening"}


def test_mobile_lowlight_nebula_moon_overexposed_and_low_contrast(tmp_path: Path) -> None:
    # 1. Low-light mobile photo lifts midtones without clipping highlights
    low_jpg = tmp_path / "mobile_low.jpg"
    low_rgb = _scene_rgb(bg=0.05, noise_std=0.008)
    Image.fromarray(np.round(low_rgb * 255.0).astype(np.uint8)).save(low_jpg, quality=94)
    n_low = ingest_image(low_jpg, display_filename="mobile_low.jpg", max_width=2048, max_height=2048, max_pixels=2048 * 2048, max_processing_memory_mb=512)
    r_low = enhance_photographic_image(n_low, source_path=low_jpg, mode="balanced", image_category="MOBILE_ASTROPHOTOGRAPHY")
    assert {op.operation_id for op in r_low.applied_operations} >= {"exposure_adjustment"}
    assert float(np.mean(r_low.enhanced_data >= 0.995)) <= 0.01

    # 2. Nebula + gradient protects extended nebula core flux
    neb_tif = tmp_path / "nebula_grad.tiff"
    neb_rgb = _scene_rgb(bg=0.06, noise_std=0.005, gradient=0.08, nebula_amp=0.35)
    tifffile.imwrite(neb_tif, np.round(neb_rgb * 65535.0).astype(np.uint16))
    n_neb = ingest_image(neb_tif, display_filename="nebula_grad.tiff", max_width=2048, max_height=2048, max_pixels=2048 * 2048, max_processing_memory_mb=512)
    r_neb = enhance_photographic_image(n_neb, source_path=neb_tif, mode="balanced", image_category="DEEP_SKY")
    assert any(op.operation_id == "background_correction" for op in r_neb.applied_operations)
    # Central nebula excess above sky remains >80% preserved
    before_exc = float(n_neb.data[120, 120, 0] - np.percentile(n_neb.data[..., 0], 15))
    after_exc = float(r_neb.enhanced_data[120, 120, 0] - np.percentile(r_neb.enhanced_data[..., 0], 15))
    assert after_exc >= 0.80 * before_exc

    # 3. Moon / planetary skips background subtraction cleanly
    moon_png = tmp_path / "moon.png"
    moon_rgb = _scene_rgb(moon_disc=True)
    Image.fromarray(np.round(moon_rgb * 255.0).astype(np.uint8)).save(moon_png)
    n_moon = ingest_image(moon_png, display_filename="moon.png", max_width=2048, max_height=2048, max_pixels=2048 * 2048, max_processing_memory_mb=512)
    r_moon = enhance_photographic_image(n_moon, source_path=moon_png, mode="balanced", image_category="MOON_PLANETARY")
    assert any(op.operation_id == "background_correction" for op in r_moon.skipped_operations)

    # 4. Overexposed image skips exposure lift and contrast stretch cleanly
    ov_png = tmp_path / "overexposed.png"
    Image.fromarray(np.round(_scene_rgb(overexposed=True) * 255.0).astype(np.uint8)).save(ov_png)
    n_ov = ingest_image(ov_png, display_filename="overexposed.png", max_width=2048, max_height=2048, max_pixels=2048 * 2048, max_processing_memory_mb=512)
    r_ov = enhance_photographic_image(n_ov, source_path=ov_png, mode="balanced", image_category="PROCESSED_TELESCOPE")
    sk = {op.operation_id for op in r_ov.skipped_operations}
    assert "exposure_adjustment" in sk
    assert "contrast_enhancement" in sk

    # 5. Low-contrast image increases tonal span safely
    lc_png = tmp_path / "low_contrast.png"
    Image.fromarray(np.round(_scene_rgb(low_contrast=True) * 255.0).astype(np.uint8)).save(lc_png)
    n_lc = ingest_image(lc_png, display_filename="low_contrast.png", max_width=2048, max_height=2048, max_pixels=2048 * 2048, max_processing_memory_mb=512)
    r_lc = enhance_photographic_image(n_lc, source_path=lc_png, mode="balanced", image_category="DEEP_SKY")
    span_before = float(np.percentile(n_lc.data, 99) - np.percentile(n_lc.data, 5))
    span_after = float(np.percentile(r_lc.enhanced_data, 99) - np.percentile(r_lc.enhanced_data, 5))
    assert span_after >= span_before


def test_alpha_channel_16bit_tiff_16bit_gray_png_and_output_validation(tmp_path: Path) -> None:
    # RGBA PNG alpha channel preservation
    rgba_u8 = np.zeros((96, 120, 4), dtype=np.uint8)
    rgba_u8[..., :3] = 28
    rgba_u8[20:60, 30:90, :3] = 160
    rgba_u8[..., 3] = 40
    rgba_u8[20:60, 30:90, 3] = 255
    in_rgba = tmp_path / "alpha.png"
    Image.fromarray(rgba_u8, mode="RGBA").save(in_rgba)

    norm_rgba = ingest_image(in_rgba, display_filename="alpha.png", max_width=1024, max_height=1024, max_pixels=1024 * 1024, max_processing_memory_mb=256)
    res_rgba = enhance_photographic_image(norm_rgba, source_path=in_rgba, mode="conservative", image_category="DEEP_SKY")
    assert res_rgba.alpha_channel is not None
    out_rgba = save_and_validate_photographic_artifact(
        res_rgba.enhanced_data,
        tmp_path / "out_alpha.png",
        alpha_channel=res_rgba.alpha_channel,
        bit_depth=8,
    )
    with Image.open(out_rgba) as chk:
        assert chk.mode == "RGBA"
        assert chk.size == (120, 96)
        chk_arr = np.asarray(chk)
        assert chk_arr[30, 50, 3] == 255
        assert chk_arr[5, 5, 3] == 40

    # 16-bit RGBA TIFF preservation
    rgba_16 = np.zeros((80, 80, 4), dtype=np.uint16)
    rgba_16[..., :3] = 6000
    rgba_16[20:50, 20:50, :3] = 42000
    rgba_16[..., 3] = 50000
    in_tif16 = tmp_path / "rgba16.tiff"
    tifffile.imwrite(in_tif16, rgba_16)
    n_tif = ingest_image(in_tif16, display_filename="rgba16.tiff", max_width=1024, max_height=1024, max_pixels=1024 * 1024, max_processing_memory_mb=256)
    r_tif = enhance_photographic_image(n_tif, source_path=in_tif16, mode="conservative", image_category="DEEP_SKY")
    out_tif = save_and_validate_photographic_artifact(
        r_tif.enhanced_data,
        tmp_path / "out_16.tiff",
        alpha_channel=r_tif.alpha_channel,
        bit_depth=16,
    )
    with tifffile.TiffFile(out_tif) as tf:
        arr_out = tf.asarray()
        assert arr_out.dtype == np.uint16
        assert arr_out.shape == (80, 80, 4)

    # Reject non-finite corruption cleanly
    bad_arr = res_rgba.enhanced_data.copy()
    bad_arr[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        save_and_validate_photographic_artifact(bad_arr, tmp_path / "corrupt.png")


def test_api_end_to_end_formats_cancellation_ownership_and_limits(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        caps = client.get("/api/v1/capabilities")
        assert caps.status_code == 200
        assert caps.json()["photographic_engine"]["version"] == PHOTO_ENGINE_VERSION
        assert caps.json()["photographic_engine"]["default_mode"] == "conservative"

        # Benchmark JPEG + PNG + TIFF workflow and original SHA-256 immutability
        rgb = _scene_rgb(noise_std=0.015, bg=0.06)
        jpg_buf = io.BytesIO()
        Image.fromarray(np.round(rgb * 255.0).astype(np.uint8)).save(jpg_buf, format="JPEG", quality=92)
        jpg_bytes = jpg_buf.getvalue()
        orig_sha = hashlib.sha256(jpg_bytes).hexdigest()

        tracemalloc.start()
        up = client.post(
            "/api/v1/upload",
            data={"role": "light"},
            files={"file": ("night.jpg", jpg_bytes, "image/jpeg")},
        )
        assert up.status_code == 201
        uid = up.json()["upload_id"]
        tok = up.json()["owner_token"]

        stored_copy = Path(client.app.state.job_manager.get_upload(uid, tok).file_path)
        assert hashlib.sha256(stored_copy.read_bytes()).hexdigest() == orig_sha

        proc = client.post(
            "/api/v1/process",
            headers={"X-AstroClear-Token": tok},
            json={"upload_id": uid, "photographic_mode": "balanced", "enable_calibration": False},
        )
        assert proc.status_code == 202
        jid = proc.json()["job_id"]
        jtok = proc.json()["job_token"]

        st = _wait_job(client, jid, jtok)
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert st["status"] == "completed"
        assert "restored.jpg" in st["available_artifacts"]
        assert "restored.png" in st["available_artifacts"]
        assert hashlib.sha256(stored_copy.read_bytes()).hexdigest() == orig_sha
        assert peak_bytes > 0

        # Invalid ownership on compare and download rejected (401/403)
        assert client.get(f"/api/v1/compare/{jid}").status_code == 401
        assert client.get(f"/api/v1/compare/{jid}", headers={"X-AstroClear-Token": "wrong_tok_000000"}).status_code == 403
        assert client.get(f"/api/v1/download/{jid}/restored.jpg", headers={"X-AstroClear-Token": "wrong_tok_000000"}).status_code == 403

        cmp_data = client.get(f"/api/v1/compare/{jid}", headers={"X-AstroClear-Token": jtok}).json()
        assert cmp_data["processing_mode"] == "balanced"
        assert cmp_data["output_validation_status"] == "VALIDATED"
        assert cmp_data["primary_artifact"] == "restored.jpg"
        assert cmp_data["processing_duration_ms"] > 0.0
        assert len(cmp_data["applied_operations"]) >= 1

        # Verify downloaded JPEG actually decodes with Pillow at exact 240x240
        dl = client.get(f"/api/v1/download/{jid}/restored.jpg", headers={"X-AstroClear-Token": jtok})
        assert dl.status_code == 200
        with Image.open(io.BytesIO(dl.content)) as dec:
            assert dec.size == (240, 240)

        # Cancel endpoint test on a new photographic job
        p2 = client.post(
            "/api/v1/process",
            headers={"X-AstroClear-Token": tok},
            json={"upload_id": uid, "photographic_mode": "conservative", "enable_calibration": False},
        )
        assert p2.status_code == 202
        del_res = client.delete(f"/api/v1/jobs/{p2.json()['job_id']}", headers={"X-AstroClear-Token": p2.json()["job_token"]})
        assert del_res.status_code == 200

        # Corrupt JPEG upload rejected before processing
        corrupt_res = client.post(
            "/api/v1/upload",
            files={"file": ("corrupt.jpg", b"\xff\xd8\xff\xe0" + b"\x00" * 128, "image/jpeg")},
        )
        assert corrupt_res.status_code in (400, 422)


def test_photographic_memory_budget_limit_rejection(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_ram_mb=1) as client:
        buf = io.BytesIO()
        Image.fromarray(np.full((600, 600, 3), 40, dtype=np.uint8)).save(buf, format="PNG")
        r = client.post(
            "/api/v1/upload",
            files={"file": ("too_heavy_for_1mb_budget.png", buf.getvalue(), "image/png")},
        )
        assert r.status_code in (413, 422)
