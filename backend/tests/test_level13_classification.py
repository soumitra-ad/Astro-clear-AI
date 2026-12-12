"""Level 13 tests: automatic image classification, routing advice, overrides, and security."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import tifffile
from astropy.io import fits
from fastapi.testclient import TestClient
from PIL import Image

from app.classification import (
    CONFIDENCE_BASIS,
    ImageCategory,
    SuggestedPipeline,
    classify_uploaded_image,
    extract_lightweight_visual_cues,
    recommend_pipeline,
)
from app.config import Settings
from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    cfg = Settings(
        env="development",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "missing_ckpt.pt",
        max_upload_mb=16,
        max_combined_upload_mb=16,
        max_image_width=4096,
        max_image_height=4096,
        max_image_pixels=4096 * 4096,
        max_processing_memory_mb=1024,
        rate_limit_per_minute=200,
    )
    return TestClient(create_app(cfg))


def _fits_bytes(data: np.ndarray, **hdr_overrides: object) -> bytes:
    hdr = fits.Header()
    for k, v in hdr_overrides.items():
        hdr[k] = v
    buf = io.BytesIO()
    fits.PrimaryHDU(data=data, header=hdr).writeto(buf)
    return buf.getvalue()


def _starfield_array(h: int = 160, w: int = 160, bg: float = 0.05, diffuse: bool = False) -> np.ndarray:
    rng = np.random.default_rng(19)
    arr = rng.normal(bg, 0.008, size=(h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if diffuse:
        arr += (0.28 * np.exp(-((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2) / (2 * 18.0**2))).astype(np.float32)
    for sy, sx in ((25, 30), (35, 115), (60, 45), (90, 125), (125, 35), (130, 105), (50, 95), (110, 75)):
        arr += (0.75 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.3**2))).astype(np.float32)
    return np.clip(arr, 0.0, 1.0)


def _jpeg_from_luma(
    luma: np.ndarray,
    *,
    make: str | None = None,
    model: str | None = None,
    software: str | None = None,
    exptime: float | None = None,
    iso: int | None = None,
    focal_mm: float | None = None,
) -> bytes:
    u8 = np.round(np.clip(luma, 0.0, 1.0) * 255.0).astype(np.uint8)
    rgb = np.stack([u8, u8, u8], axis=-1)
    pil = Image.fromarray(rgb, mode="RGB")
    exif = pil.getexif()
    if make:
        exif[271] = make
    if model:
        exif[272] = model
    if software:
        exif[305] = software
    if exptime is not None:
        exif[33434] = exptime
    if iso is not None:
        exif[34855] = iso
    if focal_mm is not None:
        exif[37386] = focal_mm
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=92, exif=exif.tobytes())
    return buf.getvalue()


def test_all_seven_classification_categories_and_evidence(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # 1. FITS_TELESCOPE (generic sub/calibration FITS with full telemetry)
        fits_tel = _fits_bytes(
            _starfield_array(96, 96),
            INSTRUME="ZWO ASI533MC Pro",
            TELESCOP="GSO 6in F5",
            BAYERPAT="RGGB",
            EXPTIME=60.0,
            GAIN=200,
            IMAGETYP="LIGHT",
        )
        r1 = client.post("/api/v1/upload", files={"file": ("sub_0001.fits", fits_tel)})
        assert r1.status_code == 201
        tok = r1.json()["owner_token"]
        c1 = r1.json()["classification"]
        assert c1["classification"] == ImageCategory.FITS_TELESCOPE.value
        assert c1["suggested_pipeline"] == SuggestedPipeline.SCIENTIFIC_FITS.value
        assert c1["confidence_basis"] == CONFIDENCE_BASIS
        assert 0.5 <= c1["confidence"] <= 0.94

        # 2. DEEP_SKY (FITS deep-sky target -> scientific pipeline; TIFF astro -> photographic pipeline)
        fits_dso = _fits_bytes(
            _starfield_array(160, 160, diffuse=True),
            INSTRUME="ZWO ASI533MC Pro",
            TELESCOP="GSO 6in F5",
            BAYERPAT="RGGB",
            OBJECT="M31_Andromeda",
            EXPTIME=60.0,
        )
        r2 = client.post(
            "/api/v1/upload",
            files={"file": ("andromeda.fits", fits_dso)},
            headers={"X-AstroClear-Token": tok},
        )
        assert r2.status_code == 201
        c2 = r2.json()["classification"]
        assert c2["classification"] == ImageCategory.DEEP_SKY.value
        assert c2["suggested_pipeline"] == SuggestedPipeline.SCIENTIFIC_FITS.value

        # Photographic 16-bit TIFF with diffuse core + starfield -> DEEP_SKY -> photographic enhancement
        tiff_arr = np.round(_starfield_array(160, 160, diffuse=True) * 65535.0).astype(np.uint16)
        tiff_rgb = np.stack([tiff_arr, tiff_arr, tiff_arr], axis=-1)
        tif_buf = io.BytesIO()
        tifffile.imwrite(tif_buf, tiff_rgb)
        r2b = client.post(
            "/api/v1/upload",
            files={"file": ("stacked_nebula.tiff", tif_buf.getvalue())},
            headers={"X-AstroClear-Token": tok},
        )
        assert r2b.status_code == 201
        c2b = r2b.json()["classification"]
        assert c2b["classification"] == ImageCategory.DEEP_SKY.value
        assert c2b["suggested_pipeline"] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT.value

        # 3. PROCESSED_TELESCOPE (Siril / PixInsight processed JPEG without diffuse core)
        proc_jpg = _jpeg_from_luma(
            _starfield_array(160, 160, diffuse=False),
            software="Siril 1.2.0",
            focal_mm=600.0,
        )
        r3 = client.post(
            "/api/v1/upload",
            files={"file": ("cluster_siril.jpg", proc_jpg)},
            headers={"X-AstroClear-Token": tok},
        )
        assert r3.status_code == 201
        c3 = r3.json()["classification"]
        assert c3["classification"] == ImageCategory.PROCESSED_TELESCOPE.value
        assert c3["suggested_pipeline"] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT.value

        # 4. MOBILE_ASTROPHOTOGRAPHY (mobile EXIF + dark sky framing)
        mob_jpg = _jpeg_from_luma(
            _starfield_array(160, 160, diffuse=False),
            make="Google",
            model="Pixel 8 Pro",
            exptime=16.0,
            iso=1600,
            focal_mm=6.9,
        )
        r4 = client.post(
            "/api/v1/upload",
            files={"file": ("night_sky_pixel.jpg", mob_jpg)},
            headers={"X-AstroClear-Token": tok},
        )
        assert r4.status_code == 201
        c4 = r4.json()["classification"]
        assert c4["classification"] == ImageCategory.MOBILE_ASTROPHOTOGRAPHY.value
        assert c4["suggested_pipeline"] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT.value

        # 5. MOON_PLANETARY (PNG showing isolated bright circular lunar disk inside dark sky border)
        yy, xx = np.mgrid[0:160, 0:160].astype(np.float32)
        disk = (((yy - 80) ** 2 + (xx - 80) ** 2) <= 28**2).astype(np.float32) * 0.85 + 0.03
        u8_disk = np.round(np.clip(disk, 0.0, 1.0) * 255.0).astype(np.uint8)
        png_buf = io.BytesIO()
        Image.fromarray(np.stack([u8_disk, u8_disk, u8_disk], axis=-1), mode="RGB").save(png_buf, format="PNG")
        r5 = client.post(
            "/api/v1/upload",
            files={"file": ("lunar_capture.png", png_buf.getvalue())},
            headers={"X-AstroClear-Token": tok},
        )
        assert r5.status_code == 201
        c5 = r5.json()["classification"]
        assert c5["classification"] == ImageCategory.MOON_PLANETARY.value
        assert c5["suggested_pipeline"] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT.value

        # 6. UNSUPPORTED_NON_ASTRONOMICAL (bright daylight JPEG with bright specular points & mobile EXIF)
        day_arr = np.full((160, 160), 0.62, dtype=np.float32)
        day_arr[30:33, 40:43] = 0.99  # bright glints must NOT fool classifier into astro
        day_arr[70:73, 90:93] = 0.98
        day_jpg = _jpeg_from_luma(day_arr, make="Apple", model="iPhone 15", exptime=0.004, iso=50, focal_mm=5.7)
        r6 = client.post(
            "/api/v1/upload",
            files={"file": ("daytime_galaxy_fake.jpg", day_jpg)},
            headers={"X-AstroClear-Token": tok},
        )
        assert r6.status_code == 201
        c6 = r6.json()["classification"]
        assert c6["classification"] == ImageCategory.UNSUPPORTED_NON_ASTRONOMICAL.value
        assert c6["suggested_pipeline"] == SuggestedPipeline.UNSUPPORTED.value

        # 7. UNKNOWN_REVIEW_REQUIRED (dark ambiguous JPEG with stripped EXIF -> never assume mobile astro!)
        ambig_jpg = _jpeg_from_luma(np.full((160, 160), 0.04, dtype=np.float32))
        r7 = client.post(
            "/api/v1/upload",
            files={"file": ("m31_stripped_astro.jpg", ambig_jpg)},
            headers={"X-AstroClear-Token": tok},
        )
        assert r7.status_code == 201
        c7 = r7.json()["classification"]
        assert c7["classification"] == ImageCategory.UNKNOWN_REVIEW_REQUIRED.value
        assert c7["requires_user_confirmation"] is True
        assert c7["suggested_pipeline"] == SuggestedPipeline.USER_CONFIRMATION.value
        assert c7["confidence"] < 0.65


def test_bare_fits_missing_metadata_and_invalid_preflight_classification(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        # Bright non-sky FITS with zero astro headers must require confirmation instead of blind high confidence
        bare_fits = _fits_bytes(np.full((64, 64), 0.85, dtype=np.float32))
        r = client.post("/api/v1/upload", files={"file": ("bare.fits", bare_fits)})
        assert r.status_code == 201
        c = r.json()["classification"]
        assert c["requires_user_confirmation"] is True
        assert c["classification"] in (
            ImageCategory.UNKNOWN_REVIEW_REQUIRED.value,
            ImageCategory.FITS_TELESCOPE.value,
        )
        assert len(c["warnings"]) >= 1

        # Misleading extension rejected at ingestion (FITS content disguised as .png)
        r_bad = client.post("/api/v1/upload", files={"file": ("spoof.png", bare_fits)})
        assert r_bad.status_code == 415

    # Invalid preflight summary classifies conservatively as UNSUPPORTED_NON_ASTRONOMICAL
    bad_cls = classify_uploaded_image({"valid": False})
    assert bad_cls.classification == ImageCategory.UNSUPPORTED_NON_ASTRONOMICAL
    assert bad_cls.suggested_pipeline == SuggestedPipeline.UNSUPPORTED


def test_classification_endpoint_override_preservation_and_security(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        ambig_jpg = _jpeg_from_luma(np.full((128, 128), 0.05, dtype=np.float32))
        up = client.post("/api/v1/upload", files={"file": ("mystery.jpg", ambig_jpg)}).json()
        uid = up["upload_id"]
        tok = up["owner_token"]

        # Auth checks
        assert client.post(f"/api/v1/classify/{uid}").status_code == 401
        assert client.post(f"/api/v1/classify/{uid}", headers={"X-AstroClear-Token": "bad"}).status_code == 403
        assert client.post("/api/v1/classify/not_a_valid_id", headers={"X-AstroClear-Token": tok}).status_code == 400

        # Explicit POST /classify/{upload_id} returns original auto result
        r_cls = client.post(f"/api/v1/classify/{uid}", headers={"X-AstroClear-Token": tok})
        assert r_cls.status_code == 200
        orig = r_cls.json()
        assert orig["overridden"] is False
        assert orig["classification"] == ImageCategory.UNKNOWN_REVIEW_REQUIRED.value

        # Invalid category rejected cleanly by Pydantic (422)
        assert (
            client.put(
                f"/api/v1/classify/{uid}/override",
                json={"classification": "ALIEN_SPACESHIP"},
                headers={"X-AstroClear-Token": tok},
            ).status_code
            == 422
        )

        # Valid manual override preserves original_classification & updates effective suggested_pipeline
        r_ovr = client.put(
            f"/api/v1/classify/{uid}/override",
            json={
                "classification": ImageCategory.PROCESSED_TELESCOPE.value,
                "reason": "Cropped stacked DSLR sub",
            },
            headers={"X-AstroClear-Token": tok},
        )
        assert r_ovr.status_code == 200
        ovr = r_ovr.json()
        assert ovr["overridden"] is True
        assert ovr["classification"] == ImageCategory.PROCESSED_TELESCOPE.value
        assert ovr["suggested_pipeline"] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT.value
        assert ovr["requires_user_confirmation"] is False
        assert ovr["original_classification"]["classification"] == ImageCategory.UNKNOWN_REVIEW_REQUIRED.value
        assert ovr["user_override"]["selected_classification"] == ImageCategory.PROCESSED_TELESCOPE.value
        assert ovr["user_override"]["override_reason"] == "Cropped stacked DSLR sub"


def test_pipeline_recommendation_mapping_completeness() -> None:
    assert recommend_pipeline(ImageCategory.FITS_TELESCOPE, {"pipeline_kind": "scientific_fits"})[0] == SuggestedPipeline.SCIENTIFIC_FITS
    assert recommend_pipeline(ImageCategory.PROCESSED_TELESCOPE, {"pipeline_kind": "photographic"})[0] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT
    assert recommend_pipeline(ImageCategory.MOBILE_ASTROPHOTOGRAPHY, {"pipeline_kind": "photographic"})[0] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT
    assert recommend_pipeline(ImageCategory.MOON_PLANETARY, {"pipeline_kind": "photographic"})[0] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT
    assert recommend_pipeline(ImageCategory.DEEP_SKY, {"pipeline_kind": "scientific_fits"})[0] == SuggestedPipeline.SCIENTIFIC_FITS
    assert recommend_pipeline(ImageCategory.DEEP_SKY, {"pipeline_kind": "photographic"})[0] == SuggestedPipeline.PHOTOGRAPHIC_ENHANCEMENT
    assert recommend_pipeline(ImageCategory.UNKNOWN_REVIEW_REQUIRED, {})[0] == SuggestedPipeline.USER_CONFIRMATION
    assert recommend_pipeline(ImageCategory.UNSUPPORTED_NON_ASTRONOMICAL, {})[0] == SuggestedPipeline.UNSUPPORTED


def test_real_validation_fits_classification_uses_low_mem_thumbnail_and_avoids_m33() -> None:
    # Use permitted validation target M13 (never M33!) if dataset exists locally
    dataset_m13 = Path("/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset/M13/M13_0000.fits")
    if not dataset_m13.is_file():
        return

    with fits.open(dataset_m13, memmap=True) as hdul:
        hdr = hdul[0].header
        summary = {
            "valid": True,
            "pipeline_kind": "scientific_fits",
            "detected_format": "FITS",
            "width": int(hdr["NAXIS1"]),
            "height": int(hdr["NAXIS2"]),
            "channels": 1,
            "bitpix": int(hdr["BITPIX"]),
            "bayerpat": str(hdr.get("BAYERPAT", "")).strip() or None,
            "instrume": str(hdr.get("INSTRUME", "")).strip() or None,
            "telescop": str(hdr.get("TELESCOP", "")).strip() or None,
            "object_hdr": str(hdr.get("OBJECT", "")).strip() or None,
            "exptime_s": float(hdr["EXPTIME"]) if "EXPTIME" in hdr else None,
            "gain": float(hdr["GAIN"]) if "GAIN" in hdr else None,
            "ccd_temp_c": float(hdr["CCD-TEMP"]) if "CCD-TEMP" in hdr else None,
            "imagetyp": str(hdr.get("IMAGETYP", "")).strip() or None,
        }

    cues = extract_lightweight_visual_cues(dataset_m13, summary)
    assert cues["thumbnail_analyzed"] is True
    assert max(cues["thumb_shape"]) <= 384
    res = classify_uploaded_image(summary, visual_cues=cues)
    assert res.classification in (ImageCategory.DEEP_SKY, ImageCategory.FITS_TELESCOPE)
    assert res.suggested_pipeline == SuggestedPipeline.SCIENTIFIC_FITS
