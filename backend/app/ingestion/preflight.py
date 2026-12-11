"""Header-first format inspection, magic-byte validation, and RAM budget estimation."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from fastapi import HTTPException, status
from PIL import Image, ImageCms, ImageOps

from app.ingestion.models import PipelineKind, PreflightResult, SupportedImageFormat

FITS_EXTENSIONS = {".fits", ".fit", ".fts"}
TIFF_EXTENSIONS = {".tif", ".tiff"}
JPEG_EXTENSIONS = {".jpg", ".jpeg"}
PNG_EXTENSIONS = {".png"}
PHOTO_EXTENSIONS = TIFF_EXTENSIONS | JPEG_EXTENSIONS | PNG_EXTENSIONS
ALLOWED_UPLOAD_EXTENSIONS = FITS_EXTENSIONS | PHOTO_EXTENSIONS

UNSUPPORTED_FORMAT_HINTS: dict[str, str] = {
    ".heic": (
        "HEIC/HEIF images are not enabled in Level 12 because native libheif/HEVC "
        "codecs are not bundled. Export to JPEG, PNG, 16-bit TIFF, or FITS."
    ),
    ".heif": (
        "HEIC/HEIF images are not enabled in Level 12 because native libheif/HEVC "
        "codecs are not bundled. Export to JPEG, PNG, 16-bit TIFF, or FITS."
    ),
    ".dng": (
        "Adobe DNG RAW files are not enabled in Level 12 because LibRaw (LGPL/CDDL) "
        "is not bundled. Convert to 16-bit TIFF or linear FITS first."
    ),
}

FITS_MAGIC_PREFIX = b"SIMPLE  ="
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC_PREFIX = b"\xff\xd8\xff"
TIFF_LE_MAGIC = b"II*\x00"
TIFF_BE_MAGIC = b"MM\x00*"

MAX_FITS_HDUS = 16
# TIFF DNGVersion tag ID (0xC612 = 50706) catches DNG content renamed to .tif
TIFF_TAG_DNG_VERSION = 50706


def sanitize_preflight_error(message: str) -> str:
    """Ensure preflight errors never leak internal host paths."""
    import re

    return re.sub(
        r"/(?:Users|private|var|tmp|home|opt|srv|app|etc)(?:/[^\s'\";,)]+)+",
        "<server-path>",
        message,
    )


def classify_extension(filename: str) -> tuple[str, PipelineKind, SupportedImageFormat]:
    """Validate and classify upload filename extension without accepting unsupported containers."""
    ext = Path(filename).suffix.lower()
    if ext in UNSUPPORTED_FORMAT_HINTS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=UNSUPPORTED_FORMAT_HINTS[ext],
        )
    if ext in FITS_EXTENSIONS:
        return ext, "scientific_fits", "FITS"
    if ext in TIFF_EXTENSIONS:
        return ext, "photographic", "TIFF"
    if ext in JPEG_EXTENSIONS:
        return ext, "photographic", "JPEG"
    if ext in PNG_EXTENSIONS:
        return ext, "photographic", "PNG"
    raise HTTPException(
        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        detail=(
            f"Unsupported file format {ext!r}. Allowed formats: "
            "FITS (.fits, .fit, .fts), TIFF (.tif, .tiff), JPEG (.jpg, .jpeg), PNG (.png)."
        ),
    )


def verify_magic_bytes(chunk: bytes, ext: str, expected_format: SupportedImageFormat) -> None:
    """Validate leading binary magic signature against the declared extension."""
    if expected_format == "FITS":
        if not chunk.startswith(FITS_MAGIC_PREFIX):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid FITS file content: missing 'SIMPLE  =' FITS primary header signature.",
            )
        return

    if expected_format == "PNG":
        if not chunk.startswith(PNG_MAGIC):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"File content does not match declared PNG format ({ext}).",
            )
        return

    if expected_format == "JPEG":
        if not chunk.startswith(JPEG_MAGIC_PREFIX):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"File content does not match declared JPEG format ({ext}).",
            )
        return

    if expected_format == "TIFF":
        if not (chunk.startswith(TIFF_LE_MAGIC) or chunk.startswith(TIFF_BE_MAGIC)):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"File content does not match declared standard TIFF format ({ext}).",
            )


def estimate_processing_memory_bytes(
    width: int,
    height: int,
    channels: int,
    pipeline_kind: PipelineKind,
) -> int:
    """Estimate conservative full-resolution float32 working memory before pixel allocation."""
    raw_float32_bytes = int(width) * int(height) * int(max(1, channels)) * 4
    # Empirically calibrated against Level 10.5 M31_0017 (3008x3008x1 -> ~480 MiB heap peak -> ~14x)
    multiplier = 14 if pipeline_kind == "scientific_fits" else 10
    base_buffer_bytes = 48 * 1024 * 1024
    return raw_float32_bytes * multiplier + base_buffer_bytes


def _enforce_geometry_and_memory_budget(
    *,
    width: int,
    height: int,
    channels: int,
    pipeline_kind: PipelineKind,
    max_width: int,
    max_height: int,
    max_pixels: int,
    max_processing_memory_mb: int,
) -> int:
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image dimensions {width}x{height}.")
    if width > max_width or height > max_height:
        raise ValueError(
            f"Image dimensions {width}x{height} exceed allowed limits (<= {max_width}x{max_height})."
        )
    total_pixels = width * height
    if total_pixels > max_pixels:
        raise ValueError(
            f"Image pixel count ({total_pixels:,} px) exceeds maximum allowed ({max_pixels:,} px)."
        )

    est_bytes = estimate_processing_memory_bytes(width, height, channels, pipeline_kind)
    est_mb = est_bytes / (1024 * 1024)
    budget_bytes = max(1, int(max_processing_memory_mb)) * 1024 * 1024
    if est_bytes > budget_bytes:
        raise ValueError(
            f"Insufficient processing memory budget: {width}x{height} ({channels} ch) estimates "
            f"{est_mb:.1f} MB working RAM, exceeding server limit ({max_processing_memory_mb} MB)."
        )
    return est_bytes


def _preflight_fits(
    path: Path,
    extension: str,
    max_width: int,
    max_height: int,
    max_pixels: int,
    max_processing_memory_mb: int,
) -> PreflightResult:
    try:
        with fits.open(path, memmap=False, lazy_load_hdus=True) as hdul:
            if len(hdul) == 0:
                raise ValueError("FITS file contains no HDUs.")
            if len(hdul) > MAX_FITS_HDUS:
                raise ValueError(
                    f"FITS HDU count ({len(hdul)}) exceeds maximum allowed ({MAX_FITS_HDUS})."
                )

            hdr = hdul[0].header
            naxis = int(hdr.get("NAXIS", 0))
            if naxis == 0 and len(hdul) > 1:
                raise ValueError("Compressed or multi-extension empty primary HDUs are not supported.")
            if naxis not in (2, 3):
                raise ValueError(f"Unsupported FITS NAXIS={naxis}; expected 2D or 3D primary image.")

            h_width = int(hdr.get("NAXIS1", 0))
            h_height = int(hdr.get("NAXIS2", 0))
            h_depth = int(hdr.get("NAXIS3", 1)) if naxis == 3 else 1
            if h_depth not in (1, 3, 4):
                raise ValueError(
                    f"Image dimensions {h_width}x{h_height} (depth={h_depth}) have unsupported channel depth."
                )

            est_bytes = _enforce_geometry_and_memory_budget(
                width=h_width,
                height=h_height,
                channels=h_depth,
                pipeline_kind="scientific_fits",
                max_width=max_width,
                max_height=max_height,
                max_pixels=max_pixels,
                max_processing_memory_mb=max_processing_memory_mb,
            )

            data = hdul[0].data
            if data is None:
                raise ValueError("Primary HDU contains no image pixel data.")
            if data.ndim not in (2, 3):
                raise ValueError(f"Unsupported dimensionality ndim={data.ndim}; expected 2D or 3D image.")
            if data.ndim == 2:
                height, width = int(data.shape[0]), int(data.shape[1])
                channels = 1
            else:
                channels, height, width = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
                if channels not in (1, 3, 4):
                    raise ValueError(f"Unsupported 3D channel count {channels}.")

            est_bytes = _enforce_geometry_and_memory_budget(
                width=width,
                height=height,
                channels=channels,
                pipeline_kind="scientific_fits",
                max_width=max_width,
                max_height=max_height,
                max_pixels=max_pixels,
                max_processing_memory_mb=max_processing_memory_mb,
            )

            if not np.all(np.isfinite(data)):
                raise ValueError("Image pixel buffer contains NaN or Inf values.")

            bayerpat = str(hdr.get("BAYERPAT", "")).strip() or None
            color_space = (
                f"bayer_{bayerpat.lower()}"
                if (channels == 1 and bayerpat)
                else ("mono" if channels == 1 else "rgb")
            )
            bitpix = int(hdr.get("BITPIX", 0))
            summary = {
                "valid": True,
                "pipeline_kind": "scientific_fits",
                "detected_format": "FITS",
                "extension": extension,
                "width": width,
                "height": height,
                "channels": channels,
                "ndim": int(data.ndim),
                "bitpix": bitpix,
                "bit_depth": abs(bitpix) if bitpix else None,
                "color_space": color_space,
                "bayerpat": bayerpat,
                "instrume": str(hdr.get("INSTRUME", "")).strip() or None,
                "telescop": str(hdr.get("TELESCOP", "")).strip() or None,
                "object_hdr": str(hdr.get("OBJECT", "")).strip() or None,
                "exptime_s": float(hdr["EXPTIME"]) if "EXPTIME" in hdr and hdr["EXPTIME"] is not None else None,
                "gain": float(hdr["GAIN"]) if "GAIN" in hdr and hdr["GAIN"] is not None else None,
                "offset": float(hdr["OFFSET"]) if "OFFSET" in hdr and hdr["OFFSET"] is not None else None,
                "ccd_temp_c": float(hdr["CCD-TEMP"]) if "CCD-TEMP" in hdr and hdr["CCD-TEMP"] is not None else None,
                "focallen_mm": float(hdr["FOCALLEN"]) if "FOCALLEN" in hdr and hdr["FOCALLEN"] is not None else None,
                "date_obs": str(hdr.get("DATE-OBS", "")).strip() or None,
                "ra_deg": float(hdr["RA"]) if "RA" in hdr and hdr["RA"] is not None else None,
                "dec_deg": float(hdr["DEC"]) if "DEC" in hdr and hdr["DEC"] is not None else None,
                "imagetyp": str(hdr.get("IMAGETYP", "")).strip() or None,
                "exif_orientation": None,
                "icc_profile_present": False,
                "estimated_processing_ram_mb": round(est_bytes / (1024 * 1024), 2),
            }
            return PreflightResult(
                valid=True,
                pipeline_kind="scientific_fits",
                detected_format="FITS",
                extension=extension,
                width=width,
                height=height,
                channels=channels,
                bit_depth=abs(bitpix) if bitpix else None,
                color_space=color_space,
                estimated_processing_ram_bytes=est_bytes,
                estimated_processing_ram_mb=round(est_bytes / (1024 * 1024), 2),
                header_summary=summary,
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Malformed or unsupported FITS file: {sanitize_preflight_error(str(exc))}",
        ) from exc


def _extract_photographic_header_metadata(img: Image.Image) -> tuple[dict[str, Any], int | None, bool, str | None]:
    exif = img.getexif()
    orientation_raw = exif.get(274) if exif else None
    orientation = int(orientation_raw) if orientation_raw is not None else None

    make = str(exif.get(271, "")).strip() or None if exif else None
    model = str(exif.get(272, "")).strip() or None if exif else None
    software = str(exif.get(305, "")).strip() or None if exif else None
    date_obs = str(exif.get(36867, "") or exif.get(306, "")).strip() or None if exif else None

    # ExposureTime / FNumber / ISOSpeedRatings / FocalLength
    exptime_val = None
    iso_val = None
    focallen_val = None
    if exif:
        try:
            exp_raw = exif.get(33434)
            if exp_raw is not None:
                exptime_val = round(float(exp_raw), 6)
        except Exception:
            exptime_val = None
        try:
            iso_raw = exif.get(34855)
            if iso_raw is not None:
                iso_val = float(iso_raw[0] if isinstance(iso_raw, (tuple, list)) else iso_raw)
        except Exception:
            iso_val = None
        try:
            fl_raw = exif.get(37386)
            if fl_raw is not None:
                focallen_val = round(float(fl_raw), 2)
        except Exception:
            focallen_val = None

    icc_bytes = img.info.get("icc_profile")
    icc_present = bool(icc_bytes)
    icc_name: str | None = None
    if icc_bytes:
        try:
            import io

            prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            icc_name = (ImageCms.getProfileDescription(prof) or "").strip() or "Embedded ICC"
        except Exception:
            icc_name = "Embedded ICC (unparsed)"

    meta = {
        "instrume": f"{make} {model}".strip() if (make or model) else None,
        "camera_make": make,
        "camera_model": model,
        "software": software,
        "date_obs": date_obs,
        "exptime_s": exptime_val,
        "gain": iso_val,
        "focallen_mm": focallen_val,
    }
    return meta, orientation, icc_present, icc_name


def _preflight_photographic(
    path: Path,
    extension: str,
    expected_format: SupportedImageFormat,
    max_width: int,
    max_height: int,
    max_pixels: int,
    max_processing_memory_mb: int,
) -> PreflightResult:
    try:
        prev_limit = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = max_pixels
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(path) as img:
                    actual_fmt = (img.format or "").upper()
                    if actual_fmt != expected_format:
                        raise HTTPException(
                            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                            detail=(
                                f"File content format {actual_fmt!r} does not match "
                                f"extension {extension!r} (expected {expected_format})."
                            ),
                        )

                    # Reject DNG content disguised with a .tif/.tiff extension
                    if expected_format == "TIFF":
                        tag_v2 = getattr(img, "tag_v2", None)
                        if tag_v2 is not None and TIFF_TAG_DNG_VERSION in tag_v2:
                            raise HTTPException(
                                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                                detail=UNSUPPORTED_FORMAT_HINTS[".dng"],
                            )

                    raw_w, raw_h = img.size
                    channels = len(img.getbands()) if img.getbands() else 3
                    _enforce_geometry_and_memory_budget(
                        width=raw_w,
                        height=raw_h,
                        channels=min(max(channels, 1), 4),
                        pipeline_kind="photographic",
                        max_width=max(max_width, max_height),
                        max_height=max(max_width, max_height),
                        max_pixels=max_pixels,
                        max_processing_memory_mb=max_processing_memory_mb,
                    )

                # Verify container/stream integrity cleanly on a fresh handle (Pillow requirement)
                with Image.open(path) as verify_img:
                    verify_img.verify()

                # Read EXIF orientation & ICC headers cleanly, verify oriented geometry/RAM, then decode
                with Image.open(path) as dec_img:
                    meta, orientation, icc_present, icc_name = _extract_photographic_header_metadata(dec_img)
                    w_eff, h_eff = (raw_h, raw_w) if orientation in (5, 6, 7, 8) else (raw_w, raw_h)
                    est_bytes = _enforce_geometry_and_memory_budget(
                        width=w_eff,
                        height=h_eff,
                        channels=min(max(channels, 1), 4),
                        pipeline_kind="photographic",
                        max_width=max_width,
                        max_height=max_height,
                        max_pixels=max_pixels,
                        max_processing_memory_mb=max_processing_memory_mb,
                    )
                    dec_img.load()
                    bit_depth = 16 if dec_img.mode in ("I;16", "I;16B", "I;16L", "I;16N") else 8
                    mode_str = dec_img.mode
        finally:
            Image.MAX_IMAGE_PIXELS = prev_limit
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Image rejected by decompression-bomb guard: {sanitize_preflight_error(str(exc))}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Malformed or corrupt {expected_format} image: {sanitize_preflight_error(str(exc))}",
        ) from exc

    # Refine TIFF 16-bit RGB bit-depth cleanly from tifffile header without keeping array in RAM
    if expected_format == "TIFF":
        try:
            import tifffile

            with tifffile.TiffFile(path) as tif:
                if len(tif.pages) > 0:
                    page = tif.pages[0]
                    shape = page.shape
                    if len(shape) == 2:
                        channels = 1
                    elif len(shape) == 3:
                        channels = min(int(shape[2]) if shape[2] <= 4 else int(shape[0]), 4)
                    bit_depth = int(page.bitspersample)
        except Exception:
            pass

    color_space = "grayscale" if channels == 1 else ("rgba" if channels == 4 else "rgb")
    out_channels = 1 if channels == 1 else 3
    summary = {
        "valid": True,
        "pipeline_kind": "photographic",
        "detected_format": expected_format,
        "extension": extension,
        "width": w_eff,
        "height": h_eff,
        "channels": out_channels,
        "ndim": 2 if out_channels == 1 else 3,
        "bitpix": bit_depth,
        "bit_depth": bit_depth,
        "color_space": color_space,
        "bayerpat": None,
        "telescop": None,
        "object_hdr": None,
        "offset": None,
        "ccd_temp_c": None,
        "ra_deg": None,
        "dec_deg": None,
        "imagetyp": f"PHOTOGRAPHIC_{expected_format}",
        "exif_orientation": orientation,
        "orientation_corrected": bool(orientation and orientation != 1),
        "icc_profile_present": icc_present,
        "icc_profile_name": icc_name,
        "mode": mode_str,
        "estimated_processing_ram_mb": round(est_bytes / (1024 * 1024), 2),
        **meta,
    }
    return PreflightResult(
        valid=True,
        pipeline_kind="photographic",
        detected_format=expected_format,
        extension=extension,
        width=w_eff,
        height=h_eff,
        channels=out_channels,
        bit_depth=bit_depth,
        color_space=color_space,
        estimated_processing_ram_bytes=est_bytes,
        estimated_processing_ram_mb=round(est_bytes / (1024 * 1024), 2),
        header_summary=summary,
    )


def preflight_validate_image(
    path: Path,
    *,
    display_filename: str,
    max_width: int,
    max_height: int,
    max_pixels: int,
    max_processing_memory_mb: int,
) -> PreflightResult:
    """Validate format signature, header dimensions, RAM budget, and payload integrity."""
    ext, pipeline_kind, expected_format = classify_extension(display_filename)
    if not path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Uploaded image not found.")

    with open(path, "rb") as f:
        head = f.read(16)
    verify_magic_bytes(head, ext, expected_format)

    if pipeline_kind == "scientific_fits":
        return _preflight_fits(
            path,
            extension=ext,
            max_width=max_width,
            max_height=max_height,
            max_pixels=max_pixels,
            max_processing_memory_mb=max_processing_memory_mb,
        )

    return _preflight_photographic(
        path,
        extension=ext,
        expected_format=expected_format,
        max_width=max_width,
        max_height=max_height,
        max_pixels=max_pixels,
        max_processing_memory_mb=max_processing_memory_mb,
    )
