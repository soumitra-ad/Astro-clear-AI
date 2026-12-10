"""Strict FITS upload streaming, content validation, and path traversal guards."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from fastapi import HTTPException, UploadFile, status

ALLOWED_FITS_EXTENSIONS = {".fits", ".fit", ".fts"}
FITS_MAGIC_PREFIX = b"SIMPLE  ="
SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def sanitize_display_filename(filename: str | None) -> str:
    """Sanitize client filename for metadata display only; never used as storage path."""
    raw_name = Path(filename or "upload.fits").name
    if "\x00" in raw_name or ".." in raw_name or "/" in raw_name or "\\" in raw_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Malicious filename rejected.",
        )
    cleaned = SAFE_NAME_RE.sub("_", raw_name).strip("._")
    if not cleaned:
        cleaned = "upload.fits"
    return cleaned[:120]


def validate_fits_extension(filename: str | None) -> str:
    """Ensure client filename uses an allowlisted FITS extension."""
    if not filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Filename is required.")
    # Reject explicit traversal, encoded null bytes, or control characters
    if (
        "\x00" in filename
        or "%00" in filename.lower()
        or any(ord(ch) < 32 for ch in filename)
        or ".." in filename
        or "/" in filename
        or "\\" in filename
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid characters or path traversal in filename.",
        )
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_FITS_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension {ext!r}; allowed: {sorted(ALLOWED_FITS_EXTENSIONS)}.",
        )
    return ext


def ensure_within_base(path: Path, base_dir: Path) -> Path:
    """Resolve `path` and guarantee it resides strictly inside `base_dir`."""
    resolved_base = base_dir.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_base):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Path traversal rejected.",
        )
    return resolved_path


async def stream_validated_upload(
    upload_file: UploadFile,
    dest_path: Path,
    base_dir: Path,
    max_bytes: int,
) -> dict[str, Any]:
    """Stream an upload in 1 MB chunks, enforcing size limit and FITS magic bytes."""
    ext = validate_fits_extension(upload_file.filename)
    display_name = sanitize_display_filename(upload_file.filename)
    safe_dest = ensure_within_base(dest_path, base_dir)
    safe_dest.parent.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    first_chunk = True
    try:
        with open(safe_dest, "wb") as out_f:
            while True:
                chunk = await upload_file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"Upload exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
                    )
                if first_chunk:
                    first_chunk = False
                    if not chunk.startswith(FITS_MAGIC_PREFIX):
                        raise HTTPException(
                            status_code=status.HTTP_400_BAD_REQUEST,
                            detail="Invalid FITS file content: missing 'SIMPLE  =' FITS primary header signature.",
                        )
                out_f.write(chunk)
        if total_bytes < 2880:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="File is too small to be a valid FITS image (minimum 2880-byte header block).",
            )
        # Non-executable permissions
        os.chmod(safe_dest, 0o600)
    except HTTPException:
        if safe_dest.exists():
            safe_dest.unlink(missing_ok=True)
        raise
    except Exception as exc:
        if safe_dest.exists():
            safe_dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to store uploaded FITS file: {exc}",
        ) from exc

    return {
        "display_filename": display_name,
        "extension": ext,
        "size_bytes": total_bytes,
    }


def validate_fits_structure(
    fits_path: Path,
    max_width: int,
    max_height: int,
) -> dict[str, Any]:
    """Deep-validate FITS HDU structure, dimensions, finiteness, and header metadata."""
    if not fits_path.is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="FITS file not found.")

    with open(fits_path, "rb") as f:
        magic = f.read(9)
    if magic != FITS_MAGIC_PREFIX:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid FITS content signature.",
        )

    try:
        with fits.open(fits_path, memmap=False) as hdul:
            if len(hdul) == 0 or hdul[0].data is None:
                raise ValueError("Primary HDU contains no image pixel data.")
            data = hdul[0].data
            hdr = hdul[0].header
            if data.ndim not in (2, 3):
                raise ValueError(f"Unsupported dimensionality ndim={data.ndim}; expected 2D or 3D image.")
            if data.ndim == 2:
                height, width = int(data.shape[0]), int(data.shape[1])
                channels = 1
            else:
                channels, height, width = int(data.shape[0]), int(data.shape[1]), int(data.shape[2])
                if channels not in (1, 3, 4):
                    raise ValueError(f"Unsupported 3D channel count {channels}.")

            if width <= 0 or height <= 0 or width > max_width or height > max_height:
                raise ValueError(
                    f"Image dimensions {width}x{height} exceed allowed limits (<= {max_width}x{max_height})."
                )
            if not np.all(np.isfinite(data)):
                raise ValueError("Image pixel buffer contains NaN or Inf values.")

            summary = {
                "valid": True,
                "width": width,
                "height": height,
                "channels": channels,
                "ndim": int(data.ndim),
                "bitpix": int(hdr.get("BITPIX", 0)),
                "bayerpat": str(hdr.get("BAYERPAT", "")).strip() or None,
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
            }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Malformed or unsupported FITS file: {exc}",
        ) from exc

    return summary
