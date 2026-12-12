"""Alpha-preserving photographic artifact encoding and round-trip decode validation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tifffile
from PIL import Image, ImageOps

from app.ingestion.models import NormalizedImage
from app.ingestion.photographic import _apply_exif_orientation_array


def extract_preserved_alpha(source_path: Path, norm_img: NormalizedImage) -> np.ndarray | None:
    """Load EXIF-oriented alpha channel untouched as float32 [0, 1] when source has alpha."""
    if not norm_img.metadata.get("had_alpha"):
        return None

    if norm_img.detected_format == "TIFF":
        with tifffile.TiffFile(source_path) as tif:
            arr = tif.asarray()
        if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim == 3 and arr.shape[2] in (2, 4):
            alpha_raw = arr[..., -1]
            alpha_oriented, _ = _apply_exif_orientation_array(alpha_raw, norm_img.exif_orientation)
            if np.issubdtype(alpha_oriented.dtype, np.uint16):
                return np.clip(alpha_oriented.astype(np.float32) / 65535.0, 0.0, 1.0)
            if np.issubdtype(alpha_oriented.dtype, np.floating):
                return np.clip(alpha_oriented.astype(np.float32), 0.0, 1.0)
            return np.clip(alpha_oriented.astype(np.float32) / 255.0, 0.0, 1.0)
        return None

    with Image.open(source_path) as pil_img:
        transposed = ImageOps.exif_transpose(pil_img)
        if transposed.mode in ("RGBA", "LA", "PA"):
            rgba = transposed.convert("RGBA") if transposed.mode != "LA" else transposed.convert("LA")
            alpha_pil = rgba.getchannel("A")
            arr = np.asarray(alpha_pil, dtype=np.uint8)
            return np.clip(arr.astype(np.float32) / 255.0, 0.0, 1.0)
    return None


def validate_written_image_file(
    out_path: Path,
    *,
    expected_width: int,
    expected_height: int,
) -> bool:
    """Re-open written artifact from disk to guarantee valid headers, dimensions, and finite pixels."""
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise ValueError(f"Generated output artifact is missing or empty: {out_path.name}")

    suffix = out_path.suffix.lower()
    if suffix in (".tif", ".tiff"):
        with tifffile.TiffFile(out_path) as tif:
            arr = tif.asarray()
        h, w = int(arr.shape[0]), int(arr.shape[1])
        if h != expected_height or w != expected_width:
            raise ValueError(
                f"Decoded TIFF dimension mismatch ({w}x{h} vs expected {expected_width}x{expected_height})."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("Decoded TIFF artifact contains non-finite values.")
        return True

    with Image.open(out_path) as verify_img:
        verify_img.load()
        w, h = verify_img.size
        if w != expected_width or h != expected_height:
            raise ValueError(
                f"Decoded image dimension mismatch ({w}x{h} vs expected {expected_width}x{expected_height})."
            )
    return True


def save_and_validate_photographic_artifact(
    enhanced: np.ndarray,
    out_path: Path,
    *,
    alpha_channel: np.ndarray | None = None,
    bit_depth: int | None = 8,
) -> Path:
    """Write enhanced PNG, 16-bit TIFF, or JPEG and validate decoded output on disk."""
    if not np.all(np.isfinite(enhanced)):
        raise ValueError("Enhanced photographic array contains non-finite (NaN/Inf) values.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = int(enhanced.shape[0]), int(enhanced.shape[1])
    suffix = out_path.suffix.lower()
    clipped = np.clip(enhanced, 0.0, 1.0)

    has_valid_alpha = (
        alpha_channel is not None
        and alpha_channel.shape[:2] == (h, w)
        and bool(np.all(np.isfinite(alpha_channel)))
    )

    if suffix in (".tif", ".tiff"):
        if has_valid_alpha:
            a_plane = np.clip(alpha_channel, 0.0, 1.0)
            combined = np.dstack([clipped, a_plane]) if clipped.ndim == 3 else np.stack([clipped, a_plane], axis=-1)
        else:
            combined = clipped

        if (bit_depth or 8) >= 16:
            tifffile.imwrite(out_path, np.round(combined * 65535.0).astype(np.uint16))
        else:
            tifffile.imwrite(out_path, np.round(combined * 255.0).astype(np.uint8))
        validate_written_image_file(out_path, expected_width=w, expected_height=h)
        return out_path

    if suffix in (".jpg", ".jpeg"):
        rgb = np.stack([clipped, clipped, clipped], axis=-1) if clipped.ndim == 2 else clipped[..., :3]
        u8 = np.round(rgb * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out_path, format="JPEG", quality=95, subsampling=0)
        validate_written_image_file(out_path, expected_width=w, expected_height=h)
        return out_path

    # Default lossless PNG (preserves 16-bit grayscale & alpha when present)
    if (bit_depth or 8) >= 16 and clipped.ndim == 2 and not has_valid_alpha:
        arr16 = np.round(clipped * 65535.0).astype(np.uint16)
        Image.fromarray(arr16).save(out_path, format="PNG")
    elif has_valid_alpha:
        a_u8 = np.round(np.clip(alpha_channel, 0.0, 1.0) * 255.0).astype(np.uint8)
        if clipped.ndim == 2:
            g_u8 = np.round(clipped * 255.0).astype(np.uint8)
            la = np.stack([g_u8, a_u8], axis=-1)
            Image.fromarray(la, mode="LA").save(out_path, format="PNG", optimize=True)
        else:
            rgb_u8 = np.round(clipped[..., :3] * 255.0).astype(np.uint8)
            rgba = np.dstack([rgb_u8, a_u8])
            Image.fromarray(rgba, mode="RGBA").save(out_path, format="PNG", optimize=True)
    else:
        u8 = np.round(clipped * 255.0).astype(np.uint8)
        Image.fromarray(u8, mode="L" if clipped.ndim == 2 else "RGB").save(
            out_path, format="PNG", optimize=True
        )

    validate_written_image_file(out_path, expected_width=w, expected_height=h)
    return out_path
