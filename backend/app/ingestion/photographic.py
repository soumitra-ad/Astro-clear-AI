"""Safe photographic decoding, EXIF orientation normalization, and bit-depth-preserving loaders."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image, ImageCms, ImageOps

from app.ingestion.models import NormalizedImage, SupportedImageFormat
from app.ingestion.preflight import _extract_photographic_header_metadata, estimate_processing_memory_bytes


def _apply_exif_orientation_array(arr: np.ndarray, orientation: int | None) -> tuple[np.ndarray, bool]:
    """Align numpy image array cleanly according to EXIF orientation tags 1..8."""
    if not orientation or orientation == 1:
        return arr, False
    if orientation == 2:
        return np.fliplr(arr).copy(), True
    if orientation == 3:
        return np.rot90(arr, 2).copy(), True
    if orientation == 4:
        return np.flipud(arr).copy(), True
    if orientation == 5:
        return np.rot90(np.fliplr(arr), 1).copy(), True
    if orientation == 6:
        return np.rot90(arr, 3).copy(), True
    if orientation == 7:
        return np.rot90(np.fliplr(arr), 3).copy(), True
    if orientation == 8:
        return np.rot90(arr, 1).copy(), True
    return arr, False


def _to_srgb_with_icc(pil_img: Image.Image) -> tuple[Image.Image, bool, str | None]:
    """Convert embedded ICC profile to sRGB cleanly when supported on 8-bit images."""
    icc_bytes = pil_img.info.get("icc_profile")
    if not icc_bytes:
        return pil_img, False, None

    prof_name: str | None = None
    try:
        src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
        prof_name = (ImageCms.getProfileDescription(src_prof) or "").strip() or "Embedded ICC"
        if pil_img.mode in ("RGB", "RGBA", "L"):
            srgb = ImageCms.createProfile("sRGB")
            if pil_img.mode == "L":
                # Keep grayscale single channel; record ICC presence rather than distorting mode
                return pil_img, True, prof_name
            converted = ImageCms.profileToProfile(
                pil_img,
                src_prof,
                srgb,
                outputMode=pil_img.mode,
            )
            return converted, True, prof_name
    except Exception:
        return pil_img, True, prof_name or "Embedded ICC (unconverted)"
    return pil_img, True, prof_name


def _load_tiff_preserving_bitdepth(
    path: Path,
    orientation: int | None,
    icc_present: bool,
    icc_name: str | None,
    meta: dict[str, Any],
) -> tuple[np.ndarray, int, bool, str]:
    """Read TIFF via tifffile when needed to avoid Pillow's 16-bit RGB -> 8-bit truncation."""
    with tifffile.TiffFile(path) as tif:
        arr = tif.asarray()

    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[..., :3]
        meta["had_alpha"] = True
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[..., 0]

    arr, oriented = _apply_exif_orientation_array(arr, orientation)

    if np.issubdtype(arr.dtype, np.uint16):
        bit_depth = 16
        f32 = (arr.astype(np.float32) / 65535.0).clip(0.0, 1.0)
    elif np.issubdtype(arr.dtype, np.uint8):
        bit_depth = 8
        f32 = (arr.astype(np.float32) / 255.0).clip(0.0, 1.0)
    elif np.issubdtype(arr.dtype, np.floating):
        bit_depth = 32
        f32 = np.clip(arr.astype(np.float32), 0.0, 1.0)
    else:
        bit_depth = 16
        f32 = np.clip(arr.astype(np.float32) / float(np.max(arr) or 1.0), 0.0, 1.0)

    if not np.all(np.isfinite(f32)):
        raise ValueError("TIFF pixel array contains NaN or Inf values.")

    color_space = "grayscale" if f32.ndim == 2 else "rgb"
    return f32, bit_depth, oriented, color_space


def load_photographic_image(
    path: Path,
    expected_format: SupportedImageFormat,
    extension: str,
    max_pixels: int,
) -> NormalizedImage:
    """Decode JPEG, PNG, or TIFF with EXIF orientation, ICC respect, and bit-depth preservation."""
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(path) as pil_img:
            meta, orientation, icc_present, icc_name = _extract_photographic_header_metadata(pil_img)
            raw_mode = pil_img.mode

            # Use tifffile for TIFF so 16-bit multi-channel RGB stays 16-bit instead of 8-bit
            if expected_format == "TIFF" and raw_mode not in ("RGB", "RGBA", "L") or (
                expected_format == "TIFF"
            ):
                # Check via tifffile if >8 bit or multi-channel uint16
                import tifffile as _tf

                with _tf.TiffFile(path) as tif_probe:
                    bps = int(tif_probe.pages[0].bitspersample) if len(tif_probe.pages) > 0 else 8
                if bps > 8:
                    f32, bit_depth, oriented, color_space = _load_tiff_preserving_bitdepth(
                        path,
                        orientation=orientation,
                        icc_present=icc_present,
                        icc_name=icc_name,
                        meta=meta,
                    )
                    h, w = int(f32.shape[0]), int(f32.shape[1])
                    ch = 1 if f32.ndim == 2 else int(f32.shape[2])
                    est_bytes = estimate_processing_memory_bytes(w, h, ch, "photographic")
                    return NormalizedImage(
                        pipeline_kind="photographic",
                        detected_format=expected_format,
                        extension=extension,
                        width=w,
                        height=h,
                        channels=ch,
                        bit_depth=bit_depth,
                        color_space=color_space,
                        exif_orientation=orientation,
                        orientation_corrected=oriented,
                        icc_profile_present=icc_present,
                        icc_profile_name=icc_name,
                        metadata=meta,
                        estimated_processing_ram_bytes=est_bytes,
                        linear_preserved=False,
                        data=f32,
                        fits_header=None,
                    )

            # 16-bit PNG grayscale ("I;16", "I;16B", "I;16L", "I;16N")
            if raw_mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                arr16 = np.asarray(pil_img, dtype=np.uint16)
                arr16, oriented = _apply_exif_orientation_array(arr16, orientation)
                f32 = (arr16.astype(np.float32) / 65535.0).clip(0.0, 1.0)
                h, w = int(f32.shape[0]), int(f32.shape[1])
                est_bytes = estimate_processing_memory_bytes(w, h, 1, "photographic")
                return NormalizedImage(
                    pipeline_kind="photographic",
                    detected_format=expected_format,
                    extension=extension,
                    width=w,
                    height=h,
                    channels=1,
                    bit_depth=16,
                    color_space="grayscale",
                    exif_orientation=orientation,
                    orientation_corrected=oriented,
                    icc_profile_present=icc_present,
                    icc_profile_name=icc_name,
                    metadata=meta,
                    estimated_processing_ram_bytes=est_bytes,
                    linear_preserved=False,
                    data=f32,
                    fits_header=None,
                )

            oriented = bool(orientation and orientation != 1)
            transposed = ImageOps.exif_transpose(pil_img)
            icc_img, icc_present, icc_name = _to_srgb_with_icc(transposed)

            if icc_img.mode in ("LA", "RGBA", "PA"):
                meta["had_alpha"] = True
            if icc_img.mode in ("L", "LA"):
                norm_pil = icc_img.convert("L")
                arr = np.asarray(norm_pil, dtype=np.uint8)
                f32 = (arr.astype(np.float32) / 255.0).clip(0.0, 1.0)
                color_space = "grayscale"
                channels = 1
            else:
                norm_pil = icc_img.convert("RGB")
                arr = np.asarray(norm_pil, dtype=np.uint8)
                f32 = (arr.astype(np.float32) / 255.0).clip(0.0, 1.0)
                color_space = "rgb"
                channels = 3

            h, w = int(f32.shape[0]), int(f32.shape[1])
            est_bytes = estimate_processing_memory_bytes(w, h, channels, "photographic")
            return NormalizedImage(
                pipeline_kind="photographic",
                detected_format=expected_format,
                extension=extension,
                width=w,
                height=h,
                channels=channels,
                bit_depth=8,
                color_space=color_space,
                exif_orientation=orientation,
                orientation_corrected=oriented,
                icc_profile_present=icc_present,
                icc_profile_name=icc_name,
                metadata=meta,
                estimated_processing_ram_bytes=est_bytes,
                linear_preserved=False,
                data=f32,
                fits_header=None,
            )
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit
