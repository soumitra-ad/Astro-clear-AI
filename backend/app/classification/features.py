"""Memory-bounded lightweight thumbnail cue extraction for Level 13 classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from PIL import Image, ImageOps
from scipy import ndimage

MAX_THUMB_DIM = 384


def _compute_cues_from_luma(thumb: np.ndarray, *, source: str) -> dict[str, Any]:
    """Compute conservative structural & background cues strictly on a <=384 px grayscale thumbnail."""
    h, w = int(thumb.shape[0]), int(thumb.shape[1])
    if h < 16 or w < 16:
        return {"thumbnail_analyzed": False, "reason": "Image too small for structural cues."}

    clean = np.nan_to_num(thumb.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=0.0)
    clean = np.clip(clean, 0.0, 1.0)

    bg_median = float(np.percentile(clean, 20))
    med = float(np.median(clean))
    mad_noise = float(np.median(np.abs(clean - med))) * 1.4826
    p95 = float(np.percentile(clean, 95))
    p99 = float(np.percentile(clean, 99))

    # Perimeter darkness ratio (outer 12% margin)
    by = max(2, int(round(h * 0.12)))
    bx = max(2, int(round(w * 0.12)))
    border_mask = np.zeros((h, w), dtype=bool)
    border_mask[:by, :] = True
    border_mask[-by:, :] = True
    border_mask[:, :bx] = True
    border_mask[:, -bx:] = True
    border_vals = clean[border_mask]
    dark_border_fraction = float(np.mean(border_vals <= 0.22)) if border_vals.size > 0 else 0.0

    # Resolved bright disk detection (for Moon / Planetary candidates)
    disk_thresh = max(0.45, bg_median + 0.28)
    bright_mask = clean >= disk_thresh
    lbl, n_comp = ndimage.label(bright_mask, structure=np.ones((3, 3), dtype=int))
    largest_blob_frac = 0.0
    largest_blob_circularity = 0.0
    disk_count = 0

    if n_comp > 0:
        counts = np.bincount(lbl.ravel())[1:]
        total_px = float(h * w)
        min_disk_px = max(20, int(0.012 * total_px))
        slices = ndimage.find_objects(lbl)
        for idx, cnt in enumerate(counts, start=1):
            frac = float(cnt) / total_px
            if cnt >= min_disk_px and frac <= 0.70:
                disk_count += 1
                if frac > largest_blob_frac:
                    largest_blob_frac = frac
                    sl = slices[idx - 1]
                    if sl is not None:
                        bh = max(1, sl[0].stop - sl[0].start)
                        bw = max(1, sl[1].stop - sl[1].start)
                        fill_ratio = float(cnt) / float(bh * bw)
                        aspect = min(bh, bw) / float(max(bh, bw))
                        # Circle fill_ratio in bbox is pi/4 ~= 0.785
                        largest_blob_circularity = round(min(1.0, aspect * (fill_ratio / 0.7854)), 4)

    # Compact star-like peaks ONLY evaluated on genuinely dark-sky framing
    compact_point_count = 0
    diffuse_core_fraction = 0.0
    if dark_border_fraction >= 0.55 and bg_median <= 0.30:
        smooth = ndimage.gaussian_filter(clean, sigma=3.5, mode="mirror")
        hp = clean - smooth
        hp_med = float(np.median(hp))
        hp_mad = max(float(np.median(np.abs(hp - hp_med))) * 1.4826, 0.004)
        peak_mask = (hp - hp_med) > (5.5 * hp_mad)
        p_lbl, p_n = ndimage.label(peak_mask, structure=np.ones((3, 3), dtype=int))
        if p_n > 0:
            p_counts = np.bincount(p_lbl.ravel())[1:]
            compact_point_count = int(np.count_nonzero((p_counts >= 1) & (p_counts <= 32)))

        # Extended smooth nebula / galaxy core fraction above sky pedestal
        bg_base = float(np.percentile(smooth, 15))
        diffuse_core_fraction = round(float(np.mean((smooth - bg_base) > max(0.055, 4.0 * mad_noise))), 4)

    return {
        "thumbnail_analyzed": True,
        "thumbnail_source": source,
        "thumb_shape": [h, w],
        "bg_median": round(bg_median, 4),
        "mad_noise": round(mad_noise, 4),
        "p95_luma": round(p95, 4),
        "p99_luma": round(p99, 4),
        "dark_border_fraction": round(dark_border_fraction, 4),
        "bright_disk_area_frac": round(largest_blob_frac, 4),
        "bright_disk_circularity": round(largest_blob_circularity, 4),
        "bright_disk_count": int(disk_count),
        "compact_point_count": int(compact_point_count),
        "diffuse_core_fraction": diffuse_core_fraction,
    }


def extract_lightweight_visual_cues(
    path: Path,
    header_summary: dict[str, Any],
) -> dict[str, Any]:
    """Extract low-memory <=384px visual cues without allocating full-res pixel arrays."""
    pipeline_kind = header_summary.get("pipeline_kind")
    detected_format = header_summary.get("detected_format")

    try:
        if pipeline_kind == "scientific_fits":
            with fits.open(path, memmap=True) as hdul:
                raw = hdul[0].data
                if raw is None:
                    return {"thumbnail_analyzed": False, "reason": "No primary FITS pixel array."}
                plane = raw[0] if raw.ndim == 3 else raw
                step = max(1, int(max(plane.shape[0], plane.shape[1]) // MAX_THUMB_DIM))
                sub = np.asarray(plane[::step, ::step], dtype=np.float32)
                bitpix = int(header_summary.get("bitpix") or 0)
                if bitpix == 16 and np.nanmax(sub) > 2.0:
                    sub = sub / 65535.0
                elif bitpix == 8 and np.nanmax(sub) > 1.5:
                    sub = sub / 255.0
                # Stretch linear astronomical sub conservatively only for structural sky/disk cue check
                lo = float(np.nanpercentile(sub, 1))
                hi = float(np.nanpercentile(sub, 99.5))
                if hi > lo + 1e-6:
                    norm = np.clip((sub - lo) / (hi - lo), 0.0, 1.0)
                    # Mild asinh preserves faint nebula + dark sky pedestal cleanly
                    thumb = np.arcsinh(norm / 0.12) / np.arcsinh(1.0 / 0.12)
                else:
                    thumb = np.clip(sub, 0.0, 1.0)
                return _compute_cues_from_luma(thumb, source="fits_strided_thumbnail")

        if detected_format == "TIFF":
            # Use Pillow lazy reader first to downsample without decoding full-res RGB16 buffers
            try:
                with Image.open(path) as t_img:
                    transposed = ImageOps.exif_transpose(t_img)
                    if transposed.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                        transposed.thumbnail((MAX_THUMB_DIM, MAX_THUMB_DIM), Image.Resampling.BILINEAR)
                        sub = np.asarray(transposed, dtype=np.float32) / 65535.0
                    else:
                        gray = transposed.convert("L")
                        gray.thumbnail((MAX_THUMB_DIM, MAX_THUMB_DIM), Image.Resampling.BILINEAR)
                        sub = np.asarray(gray, dtype=np.float32) / 255.0
                    return _compute_cues_from_luma(sub, source="tiff_pil_thumbnail")
            except Exception:
                import tifffile

                with tifffile.TiffFile(path) as tif:
                    if len(tif.pages) == 0:
                        return {"thumbnail_analyzed": False, "reason": "Empty TIFF."}
                    page = tif.pages[0]
                    arr = page.asarray()
                    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[2] > 4:
                        arr = np.transpose(arr, (1, 2, 0))
                    h_t, w_t = arr.shape[0], arr.shape[1]
                    step = max(1, int(max(h_t, w_t) // MAX_THUMB_DIM))
                    sub = arr[::step, ::step]
                    if sub.ndim == 3:
                        sub = np.mean(sub[..., :3].astype(np.float32), axis=-1)
                    else:
                        sub = sub.astype(np.float32)
                    bps = int(page.bitspersample)
                    if bps >= 16 and float(np.max(sub)) > 1.0:
                        sub = sub / 65535.0
                    elif bps == 8 and float(np.max(sub)) > 1.0:
                        sub = sub / 255.0
                    return _compute_cues_from_luma(sub, source="tiff_strided_thumbnail")

        with Image.open(path) as img:
            if (img.format or "").upper() == "JPEG":
                img.draft("L", (MAX_THUMB_DIM, MAX_THUMB_DIM))
            transposed = ImageOps.exif_transpose(img)
            if transposed.mode in ("I;16", "I;16B", "I;16L", "I;16N"):
                transposed.thumbnail((MAX_THUMB_DIM, MAX_THUMB_DIM), Image.Resampling.BILINEAR)
                sub = np.asarray(transposed, dtype=np.float32) / 65535.0
            else:
                gray = transposed.convert("L")
                gray.thumbnail((MAX_THUMB_DIM, MAX_THUMB_DIM), Image.Resampling.BILINEAR)
                sub = np.asarray(gray, dtype=np.float32) / 255.0
            return _compute_cues_from_luma(sub, source="pil_thumbnail")
    except Exception as exc:
        return {"thumbnail_analyzed": False, "reason": f"Thumbnail cue fallback: {type(exc).__name__}"}
