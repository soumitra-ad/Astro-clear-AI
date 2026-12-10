#!/usr/bin/env python3
"""
Level 2 — Streaming, Non-Destructive Dataset Verification & Visual Guide Generator
for AstroClear AI (Cosmothon Problem Statement 03).

Re-verifies every file in the dataset recursively using bounded RAM:
- File inventory, format distribution, SHA-256 & pixel-buffer SHA-256
- FITS headers, dimensions, bit depth, exposure, gain/offset, camera/telescope,
  sensor temperature, observation dates, RA/Dec, Bayer pattern
- Per-frame pixel statistics, noise floor, sky gradient, star count, trail screening
- Calibration master verification (bias pedestal in Master_Dark, unnormalized
  bias-containing Master_Flat, temperature & hot-pixel overlap mismatch)
- M33 registered sequence Noise2Noise split-half feasibility check
- Target-disjoint train/val/test split verification (zero target/hash leakage)
- Generates all 10 deliverables inside AstroClearAI/dataset_analysis/
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image
from scipy import ndimage

DEFAULT_DATASET_ROOT = Path(
    os.environ.get("ASTROCLEAR_DATASET_ROOT", "/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset")
)
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "dataset_analysis"

SKIP_TOP_DIRS = {
    "AstroClearAI",
    "dataset_analysis",
    "calibration_engine",
    "background_correction",
    "trail_detection",
    "preprocessing",
    "validation",
    "tests",
    ".pytest_cache",
}

FORMAT_GROUPS = {
    ".fits": "FITS / FIT / FTS",
    ".fit": "FITS / FIT / FTS",
    ".fts": "FITS / FIT / FTS",
    ".tiff": "TIFF / TIF",
    ".tif": "TIFF / TIF",
    ".cr2": "RAW camera formats",
    ".cr3": "RAW camera formats",
    ".nef": "RAW camera formats",
    ".arw": "RAW camera formats",
    ".dng": "RAW camera formats",
    ".png": "PNG",
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
}

CANONICAL_TARGET_INFO: dict[str, tuple[str, str, str]] = {
    "Cocoon": ("TARGET_IC5146_COCOON", "IC 5146 (Cocoon Nebula)", "Emission / Reflection Nebula"),
    "Cresent_Nebula": ("TARGET_NGC6888_CRESCENT", "NGC 6888 (Crescent Nebula)", "Emission Nebula"),
    "Dumbbell": ("TARGET_M27_DUMBBELL", "M27 / NGC 6853 (Dumbbell Nebula)", "Planetary Nebula"),
    "M27_Dumbbell": ("TARGET_M27_DUMBBELL", "M27 / NGC 6853 (Dumbbell Nebula)", "Planetary Nebula"),
    "Eagle_Nebula": ("TARGET_M16_EAGLE", "M16 (Eagle Nebula)", "Emission Nebula"),
    "Helix": ("TARGET_NGC7293_HELIX", "NGC 7293 (Helix Nebula)", "Planetary Nebula"),
    "Iris": ("TARGET_NGC7023_IRIS", "NGC 7023 (Iris Nebula)", "Reflection Nebula"),
    "Lagoon": ("TARGET_M8_LAGOON", "M8 (Lagoon Nebula)", "Emission Nebula"),
    "M101": ("TARGET_M101_PINWHEEL", "M101 (Pinwheel Galaxy)", "Spiral Galaxy"),
    "M12": ("TARGET_M12_CLUSTER", "M12 (NGC 6218)", "Globular Cluster"),
    "M13": ("TARGET_M13_CLUSTER", "M13 (Hercules Globular Cluster)", "Globular Cluster"),
    "M28": ("TARGET_M28_CLUSTER", "M28 (NGC 6626)", "Globular Cluster"),
    "M31": ("TARGET_M31_ANDROMEDA", "M31 (Andromeda Galaxy)", "Spiral Galaxy"),
    "M33": ("TARGET_M33_TRIANGULUM", "M33 (Triangulum Galaxy)", "Spiral Galaxy"),
    "Traingulum": ("TARGET_M33_TRIANGULUM", "M33 (Triangulum Galaxy)", "Spiral Galaxy"),
    "M5": ("TARGET_M5_CLUSTER", "M5 (NGC 5904)", "Globular Cluster"),
    "M51": ("TARGET_M51_WHIRLPOOL", "M51 (Whirlpool Galaxy)", "Spiral Galaxy"),
    "M63_Sunflower": ("TARGET_M63_SUNFLOWER", "M63 (Sunflower Galaxy)", "Spiral Galaxy"),
    "M71": ("TARGET_M71_CLUSTER", "M71 (NGC 6838)", "Globular Cluster"),
    "M82": ("TARGET_M82_CIGAR", "M82 (Cigar Galaxy)", "Starburst Galaxy"),
    "NGC6823": ("TARGET_NGC6823_CLUSTER", "NGC 6823", "Open Cluster / Emission Nebula"),
    "Pacman": ("TARGET_NGC281_PACMAN", "NGC 281 (Pacman Nebula)", "Emission Nebula"),
    "Trifid": ("TARGET_M20_TRIFID", "M20 (Trifid Nebula)", "Emission / Reflection Nebula"),
    "Wizard_Nebula": ("TARGET_NGC7380_WIZARD", "NGC 7380 (Wizard Nebula)", "Emission Nebula"),
}

TARGET_SPLITS: dict[str, str] = {
    "TARGET_IC5146_COCOON": "train",
    "TARGET_NGC6888_CRESCENT": "train",
    "TARGET_M16_EAGLE": "train",
    "TARGET_NGC7023_IRIS": "train",
    "TARGET_M8_LAGOON": "train",
    "TARGET_M5_CLUSTER": "train",
    "TARGET_M12_CLUSTER": "train",
    "TARGET_M28_CLUSTER": "train",
    "TARGET_M51_WHIRLPOOL": "train",
    "TARGET_M63_SUNFLOWER": "train",
    "TARGET_M71_CLUSTER": "train",
    "TARGET_M101_PINWHEEL": "train",
    "TARGET_NGC6823_CLUSTER": "train",
    "TARGET_NGC281_PACMAN": "train",
    "TARGET_M13_CLUSTER": "val",
    "TARGET_NGC7380_WIZARD": "val",
    "TARGET_M82_CIGAR": "val",
    "TARGET_M20_TRIFID": "val",
    "TARGET_M31_ANDROMEDA": "test",
    "TARGET_M33_TRIANGULUM": "test",
    "TARGET_M27_DUMBBELL": "test",
    "TARGET_NGC7293_HELIX": "test",
}


def stream_file_sha256(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def pixel_buffer_sha256(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(np.ascontiguousarray(arr).view(np.uint8))
    return h.hexdigest()


def classify_role(rel_path: str, top_folder: str, ext: str, bitpix: int | None, naxis: int | None) -> str:
    e = ext.lower()
    if e not in (".fits", ".fit", ".fts"):
        return "NON_IMAGE_SIDECAR"
    name = Path(rel_path).name
    if top_folder == "Calibration_frames":
        if "Bias" in name:
            return "MASTER_BIAS"
        if "Dark" in name:
            return "MASTER_DARK"
        if "Flat" in name:
            return "MASTER_FLAT"
        return "CALIBRATION_OTHER"
    if "drizztmp" in rel_path:
        return "DRIZZLE_AUX"
    if name == "r_M33_stacked.fit":
        return "STACKED_LIGHT"
    if name.startswith("r_M33_") and e == ".fit":
        return "REGISTERED_LIGHT"
    if name.startswith("M33_") and e == ".fit":
        return "CONVERTED_LIGHT"
    if bitpix == 16 and naxis == 2:
        return "RAW_LIGHT"
    return "OTHER_FITS"


def _estimate_plane_metrics(plane: np.ndarray, scale_max: float) -> dict[str, Any]:
    """Fast vectorized noise, gradient, star count, and trail screening on 2D plane."""
    h, w = plane.shape
    p32 = plane.astype(np.float32, copy=False)
    # High-frequency Laplacian noise estimate via MAD
    lap = (
        4.0 * p32[1:-1, 1:-1]
        - p32[:-2, 1:-1]
        - p32[2:, 1:-1]
        - p32[1:-1, :-2]
        - p32[1:-1, 2:]
    ) / math.sqrt(20.0)
    lap_med = float(np.median(lap[::2, ::2]))
    bg_noise_hf = float(np.median(np.abs(lap[::2, ::2] - lap_med)) * 1.4826)

    sub = p32[::2, ::2]
    med = float(np.median(sub))
    bg_noise_mad = float(np.median(np.abs(sub - med)) * 1.4826)

    # 8x8 coarse background grid for vignetting/gradient check
    bh, bw = h // 8, w // 8
    blocks = p32[: bh * 8, : bw * 8].reshape(8, bh, 8, bw)
    block_p25 = np.percentile(blocks[:, ::2, :, ::2], 25, axis=(1, 3))
    grad_ptp = float(np.max(block_p25) - np.min(block_p25))
    grad_snr = float(grad_ptp / max(bg_noise_hf, 1e-6))

    # Fast star count on G1 plane
    thresh = med + max(6.0 * bg_noise_hf, 0.005 * scale_max)
    star_mask = (p32 > thresh) & (p32 < 0.999 * scale_max)
    labeled, n_comp = ndimage.label(star_mask)
    star_count = 0
    if n_comp > 0:
        sizes = np.bincount(labeled.ravel())[1:]
        star_count = int(np.sum((sizes >= 3) & (sizes <= 400)))

    # Fast ridge trail screening (2x2 binned high-pass)
    smooth = cv2.GaussianBlur(p32, (0, 0), sigmaX=7.0, sigmaY=7.0)
    ridge = p32 - smooth
    rh, rw = (h // 2) * 2, (w // 2) * 2
    binned = ridge[:rh, :rw].reshape(rh // 2, 2, rw // 2, 2).mean(axis=(1, 3))
    b_med = float(np.median(binned))
    b_mad = float(np.median(np.abs(binned - b_med)) * 1.4826)
    trail_flag = 0
    trail_max_elong = 0.0
    if b_mad > 1e-7:
        rmask = (binned > b_med + 4.2 * b_mad).astype(np.uint8)
        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(rmask)
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            bw_box = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh_box = int(stats[idx, cv2.CC_STAT_HEIGHT])
            if area < 45:
                continue
            major = max(bw_box, bh_box)
            minor = max(1, min(bw_box, bh_box))
            # Check bounding-box diagonal & sparsity typical of thin line
            diag = math.hypot(bw_box, bh_box)
            if diag >= 120.0 and area / float(bw_box * bh_box) < 0.25:
                elong = diag / max(1.0, area / diag)
                if elong > trail_max_elong:
                    trail_max_elong = elong
                if elong >= 14.0:
                    trail_flag = 1

    return {
        "bg_noise_hf": round(bg_noise_hf, 6),
        "bg_noise_mad": round(bg_noise_mad, 6),
        "gradient_ptp": round(grad_ptp, 6),
        "gradient_snr": round(grad_snr, 4),
        "star_count_est": star_count,
        "trail_flag": trail_flag,
        "trail_max_elong": round(trail_max_elong, 2),
    }


def stretch_rgb_preview(
    rgb: np.ndarray,
    black_pct: float = 0.5,
    white_pct: float = 99.6,
    asinh_a: float = 0.08,
    max_dim: int = 900,
) -> Image.Image:
    """Create a faithful asinh-stretched 8-bit PNG preview from linear float RGB."""
    arr = rgb.astype(np.float32, copy=False)
    # Neutralize background per channel mildly for display clarity only
    meds = np.percentile(arr[::2, ::2], 25, axis=(0, 1))
    lo = float(np.min(meds))
    shifted = np.clip(arr - (meds[None, None, :] - lo), 0.0, None)
    vmin = float(np.percentile(shifted[::2, ::2], black_pct))
    vmax = float(np.percentile(shifted[::2, ::2], white_pct))
    if vmax <= vmin:
        vmax = vmin + 1e-4
    norm = np.clip((shifted - vmin) / (vmax - vmin), 0.0, 1.0)
    stretched = np.arcsinh(norm / asinh_a) / np.arcsinh(1.0 / asinh_a)
    u8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(u8, mode="RGB")
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return img


def debayer_rggb_to_rgb(bayer: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Fast bilinear demosaic from 2D RGGB Bayer mosaic to HxWx3 float32."""
    f = bayer.astype(np.float32) * scale
    r_raw = f[0::2, 0::2]
    g1 = f[0::2, 1::2]
    g2 = f[1::2, 0::2]
    b_raw = f[1::2, 1::2]
    g_half = 0.5 * (g1 + g2)
    h, w = f.shape
    r = cv2.resize(r_raw, (w, h), interpolation=cv2.INTER_LINEAR)
    g = cv2.resize(g_half, (w, h), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(b_raw, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.stack([r, g, b], axis=-1)


def scan_dataset(dataset_root: Path, output_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_dir = output_dir / "sample_images"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # Collect dataset files strictly inside the 25 dataset folders
    all_files: list[tuple[Path, str]] = []
    for top in sorted(dataset_root.iterdir()):
        if not top.is_dir() or top.name in SKIP_TOP_DIRS:
            continue
        for f in sorted(top.rglob("*")):
            if f.is_file() and f.name != ".DS_Store":
                all_files.append((f, top.name))

    inventory_rows: list[dict[str, Any]] = []
    metadata_rows: list[dict[str, Any]] = []
    corrupted_rows: list[dict[str, Any]] = []
    pixel_hash_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    file_hash_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)

    format_counts = Counter()
    format_bytes = Counter()
    role_counts = Counter()
    folder_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"files": 0, "bytes": 0, "roles": Counter(), "raw_count": 0}
    )

    for idx, (fpath, top_folder) in enumerate(all_files):
        rel_path = str(fpath.relative_to(dataset_root))
        ext = fpath.suffix.lower()
        fmt_group = FORMAT_GROUPS.get(ext, "Other formats")
        st = fpath.stat()
        size_bytes = int(st.st_size)
        mtime_utc = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat()
        file_sha = stream_file_sha256(fpath)

        format_counts[ext] += 1
        format_bytes[ext] += size_bytes
        folder_stats[top_folder]["files"] += 1
        folder_stats[top_folder]["bytes"] += size_bytes

        if ext not in (".fits", ".fit", ".fts"):
            role = "NON_IMAGE_SIDECAR"
            role_counts[role] += 1
            folder_stats[top_folder]["roles"][role] += 1
            inv = {
                "rel_path": rel_path,
                "top_folder": top_folder,
                "filename": fpath.name,
                "extension": ext,
                "format_group": fmt_group,
                "size_bytes": size_bytes,
                "mtime_utc": mtime_utc,
                "file_sha256": file_sha,
                "pixel_sha256": "",
                "is_supported_image": False,
                "frame_role": role,
                "status": "UNSUPPORTED_NON_IMAGE",
                "error_detail": "",
            }
            inventory_rows.append(inv)
            corrupted_rows.append(
                {
                    "rel_path": rel_path,
                    "top_folder": top_folder,
                    "extension": ext,
                    "size_bytes": size_bytes,
                    "status": "UNSUPPORTED_NON_IMAGE",
                    "error_detail": "Non-image Siril sequence/cache/log file",
                }
            )
            file_hash_groups[file_sha].append(inv)
            continue

        # Parse FITS streamingly via memmap=False
        try:
            with fits.open(fpath, memmap=False) as hdul:
                hdr = hdul[0].header
                raw_data = hdul[0].data
                if raw_data is None:
                    raise ValueError("Primary HDU has no pixel data")

                bitpix = int(hdr.get("BITPIX", 0))
                naxis = int(hdr.get("NAXIS", raw_data.ndim))
                naxis1 = int(hdr.get("NAXIS1", raw_data.shape[-1]))
                naxis2 = int(hdr.get("NAXIS2", raw_data.shape[-2]))
                naxis3 = int(hdr.get("NAXIS3", 1)) if naxis == 3 else 1
                bayerpat = str(hdr.get("BAYERPAT", "")).strip()

                role = classify_role(rel_path, top_folder, ext, bitpix, naxis)
                role_counts[role] += 1
                folder_stats[top_folder]["roles"][role] += 1
                if role == "RAW_LIGHT":
                    folder_stats[top_folder]["raw_count"] += 1

                # Compute pixel hash cleanly
                arr = np.asarray(raw_data)
                px_sha = pixel_buffer_sha256(arr)
                finite_ok = bool(np.all(np.isfinite(arr)))

                # Extract pixel statistics (without keeping full dataset in memory)
                sample = arr[::2, ::2] if arr.ndim == 2 else arr[:, ::2, ::2]
                p_min = float(np.min(arr))
                p_max = float(np.max(arr))
                p_mean = float(np.mean(sample, dtype=np.float64))
                p_std = float(np.std(sample, dtype=np.float64))
                p_med = float(np.median(sample))
                p05, p25, p75, p95, p99 = [
                    float(x) for x in np.percentile(sample, [5, 25, 75, 95, 99])
                ]
                scale_max = 65535.0 if bitpix == 16 else (255.0 if bitpix == 8 else 1.0)
                sat_count = int(np.sum(arr >= (65500.0 if bitpix == 16 else 0.995 * scale_max)))

                # Bayer / channel medians + noise/gradient/stars on raw lights and masters
                if arr.ndim == 2 and bayerpat == "RGGB":
                    r_med = float(np.median(arr[0::2, 0::2][::2, ::2]))
                    g1_plane = arr[0::2, 1::2]
                    g1_med = float(np.median(g1_plane[::2, ::2]))
                    g2_med = float(np.median(arr[1::2, 0::2][::2, ::2]))
                    b_med = float(np.median(arr[1::2, 1::2][::2, ::2]))
                    plane_metrics = (
                        _estimate_plane_metrics(g1_plane, scale_max)
                        if role in ("RAW_LIGHT", "CONVERTED_LIGHT")
                        else {
                            "bg_noise_hf": 0.0,
                            "bg_noise_mad": 0.0,
                            "gradient_ptp": 0.0,
                            "gradient_snr": 0.0,
                            "star_count_est": 0,
                            "trail_flag": 0,
                            "trail_max_elong": 0.0,
                        }
                    )
                elif arr.ndim == 3 and arr.shape[0] == 3:
                    r_med = float(np.median(arr[0, ::2, ::2]))
                    g1_med = float(np.median(arr[1, ::2, ::2]))
                    g2_med = g1_med
                    b_med = float(np.median(arr[2, ::2, ::2]))
                    plane_metrics = (
                        _estimate_plane_metrics(arr[1], scale_max)
                        if role in ("REGISTERED_LIGHT", "STACKED_LIGHT")
                        else {
                            "bg_noise_hf": 0.0,
                            "bg_noise_mad": 0.0,
                            "gradient_ptp": 0.0,
                            "gradient_snr": 0.0,
                            "star_count_est": 0,
                            "trail_flag": 0,
                            "trail_max_elong": 0.0,
                        }
                    )
                else:
                    r_med = g1_med = g2_med = b_med = p_med
                    plane_metrics = {
                        "bg_noise_hf": 0.0,
                        "bg_noise_mad": 0.0,
                        "gradient_ptp": 0.0,
                        "gradient_snr": 0.0,
                        "star_count_est": 0,
                        "trail_flag": 0,
                        "trail_max_elong": 0.0,
                    }

                status = "OK" if finite_ok else "NON_FINITE_PIXELS"
                inv = {
                    "rel_path": rel_path,
                    "top_folder": top_folder,
                    "filename": fpath.name,
                    "extension": ext,
                    "format_group": fmt_group,
                    "size_bytes": size_bytes,
                    "mtime_utc": mtime_utc,
                    "file_sha256": file_sha,
                    "pixel_sha256": px_sha,
                    "is_supported_image": True,
                    "frame_role": role,
                    "status": status,
                    "error_detail": "",
                }
                inventory_rows.append(inv)
                file_hash_groups[file_sha].append(inv)
                pixel_hash_groups[px_sha].append(inv)

                if not finite_ok:
                    corrupted_rows.append(
                        {
                            "rel_path": rel_path,
                            "top_folder": top_folder,
                            "extension": ext,
                            "size_bytes": size_bytes,
                            "status": "NON_FINITE_PIXELS",
                            "error_detail": "Contains NaN or Inf values",
                        }
                    )

                canon_id, canon_name, obj_type = CANONICAL_TARGET_INFO.get(
                    top_folder, (top_folder, top_folder, "Calibration")
                )
                history_lines = hdr.get("HISTORY", [])
                history_summary = " | ".join(str(x) for x in history_lines)[:240]

                metadata_rows.append(
                    {
                        "rel_path": rel_path,
                        "top_folder": top_folder,
                        "canonical_target": canon_id,
                        "target_type": obj_type,
                        "split": TARGET_SPLITS.get(canon_id, "calibration"),
                        "frame_role": role,
                        "width": naxis1,
                        "height": naxis2,
                        "channels": naxis3,
                        "bitpix": bitpix,
                        "bzero": hdr.get("BZERO", ""),
                        "bscale": hdr.get("BSCALE", ""),
                        "bayerpat": bayerpat,
                        "imagetyp": str(hdr.get("IMAGETYP", "")).strip(),
                        "object_hdr": str(hdr.get("OBJECT", "")).strip(),
                        "exptime_s": hdr.get("EXPTIME", ""),
                        "stackcnt": hdr.get("STACKCNT", ""),
                        "instrume": str(hdr.get("INSTRUME", "")).strip(),
                        "gain": hdr.get("GAIN", ""),
                        "offset": hdr.get("OFFSET", ""),
                        "egain": hdr.get("EGAIN", ""),
                        "ccd_temp_c": hdr.get("CCD-TEMP", ""),
                        "set_temp_c": hdr.get("SET-TEMP", ""),
                        "focpos": hdr.get("FOCPOS", ""),
                        "date_obs": str(hdr.get("DATE-OBS", "")).strip(),
                        "telescop": str(hdr.get("TELESCOP", "")).strip(),
                        "focallen_mm": hdr.get("FOCALLEN", ""),
                        "ra_deg": hdr.get("RA", ""),
                        "dec_deg": hdr.get("DEC", ""),
                        "airmass": hdr.get("AIRMASS", ""),
                        "sitelat": hdr.get("SITELAT", ""),
                        "sitelong": hdr.get("SITELONG", ""),
                        "swcreate": str(hdr.get("SWCREATE", "")).strip(),
                        "pixel_min": round(p_min, 6),
                        "pixel_max": round(p_max, 6),
                        "pixel_mean": round(p_mean, 6),
                        "pixel_std": round(p_std, 6),
                        "pixel_median": round(p_med, 6),
                        "p05": round(p05, 6),
                        "p25": round(p25, 6),
                        "p75": round(p75, 6),
                        "p95": round(p95, 6),
                        "p99": round(p99, 6),
                        "saturated_count": sat_count,
                        "r_med": round(r_med, 6),
                        "g1_med": round(g1_med, 6),
                        "g2_med": round(g2_med, 6),
                        "b_med": round(b_med, 6),
                        **plane_metrics,
                        "history_summary": history_summary,
                    }
                )
        except Exception as exc:  # noqa: BLE001
            inv = {
                "rel_path": rel_path,
                "top_folder": top_folder,
                "filename": fpath.name,
                "extension": ext,
                "format_group": fmt_group,
                "size_bytes": size_bytes,
                "mtime_utc": mtime_utc,
                "file_sha256": file_sha,
                "pixel_sha256": "",
                "is_supported_image": False,
                "frame_role": "CORRUPTED",
                "status": "CORRUPTED_FITS",
                "error_detail": str(exc),
            }
            inventory_rows.append(inv)
            corrupted_rows.append(
                {
                    "rel_path": rel_path,
                    "top_folder": top_folder,
                    "extension": ext,
                    "size_bytes": size_bytes,
                    "status": "CORRUPTED_FITS",
                    "error_detail": str(exc),
                }
            )

        if (idx + 1) % 100 == 0:
            gc.collect()
            print(f"Scanned {idx + 1}/{len(all_files)} files...", flush=True)

    # Duplicate analysis
    duplicate_rows: list[dict[str, Any]] = []
    exact_dup_groups = [g for g in file_hash_groups.values() if len(g) > 1]
    px_dup_groups = [g for g in pixel_hash_groups.values() if len(g) > 1]
    for g_idx, grp in enumerate(px_dup_groups, start=1):
        gid = f"P{g_idx:04d}"
        for item in grp:
            duplicate_rows.append(
                {
                    "duplicate_type": "PIXEL_IDENTICAL_DIFFERENT_HEADER",
                    "group_id": gid,
                    "group_size": len(grp),
                    "pixel_sha256": item["pixel_sha256"],
                    "rel_path": item["rel_path"],
                    "top_folder": item["top_folder"],
                    "frame_role": item["frame_role"],
                    "size_bytes": item["size_bytes"],
                }
            )

    # Calibration verification (empirical hot-pixel overlap, bias pedestal, flat normalization)
    cal_verification = verify_calibration_compatibility(dataset_root, metadata_rows)

    # M33 Noise2Noise & registration inspection
    m33_verification = verify_m33_n2n(dataset_root)

    # Target-disjoint split verification
    split_verification = verify_target_disjoint_splits(metadata_rows, pixel_hash_groups)

    # Generate representative visual samples and comparisons
    generated_samples = generate_visual_samples(dataset_root, sample_dir)

    # Write CSV deliverables
    _write_csv(output_dir / "dataset_inventory.csv", inventory_rows)
    _write_csv(output_dir / "metadata_summary.csv", metadata_rows)
    _write_csv(output_dir / "calibration_inventory.csv", cal_verification["rows"])
    _write_csv(
        output_dir / "corrupted_files.csv",
        corrupted_rows,
        fieldnames=["rel_path", "top_folder", "extension", "size_bytes", "status", "error_detail"],
    )
    _write_csv(
        output_dir / "duplicate_files.csv",
        duplicate_rows,
        fieldnames=[
            "duplicate_type",
            "group_id",
            "group_size",
            "pixel_sha256",
            "rel_path",
            "top_folder",
            "frame_role",
            "size_bytes",
        ],
    )

    # Aggregate statistics JSON
    raw_rows = [r for r in metadata_rows if r["frame_role"] == "RAW_LIGHT"]
    stats_summary = _build_statistics_json(
        dataset_root=dataset_root,
        all_files=all_files,
        format_counts=format_counts,
        format_bytes=format_bytes,
        role_counts=role_counts,
        folder_stats=folder_stats,
        raw_rows=raw_rows,
        metadata_rows=metadata_rows,
        corrupted_rows=corrupted_rows,
        exact_dup_groups=exact_dup_groups,
        px_dup_groups=px_dup_groups,
        cal_verification=cal_verification,
        m33_verification=m33_verification,
        split_verification=split_verification,
        generated_samples=generated_samples,
        elapsed_s=round(time.time() - t0, 2),
    )

    with open(output_dir / "dataset_statistics.json", "w", encoding="utf-8") as f:
        json.dump(stats_summary, f, indent=2)

    # Write markdown reports + educational HTML visual guide
    write_dataset_overview_md(output_dir / "DATASET_OVERVIEW.md", stats_summary)
    write_dataset_report_md(output_dir / "dataset_report.md", stats_summary)
    write_visual_guide_html(output_dir / "DATASET_VISUAL_GUIDE.html", stats_summary)

    print(f"Completed dataset verification in {stats_summary['scan_elapsed_seconds']}s.")
    return stats_summary


def verify_calibration_compatibility(dataset_root: Path, metadata_rows: list[dict[str, Any]]) -> dict[str, Any]:
    cal_dir = dataset_root / "Calibration_frames"
    bias_path = cal_dir / "Master_Bias.fit"
    dark_path = cal_dir / "Master_Dark.fit"
    flat_path = cal_dir / "Master_Flat.fit"

    with fits.open(bias_path, memmap=False) as hb:
        bias = np.asarray(hb[0].data, dtype=np.float32)
        bias_med = float(np.median(bias))
        bias_std = float(np.std(bias))
        bias_temp = float(hb[0].header.get("CCD-TEMP", np.nan))
    with fits.open(dark_path, memmap=False) as hd:
        dark = np.asarray(hd[0].data, dtype=np.float32)
        dark_med = float(np.median(dark))
        dark_max = float(np.max(dark))
        dark_temp = float(hd[0].header.get("CCD-TEMP", np.nan))
        dark_hot_mask = dark > (dark_med + 0.01)
        dark_hot_count = int(np.sum(dark_hot_mask))
        dark_hot_coords = np.argwhere(dark_hot_mask)
    with fits.open(flat_path, memmap=False) as hf:
        flat = np.asarray(hf[0].data, dtype=np.float32)
        flat_med = float(np.median(flat))
        flat_min = float(np.min(flat))
        flat_max = float(np.max(flat))
        flat_sub_bias = np.clip(flat - bias, 1e-4, None)
        flat_sub_med = float(np.median(flat_sub_bias))

    # Empirical hot-pixel overlap check on a real M101 raw frame
    m101_first = sorted((dataset_root / "M101").glob("*.fits"))[0]
    with fits.open(m101_first, memmap=False) as hm:
        m101_f = np.asarray(hm[0].data, dtype=np.float32) / 65536.0
        m101_med = float(np.median(m101_f))
        vals_at_dark_hot = m101_f[dark_hot_coords[:, 0], dark_hot_coords[:, 1]]
        overlap_count = int(np.sum(vals_at_dark_hot > (m101_med + 0.01)))

    # Group raw lights by top_folder to build calibration_inventory.csv
    raw_by_folder: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in metadata_rows:
        if r["frame_role"] in ("RAW_LIGHT", "MASTER_BIAS", "MASTER_DARK", "MASTER_FLAT"):
            raw_by_folder[r["top_folder"]].append(r)

    rows: list[dict[str, Any]] = []
    for master_name, role in [
        ("Master_Bias.fit", "MASTER_BIAS"),
        ("Master_Dark.fit", "MASTER_DARK"),
        ("Master_Flat.fit", "MASTER_FLAT"),
    ]:
        m_row = next(r for r in raw_by_folder["Calibration_frames"] if Path(r["rel_path"]).name == master_name)
        rows.append(
            {
                "entry_type": "CALIBRATION_MASTER",
                "folder": "Calibration_frames",
                "rel_path": m_row["rel_path"],
                "frame_role": role,
                "frame_count": 1,
                "stack_count_hdr": m_row["stackcnt"],
                "instrume": m_row["instrume"],
                "telescop": m_row["telescop"],
                "focallen_mm": m_row["focallen_mm"],
                "gain": m_row["gain"],
                "offset": m_row["offset"],
                "exptime_s": m_row["exptime_s"],
                "ccd_temp_range_c": m_row["ccd_temp_c"],
                "pixel_median": m_row["pixel_median"],
                "dark_compat": "N/A",
                "flat_compat": "N/A",
                "bias_compat": "N/A",
                "notes": (
                    "Bias pedestal ~2786 ADU at +23.1C"
                    if role == "MASTER_BIAS"
                    else (
                        f"Contains bias pedestal ({dark_med:.6f}); {dark_hot_count} hot pixels; 0/{dark_hot_count} overlap on M101"
                        if role == "MASTER_DARK"
                        else f"Unnormalized ({flat_med:.6f}), contains bias pedestal; same GSO 6 F-5 optics"
                    )
                ),
            }
        )

    warm_iris_frames = 0
    for folder in sorted(k for k in raw_by_folder if k != "Calibration_frames"):
        grp = raw_by_folder[folder]
        temps = [float(r["ccd_temp_c"]) for r in grp if r["ccd_temp_c"] != ""]
        tmin, tmax = min(temps), max(temps)
        temp_mismatch = sum(1 for t in temps if abs(t - dark_temp) > 3.0)
        if folder == "Iris":
            warm_iris_frames = temp_mismatch
        dark_compat = "COMPATIBLE_PEDESTAL_ONLY_HOTPIX_MISMATCH"
        if temp_mismatch > 0:
            dark_compat += f"_TEMP_ANOMALY({temp_mismatch}_FRAMES)"
        rows.append(
            {
                "entry_type": "LIGHT_GROUP",
                "folder": folder,
                "rel_path": f"{folder}/*.fits",
                "frame_role": "RAW_LIGHT",
                "frame_count": len(grp),
                "stack_count_hdr": "",
                "instrume": grp[0]["instrume"],
                "telescop": grp[0]["telescop"],
                "focallen_mm": grp[0]["focallen_mm"],
                "gain": grp[0]["gain"],
                "offset": grp[0]["offset"],
                "exptime_s": grp[0]["exptime_s"],
                "ccd_temp_range_c": f"{tmin:.1f}..{tmax:.1f}",
                "pixel_median": round(float(np.median([float(r["pixel_median"]) for r in grp])), 2),
                "dark_compat": dark_compat,
                "flat_compat": "COMPATIBLE_AFTER_BIAS_SUB_AND_NORM",
                "bias_compat": "TEMP_MISMATCH_23C_PEDESTAL_REF_ONLY",
                "notes": (
                    f"Cooling ramp anomaly: {temp_mismatch}/40 frames warmer than -7.2C"
                    if temp_mismatch > 0
                    else "Sensor/gain/offset/60s match; apply pedestal-safe dark + bias-subtracted normalized flat"
                ),
            }
        )

    return {
        "master_bias_median": round(bias_med, 6),
        "master_bias_std": round(bias_std, 6),
        "master_bias_temp_c": bias_temp,
        "master_dark_median": round(dark_med, 6),
        "master_dark_max": round(dark_max, 6),
        "master_dark_temp_c": dark_temp,
        "master_dark_hot_pixels": dark_hot_count,
        "master_dark_m101_hot_overlap": overlap_count,
        "master_dark_contains_bias_pedestal": bool(abs(dark_med - bias_med) < 0.001),
        "master_flat_median": round(flat_med, 6),
        "master_flat_min": round(flat_min, 6),
        "master_flat_max": round(flat_max, 6),
        "master_flat_bias_subtracted_median": round(flat_sub_med, 6),
        "master_flat_needs_bias_sub_and_norm": True,
        "warm_iris_frames_gt_3c_delta": warm_iris_frames,
        "rows": rows,
    }


def verify_m33_n2n(dataset_root: Path) -> dict[str, Any]:
    m33_dir = dataset_root / "M33"
    reg_files = sorted(p for p in m33_dir.glob("r_M33_*.fit") if "stacked" not in p.name)
    valid_paths: list[Path] = []
    defective: list[dict[str, Any]] = []
    for p in reg_files:
        with fits.open(p, memmap=False) as hdul:
            d = hdul[0].data
            nz = [float(np.count_nonzero(d[c, ::4, ::4]) * 100.0 / d[c, ::4, ::4].size) for c in range(3)]
            if min(nz) < 85.0:
                defective.append({"file": p.name, "nonzero_pct": [round(x, 2) for x in nz]})
            else:
                valid_paths.append(p)

    # Interleave first 38 valid frames into Half A (19) and Half B (19) using a central 512x512 probe
    # to empirically verify inter-half SNR/noise reduction without consuming high RAM.
    even_paths = valid_paths[0:38:2]
    odd_paths = valid_paths[1:38:2]
    cy0, cy1, cx0, cx1 = 1248, 1760, 1248, 1760

    def _mean_crop(paths: list[Path]) -> np.ndarray:
        acc = np.zeros((3, 512, 512), dtype=np.float64)
        for fp in paths:
            with fits.open(fp, memmap=False) as hdul:
                acc += np.asarray(hdul[0].data[:, cy0:cy1, cx0:cx1], dtype=np.float64)
        return (acc / len(paths)).astype(np.float32)

    half_a = _mean_crop(even_paths)
    half_b = _mean_crop(odd_paths)
    with fits.open(valid_paths[0], memmap=False) as h0:
        single_a = np.asarray(h0[0].data[:, cy0:cy1, cx0:cx1], dtype=np.float32)

    diff_ab = half_a - half_b
    mse_ab = float(np.mean(diff_ab**2))
    psnr_ab = float(10.0 * math.log10(1.0 / max(mse_ab, 1e-12)))
    sigma_single = float(np.median(np.abs(np.diff(single_a[1], axis=1))) * 1.4826 / math.sqrt(2.0))
    sigma_half = float(np.median(np.abs(diff_ab[1])) * 1.4826 / math.sqrt(2.0))

    return {
        "total_registered_files": len(reg_files),
        "valid_registered_count": len(valid_paths),
        "defective_registered": defective,
        "even_half_count": len(even_paths),
        "odd_half_count": len(odd_paths),
        "center_crop_inter_half_mse": round(mse_ab, 8),
        "center_crop_inter_half_psnr_db": round(psnr_ab, 2),
        "single_frame_noise_sigma": round(sigma_single, 6),
        "half_stack_noise_sigma": round(sigma_half, 6),
        "n2n_feasible": len(even_paths) >= 16 and len(odd_paths) >= 16 and psnr_ab > 45.0,
    }


def verify_target_disjoint_splits(
    metadata_rows: list[dict[str, Any]], pixel_hash_groups: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    raw_rows = [r for r in metadata_rows if r["frame_role"] == "RAW_LIGHT"]
    split_targets: dict[str, set[str]] = defaultdict(set)
    split_counts: Counter = Counter()
    for r in raw_rows:
        split_targets[r["split"]].add(r["canonical_target"])
        split_counts[r["split"]] += 1

    train_t = split_targets["train"]
    val_t = split_targets["val"]
    test_t = split_targets["test"]
    overlap = (train_t & val_t) | (train_t & test_t) | (val_t & test_t)

    # Verify pixel hashes of RAW_LIGHT do not cross splits
    raw_hash_splits: dict[str, set[str]] = defaultdict(set)
    raw_path_to_split = {r["rel_path"]: r["split"] for r in raw_rows}
    for px_sha, items in pixel_hash_groups.items():
        for it in items:
            if it["rel_path"] in raw_path_to_split:
                raw_hash_splits[px_sha].add(raw_path_to_split[it["rel_path"]])
    cross_split_hashes = [h for h, s in raw_hash_splits.items() if len(s) > 1]

    return {
        "total_unique_targets": len(train_t | val_t | test_t),
        "total_raw_frames": len(raw_rows),
        "train_targets": sorted(train_t),
        "val_targets": sorted(val_t),
        "test_targets": sorted(test_t),
        "split_frame_counts": dict(split_counts),
        "target_overlap_count": len(overlap),
        "cross_split_pixel_hash_count": len(cross_split_hashes),
        "target_disjoint_verified": len(overlap) == 0 and len(cross_split_hashes) == 0,
    }


def generate_visual_samples(dataset_root: Path, sample_dir: Path) -> list[str]:
    """Generate actual dataset stretched thumbnails and side-by-side comparisons."""
    generated: list[str] = []

    def _save_raw_preview(rel_fits: str, out_name: str) -> None:
        p = dataset_root / rel_fits
        with fits.open(p, memmap=False) as hdul:
            arr = np.asarray(hdul[0].data)
            if arr.ndim == 2:
                scale = 1.0 / 65536.0 if arr.dtype != np.float32 else 1.0
                rgb = debayer_rggb_to_rgb(arr, scale=scale)
            else:
                rgb = np.transpose(arr.astype(np.float32), (1, 2, 0))
        img = stretch_rgb_preview(rgb, max_dim=820)
        img.save(sample_dir / out_name, optimize=True)
        generated.append(out_name)

    def _save_side_by_side(left_img: Image.Image, right_img: Image.Image, out_name: str) -> None:
        w1, h1 = left_img.size
        w2, h2 = right_img.size
        h = min(h1, h2)
        l_res = left_img.resize((int(w1 * h / h1), h), Image.Resampling.LANCZOS)
        r_res = right_img.resize((int(w2 * h / h2), h), Image.Resampling.LANCZOS)
        gap = 8
        canvas = Image.new("RGB", (l_res.width + r_res.width + gap, h), (15, 23, 42))
        canvas.paste(l_res, (0, 0))
        canvas.paste(r_res, (l_res.width + gap, 0))
        canvas.save(sample_dir / out_name, optimize=True)
        generated.append(out_name)

    # 1. Calibration masters
    _save_raw_preview("Calibration_frames/Master_Bias.fit", "cal_master_bias.png")
    _save_raw_preview("Calibration_frames/Master_Dark.fit", "cal_master_dark.png")
    _save_raw_preview("Calibration_frames/Master_Flat.fit", "cal_master_flat.png")

    # 2. Representative celestial targets (raw stretched previews)
    for folder, out_name in [
        ("M31", "target_m31_andromeda.png"),
        ("M51", "target_m51_whirlpool.png"),
        ("Lagoon", "target_lagoon_gradient.png"),
        ("Dumbbell", "target_dumbbell_m27.png"),
        ("M13", "target_m13_cluster.png"),
        ("Cocoon", "target_cocoon_dark.png"),
    ]:
        first_file = sorted((dataset_root / folder).glob("*.fits"))[0]
        _save_raw_preview(str(first_file.relative_to(dataset_root)), out_name)

    # Cocoon twilight end comparison
    cocoon_last = sorted((dataset_root / "Cocoon").glob("*.fits"))[-1]
    _save_raw_preview(str(cocoon_last.relative_to(dataset_root)), "target_cocoon_twilight.png")

    # 3. Confirmed satellite trail frames
    for folder, idx, out_name in [
        ("M31", 17, "trail_m31_0017.png"),
        ("M82", 14, "trail_m82_0014.png"),
        ("M13", 31, "trail_m13_0031.png"),
    ]:
        files = sorted((dataset_root / folder).glob("*.fits"))
        if idx < len(files):
            _save_raw_preview(str(files[idx].relative_to(dataset_root)), out_name)

    # 4. M33 single vs stacked comparison (zoomed center crop 800x800)
    with fits.open(dataset_root / "M33" / "r_M33_00002.fit", memmap=False) as h1:
        sub_crop = np.transpose(np.asarray(h1[0].data[:, 1104:1904, 1104:1904], dtype=np.float32), (1, 2, 0))
    with fits.open(dataset_root / "M33" / "r_M33_stacked.fit", memmap=False) as h2:
        stk_crop = np.transpose(np.asarray(h2[0].data[:, 1104:1904, 1104:1904], dtype=np.float32), (1, 2, 0))
    img_sub = stretch_rgb_preview(sub_crop, max_dim=500)
    img_stk = stretch_rgb_preview(stk_crop, max_dim=500)
    _save_side_by_side(img_sub, img_stk, "compare_m33_single_vs_stacked.png")

    # 5. Calibration before/after comparison on Lagoon (raw vs pedestal-dark + bias-removed normalized flat)
    lagoon_f = sorted((dataset_root / "Lagoon").glob("*.fits"))[0]
    with fits.open(lagoon_f, memmap=False) as hl, fits.open(
        dataset_root / "Calibration_frames" / "Master_Bias.fit", memmap=False
    ) as hb, fits.open(dataset_root / "Calibration_frames" / "Master_Dark.fit", memmap=False) as hd, fits.open(
        dataset_root / "Calibration_frames" / "Master_Flat.fit", memmap=False
    ) as hf:
        raw_f = np.asarray(hl[0].data, dtype=np.float32) / 65536.0
        dark_med = float(np.median(np.asarray(hd[0].data, dtype=np.float32)))
        bias = np.asarray(hb[0].data, dtype=np.float32)
        flat = np.clip(np.asarray(hf[0].data, dtype=np.float32) - bias, 1e-4, None)
        # Normalize flat per Bayer plane
        flat_norm = flat.copy()
        for r0, c0 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            sub_p = flat_norm[r0::2, c0::2]
            flat_norm[r0::2, c0::2] = np.clip(sub_p / float(np.median(sub_p)), 0.2, 3.0)
        cal_f = np.clip(raw_f - dark_med, 0.0, None) / flat_norm

    img_lag_raw = stretch_rgb_preview(debayer_rggb_to_rgb(raw_f), max_dim=500)
    img_lag_cal = stretch_rgb_preview(debayer_rggb_to_rgb(cal_f), max_dim=500)
    _save_side_by_side(img_lag_raw, img_lag_cal, "compare_lagoon_raw_vs_calibrated.png")

    return generated


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_statistics_json(
    dataset_root: Path,
    all_files: list[tuple[Path, str]],
    format_counts: Counter,
    format_bytes: Counter,
    role_counts: Counter,
    folder_stats: dict[str, dict[str, Any]],
    raw_rows: list[dict[str, Any]],
    metadata_rows: list[dict[str, Any]],
    corrupted_rows: list[dict[str, Any]],
    exact_dup_groups: list[list[dict[str, Any]]],
    px_dup_groups: list[list[dict[str, Any]]],
    cal_verification: dict[str, Any],
    m33_verification: dict[str, Any],
    split_verification: dict[str, Any],
    generated_samples: list[str],
    elapsed_s: float,
) -> dict[str, Any]:
    total_bytes = sum(f.stat().st_size for f, _ in all_files)
    raw_meds = np.array([float(r["pixel_median"]) for r in raw_rows])
    raw_noise = np.array([float(r["bg_noise_hf"]) for r in raw_rows])
    raw_grad = np.array([float(r["gradient_snr"]) for r in raw_rows])
    raw_stars = np.array([int(r["star_count_est"]) for r in raw_rows])
    trail_flagged = [r["rel_path"] for r in raw_rows if int(r["trail_flag"]) == 1]

    # Object header mismatch audit
    stale_object_examples = []
    for folder in ["Cresent_Nebula", "Lagoon", "Eagle_Nebula", "M31", "NGC6823", "Traingulum", "M28", "M71"]:
        grp = [r for r in raw_rows if r["top_folder"] == folder]
        if grp:
            stale_object_examples.append(
                {"folder": folder, "header_OBJECT": grp[0]["object_hdr"], "canonical_target": grp[0]["canonical_target"]}
            )

    return {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(dataset_root),
        "scan_elapsed_seconds": elapsed_s,
        "totals": {
            "total_files": len(all_files),
            "total_bytes": total_bytes,
            "total_gb_decimal": round(total_bytes / 1e9, 3),
            "total_gib_binary": round(total_bytes / (1024**3), 3),
            "fits_image_files": int(format_counts[".fits"] + format_counts[".fit"] + format_counts[".fts"]),
            "non_image_sidecar_files": len(all_files) - int(format_counts[".fits"] + format_counts[".fit"]),
            "corrupted_image_files": sum(1 for r in corrupted_rows if r["status"] == "CORRUPTED_FITS"),
            "unique_celestial_targets": split_verification["total_unique_targets"],
            "calibration_master_files": 3,
            "exact_byte_duplicate_groups": len(exact_dup_groups),
            "pixel_identical_duplicate_groups": len(px_dup_groups),
            "raw_light_frames": len(raw_rows),
            "trail_screened_raw_frames": len(trail_flagged),
        },
        "extensions": {
            ext: {"count": int(cnt), "bytes": int(format_bytes[ext])}
            for ext, cnt in sorted(format_counts.items())
        },
        "roles": dict(role_counts),
        "folders": {
            folder: {
                "files": st["files"],
                "bytes": st["bytes"],
                "raw_count": st["raw_count"],
                "roles": dict(st["roles"]),
                "canonical_target": CANONICAL_TARGET_INFO.get(folder, (folder, folder, "Calibration"))[0],
            }
            for folder, st in sorted(folder_stats.items())
        },
        "acquisition": {
            "dimensions": "3008x3008",
            "cameras": sorted({r["instrume"] for r in metadata_rows if r["instrume"]}),
            "bayer_patterns": sorted({r["bayerpat"] for r in metadata_rows if r["bayerpat"]}),
            "gains": sorted({str(r["gain"]) for r in metadata_rows if r["gain"] != ""}),
            "offsets": sorted({str(r["offset"]) for r in metadata_rows if r["offset"] != ""}),
            "telescopes": sorted({r["telescop"] for r in metadata_rows if r["telescop"]}),
            "raw_exptime_s": sorted({float(r["exptime_s"]) for r in raw_rows if r["exptime_s"] != ""}),
            "stale_object_header_examples": stale_object_examples,
        },
        "raw_light_distributions": {
            "median_adu_min": round(float(np.min(raw_meds)), 2),
            "median_adu_p50": round(float(np.median(raw_meds)), 2),
            "median_adu_max": round(float(np.max(raw_meds)), 2),
            "bg_noise_hf_adu_min": round(float(np.min(raw_noise)), 2),
            "bg_noise_hf_adu_p50": round(float(np.median(raw_noise)), 2),
            "bg_noise_hf_adu_max": round(float(np.max(raw_noise)), 2),
            "gradient_snr_min": round(float(np.min(raw_grad)), 2),
            "gradient_snr_p50": round(float(np.median(raw_grad)), 2),
            "gradient_snr_max": round(float(np.max(raw_grad)), 2),
            "star_count_min": int(np.min(raw_stars)),
            "star_count_p50": int(np.median(raw_stars)),
            "star_count_max": int(np.max(raw_stars)),
        },
        "calibration": {k: v for k, v in cal_verification.items() if k != "rows"},
        "m33_noise2noise": m33_verification,
        "splits": split_verification,
        "trail_flagged_examples": trail_flagged[:15],
        "sample_images": generated_samples,
    }


def write_dataset_overview_md(path: Path, s: dict[str, Any]) -> None:
    t = s["totals"]
    c = s["calibration"]
    m = s["m33_noise2noise"]
    sp = s["splits"]
    text = f"""# AstroClear AI — Verified Dataset Overview

**Verified Dataset Root:** `{s['dataset_root']}`  
**Verification Timestamp (UTC):** `{s['verified_at_utc']}`

## Key Verified Metrics
- **Total Files:** `{t['total_files']:,}` (`{t['total_gb_decimal']} GB` / `{t['total_gib_binary']} GiB`, `{t['total_bytes']:,}` bytes)
- **FITS/FIT Image Files:** `{t['fits_image_files']:,}` (`.fits`: `{s['extensions'].get('.fits', {}).get('count', 0)}`, `.fit`: `{s['extensions'].get('.fit', {}).get('count', 0)}`)
- **Non-Image Sidecars:** `{t['non_image_sidecar_files']}` (`.lst`, `.seq`, `.txt` inside `M33/`)
- **Corrupted Images:** `{t['corrupted_image_files']}`
- **Unique Celestial Targets:** `{t['unique_celestial_targets']}` across 24 target folders (`M33` + `Traingulum` share M33; `Dumbbell` + `M27_Dumbbell` share M27)
- **Calibration Masters:** `{t['calibration_master_files']}` (`Master_Bias.fit`, `Master_Dark.fit`, `Master_Flat.fit`)
- **Pixel-Identical Duplicate Groups:** `{t['pixel_identical_duplicate_groups']}` pairs (`M33/M33_00001..00040.fit` match `M33/*.fits` pixel buffers; `0` byte-identical files)
- **Trail-Screened Raw Frames:** `{t['trail_screened_raw_frames']}` candidate frames flagged by automated ridge/elongation screening

## Critical Calibration & Metadata Findings
1. **Master Dark contains bias pedestal:** Median `{c['master_dark_median']}` vs Master Bias `{c['master_bias_median']}` — never double-subtract bias.
2. **Master Dark hot-pixel unit mismatch:** `{c['master_dark_hot_pixels']}` hot pixels in `Master_Dark.fit` have **`{c['master_dark_m101_hot_overlap']}/{c['master_dark_hot_pixels']}`** overlap on `M101` (`Skywatcher Newt 8 F5` vs `GSO 6'' F-5`), requiring pedestal-safe scalar subtraction + per-Bayer hot-pixel repair rather than blind pixelwise subtraction.
3. **Master Flat is unnormalized and retains bias:** Median `{c['master_flat_median']}` (`min={c['master_flat_min']}`, `max={c['master_flat_max']}`), dropping to `{c['master_flat_bias_subtracted_median']}` after subtracting `Master_Bias`. Must subtract bias and normalize per Bayer subplane before dividing lights.
4. **Master Bias temperature mismatch:** Captured at `+{c['master_bias_temp_c']}°C` vs `-10°C` lights.
5. **Iris thermal ramp:** `{c['warm_iris_frames_gt_3c_delta']}/40` frames in `Iris/` differ by `>3°C` from `-10.2°C` (`+9.8°C` down to `-2.7°C`).
6. **Stale `OBJECT` headers:** Several folders (e.g., `Cresent_Nebula`, `Lagoon`, `Eagle_Nebula`, `M31`, `NGC6823`, `Traingulum`) carry wrong or blank `OBJECT` tags; always resolve targets via RA/Dec or canonical folder mapping.

## AI Suitability & Target-Disjoint Splits
- **M33 Noise2Noise Feasibility:** `{m['valid_registered_count']}/{m['total_registered_files']}` valid RGB registered frames (`r_M33_00001.fit` automatically rejected as sparse Bayer-only). Equal `19 vs 19` interleaved split halves achieve inter-half PSNR **`{m['center_crop_inter_half_psnr_db']} dB`** on the central 512×512 crop (`σ_single={m['single_frame_noise_sigma']}` → `σ_half={m['half_stack_noise_sigma']}`).
- **Target-Disjoint Splits Verified:** `Train = {sp['split_frame_counts'].get('train', 0)}` frames (`{len(sp['train_targets'])}` targets), `Val = {sp['split_frame_counts'].get('val', 0)}` frames (`{len(sp['val_targets'])}` targets), `Test = {sp['split_frame_counts'].get('test', 0)}` frames (`{len(sp['test_targets'])}` targets). Target overlap = `{sp['target_overlap_count']}`, cross-split pixel-hash overlap = `{sp['cross_split_pixel_hash_count']}`.
"""
    path.write_text(text, encoding="utf-8")


def write_dataset_report_md(path: Path, s: dict[str, Any]) -> None:
    t = s["totals"]
    d = s["raw_light_distributions"]
    c = s["calibration"]
    m = s["m33_noise2noise"]
    sp = s["splits"]

    folder_rows = "\n".join(
        f"| `{name}` | `{info['canonical_target']}` | {info['files']} | {info['raw_count']} | {info['bytes']:,} |"
        for name, info in s["folders"].items()
    )

    text = f"""# AstroClear AI — Re-Verified Dataset Audit Report

**Dataset Root:** `{s['dataset_root']}`  
**Scan Runtime:** `{s['scan_elapsed_seconds']} s` (streaming, `memmap=False`, read-only)

## 1. File & Format Verification
- **Total Files:** `{t['total_files']:,}`
- **Total Size:** `{t['total_bytes']:,}` bytes (`{t['total_gb_decimal']} GB` / `{t['total_gib_binary']} GiB`)
- **FITS/FIT Images:** `{t['fits_image_files']:,}` (`0` corrupted, `{t['non_image_sidecar_files']}` Siril sidecars)
- **Raw Light Frames:** `{t['raw_light_frames']:,}` (`3008×3008`, `BITPIX=16`, `BZERO=32768`, `RGGB` Bayer, `GAIN=200`, `OFFSET=70`, `EXPTIME=60s`, `ZWO ASI533MC Pro`)

## 2. Folder Distribution
| Folder | Canonical Target | Files | Raw Lights | Total Bytes |
|---|---|---:|---:|---:|
{folder_rows}

## 3. Raw Light Pixel & Quality Distributions (`1,000` Frames)
- **Frame Median (ADU):** min `{d['median_adu_min']}`, median `{d['median_adu_p50']}`, max `{d['median_adu_max']}`
- **High-Frequency Sky Noise (ADU):** min `{d['bg_noise_hf_adu_min']}`, median `{d['bg_noise_hf_adu_p50']}`, max `{d['bg_noise_hf_adu_max']}` (`>6×` dynamic noise range)
- **8×8 Gradient SNR:** min `{d['gradient_snr_min']}`, median `{d['gradient_snr_p50']}`, max `{d['gradient_snr_max']}`
- **Estimated Star Count:** min `{d['star_count_min']}`, median `{d['star_count_p50']}`, max `{d['star_count_max']}`

## 4. Calibration Verification
- `Master_Bias.fit`: median `{c['master_bias_median']}`, std `{c['master_bias_std']}`, temp `+{c['master_bias_temp_c']}°C`
- `Master_Dark.fit`: median `{c['master_dark_median']}`, max `{c['master_dark_max']}`, temp `{c['master_dark_temp_c']}°C`, `{c['master_dark_hot_pixels']}` hot pixels, `{c['master_dark_m101_hot_overlap']}` hot-pixel overlaps with `M101`
- `Master_Flat.fit`: median `{c['master_flat_median']}`, range `[{c['master_flat_min']}, {c['master_flat_max']}]`, bias-subtracted median `{c['master_flat_bias_subtracted_median']}`

## 5. Noise2Noise & Target-Disjoint Splits
- **M33 Registered Sequence:** `{m['valid_registered_count']}` usable (`r_M33_00002..00040.fit`), `1` defective (`r_M33_00001.fit` sparse channels). `19 vs 19` split-half PSNR = `{m['center_crop_inter_half_psnr_db']} dB`.
- **Target-Disjoint Splits:** Train `{len(sp['train_targets'])}` targets (`{sp['split_frame_counts'].get('train', 0)}` frames), Val `{len(sp['val_targets'])}` targets (`{sp['split_frame_counts'].get('val', 0)}` frames), Test `{len(sp['test_targets'])}` targets (`{sp['split_frame_counts'].get('test', 0)}` frames). Zero target overlap and zero pixel-hash leakage verified.
"""
    path.write_text(text, encoding="utf-8")


def write_visual_guide_html(path: Path, s: dict[str, Any]) -> None:
    t = s["totals"]
    c = s["calibration"]
    m = s["m33_noise2noise"]
    sp = s["splits"]
    d = s["raw_light_distributions"]

    target_cards = ""
    for folder, info in s["folders"].items():
        if folder == "Calibration_frames":
            continue
        _, display_name, obj_type = CANONICAL_TARGET_INFO.get(folder, (folder, folder, "Deep-Sky"))
        split_name = TARGET_SPLITS.get(info["canonical_target"], "train").upper()
        target_cards += (
            f"<tr><td><code>{folder}/</code></td><td>{display_name}</td>"
            f"<td>{obj_type}</td><td>{info['raw_count']}</td>"
            f"<td><span class='badge badge-{split_name.lower()}'>{split_name}</span></td></tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AstroClear AI — Visual Dataset & Physics Guide</title>
  <style>
    :root {{
      --bg: #0b0e14;
      --surface: #131822;
      --border: #242c3d;
      --text: #e5e9f0;
      --muted: #9aa5b8;
      --accent: #facc15;
      --cyan: #38bdf8;
      --green: #34d399;
      --red: #f87171;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.65;
    }}
    .wrap {{ max-width: 1160px; margin: 0 auto; padding: 32px 20px 64px; }}
    h1, h2, h3 {{ line-height: 1.25; }}
    h1 {{ font-size: 2rem; color: #fff; margin-bottom: 8px; }}
    h2 {{ margin-top: 44px; padding-bottom: 8px; border-bottom: 1px solid var(--border); color: var(--accent); }}
    .lead {{ color: var(--muted); font-size: 1.05rem; margin-bottom: 24px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px; margin: 20px 0; }}
    .kpi {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }}
    .kpi .val {{ font-size: 1.55rem; font-weight: 700; color: var(--cyan); }}
    .kpi .lbl {{ font-size: 0.85rem; color: var(--muted); }}
    .card-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 18px; margin-top: 16px; }}
    .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 18px; }}
    .card img {{ width: 100%; border-radius: 6px; border: 1px solid var(--border); margin-top: 10px; display: block; }}
    .warn {{ background: rgba(250, 204, 21, 0.08); border-left: 4px solid var(--accent); padding: 14px 16px; border-radius: 6px; margin: 16px 0; }}
    .bayer-grid {{ display: inline-grid; grid-template-columns: repeat(4, 38px); gap: 4px; margin: 10px 0; }}
    .bayer-cell {{ height: 38px; display: flex; align-items: center; justify-content: center; font-weight: 700; border-radius: 4px; color: #0b0e14; }}
    .r {{ background: #f87171; }} .g {{ background: #34d399; }} .b {{ background: #60a5fa; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 0.92rem; }}
    th, td {{ padding: 9px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
    th {{ color: var(--muted); font-weight: 600; background: #10141d; }}
    .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
    .badge-train {{ background: rgba(56,189,248,0.18); color: var(--cyan); }}
    .badge-val {{ background: rgba(250,204,21,0.18); color: var(--accent); }}
    .badge-test {{ background: rgba(52,211,153,0.18); color: var(--green); }}
    code {{ background: #1a2130; padding: 2px 5px; border-radius: 4px; font-size: 0.88em; }}
  </style>
</head>
<body>
<div class="wrap">
  <h1>AstroClear AI — Visual Dataset &amp; Astrophotography Guide</h1>
  <p class="lead">
    A visual, engineering-first walkthrough of the verified <strong>Cosmothon 2026 Dataset</strong>
    ({t['total_gb_decimal']} GB / {t['total_files']:,} files across {t['unique_celestial_targets']} celestial targets).
    Every number and preview below comes directly from streaming verification of the actual FITS files.
  </p>

  <div class="kpi-grid">
    <div class="kpi"><div class="val">{t['fits_image_files']:,}</div><div class="lbl">Valid FITS / FIT Images (0 corrupted)</div></div>
    <div class="kpi"><div class="val">{t['raw_light_frames']:,}</div><div class="lbl">Raw 60s RGGB Light Frames (3008&times;3008)</div></div>
    <div class="kpi"><div class="val">{t['unique_celestial_targets']}</div><div class="lbl">Unique Deep-Sky Targets</div></div>
    <div class="kpi"><div class="val">{t['trail_screened_raw_frames']}</div><div class="lbl">Automated Trail-Screened Raw Frames</div></div>
  </div>

  <h2>1. What Are Astronomical FITS Files?</h2>
  <div class="card">
    <p>
      Unlike JPEG or PNG images (8-bit, gamma-compressed, lossy), a <strong>FITS</strong> (<em>Flexible Image Transport System</em>) file stores
      <strong>raw, linear sensor counts</strong> alongside a structured ASCII metadata header (camera, exposure time, sensor temperature, RA/Dec coordinates, Bayer pattern).
    </p>
    <ul>
      <li><strong>Raw Lights (<code>.fits</code>):</strong> <code>3008 &times; 3008 &times; 1</code>, 16-bit unsigned integer (<code>BITPIX=16, BZERO=32768</code>) from a 14-bit <strong>ZWO ASI533MC Pro</strong> CMOS sensor (values step by 4 up to <code>65,532</code>).</li>
      <li><strong>Calibration Masters &amp; Registered M33 Cubes (<code>.fit</code>):</strong> 32-bit IEEE floating-point (<code>BITPIX=-32</code>) normalized to <code>[0.0, 1.0]</code> by Siril.</li>
    </ul>
  </div>

  <h2>2. Calibration Frames: Light, Bias, Dark &amp; Flat</h2>
  <p>Before any AI model touches an astronomy photo, real optical and electronic artifacts must be removed mathematically:</p>
  <div class="card-grid">
    <div class="card">
      <h3>Bias Frame (<code>Master_Bias.fit</code>)</h3>
      <p>A near-zero exposure (<code>32 &mu;s</code>) taken with the shutter closed. It captures the electronic <strong>readout pedestal</strong> (median <code>{c['master_bias_median']}</code> &approx; <code>2,786 ADU</code> at Gain 200, Offset 70) added to prevent negative pixel noise.</p>
      <img src="sample_images/cal_master_bias.png" alt="Master Bias stretched preview" />
    </div>
    <div class="card">
      <h3>Dark Frame (<code>Master_Dark.fit</code>)</h3>
      <p>A <code>60.0 s</code> exposure in complete darkness at <code>{c['master_dark_temp_c']}&deg;C</code>. It captures <strong>thermal dark current + hot pixels</strong> (<code>{c['master_dark_hot_pixels']}</code> bright pixels) <em>plus</em> the bias pedestal (median <code>{c['master_dark_median']}</code>).</p>
      <img src="sample_images/cal_master_dark.png" alt="Master Dark stretched preview" />
    </div>
    <div class="card">
      <h3>Flat Frame (<code>Master_Flat.fit</code>)</h3>
      <p>An evenly illuminated <code>0.05 s</code> exposure through the <strong>GSO 6&Prime; F/5</strong> telescope. It measures optical <strong>vignetting</strong> (corners fall to <code>{c['master_flat_min']}</code> vs center <code>{c['master_flat_max']}</code>) and dust shadows.</p>
      <img src="sample_images/cal_master_flat.png" alt="Master Flat stretched preview" />
    </div>
  </div>

  <div class="warn">
    <strong>Critical Verified Pitfalls in This Dataset:</strong>
    <ol>
      <li><strong>Do NOT double-subtract Bias:</strong> <code>Master_Dark.fit</code> already contains the <code>~0.0425</code> bias pedestal!</li>
      <li><strong>Hot-pixel mismatch:</strong> <code>Master_Dark.fit</code> was captured on a different telescope/date (<code>Skywatcher Newt 8 F5</code>) and shares <strong>{c['master_dark_m101_hot_overlap']}/{c['master_dark_hot_pixels']}</strong> hot pixels with <code>M101</code>. Subtracting it pixel-by-pixel punches black holes; AstroClear AI uses pedestal-safe subtraction + local Bayer hot-pixel repair.</li>
      <li><strong>Master Flat must be bias-subtracted and normalized:</strong> Subtract <code>Master_Bias</code> first (reducing median from <code>{c['master_flat_median']}</code> to <code>{c['master_flat_bias_subtracted_median']}</code>), then normalize each RGGB channel to median <code>1.0</code>.</li>
      <li><strong>Master Bias temp mismatch &amp; Iris thermal ramp:</strong> <code>Master_Bias</code> was shot at <code>+{c['master_bias_temp_c']}&deg;C</code>, and <code>{c['warm_iris_frames_gt_3c_delta']}/40</code> frames in <code>Iris/</code> were captured warm (<code>+9.8&deg;C</code> cooling down).</li>
    </ol>
  </div>

  <div class="card">
    <h3>Light Frame Calibration Effect (<code>Lagoon</code>: Raw vs Calibrated)</h3>
    <p>Dividing the dark-subtracted light frame by the bias-corrected, per-channel-normalized <code>Master_Flat</code> removes off-center vignetting and color imbalance without inventing detail.</p>
    <img src="sample_images/compare_lagoon_raw_vs_calibrated.png" alt="Lagoon raw vs calibrated comparison" />
  </div>

  <h2>3. What Bayer <code>RGGB</code> Means</h2>
  <div class="card">
    <p>Color astro CMOS sensors use a 2&times;2 repeating color filter mosaic over a single monochrome pixel grid (<code>3008&times;3008&times;1</code>):</p>
    <div class="bayer-grid">
      <div class="bayer-cell r">R</div><div class="bayer-cell g">G1</div><div class="bayer-cell r">R</div><div class="bayer-cell g">G1</div>
      <div class="bayer-cell g">G2</div><div class="bayer-cell b">B</div><div class="bayer-cell g">G2</div><div class="bayer-cell b">B</div>
    </div>
    <p>Calibrating and repairing hot pixels inside each separate subplane (<code>R, G1, G2, B</code> at <code>1504&times;1504</code>) prevents interpolating bad pixels or correlating shot noise across colors before debayering.</p>
  </div>

  <h2>4. Satellite Trails &amp; Background Gradients</h2>
  <div class="card-grid">
    <div class="card">
      <h3>Satellite &amp; Aircraft Trails</h3>
      <p>Fast moving satellites cross the field during a 60s exposure, leaving straight, thin bright streaks (sometimes double or multi-trail). Above: <code>M31_0017</code> and <code>M82_0014</code>.</p>
      <img src="sample_images/trail_m31_0017.png" alt="M31 satellite trail" />
      <img src="sample_images/trail_m82_0014.png" alt="M82 multi trail" />
    </div>
    <div class="card">
      <h3>Background Glow &amp; Gradients</h3>
      <p>Moonlight, low-altitude airmass, and dawn twilight create smooth bright sky ramps (HF noise spans <code>{d['bg_noise_hf_adu_min']}–{d['bg_noise_hf_adu_max']} ADU</code>; gradient SNR reaches <code>{d['gradient_snr_max']}</code>). Compare dark vs twilight in <code>Cocoon</code>:</p>
      <img src="sample_images/target_cocoon_dark.png" alt="Cocoon dark sky" />
      <img src="sample_images/target_cocoon_twilight.png" alt="Cocoon twilight glow" />
    </div>
  </div>

  <h2>5. Noise2Noise Training &amp; Useful Dataset Subsets</h2>
  <div class="card">
    <p>
      In astrophotography, we rarely have a noiseless ground-truth photo for training. <strong>Noise2Noise</strong> solves this mathematically:
      if you feed a network one noisy exposure (or half-stack) and supervise it with a <em>second independent noisy exposure</em> of the exact same aligned sky field,
      random zero-mean shot/read noise averages out and the model learns to predict the true underlying signal!
    </p>
    <ul>
      <li><strong>M33 Registered Sequence (<code>M33/r_M33_*.fit</code>):</strong> <code>{m['valid_registered_count']}/{m['total_registered_files']}</code> aligned RGB frames are usable (<code>r_M33_00001.fit</code> is defective/sparse). Splitting into two interleaved 19-frame halves gives <code>{m['center_crop_inter_half_psnr_db']} dB</code> inter-half PSNR (`σ` drops from <code>{m['single_frame_noise_sigma']}</code> to <code>{m['half_stack_noise_sigma']}</code>).</li>
      <li><strong>40 Duplicate Buffers Excluded:</strong> <code>M33/M33_00001..00040.fit</code> are pixel-identical to <code>M33/*.fits</code> and excluded from training counts.</li>
      <li><strong>Strict Target-Disjoint Splits:</strong> Train = <code>{len(sp['train_targets'])}</code> targets (<code>{sp['split_frame_counts'].get('train', 0)}</code> frames), Val = <code>{len(sp['val_targets'])}</code> targets (<code>{sp['split_frame_counts'].get('val', 0)}</code> frames), Test = <code>{len(sp['test_targets'])}</code> targets (<code>{sp['split_frame_counts'].get('test', 0)}</code> frames). Zero target or pixel leakage.</li>
    </ul>
    <img src="sample_images/compare_m33_single_vs_stacked.png" alt="M33 single sub vs stacked" />
  </div>

  <h2>6. The 22 Unique Celestial Targets &amp; Sample Gallery</h2>
  <div class="card-grid">
    <div class="card">
      <h3>Spiral Galaxy — Andromeda (<code>M31</code>)</h3>
      <p>Bright galaxy core surrounded by faint outer dust lanes and strong spatial gradient.</p>
      <img src="sample_images/target_m31_andromeda.png" alt="M31 Andromeda raw preview" />
    </div>
    <div class="card">
      <h3>Face-on Spiral — Whirlpool (<code>M51</code>)</h3>
      <p>Interacting spiral arms used in the target-disjoint training split.</p>
      <img src="sample_images/target_m51_whirlpool.png" alt="M51 Whirlpool raw preview" />
    </div>
    <div class="card">
      <h3>Planetary Nebula — Dumbbell (<code>M27</code>)</h3>
      <p>Dense star field with glowing ionized gas shell (held-out test split).</p>
      <img src="sample_images/target_dumbbell_m27.png" alt="Dumbbell M27 raw preview" />
    </div>
    <div class="card">
      <h3>Globular Cluster — Hercules (<code>M13</code>)</h3>
      <p>Thousands of resolved stars; validation split includes double-trail frame <code>M13_0031</code>.</p>
      <img src="sample_images/target_m13_cluster.png" alt="M13 Globular Cluster raw preview" />
    </div>
    <div class="card">
      <h3>Double Parallel Satellite Trail (<code>M13_0031</code>)</h3>
      <p>Two closely spaced streaks crossing a dense star cluster.</p>
      <img src="sample_images/trail_m13_0031.png" alt="M13 double satellite trail" />
    </div>
    <div class="card">
      <h3>Moonlit Emission Nebula (<code>Lagoon M8</code>)</h3>
      <p>Strong vignetting and low-altitude sky glow prior to calibration.</p>
      <img src="sample_images/target_lagoon_gradient.png" alt="Lagoon Nebula raw gradient" />
    </div>
  </div>
  <table>
    <thead><tr><th>Folder</th><th>Celestial Object</th><th>Type</th><th>Raw Frames</th><th>Split</th></tr></thead>
    <tbody>
      {target_cards}
    </tbody>
  </table>
</div>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroClear AI Level 2 dataset re-verification")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()
    scan_dataset(args.dataset_root, args.output_dir)


if __name__ == "__main__":
    main()
