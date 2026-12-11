"""Unified ingestion dispatcher & Pipeline B (photographic) restoration workflow."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tifffile
from PIL import Image

from app.ingestion.models import NormalizedImage
from app.ingestion.photographic import load_photographic_image
from app.ingestion.preflight import classify_extension, estimate_processing_memory_bytes, preflight_validate_image
from app.processing.background import BackgroundResult, correct_background
from app.processing.fits_io import load_fits
from app.processing.metrics import PreservationMetrics, compute_preservation_metrics
from app.processing.stars import estimate_background_noise
from app.processing.trails import TrailDetectionResult, TrailRemovalResult, detect_and_mask_trails, inpaint_trail_mask


@dataclass
class PhotographicRunResult:
    """Outputs and audit diagnostics for Pipeline B photographic frames."""

    restored_data: np.ndarray
    background_model: np.ndarray | None
    background_result: BackgroundResult | None
    trail_detection: TrailDetectionResult | None
    trail_removal: TrailRemovalResult | None
    trail_mask: np.ndarray | None
    reconstructed_mask: np.ndarray | None
    metrics: PreservationMetrics
    denoise_info: dict[str, Any]


def ingest_image(
    path: Path,
    *,
    display_filename: str,
    max_width: int,
    max_height: int,
    max_pixels: int,
    max_processing_memory_mb: int,
) -> NormalizedImage:
    """Run safe preflight checks and load either Pipeline A (FITS) or Pipeline B (photographic)."""
    pre = preflight_validate_image(
        path,
        display_filename=display_filename,
        max_width=max_width,
        max_height=max_height,
        max_pixels=max_pixels,
        max_processing_memory_mb=max_processing_memory_mb,
    )
    if pre.pipeline_kind == "scientific_fits":
        data, hdr, info = load_fits(path)
        bayerpat = str(hdr.get("BAYERPAT", "")).strip() or None
        est = estimate_processing_memory_bytes(pre.width, pre.height, pre.channels, "scientific_fits")
        return NormalizedImage(
            pipeline_kind="scientific_fits",
            detected_format="FITS",
            extension=pre.extension,
            width=pre.width,
            height=pre.height,
            channels=pre.channels,
            bit_depth=abs(int(info.get("bitpix", 0))) or None,
            color_space=(
                f"bayer_{bayerpat.lower()}"
                if (pre.channels == 1 and bayerpat)
                else ("mono" if pre.channels == 1 else "rgb")
            ),
            exif_orientation=None,
            orientation_corrected=False,
            icc_profile_present=False,
            icc_profile_name=None,
            metadata=pre.header_summary,
            estimated_processing_ram_bytes=est,
            linear_preserved=True,
            data=data,
            fits_header=hdr,
        )

    ext, _, fmt = classify_extension(display_filename)
    return load_photographic_image(
        path,
        expected_format=fmt,
        extension=ext,
        max_pixels=max_pixels,
    )


def _photographic_bilateral(img: np.ndarray, sigma_mult: float = 1.2) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply gentle per-channel edge-preserving bilateral filter on normalized [0, 1] images."""
    work = img.astype(np.float32, copy=True)
    if work.ndim == 2:
        _, _, hf = estimate_background_noise(work)
        sig_color = max(sigma_mult * hf, 1e-4)
        out = cv2.bilateralFilter(work, d=5, sigmaColor=sig_color, sigmaSpace=2.5)
        return np.clip(out, 0.0, 1.0).astype(np.float32), {"mode": "classical_bilateral", "applied": True}

    out = np.empty_like(work)
    for c in range(work.shape[2]):
        _, _, hf = estimate_background_noise(work[..., c])
        sig_color = max(sigma_mult * hf, 1e-4)
        out[..., c] = cv2.bilateralFilter(work[..., c], d=5, sigmaColor=sig_color, sigmaSpace=2.5)
    return np.clip(out, 0.0, 1.0).astype(np.float32), {"mode": "classical_bilateral", "applied": True}


def run_photographic_restoration(
    norm_img: NormalizedImage,
    *,
    enable_background_correction: bool = True,
    background_method: str = "poly2",
    background_target_pedestal: float | None = None,
    enable_trail_detection: bool = True,
    enable_trail_removal: bool = True,
    trail_snr_thresh: float = 3.8,
    denoise_mode: str = "off",
) -> PhotographicRunResult:
    """Run Pipeline B restoration on photographic images without FITS calibration."""
    if norm_img.pipeline_kind != "photographic":
        raise ValueError("run_photographic_restoration only handles photographic images.")

    if denoise_mode == "tiny_unet_n2n":
        raise ValueError(
            "Tiny U-Net AI denoising is trained strictly on linear RGGB Bayer FITS mosaics and "
            "cannot be applied to non-Bayer photographic JPEG/PNG/TIFF captures. Use 'off' or 'classical_bilateral'."
        )

    base = norm_img.data.astype(np.float32, copy=True)
    current = base.copy()

    bg_res: BackgroundResult | None = None
    bg_model: np.ndarray | None = None
    if enable_background_correction:
        bg_res = correct_background(
            current,
            is_bayer=False,
            method=background_method,
            target_pedestal=background_target_pedestal,
            clip_negative=True,
        )
        current = np.clip(bg_res.corrected, 0.0, 1.0).astype(np.float32)
        bg_model = bg_res.background_model

    td_res: TrailDetectionResult | None = None
    tr_res: TrailRemovalResult | None = None
    trail_mask: np.ndarray | None = None
    recon_mask: np.ndarray | None = None

    if enable_trail_detection:
        td_res = detect_and_mask_trails(
            current,
            is_bayer=False,
            snr_thresh=trail_snr_thresh,
        )
        trail_mask = td_res.mask_full
        if enable_trail_removal and td_res.trail_detected:
            tr_res = inpaint_trail_mask(
                current,
                td_res.mask_full,
                is_bayer=False,
                n_iters=90,
                candidates=td_res.candidates,
            )
            current = np.clip(tr_res.restored_image, 0.0, 1.0).astype(np.float32)
            recon_mask = tr_res.reconstructed_mask

    denoise_info: dict[str, Any] = {"mode": "off", "applied": False}
    if denoise_mode == "classical_bilateral":
        current, denoise_info = _photographic_bilateral(current)

    metrics = compute_preservation_metrics(
        before_img=base,
        after_img=current,
        is_bayer=False,
        reconstructed_mask=recon_mask,
        source_mask=bg_res.source_mask if bg_res else None,
    )
    return PhotographicRunResult(
        restored_data=current,
        background_model=bg_model,
        background_result=bg_res,
        trail_detection=td_res,
        trail_removal=tr_res,
        trail_mask=trail_mask,
        reconstructed_mask=recon_mask,
        metrics=metrics,
        denoise_info=denoise_info,
    )


def save_photographic_output(img: np.ndarray, out_path: Path, bit_depth: int | None = 8) -> Path:
    """Save restored photographic image without truncating 16-bit depth when outputting TIFF."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(img, 0.0, 1.0)
    suffix = out_path.suffix.lower()

    if suffix in (".tif", ".tiff") and (bit_depth or 8) >= 16:
        arr16 = np.round(clipped * 65535.0).astype(np.uint16)
        tifffile.imwrite(out_path, arr16)
        return out_path

    if suffix == ".png" and clipped.ndim == 2 and (bit_depth or 8) >= 16:
        arr16 = np.round(clipped * 65535.0).astype(np.uint16)
        Image.fromarray(arr16).save(out_path, format="PNG")
        return out_path

    arr8 = np.round(clipped * 255.0).astype(np.uint8)
    Image.fromarray(arr8).save(out_path, format="PNG", optimize=True)
    return out_path
