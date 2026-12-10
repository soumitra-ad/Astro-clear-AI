"""Bayer-plane-aware hot and cold pixel detection and repair with audit records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage

from app.processing.bayer import merge_rggb_bayer, split_rggb_bayer


@dataclass
class HotPixelRepairResult:
    """Output and provenance record of per-Bayer-channel hot/cold pixel repair."""

    repaired_image: np.ndarray
    mask: np.ndarray
    repaired_count: int
    per_channel_counts: dict[str, int]
    sample_coordinates_yx: list[tuple[int, int]]
    parameters: dict[str, Any]


def detect_and_repair_hot_pixels(
    img2d: np.ndarray,
    bayerpat: str = "RGGB",
    sigma_thresh: float = 8.0,
    min_abs_delta: float = 0.015,
    max_coord_samples: int = 200,
) -> HotPixelRepairResult:
    """Detect and repair isolated hot/cold pixels inside each Bayer subplane independently.

    Operating within each same-color subplane (R, G1, G2, B) avoids false triggers
    on chromatic stars or H-alpha emission peaks. A star-support guard (`star_support <= 1`)
    protects real undersampled stars, which elevate >= 2 same-color neighbors.
    """
    if img2d.ndim != 2:
        raise ValueError(f"Expected 2D Bayer mosaic for hot-pixel repair, got shape {img2d.shape}")

    planes = split_rggb_bayer(img2d.astype(np.float32, copy=True), bayerpat=bayerpat)
    repaired_planes: dict[str, np.ndarray] = {}
    mask_planes: dict[str, np.ndarray] = {}
    per_channel_counts: dict[str, int] = {}

    footprint = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=bool)
    for ch, pl in planes.items():
        nb_med = ndimage.median_filter(pl, footprint=footprint, mode="mirror")
        diff = pl - nb_med
        med_d = float(np.median(diff))
        mad_d = float(np.median(np.abs(diff - med_d))) * 1.4826
        thresh = max(sigma_thresh * mad_d, min_abs_delta)
        hot = diff > thresh

        global_med = float(np.median(pl))
        global_mad = float(np.median(np.abs(pl - global_med))) * 1.4826
        star_support = ndimage.convolve(
            (pl > (global_med + max(6.0 * global_mad, 0.006))).astype(np.int32),
            footprint.astype(np.int32),
            mode="mirror",
        )
        # Cold/dead pixels must fall below global sky baseline (protects steep bright star shoulders).
        cold = (diff < -thresh) & (pl < global_med)
        is_bad = (hot & (star_support <= 1)) | cold

        pl_out = pl.copy()
        pl_out[is_bad] = nb_med[is_bad]
        repaired_planes[ch] = pl_out
        mask_planes[ch] = is_bad
        per_channel_counts[ch] = int(np.count_nonzero(is_bad))

    repaired_2d = merge_rggb_bayer(repaired_planes, bayerpat=bayerpat)
    mask_2d = merge_rggb_bayer(mask_planes, bayerpat=bayerpat).astype(bool)

    coords = np.argwhere(mask_2d)
    sample_coords = [(int(y), int(x)) for y, x in coords[:max_coord_samples]]

    return HotPixelRepairResult(
        repaired_image=repaired_2d,
        mask=mask_2d,
        repaired_count=int(sum(per_channel_counts.values())),
        per_channel_counts=per_channel_counts,
        sample_coordinates_yx=sample_coords,
        parameters={
            "bayerpat": bayerpat,
            "sigma_thresh": sigma_thresh,
            "min_abs_delta": min_abs_delta,
        },
    )
