"""Lossless Bayer mosaic splitting, merging, and flux-preserving linear demosaicking."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# Uniform 2x2 Bayer phase mapping: (row_offset, col_offset) for R, G1, G2, B
BAYER_OFFSETS: dict[str, dict[str, tuple[int, int]]] = {
    "RGGB": {"R": (0, 0), "G1": (0, 1), "G2": (1, 0), "B": (1, 1)},
    "BGGR": {"B": (0, 0), "G1": (0, 1), "G2": (1, 0), "R": (1, 1)},
    "GRBG": {"G1": (0, 0), "R": (0, 1), "B": (1, 0), "G2": (1, 1)},
    "GBRG": {"G1": (0, 0), "B": (0, 1), "R": (1, 0), "G2": (1, 1)},
}


def validate_bayer_pattern(bayerpat: str) -> str:
    """Normalize and validate a 2x2 Bayer filter pattern string."""
    pat = (bayerpat or "RGGB").strip().upper()
    if pat not in BAYER_OFFSETS:
        raise ValueError(
            f"Unsupported Bayer pattern {pat!r}; supported patterns are {sorted(BAYER_OFFSETS)}."
        )
    return pat


def split_rggb_bayer(
    img2d: np.ndarray,
    bayerpat: str = "RGGB",
    x_off: int = 0,
    y_off: int = 0,
) -> dict[str, np.ndarray]:
    """Split a 2D Bayer mosaic into 4 half-resolution subplanes (R, G1, G2, B).

    Preserves exact original sensor values without interpolation.
    """
    if img2d.ndim != 2:
        raise ValueError(f"Expected 2D Bayer array, got shape {img2d.shape}")
    if x_off != 0 or y_off != 0:
        raise ValueError(f"Non-zero Bayer offsets ({x_off}, {y_off}) are not supported.")

    pat = validate_bayer_pattern(bayerpat)
    h, w = img2d.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    if h2 == 0 or w2 == 0:
        raise ValueError(f"Bayer image dimensions too small: {img2d.shape}")
    cropped = img2d[:h2, :w2]
    offsets = BAYER_OFFSETS[pat]
    return {
        channel: cropped[r0::2, c0::2].copy()
        for channel, (r0, c0) in offsets.items()
    }


def merge_rggb_bayer(planes: dict[str, np.ndarray], bayerpat: str = "RGGB") -> np.ndarray:
    """Reassemble 4 half-resolution Bayer subplanes back into a 2D mosaic."""
    pat = validate_bayer_pattern(bayerpat)
    offsets = BAYER_OFFSETS[pat]
    ref = planes["R"]
    h2, w2 = ref.shape
    out = np.empty((h2 * 2, w2 * 2), dtype=ref.dtype)
    for channel, (r0, c0) in offsets.items():
        if planes[channel].shape != (h2, w2):
            raise ValueError(
                f"Subplane {channel} shape {planes[channel].shape} does not match {(h2, w2)}"
            )
        out[r0::2, c0::2] = planes[channel]
    return out


def debayer_bilinear(img2d: np.ndarray, bayerpat: str = "RGGB") -> np.ndarray:
    """Bilinear demosaicking returning (H, W, 3) float32 RGB in linear flux scale."""
    if img2d.ndim != 2:
        raise ValueError(f"Expected 2D Bayer array, got shape {img2d.shape}")
    pat = validate_bayer_pattern(bayerpat)
    offsets = BAYER_OFFSETS[pat]

    f = img2d.astype(np.float32, copy=False)
    h, w = f.shape
    masks = {ch: np.zeros((h, w), dtype=np.float32) for ch in ("R", "G", "B")}
    r0, c0 = offsets["R"]
    masks["R"][r0::2, c0::2] = 1.0
    for g_key in ("G1", "G2"):
        gr, gc = offsets[g_key]
        masks["G"][gr::2, gc::2] = 1.0
    br, bc = offsets["B"]
    masks["B"][br::2, bc::2] = 1.0

    k_g = np.array([[0.0, 0.25, 0.0], [0.25, 1.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)
    k_rb = np.array([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], dtype=np.float32)

    channels = []
    for ch, kernel in (("R", k_rb), ("G", k_g), ("B", k_rb)):
        num = ndimage.convolve(f * masks[ch], kernel, mode="mirror")
        den = ndimage.convolve(masks[ch], kernel, mode="mirror")
        channels.append(num / np.maximum(den, 1e-6))

    return np.stack(channels, axis=-1).astype(np.float32, copy=False)
