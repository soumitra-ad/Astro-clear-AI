"""Non-mutating stretched PNG preview and trail-overlay generation for web inspection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from app.processing.bayer import split_rggb_bayer


def _to_rgb_display(img: np.ndarray, bayerpat: str = "RGGB") -> np.ndarray:
    """Convert 2D Bayer (via half-res RGGB packing for speed) or 3D RGB to (H, W, 3) float32."""
    if img.ndim == 2:
        if bayerpat:
            planes = split_rggb_bayer(img.astype(np.float32, copy=False), bayerpat=bayerpat)
            g = 0.5 * (planes["G1"] + planes["G2"])
            return np.stack([planes["R"], g, planes["B"]], axis=-1)
        mono = img.astype(np.float32, copy=False)
        return np.stack([mono, mono, mono], axis=-1)
    if img.ndim == 3 and img.shape[0] in (3, 4) and img.shape[1] > 16:
        return np.transpose(img[:3].astype(np.float32, copy=False), (1, 2, 0))
    if img.ndim == 3 and img.shape[2] >= 3:
        return img[..., :3].astype(np.float32, copy=False)
    raise ValueError(f"Unsupported image shape for preview: {img.shape}")


def render_stretched_png(
    img: np.ndarray,
    out_path: Path,
    bayerpat: str = "RGGB",
    asinh_a: float = 0.08,
    max_dim: int = 1024,
    black_pct: float = 0.5,
    white_pct: float = 99.6,
    shared_bounds: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Render an 8-bit asinh-stretched PNG preview without mutating linear input data."""
    rgb = _to_rgb_display(img, bayerpat=bayerpat)
    meds = np.percentile(rgb[::2, ::2], 25, axis=(0, 1))
    lo_med = float(np.min(meds))
    shifted = np.clip(rgb - (meds[None, None, :] - lo_med), 0.0, None)

    if shared_bounds is None:
        vmin = float(np.percentile(shifted[::2, ::2], black_pct))
        vmax = float(np.percentile(shifted[::2, ::2], white_pct))
    else:
        vmin, vmax = shared_bounds
    if vmax <= vmin:
        vmax = vmin + 1e-4

    norm = np.clip((shifted - vmin) / (vmax - vmin), 0.0, 1.0)
    stretched = np.arcsinh(norm / asinh_a) / np.arcsinh(1.0 / asinh_a)
    u8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(u8)
    if max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(out_path, format="PNG", optimize=True)
    return vmin, vmax


def render_trail_overlay_png(
    img: np.ndarray,
    trail_mask: np.ndarray,
    out_path: Path,
    bayerpat: str = "RGGB",
    max_dim: int = 1024,
    bounds: tuple[float, float] | None = None,
) -> None:
    """Render stretched preview with detected satellite trail mask highlighted in amber."""
    rgb = _to_rgb_display(img, bayerpat=bayerpat)
    meds = np.percentile(rgb[::2, ::2], 25, axis=(0, 1))
    lo_med = float(np.min(meds))
    shifted = np.clip(rgb - (meds[None, None, :] - lo_med), 0.0, None)
    vmin, vmax = bounds if bounds is not None else (
        float(np.percentile(shifted[::2, ::2], 0.5)),
        float(np.percentile(shifted[::2, ::2], 99.6)),
    )
    if vmax <= vmin:
        vmax = vmin + 1e-4
    norm = np.clip((shifted - vmin) / (vmax - vmin), 0.0, 1.0)
    stretched = np.arcsinh(norm / 0.08) / np.arcsinh(1.0 / 0.08)
    u8 = np.clip(stretched * 255.0, 0, 255).astype(np.uint8)

    if img.ndim == 2 and bayerpat:
        m_planes = split_rggb_bayer(trail_mask.astype(np.uint8), bayerpat=bayerpat)
        m_half = (m_planes["R"] > 0) | (m_planes["G1"] > 0) | (m_planes["G2"] > 0) | (m_planes["B"] > 0)
    else:
        m_half = trail_mask.astype(bool)

    if np.any(m_half):
        overlay = u8.astype(np.float32)
        highlight = np.array([250.0, 204.0, 21.0], dtype=np.float32)
        overlay[m_half] = 0.35 * overlay[m_half] + 0.65 * highlight
        u8 = np.clip(overlay, 0, 255).astype(np.uint8)

    pil_img = Image.fromarray(u8)
    if max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(out_path, format="PNG", optimize=True)


def render_photographic_png(
    img: np.ndarray,
    out_path: Path,
    max_dim: int = 1024,
) -> None:
    """Render natural sRGB-range [0, 1] PNG preview for already tone-mapped photographic frames."""
    arr = np.clip(img.astype(np.float32, copy=False), 0.0, 1.0)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    u8 = np.round(arr * 255.0).astype(np.uint8)
    pil_img = Image.fromarray(u8)
    if max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(out_path, format="PNG", optimize=True)


def render_photographic_trail_overlay_png(
    img: np.ndarray,
    trail_mask: np.ndarray,
    out_path: Path,
    max_dim: int = 1024,
) -> None:
    """Overlay detected trail mask onto natural photographic preview."""
    arr = np.clip(img.astype(np.float32, copy=False), 0.0, 1.0)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    u8 = np.round(arr * 255.0).astype(np.float32)
    mask = trail_mask.astype(bool)
    if np.any(mask):
        highlight = np.array([250.0, 204.0, 21.0], dtype=np.float32)
        u8[mask] = 0.35 * u8[mask] + 0.65 * highlight
    pil_img = Image.fromarray(np.clip(u8, 0, 255).astype(np.uint8))
    if max(pil_img.size) > max_dim:
        pil_img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_img.save(out_path, format="PNG", optimize=True)
