"""Fair fixed-stretch visual comparison grids and photometry plots using Pillow."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from app.processing.bayer import debayer_bilinear


def _stretch_rgb_with_bounds(
    bayer2d: np.ndarray,
    bounds: tuple[float, float],
    bayerpat: str = "RGGB",
) -> np.ndarray:
    """Apply identical quantile + asinh stretch bounds across methods for fair visual inspection."""
    rgb = debayer_bilinear(bayer2d, bayerpat=bayerpat).astype(np.float32)
    lo, hi = bounds
    span = max(hi - lo, 1e-5)
    norm = np.clip((rgb - lo) / span, 0.0, 1.0)
    # Mild monotonic arcsinh curve with fixed global scale
    stretched = np.arcsinh(10.0 * norm) / np.arcsinh(10.0)
    return (np.clip(stretched, 0.0, 1.0) * 255.0).astype(np.uint8)


def _compute_reference_bounds(bayer2d: np.ndarray) -> tuple[float, float]:
    sub = bayer2d[::2, ::2].astype(np.float32)
    med = float(np.median(sub))
    mad = max(float(np.median(np.abs(sub - med))) * 1.4826, 1e-5)
    lo = med - 2.0 * mad
    hi = float(np.percentile(sub, 99.7))
    if hi <= lo + 1e-4:
        hi = lo + 10.0 * mad
    return lo, hi


def _make_diff_rgb(a: np.ndarray, b: np.ndarray, amp_scale: float = 15.0) -> np.ndarray:
    """Amplified absolute residual |a - b| mapped cleanly to cyan/slate intensities."""
    diff = np.abs(a[::2, ::2].astype(np.float32) - b[::2, ::2].astype(np.float32))
    val = np.clip(diff * amp_scale / max(float(np.percentile(diff, 99.5)) * amp_scale, 1e-4), 0.0, 1.0)
    u8 = (val * 255.0).astype(np.uint8)
    rgb = np.stack([u8 // 3, u8, u8], axis=-1)
    return rgb


def save_stage_comparison_grid(
    output_path: Path,
    panels: list[tuple[str, np.ndarray]],
    reference_img: np.ndarray,
    bayerpat: str = "RGGB",
    trail_mask: np.ndarray | None = None,
    crop_box: tuple[int, int, int, int] | None = None,
    tile_size: int = 260,
) -> Path:
    """Save an identically stretched multi-panel inspection PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bounds = _compute_reference_bounds(reference_img)
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    pad = 12
    header_h = 26

    canvas_w = cols * tile_size + (cols + 1) * pad
    canvas_h = rows * (tile_size + header_h) + (rows + 1) * pad
    canvas = Image.new("RGB", (canvas_w, canvas_h), (8, 12, 20))
    draw = ImageDraw.Draw(canvas)

    for i, (label, img) in enumerate(panels):
        r, c = divmod(i, cols)
        x0 = pad + c * (tile_size + pad)
        y0 = pad + r * (tile_size + header_h + pad)

        if label.startswith("DIFF:"):
            # Reference residual already scaled as raw delta
            rgb = _make_diff_rgb(reference_img, img)
        else:
            rgb = _stretch_rgb_with_bounds(img, bounds=bounds, bayerpat=bayerpat)
            if "Trail Overlay" in label and trail_mask is not None:
                m_mask = trail_mask.astype(bool)
                if rgb.shape[:2] == m_mask.shape:
                    rgb[m_mask, 0] = 255
                    rgb[m_mask, 1] = np.clip(rgb[m_mask, 1] // 2, 0, 255)
                    rgb[m_mask, 2] = 60

        if crop_box is not None and not label.startswith("DIFF:"):
            cy0, cy1, cx0, cx1 = crop_box
            rgb = rgb[cy0:cy1, cx0:cx1]

        resized = cv2.resize(rgb, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        draw.text((x0 + 2, y0 + 4), label, fill=(215, 232, 250))
        canvas.paste(Image.fromarray(resized), (x0, y0 + header_h))

    canvas.save(output_path, format="PNG", optimize=True)
    return output_path


def save_photometry_scatter_plot(
    output_path: Path,
    series: list[tuple[str, list[float], list[float], tuple[int, int, int]]],
) -> Path:
    """Plot matched-star fixed-aperture log-flux preservation (After vs Before) with 1:1 reference."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    w, h = 680, 520
    margin = 68
    canvas = Image.new("RGB", (w, h), (9, 13, 22))
    draw = ImageDraw.Draw(canvas)

    plot_w = w - 2 * margin
    plot_h = h - 2 * margin
    x_left, y_top = margin, margin
    x_right, y_bottom = margin + plot_w, margin + plot_h

    # Frame & 1:1 unity diagonal
    draw.rectangle([x_left, y_top, x_right, y_bottom], outline=(70, 85, 110), width=1)
    draw.line([(x_left, y_bottom), (x_right, y_top)], fill=(120, 140, 170), width=2)

    all_vals: list[float] = []
    for _, bf, af, _ in series:
        all_vals.extend(v for v in bf if v > 0)
        all_vals.extend(v for v in af if v > 0)

    lo_log = float(np.log10(max(min(all_vals), 1e-3))) if all_vals else -2.0
    hi_log = float(np.log10(max(all_vals))) if all_vals else 2.0
    span = max(hi_log - lo_log, 1e-3)

    for idx, (label, bf, af, color) in enumerate(series):
        for x_v, y_v in zip(bf, af):
            if x_v <= 0 or y_v <= 0:
                continue
            lx = (float(np.log10(x_v)) - lo_log) / span
            ly = (float(np.log10(y_v)) - lo_log) / span
            px = int(x_left + np.clip(lx, 0.0, 1.0) * plot_w)
            py = int(y_bottom - np.clip(ly, 0.0, 1.0) * plot_h)
            draw.ellipse([px - 2, py - 2, px + 2, py + 2], fill=color)
        draw.rectangle([x_left + 12, y_top + 12 + idx * 18, x_left + 22, y_top + 22 + idx * 18], fill=color)
        draw.text((x_left + 28, y_top + 11 + idx * 18), label, fill=(226, 232, 240))

    draw.text((margin, 18), "Fixed-Aperture Matched-Star Photometry: Log10(Flux After) vs Log10(Flux Before)", fill=(241, 245, 249))
    draw.text((x_left + plot_w // 2 - 70, h - 30), "Log10 Before Flux (ADU-norm)", fill=(148, 163, 184))
    draw.text((12, y_top + 10), "After", fill=(148, 163, 184))
    draw.text((x_right - 110, y_bottom - 18), "1:1 Unity Line", fill=(148, 163, 184))

    canvas.save(output_path, format="PNG", optimize=True)
    return output_path
