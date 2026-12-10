"""Star- and extended-structure-aware sky background gradient estimation and subtraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.interpolate import RBFInterpolator

from app.processing.bayer import merge_rggb_bayer, split_rggb_bayer
from app.processing.stars import estimate_background_noise


@dataclass
class BackgroundResult:
    """Outputs and diagnostics from linear sky-background gradient modeling."""

    corrected: np.ndarray
    background_model: np.ndarray
    sky_mask: np.ndarray
    source_mask: np.ndarray
    method: str
    pre_gradient_ptp: float
    post_gradient_ptp: float
    pre_gradient_snr: float
    post_gradient_snr: float
    channel_medians_before: dict[str, float]
    channel_medians_after: dict[str, float]
    negative_pixel_count: int


def build_star_and_nebula_mask(
    plane: np.ndarray,
    star_snr: float = 3.5,
    dilate_px: int = 4,
) -> np.ndarray:
    """Identify stars, galaxies, and nebulae to exclude from sky background fitting."""
    h, w = plane.shape
    gh, gw = 8, 8
    bh, bw = max(h // gh, 1), max(w // gw, 1)
    sh, sw = min(gh, h // bh), min(gw, w // bw)
    cropped = plane[: sh * bh, : sw * bw].reshape(sh, bh, sw, bw)
    block_low = np.percentile(cropped, 15, axis=(1, 3)).astype(np.float32)
    coarse_bg = ndimage.zoom(block_low, (bh, bw), order=1)
    bg_est = np.full(plane.shape, float(np.median(block_low)), dtype=np.float32)
    bg_est[: coarse_bg.shape[0], : coarse_bg.shape[1]] = coarse_bg

    _, _, hf_noise = estimate_background_noise(plane)
    noise = max(hf_noise, 1e-6)
    bright_mask = (plane - bg_est) > (star_snr * noise)
    if dilate_px > 0:
        bright_mask = ndimage.binary_dilation(bright_mask, iterations=dilate_px)
    return bright_mask


def _design_poly2d(ys: np.ndarray, xs: np.ndarray, degree: int) -> np.ndarray:
    cols = [np.ones_like(xs), xs, ys]
    if degree >= 2:
        cols.extend([xs * xs, xs * ys, ys * ys])
    if degree >= 3:
        cols.extend([xs**3, (xs**2) * ys, xs * (ys**2), ys**3])
    return np.column_stack(cols)


def _eval_poly2d(ys: np.ndarray, xs: np.ndarray, coef: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate 2D polynomial directly without allocating a full-image design matrix."""
    out = coef[0] + coef[1] * xs + coef[2] * ys
    if degree >= 2:
        out = out + coef[3] * (xs * xs) + coef[4] * (xs * ys) + coef[5] * (ys * ys)
    if degree >= 3:
        out = (
            out
            + coef[6] * (xs**3)
            + coef[7] * ((xs * xs) * ys)
            + coef[8] * (xs * (ys * ys))
            + coef[9] * (ys**3)
        )
    return out


def fit_robust_background_2d(
    plane: np.ndarray,
    exclude_mask: np.ndarray | None = None,
    method: str = "poly2",
    grid_n: int = 16,
    n_iter: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a smooth 2D sky surface using asymmetric iteratively-reweighted regression."""
    if method not in ("poly2", "poly3", "rbf"):
        raise ValueError(f"Unsupported background method {method!r}; choose 'poly2', 'poly3', or 'rbf'.")

    h, w = plane.shape
    if exclude_mask is None:
        exclude_mask = build_star_and_nebula_mask(plane)

    _, _, hf_noise = estimate_background_noise(plane)
    hf_noise = max(hf_noise, 1e-6)

    bh, bw = max(h // grid_n, 1), max(w // grid_n, 1)
    node_y: list[float] = []
    node_x: list[float] = []
    node_val: list[float] = []
    for gy in range(grid_n):
        y0 = gy * bh
        y1 = h if gy == grid_n - 1 else (gy + 1) * bh
        for gx in range(grid_n):
            x0 = gx * bw
            x1 = w if gx == grid_n - 1 else (gx + 1) * bw
            cell = plane[y0:y1, x0:x1]
            cmask = exclude_mask[y0:y1, x0:x1]
            sky_pix = cell[~cmask]
            if sky_pix.size < 0.25 * cell.size:
                continue
            node_y.append(0.5 * (y0 + y1))
            node_x.append(0.5 * (x0 + x1))
            node_val.append(float(np.percentile(sky_pix, 35)))

    if len(node_val) < 12:
        bg_const = np.full(plane.shape, float(np.percentile(plane, 15)), dtype=np.float32)
        return bg_const, np.zeros(plane.shape, dtype=bool)

    ny = np.array(node_y, dtype=np.float64)
    nx = np.array(node_x, dtype=np.float64)
    nv = np.array(node_val, dtype=np.float64)
    y_norm = (2.0 * ny / max(h - 1, 1)) - 1.0
    x_norm = (2.0 * nx / max(w - 1, 1)) - 1.0

    deg = 3 if method == "poly3" else 2
    design = _design_poly2d(y_norm, x_norm, degree=deg)
    weights = np.ones_like(nv)
    coef = np.zeros(design.shape[1], dtype=np.float64)

    for _ in range(n_iter):
        coef, _, _, _ = np.linalg.lstsq(design * weights[:, None], nv * weights, rcond=None)
        res = nv - _eval_poly2d(y_norm, x_norm, coef, degree=deg)
        neg_res = res[res <= np.median(res)]
        scale = max(
            float(np.median(np.abs(neg_res - np.median(neg_res)))) * 1.4826,
            hf_noise * 0.5,
            1e-5,
        )
        w_new = np.ones_like(res)
        pos_out = res > (1.5 * scale)
        neg_out = res < (-3.0 * scale)
        w_new[pos_out] = (1.5 * scale / res[pos_out]) ** 2
        w_new[res > (3.5 * scale)] = 0.0
        w_new[neg_out] = (3.0 * scale / np.abs(res[neg_out])) ** 2
        weights = w_new

    yy = (2.0 * np.arange(h, dtype=np.float64) / max(h - 1, 1)) - 1.0
    xx = (2.0 * np.arange(w, dtype=np.float64) / max(w - 1, 1)) - 1.0
    gx_grid, gy_grid = np.meshgrid(xx, yy)

    if method == "rbf":
        keep = weights > 0.25
        if np.count_nonzero(keep) >= 16:
            pts = np.column_stack([y_norm[keep], x_norm[keep]])
            vals = nv[keep]
            rbf = RBFInterpolator(
                pts,
                vals,
                kernel="thin_plate_spline",
                smoothing=max(len(vals) * (hf_noise**2) * 10.0, 1e-4),
                degree=2,
            )
            cy = np.linspace(-1.0, 1.0, 64)
            cx = np.linspace(-1.0, 1.0, 64)
            cxg, cyg = np.meshgrid(cx, cy)
            c_pred = rbf(np.column_stack([cyg.ravel(), cxg.ravel()])).reshape(64, 64).astype(np.float32)
            bg_surface = ndimage.zoom(c_pred, (h / 64.0, w / 64.0), order=1)[:h, :w]
        else:
            bg_surface = _eval_poly2d(gy_grid, gx_grid, coef, degree=2).astype(np.float32)
    else:
        bg_surface = _eval_poly2d(gy_grid, gx_grid, coef, degree=deg).astype(np.float32)

    return bg_surface, ~exclude_mask


def measure_plane_gradient(plane: np.ndarray, excl_mask: np.ndarray | None = None) -> tuple[float, float]:
    """Measure 8x8 sky peak-to-peak gradient and P90-P10 gradient SNR."""
    _, _, hf = estimate_background_noise(plane)
    hf = max(hf, 1e-8)
    h, w = plane.shape
    bh, bw = max(h // 8, 1), max(w // 8, 1)
    vals: list[float] = []
    for gy in range(8):
        y0, y1 = gy * bh, (h if gy == 7 else (gy + 1) * bh)
        for gx in range(8):
            x0, x1 = gx * bw, (w if gx == 7 else (gx + 1) * bw)
            cell = plane[y0:y1, x0:x1]
            if excl_mask is not None:
                sky = cell[~excl_mask[y0:y1, x0:x1]]
                if sky.size >= 0.25 * cell.size:
                    vals.append(float(np.percentile(sky, 25)))
            else:
                vals.append(float(np.percentile(cell, 25)))
    if len(vals) < 4:
        return 0.0, 0.0
    arr = np.array(vals, dtype=np.float64)
    ptp = float(np.max(arr) - np.min(arr))
    p90_10 = float(np.percentile(arr, 90) - np.percentile(arr, 10))
    return round(ptp, 6), round(float(p90_10 / hf), 4)


def correct_background(
    img: np.ndarray,
    is_bayer: bool = True,
    bayerpat: str = "RGGB",
    method: str = "poly2",
    target_pedestal: float | None = None,
    clip_negative: bool = False,
) -> BackgroundResult:
    """Model and subtract spatial sky gradients on 2D Bayer or 3D RGB without mutating `img`.

    When `target_pedestal` is None, each channel retains its median background level
    so linear photometry and zero-mean noise stay undisturbed while spatial gradients
    are flattened. Passing a float `target_pedestal` (e.g., 0.02) also neutralizes
    chromatic sky offset across channels.
    """
    work = img.astype(np.float32, copy=True)

    if work.ndim == 2 and is_bayer:
        planes = split_rggb_bayer(work, bayerpat=bayerpat)
        excl_mask = build_star_and_nebula_mask(planes["G1"])
        pre_ptp, pre_snr = measure_plane_gradient(planes["G1"], excl_mask=excl_mask)

        corr_planes: dict[str, np.ndarray] = {}
        bg_planes: dict[str, np.ndarray] = {}
        med_before: dict[str, float] = {}
        med_after: dict[str, float] = {}

        for k, pl in planes.items():
            med_before[k] = round(float(np.median(pl)), 6)
            bg_mod, _ = fit_robust_background_2d(pl, exclude_mask=excl_mask, method=method)
            bg_planes[k] = bg_mod
            anchor = float(target_pedestal) if target_pedestal is not None else float(np.median(bg_mod))
            corr_pl = (pl - bg_mod + np.float32(anchor)).astype(np.float32)
            if clip_negative:
                corr_pl = np.clip(corr_pl, 0.0, None)
            corr_planes[k] = corr_pl
            med_after[k] = round(float(np.median(corr_pl)), 6)

        post_ptp, post_snr = measure_plane_gradient(corr_planes["G1"], excl_mask=excl_mask)
        corrected = merge_rggb_bayer(corr_planes, bayerpat=bayerpat)
        bg_model = merge_rggb_bayer(bg_planes, bayerpat=bayerpat)
        return BackgroundResult(
            corrected=corrected,
            background_model=bg_model,
            sky_mask=~excl_mask,
            source_mask=excl_mask,
            method=method,
            pre_gradient_ptp=pre_ptp,
            post_gradient_ptp=post_ptp,
            pre_gradient_snr=pre_snr,
            post_gradient_snr=post_snr,
            channel_medians_before=med_before,
            channel_medians_after=med_after,
            negative_pixel_count=int(np.count_nonzero(corrected < 0.0)),
        )

    if work.ndim == 3:
        ch_first = work.shape[0] in (3, 4) and work.shape[1] > 16
        rgb = np.transpose(work, (1, 2, 0)) if ch_first else work
        g_plane = rgb[..., 1]
        excl_mask = build_star_and_nebula_mask(g_plane)
        pre_ptp, pre_snr = measure_plane_gradient(g_plane, excl_mask=excl_mask)

        corr_rgb = np.empty_like(rgb)
        bg_rgb = np.empty_like(rgb)
        med_before = {}
        med_after = {}
        names = ["R", "G", "B"]

        for c in range(3):
            ch = rgb[..., c]
            med_before[names[c]] = round(float(np.median(ch)), 6)
            bg_mod, _ = fit_robust_background_2d(ch, exclude_mask=excl_mask, method=method)
            bg_rgb[..., c] = bg_mod
            anchor = float(target_pedestal) if target_pedestal is not None else float(np.median(bg_mod))
            corr_ch = (ch - bg_mod + np.float32(anchor)).astype(np.float32)
            if clip_negative:
                corr_ch = np.clip(corr_ch, 0.0, None)
            corr_rgb[..., c] = corr_ch
            med_after[names[c]] = round(float(np.median(corr_ch)), 6)

        post_ptp, post_snr = measure_plane_gradient(corr_rgb[..., 1], excl_mask=excl_mask)
        corr_out = np.transpose(corr_rgb, (2, 0, 1)) if ch_first else corr_rgb
        bg_out = np.transpose(bg_rgb, (2, 0, 1)) if ch_first else bg_rgb

        return BackgroundResult(
            corrected=corr_out.astype(np.float32, copy=False),
            background_model=bg_out.astype(np.float32, copy=False),
            sky_mask=~excl_mask,
            source_mask=excl_mask,
            method=method,
            pre_gradient_ptp=pre_ptp,
            post_gradient_ptp=post_ptp,
            pre_gradient_snr=pre_snr,
            post_gradient_snr=post_snr,
            channel_medians_before=med_before,
            channel_medians_after=med_after,
            negative_pixel_count=int(np.count_nonzero(corr_out < 0.0)),
        )

    raise ValueError(f"Unsupported array shape for background correction: {work.shape}")
