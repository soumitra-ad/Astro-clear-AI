"""Satellite and aircraft trail detection and Bayer-aware harmonic inpainting."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from scipy import ndimage

from app.processing.bayer import merge_rggb_bayer, split_rggb_bayer
from app.processing.stars import estimate_background_noise


@dataclass
class TrailCandidate:
    """Detected linear streak geometry, SNR, and confidence metadata."""

    trail_id: int
    length_px: float
    elongation: float
    perp_std_px: float
    line_rms_px: float
    continuity: float
    mean_snr: float
    p90_snr: float
    angle_deg: float
    half_width_px: float
    confidence: float
    bbox_full: tuple[int, int, int, int]
    masked_pixel_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TrailDetectionResult:
    """Output of multi-scale collinear-merged trail detection."""

    trail_detected: bool
    trail_count: int
    max_confidence: float
    candidates: list[TrailCandidate] = field(default_factory=list)
    mask_full: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    masked_pixel_count: int = 0
    masked_pct: float = 0.0


@dataclass
class TrailRemovalResult:
    """Output and region provenance of Bayer-safe harmonic trail removal."""

    restored_image: np.ndarray
    trail_mask: np.ndarray
    reconstructed_mask: np.ndarray
    reconstructed_pixel_count: int
    reconstructed_pct: float
    per_channel_reconstructed_counts: dict[str, int]
    reconstructed_regions: list[dict[str, Any]]
    method: str


def _build_star_spike_exclusion(plane: np.ndarray, noise: float) -> np.ndarray:
    """Exclude compact bright star cores so crossing stars or diffraction spikes don't form false trails."""
    med = float(np.median(plane))
    bright_cores = plane > (med + 25.0 * noise)
    lbl, n = ndimage.label(bright_cores, structure=np.ones((3, 3), dtype=int))
    excl = np.zeros(plane.shape, dtype=bool)
    if n > 0:
        counts = np.bincount(lbl.ravel())[1:]
        slices = ndimage.find_objects(lbl)
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sh = sl[0].stop - sl[0].start
            sw = sl[1].stop - sl[1].start
            if max(sh, sw) <= 22 and counts[idx - 1] >= 2:
                excl[sl] |= lbl[sl] == idx
        excl = ndimage.binary_dilation(excl, iterations=1)
    return excl


def _compute_confidence(
    length_px: float,
    elongation: float,
    continuity: float,
    mean_snr: float,
    p90_snr: float,
) -> float:
    """Compute a deterministic [0, 1] confidence score from geometric & SNR evidence."""
    s_snr = min(1.0, max(0.0, (p90_snr - 3.5) / 15.0))
    s_mean = min(1.0, max(0.0, (mean_snr - 3.5) / 6.0))
    s_cont = min(1.0, max(0.0, (continuity - 0.40) / 0.55))
    s_elong = min(1.0, max(0.0, (elongation - 12.0) / 30.0))
    s_len = min(1.0, max(0.0, (length_px - 200.0) / 800.0))
    score = 0.30 * s_snr + 0.20 * s_mean + 0.25 * s_cont + 0.15 * s_elong + 0.10 * s_len
    return round(float(min(0.999, max(0.05, score))), 4)


def _analyze_linear_component(
    trail_id: int,
    ys: np.ndarray,
    xs: np.ndarray,
    snr_vals: np.ndarray,
    scale: float,
    min_length_px: float,
    min_elongation: float,
    max_perp_std_px: float,
) -> tuple[TrailCandidate, float, float, float, float, float, float] | None:
    if ys.size < 20:
        return None
    ym = float(np.mean(ys))
    xm = float(np.mean(xs))
    yc = ys - ym
    xc = xs - xm
    cov = np.cov(xc, yc)
    evals, evecs = np.linalg.eigh(cov)
    lam_min = max(float(evals[0]), 1e-6)
    lam_max = max(float(evals[1]), 1e-6)
    elong = math.sqrt(lam_max / lam_min)
    perp_std_full = math.sqrt(lam_min) * scale

    if elong < min_elongation or perp_std_full > max_perp_std_px:
        return None

    major_vec = evecs[:, 1]
    minor_vec = evecs[:, 0]
    proj_major = xc * major_vec[0] + yc * major_vec[1]
    proj_minor = xc * minor_vec[0] + yc * minor_vec[1]
    t_min = float(np.min(proj_major))
    t_max = float(np.max(proj_major))
    span = t_max - t_min
    span_full = span * scale
    if span_full < min_length_px:
        return None

    line_rms_full = float(np.sqrt(np.mean(proj_minor**2))) * scale
    n_bins = max(int(span / 4.0), 8)
    bins = np.linspace(t_min, t_max, n_bins + 1)
    hist, _ = np.histogram(proj_major, bins=bins)
    continuity = float(np.count_nonzero(hist > 0) / float(n_bins))

    if continuity < 0.45 or line_rms_full > max_perp_std_px * 1.25:
        return None

    mean_snr = float(np.mean(snr_vals))
    p90_snr = float(np.percentile(snr_vals, 90))
    if perp_std_full > 6.5 and p90_snr < 8.0:
        return None

    angle_deg = math.degrees(math.atan2(major_vec[1], major_vec[0]))
    bbox_full = (
        int(np.min(ys) * scale),
        int(np.min(xs) * scale),
        int((np.max(ys) + 1) * scale),
        int((np.max(xs) + 1) * scale),
    )
    conf = _compute_confidence(span_full, elong, continuity, mean_snr, p90_snr)
    cand = TrailCandidate(
        trail_id=trail_id,
        length_px=round(span_full, 2),
        elongation=round(elong, 2),
        perp_std_px=round(perp_std_full, 2),
        line_rms_px=round(line_rms_full, 2),
        continuity=round(continuity, 4),
        mean_snr=round(mean_snr, 2),
        p90_snr=round(p90_snr, 2),
        angle_deg=round(angle_deg, 2),
        half_width_px=0.0,
        confidence=conf,
        bbox_full=bbox_full,
    )
    return cand, ym * scale, xm * scale, float(major_vec[1]), float(major_vec[0]), t_min * scale, t_max * scale


def _paint_ribbon(
    mask: np.ndarray,
    cy: float,
    cx: float,
    vy: float,
    vx: float,
    t0: float,
    t1: float,
    half_w: float,
) -> int:
    h, w = mask.shape
    y_start = max(int(min(cy + t0 * vy, cy + t1 * vy) - half_w - 2), 0)
    y_end = min(int(max(cy + t0 * vy, cy + t1 * vy) + half_w + 3), h)
    x_start = max(int(min(cx + t0 * vx, cx + t1 * vx) - half_w - 2), 0)
    x_end = min(int(max(cx + t0 * vx, cx + t1 * vx) + half_w + 3), w)
    if y_end <= y_start or x_end <= x_start:
        return 0
    yy, xx = np.mgrid[y_start:y_end, x_start:x_end]
    dy = yy - cy
    dx = xx - cx
    proj_t = dx * vx + dy * vy
    perp_d = np.abs(-dx * vy + dy * vx)
    ribbon = (proj_t >= t0) & (proj_t <= t1) & (perp_d <= half_w)
    mask[y_start:y_end, x_start:x_end] |= ribbon
    return int(np.count_nonzero(ribbon))


def detect_and_mask_trails(
    img: np.ndarray,
    is_bayer: bool = True,
    bayerpat: str = "RGGB",
    snr_thresh: float = 3.8,
    min_length_px: float = 240.0,
    min_elongation: float = 12.0,
    max_perp_std_px: float = 10.0,
    mask_dilate_full_px: int = 6,
) -> TrailDetectionResult:
    """Detect satellite/aircraft streaks via high-pass ridge filtering, 2x2 SNR boost,
    star-core exclusion, and collinear segment merging."""
    if img.ndim == 2 and is_bayer:
        planes = split_rggb_bayer(img.astype(np.float32, copy=False), bayerpat=bayerpat)
        plane = 0.5 * (planes["G1"] + planes["G2"])
        scale = 2.0
        full_h, full_w = img.shape
    elif img.ndim == 2:
        plane = img.astype(np.float32, copy=False)
        scale = 1.0
        full_h, full_w = img.shape
    elif img.ndim == 3:
        ch_first = img.shape[0] in (3, 4) and img.shape[1] > 16
        rgb = np.transpose(img, (1, 2, 0)) if ch_first else img
        plane = np.mean(rgb[..., :3], axis=-1).astype(np.float32)
        scale = 1.0
        full_h, full_w = plane.shape
    else:
        raise ValueError(f"Unsupported shape for trail detection: {img.shape}")

    smooth = ndimage.gaussian_filter(plane, sigma=7.0, mode="mirror")
    ridge = plane - smooth
    _, mad_p, hf_p = estimate_background_noise(ridge)
    noise_p = max(hf_p, mad_p, 1e-6)
    star_excl_p = _build_star_spike_exclusion(plane, noise_p)

    hb, wb = (ridge.shape[0] // 2) * 2, (ridge.shape[1] // 2) * 2
    r_bin = 0.25 * (
        ridge[0:hb:2, 0:wb:2]
        + ridge[0:hb:2, 1:wb:2]
        + ridge[1:hb:2, 0:wb:2]
        + ridge[1:hb:2, 1:wb:2]
    )
    se_bin = (
        star_excl_p[0:hb:2, 0:wb:2]
        | star_excl_p[0:hb:2, 1:wb:2]
        | star_excl_p[1:hb:2, 0:wb:2]
        | star_excl_p[1:hb:2, 1:wb:2]
    )
    med_b, mad_b, hf_b = estimate_background_noise(r_bin)
    noise_b = max(hf_b, mad_b, 1e-6)
    scale_b = scale * 2.0

    snr_map_b = (r_bin - med_b) / noise_b
    binary_b = (snr_map_b > snr_thresh) & (~se_bin)
    closed_b = ndimage.binary_closing(binary_b, structure=np.ones((3, 3), dtype=bool))
    lbl_b, n_b = ndimage.label(closed_b, structure=np.ones((3, 3), dtype=int))

    seed_lines: list[dict[str, Any]] = []
    if n_b > 0:
        slices = ndimage.find_objects(lbl_b)
        min_seed_diag = (0.45 * min_length_px) / scale_b
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sh = sl[0].stop - sl[0].start
            sw = sl[1].stop - sl[1].start
            if math.hypot(sh, sw) < min_seed_diag:
                continue
            cm = lbl_b[sl] == idx
            ys, xs = np.nonzero(cm)
            ys_abs = ys + sl[0].start
            xs_abs = xs + sl[1].start
            yc, xc = ys_abs - ys_abs.mean(), xs_abs - xs_abs.mean()
            if ys_abs.size < 8:
                continue
            ev, evec = np.linalg.eigh(np.cov(xc, yc))
            elong = math.sqrt(max(float(ev[1]), 1e-6) / max(float(ev[0]), 1e-6))
            perp = math.sqrt(max(float(ev[0]), 1e-6)) * scale_b
            if elong >= 10.0 and perp <= max_perp_std_px:
                mv = evec[:, 1]
                seed_lines.append(
                    {
                        "ys": ys_abs,
                        "xs": xs_abs,
                        "cy": float(ys_abs.mean()),
                        "cx": float(xs_abs.mean()),
                        "vy": float(mv[1]),
                        "vx": float(mv[0]),
                        "merged": False,
                    }
                )

    # Collinear segment merging (angle diff < 4.5 deg, perpendicular offset <= 16 full-res px)
    groups: list[tuple[np.ndarray, np.ndarray]] = []
    cos_tol = math.cos(math.radians(4.5))
    for i, s1 in enumerate(seed_lines):
        if s1["merged"]:
            continue
        s1["merged"] = True
        ys_list = [s1["ys"]]
        xs_list = [s1["xs"]]
        for j in range(i + 1, len(seed_lines)):
            s2 = seed_lines[j]
            if s2["merged"]:
                continue
            if abs(s1["vx"] * s2["vx"] + s1["vy"] * s2["vy"]) < cos_tol:
                continue
            d_perp = abs(-(s2["cx"] - s1["cx"]) * s1["vy"] + (s2["cy"] - s1["cy"]) * s1["vx"]) * scale_b
            if d_perp <= 16.0:
                s2["merged"] = True
                ys_list.append(s2["ys"])
                xs_list.append(s2["xs"])
        groups.append((np.concatenate(ys_list), np.concatenate(xs_list)))

    candidates: list[TrailCandidate] = []
    mask_full = np.zeros((full_h, full_w), dtype=bool)
    tid = 1
    for ys_g, xs_g in groups:
        snr_vals = snr_map_b[ys_g, xs_g]
        res = _analyze_linear_component(
            tid,
            ys_g,
            xs_g,
            snr_vals,
            scale=scale_b,
            min_length_px=min_length_px,
            min_elongation=min_elongation,
            max_perp_std_px=max_perp_std_px,
        )
        if res is None:
            continue
        cand, cy_f, cx_f, vy, vx, t0_f, t1_f = res
        half_w = float(mask_dilate_full_px) + (3.0 if cand.p90_snr > 35.0 else 0.0)
        cand.half_width_px = half_w
        cand.masked_pixel_count = _paint_ribbon(mask_full, cy_f, cx_f, vy, vx, t0_f, t1_f, half_w=half_w)
        candidates.append(cand)
        tid += 1

    masked_cnt = int(np.count_nonzero(mask_full))
    masked_pct = round((masked_cnt * 100.0) / float(full_h * full_w), 5)
    max_conf = max((c.confidence for c in candidates), default=0.0)

    return TrailDetectionResult(
        trail_detected=len(candidates) > 0,
        trail_count=len(candidates),
        max_confidence=max_conf,
        candidates=candidates,
        mask_full=mask_full,
        masked_pixel_count=masked_cnt,
        masked_pct=masked_pct,
    )


def inpaint_trail_mask(
    img: np.ndarray,
    mask_full: np.ndarray,
    is_bayer: bool = True,
    bayerpat: str = "RGGB",
    n_iters: int = 40,
    candidates: list[TrailCandidate] | None = None,
) -> TrailRemovalResult:
    """Bayer-aware harmonic inpainting strictly inside `mask_full`.

    Processes each Bayer subplane (R, G1, G2, B) independently so mosaic colors
    never bleed, and guarantees every pixel outside `mask_full` remains
    bit-for-bit identical to the input float32 array.
    """
    work = img.astype(np.float32, copy=True)
    reconstructed_mask = mask_full.astype(bool, copy=True)

    if not np.any(reconstructed_mask):
        return TrailRemovalResult(
            restored_image=work,
            trail_mask=reconstructed_mask,
            reconstructed_mask=np.zeros_like(reconstructed_mask, dtype=bool),
            reconstructed_pixel_count=0,
            reconstructed_pct=0.0,
            per_channel_reconstructed_counts={},
            reconstructed_regions=[],
            method="bayer_harmonic_inpainting (no trails masked)",
        )

    def _inpaint_2d(pl: np.ndarray, m: np.ndarray) -> np.ndarray:
        if not np.any(m):
            return pl.copy()
        out = pl.copy()
        valid = (~m).astype(np.float32)
        num = ndimage.uniform_filter(np.where(m, 0.0, pl), size=15, mode="mirror")
        den = ndimage.uniform_filter(valid, size=15, mode="mirror")
        fallback = float(np.median(pl[~m])) if np.any(~m) else 0.0
        init_val = np.where(den > 1e-4, num / np.maximum(den, 1e-4), fallback)
        out[m] = init_val[m]
        kernel = np.array([[0.0, 0.25, 0.0], [0.25, 0.0, 0.25], [0.0, 0.25, 0.0]], dtype=np.float32)
        for _ in range(n_iters):
            smoothed = ndimage.convolve(out, kernel, mode="mirror")
            out[m] = smoothed[m]
        # Guarantee exact preservation outside mask
        out[~m] = pl[~m]
        return out

    per_channel: dict[str, int] = {}
    if work.ndim == 2 and is_bayer:
        planes = split_rggb_bayer(work, bayerpat=bayerpat)
        m_planes = split_rggb_bayer(reconstructed_mask.astype(np.uint8), bayerpat=bayerpat)
        out_planes: dict[str, np.ndarray] = {}
        for k, pl in planes.items():
            mk = m_planes[k] > 0
            per_channel[k] = int(np.count_nonzero(mk))
            out_planes[k] = _inpaint_2d(pl, mk)
        restored = merge_rggb_bayer(out_planes, bayerpat=bayerpat)
        # Preserve exact pixels for any odd-edge border if present
        restored[~reconstructed_mask] = work[~reconstructed_mask]
    elif work.ndim == 2:
        per_channel["L"] = int(np.count_nonzero(reconstructed_mask))
        restored = _inpaint_2d(work, reconstructed_mask)
    elif work.ndim == 3:
        ch_first = work.shape[0] in (3, 4) and work.shape[1] > 16
        restored = work.copy()
        if ch_first:
            for c in range(work.shape[0]):
                per_channel[f"C{c}"] = int(np.count_nonzero(reconstructed_mask))
                restored[c] = _inpaint_2d(work[c], reconstructed_mask)
        else:
            for c in range(work.shape[2]):
                per_channel[f"C{c}"] = int(np.count_nonzero(reconstructed_mask))
                restored[..., c] = _inpaint_2d(work[..., c], reconstructed_mask)
    else:
        raise ValueError(f"Unsupported shape for inpainting: {work.shape}")

    cnt = int(np.count_nonzero(reconstructed_mask))
    total_px = reconstructed_mask.size
    regions = [c.to_dict() for c in candidates] if candidates else []

    return TrailRemovalResult(
        restored_image=restored.astype(np.float32, copy=False),
        trail_mask=reconstructed_mask,
        reconstructed_mask=reconstructed_mask,
        reconstructed_pixel_count=cnt,
        reconstructed_pct=round(cnt * 100.0 / float(total_px), 5),
        per_channel_reconstructed_counts=per_channel,
        reconstructed_regions=regions,
        method=f"bayer_harmonic_inpainting (iters={n_iters})",
    )
