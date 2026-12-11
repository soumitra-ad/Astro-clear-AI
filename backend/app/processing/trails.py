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


def _extract_dense_cluster_spine(
    ys_abs: np.ndarray,
    xs_abs: np.ndarray,
    snr_map_b: np.ndarray,
    scale_b: float,
    min_seed_diag_px: float,
    max_perp_std_px: float,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float, float, float] | None:
    """Recover a narrow linear trail piercing a dense star cluster without accepting wide galaxies."""
    yc0 = ys_abs - float(np.mean(ys_abs))
    xc0 = xs_abs - float(np.mean(xs_abs))
    ev0, _ = np.linalg.eigh(np.cov(xc0, yc0))
    elong0 = math.sqrt(max(float(ev0[1]), 1e-6) / max(float(ev0[0]), 1e-6))
    # Require noticeable global axis dominance before spine search
    if elong0 < 4.0:
        return None

    # Deterministic coarse-to-fine projection histogram (immune to off-axis cluster stars that tilt PCA)
    band_bin = max(10.0 / scale_b, 2.0)
    best_count = -1
    best_theta = 0.0
    best_offset = 0.0
    for deg in np.linspace(0.0, 177.0, 60):
        th = math.radians(float(deg))
        nx, ny = -math.sin(th), math.cos(th)
        d = xc0 * nx + yc0 * ny
        d_min = float(np.min(d))
        bins = int(math.ceil((float(np.max(d)) - d_min) / band_bin)) + 1
        idx = np.clip(((d - d_min) / band_bin).astype(np.int32), 0, max(bins - 1, 0))
        counts = np.bincount(idx, minlength=max(bins, 1))
        pk = int(np.argmax(counts))
        c_val = int(counts[pk])
        if c_val > best_count:
            best_count = c_val
            best_theta = th
            best_offset = d_min + (pk + 0.5) * band_bin

    # Fine angular refinement (+/- 3 deg at 0.25 deg resolution)
    fine_band = max(8.0 / scale_b, 1.5)
    for deg_off in np.linspace(-3.0, 3.0, 25):
        th = best_theta + math.radians(float(deg_off))
        nx, ny = -math.sin(th), math.cos(th)
        d = xc0 * nx + yc0 * ny
        d_min = float(np.min(d))
        bins = int(math.ceil((float(np.max(d)) - d_min) / fine_band)) + 1
        idx = np.clip(((d - d_min) / fine_band).astype(np.int32), 0, max(bins - 1, 0))
        counts = np.bincount(idx, minlength=max(bins, 1))
        pk = int(np.argmax(counts))
        c_val = int(counts[pk])
        if c_val > best_count:
            best_count = c_val
            best_theta = th
            best_offset = d_min + (pk + 0.5) * fine_band

    vx, vy = math.cos(best_theta), math.sin(best_theta)
    nx, ny = -vy, vx
    d0 = xc0 * nx + yc0 * ny
    in_init = np.abs(d0 - best_offset) <= (12.0 / scale_b)
    if int(np.count_nonzero(in_init)) < 12:
        return None
    cy = float(np.mean(ys_abs[in_init]))
    cx = float(np.mean(xs_abs[in_init]))

    # Two-step SNR-weighted PCA polish strictly inside 10 full-res px corridor
    in_mask = in_init
    for tol_full in (12.0, 10.0):
        d_perp_px = np.abs(-(xs_abs - cx) * vy + (ys_abs - cy) * vx) * scale_b
        next_mask = d_perp_px <= tol_full
        if int(np.count_nonzero(next_mask)) < 12:
            return None
        in_mask = next_mask
        ys_in = ys_abs[in_mask]
        xs_in = xs_abs[in_mask]
        w = np.clip(snr_map_b[ys_in, xs_in], 1.0, 25.0)
        w_sum = float(np.sum(w))
        cy = float(np.sum(ys_in * w) / w_sum)
        cx = float(np.sum(xs_in * w) / w_sum)
        dy_c = ys_in - cy
        dx_c = xs_in - cx
        cov_w = np.array(
            [
                [np.sum(w * dx_c * dx_c) / w_sum, np.sum(w * dx_c * dy_c) / w_sum],
                [np.sum(w * dx_c * dy_c) / w_sum, np.sum(w * dy_c * dy_c) / w_sum],
            ],
            dtype=np.float64,
        )
        _, evec = np.linalg.eigh(cov_w)
        mv = evec[:, 1]
        vx, vy = float(mv[0]), float(mv[1])

    ys_core = ys_abs[in_mask]
    xs_core = xs_abs[in_mask]
    inlier_ratio = float(ys_core.size) / float(ys_abs.size)
    # A wide galaxy/nebula blob has low spine concentration compared to a streak + sparse overlapping cluster stars
    if inlier_ratio < 0.48:
        return None

    dy_c = ys_core - cy
    dx_c = xs_core - cx
    ev_c, _ = np.linalg.eigh(np.cov(dx_c, dy_c))
    elong_c = math.sqrt(max(float(ev_c[1]), 1e-6) / max(float(ev_c[0]), 1e-6))
    perp_c = math.sqrt(max(float(ev_c[0]), 1e-6)) * scale_b
    if elong_c < 14.0 or perp_c > min(6.5, max_perp_std_px):
        return None

    proj_t = dx_c * vx + dy_c * vy
    span_bin = float(np.max(proj_t) - np.min(proj_t))
    if span_bin < min_seed_diag_px:
        return None

    # Sharp cross-sectional contrast check: ridge SNR at +/-16 full px flanks must drop sharply below centerline SNR
    h_b, w_b = snr_map_b.shape
    t_samples = np.linspace(float(np.min(proj_t)), float(np.max(proj_t)), 48)
    cen_vals = []
    flank_vals = []
    for ts in t_samples:
        sy = int(round(cy + ts * vy))
        sx = int(round(cx + ts * vx))
        if 0 <= sy < h_b and 0 <= sx < w_b:
            cen_vals.append(float(snr_map_b[sy, sx]))
        for sign in (-1.0, 1.0):
            fy = int(round(cy + ts * vy + sign * (16.0 / scale_b) * vx))
            fx = int(round(cx + ts * vx - sign * (16.0 / scale_b) * vy))
            if 0 <= fy < h_b and 0 <= fx < w_b:
                flank_vals.append(float(snr_map_b[fy, fx]))
    if not cen_vals or not flank_vals:
        return None
    med_cen = float(np.median(cen_vals))
    med_flank = float(np.median(flank_vals))
    if med_cen < 3.0 or med_flank > 0.35 * med_cen:
        return None

    return ys_core, xs_core, float(np.mean(ys_core)), float(np.mean(xs_core)), vy, vx, elong_c, perp_c


def _estimate_empirical_half_width(
    snr_map_b: np.ndarray,
    cy_f: float,
    cx_f: float,
    vy: float,
    vx: float,
    t0_f: float,
    t1_f: float,
    scale_b: float,
    base_half_w: float,
    p90_snr: float,
) -> float:
    """Measure streak shoulder extent in ridge SNR map so wide bright trails get full margin."""
    half_w = float(base_half_w) + (3.0 if p90_snr > 35.0 else 0.0)
    h_b, w_b = snr_map_b.shape
    ts = np.linspace(t0_f, t1_f, 64)
    wing_hw = base_half_w
    for d_full in np.arange(base_half_w, base_half_w + 5.0, 1.0):
        samples = []
        for t in ts:
            for sign in (-1.0, 1.0):
                yf = cy_f + t * vy + sign * d_full * vx
                xf = cx_f + t * vx - sign * d_full * vy
                yb = int(round(yf / scale_b))
                xb = int(round(xf / scale_b))
                if 0 <= yb < h_b and 0 <= xb < w_b:
                    samples.append(float(snr_map_b[yb, xb]))
        if samples and float(np.percentile(samples, 60)) > 1.4:
            wing_hw = float(d_full) + 2.0
    return float(min(max(half_w, wing_hw), base_half_w + 5.0))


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
    star-core exclusion, dense-cluster spine extraction, and collinear segment merging."""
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
    tail_fragments: list[dict[str, Any]] = []
    if n_b > 0:
        slices = ndimage.find_objects(lbl_b)
        min_seed_diag = (0.45 * min_length_px) / scale_b
        min_frag_diag = 10.0
        for idx, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            sh = sl[0].stop - sl[0].start
            sw = sl[1].stop - sl[1].start
            diag_b = math.hypot(sh, sw)
            if diag_b < min_frag_diag:
                continue
            cm = lbl_b[sl] == idx
            ys, xs = np.nonzero(cm)
            ys_abs = ys + sl[0].start
            xs_abs = xs + sl[1].start
            if ys_abs.size < 8:
                continue
            yc, xc = ys_abs - ys_abs.mean(), xs_abs - xs_abs.mean()
            ev, evec = np.linalg.eigh(np.cov(xc, yc))
            elong = math.sqrt(max(float(ev[1]), 1e-6) / max(float(ev[0]), 1e-6))
            perp = math.sqrt(max(float(ev[0]), 1e-6)) * scale_b
            mv = evec[:, 1]

            if diag_b >= min_seed_diag:
                if elong >= 10.0 and perp <= max_perp_std_px:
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
                elif perp > max_perp_std_px:
                    # Recover streaks fused with compact cluster stars along part of their length
                    spine = _extract_dense_cluster_spine(
                        ys_abs,
                        xs_abs,
                        snr_map_b=snr_map_b,
                        scale_b=scale_b,
                        min_seed_diag_px=min_seed_diag,
                        max_perp_std_px=max_perp_std_px,
                    )
                    if spine is not None:
                        ys_c, xs_c, cy_c, cx_c, vy_c, vx_c, _, _ = spine
                        seed_lines.append(
                            {
                                "ys": ys_c,
                                "xs": xs_c,
                                "cy": cy_c,
                                "cx": cx_c,
                                "vy": vy_c,
                                "vx": vx_c,
                                "merged": False,
                            }
                        )
            elif elong >= 6.0 and perp <= min(6.0, max_perp_std_px):
                tail_fragments.append(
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

        # Absorb shorter aligned tail fragments only if they lie near the validated trajectory
        ys_cur = np.concatenate(ys_list)
        xs_cur = np.concatenate(xs_list)
        t_cur = (xs_cur - s1["cx"]) * s1["vx"] + (ys_cur - s1["cy"]) * s1["vy"]
        t_lo = float(np.min(t_cur)) * scale_b
        t_hi = float(np.max(t_cur)) * scale_b
        for frag in tail_fragments:
            if frag["merged"]:
                continue
            if abs(s1["vx"] * frag["vx"] + s1["vy"] * frag["vy"]) < cos_tol:
                continue
            d_perp = abs(-(frag["cx"] - s1["cx"]) * s1["vy"] + (frag["cy"] - s1["cy"]) * s1["vx"]) * scale_b
            if d_perp > 12.0:
                continue
            t_f = ((frag["cx"] - s1["cx"]) * s1["vx"] + (frag["cy"] - s1["cy"]) * s1["vy"]) * scale_b
            if (t_lo - 220.0) <= t_f <= (t_hi + 220.0):
                frag["merged"] = True
                ys_list.append(frag["ys"])
                xs_list.append(frag["xs"])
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
        half_w = _estimate_empirical_half_width(
            snr_map_b,
            cy_f=cy_f,
            cx_f=cx_f,
            vy=vy,
            vx=vx,
            t0_f=t0_f,
            t1_f=t1_f,
            scale_b=scale_b,
            base_half_w=float(mask_dilate_full_px),
            p90_snr=cand.p90_snr,
        )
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
    n_iters: int = 90,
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
