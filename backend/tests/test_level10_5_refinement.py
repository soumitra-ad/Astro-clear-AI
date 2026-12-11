"""Level 10.5 scientific refinement tests (fixed-aperture photometry, dense-cluster & Helix trails, defaults)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

EVAL_DIR = Path(__file__).resolve().parents[2] / "evaluation"
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from app.api.schemas import ProcessRequest
from app.processing.metrics import compute_preservation_metrics, measure_fixed_aperture_series
from app.processing.trails import detect_and_mask_trails, inpaint_trail_mask
from app.services.denoiser_service import DenoiserService


def _synthetic_starfield(shape: tuple[int, int] = (512, 512), seed: int = 77) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    img = rng.normal(0.05, 0.0010, shape).astype(np.float32)
    for _ in range(45):
        sy = float(rng.uniform(24, shape[0] - 24))
        sx = float(rng.uniform(24, shape[1] - 24))
        amp = float(rng.uniform(0.04, 0.60))
        img += (amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.9**2))).astype(np.float32)
    return img


def test_fixed_photometry_handles_known_scaling_edges_and_saturation() -> None:
    """Verify controlled stars report exact flux ratios and flag edge/saturated/unmatched sources."""
    shape = (256, 256)
    yy, xx = np.mgrid[0 : shape[0], 0 : shape[1]].astype(np.float32)
    base = np.full(shape, 0.05, dtype=np.float32)

    # Known stars spanning faint, medium, bright regimes + 1 near-edge + 1 saturated star
    stars = [
        (60.0, 60.0, 0.08),
        (100.0, 140.0, 0.22),
        (150.0, 90.0, 0.55),
        (190.0, 180.0, 0.14),
        (128.0, 200.0, 0.35),
        (4.0, 128.0, 0.30),     # near edge -> truncated annulus
        (200.0, 60.0, 1.05),    # saturated >= 0.995 -> excluded
    ]
    for cy, cx, amp in stars:
        base += (amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * 2.0**2))).astype(np.float32)

    # Exact 0.90x scaling above constant sky 0.05 -> must recover 0.9000 exact ratio
    scaled = (0.05 + 0.90 * (base - 0.05)).astype(np.float32)
    # Remove one star in `scaled` completely to verify unmatched source tracking
    scaled[54:67, 54:67] = 0.05

    summary = measure_fixed_aperture_series(base, scaled, is_bayer=True, bayerpat="RGGB")
    assert summary.matched_sources >= 4
    assert summary.edge_truncated_count >= 1
    assert summary.unmatched_before_sources >= 1
    assert summary.flux_ratio_median is not None
    assert 0.88 <= summary.flux_ratio_median <= 0.92
    assert summary.faint_star_flux_ratio is not None
    assert summary.bright_star_flux_ratio is not None
    assert summary.flux_ratio_uncertainty is not None

    # Backend compute_preservation_metrics must match fixed-aperture ratio (never dynamic +16% inflation)
    denoiser = DenoiserService(Path("nonexistent.pt"))
    bilat, _ = denoiser.apply(_synthetic_starfield((256, 256), seed=88), mode="classical_bilateral", bayerpat="RGGB")
    metrics = compute_preservation_metrics(_synthetic_starfield((256, 256), seed=88), bilat, is_bayer=True, bayerpat="RGGB")
    assert metrics.median_star_flux_ratio is not None
    assert 0.93 <= metrics.median_star_flux_ratio <= 1.02


def test_dense_cluster_trail_recovery_and_galaxy_non_false_positive() -> None:
    """Recover a trail crossing a dense globular cluster while rejecting wide galaxy disks."""
    rng = np.random.default_rng(105)
    shape = (640, 640)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    cluster = rng.normal(0.05, 0.0012, shape).astype(np.float32)

    # Dense globular cluster core at center (220 compact overlapping stars within radius 90 px)
    for _ in range(220):
        r = float(rng.exponential(32.0))
        ang = float(rng.uniform(0, 2 * np.pi))
        sy = np.clip(320.0 + r * np.sin(ang), 20.0, shape[0] - 20.0)
        sx = np.clip(320.0 + r * np.cos(ang), 20.0, shape[1] - 20.0)
        amp = float(rng.uniform(0.03, 0.25))
        cluster += (amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * 1.9**2))).astype(np.float32)

    # 1. Clean dense cluster must produce 0 false trails
    det_clean = detect_and_mask_trails(cluster, is_bayer=True, bayerpat="RGGB")
    assert det_clean.trail_detected is False

    # 2. Elongated wide galaxy bulge (length~260, width~42 px) must also produce 0 false trails
    galaxy = rng.normal(0.05, 0.0012, shape).astype(np.float32)
    dx_g = (xx - 320.0) * 0.866 + (yy - 320.0) * 0.5
    dy_g = -(xx - 320.0) * 0.5 + (yy - 320.0) * 0.866
    galaxy += (0.04 * np.exp(-((dx_g / 90.0) ** 2 + (dy_g / 18.0) ** 2))).astype(np.float32)
    det_gal = detect_and_mask_trails(galaxy, is_bayer=True, bayerpat="RGGB")
    assert det_gal.trail_detected is False

    # 3. Diagonal narrow trail cutting directly through dense globular core must be recovered
    d = np.abs((yy - 60.0) * 0.707 - (xx - 60.0) * 0.707)
    t = (yy - 60.0) * 0.707 + (xx - 60.0) * 0.707
    trail_mask_gt = (t >= 0.0) & (t <= 720.0) & (d <= 2.2)
    with_trail = cluster + np.where((t >= 0.0) & (t <= 720.0) & (d <= 4.0), 0.055 * np.exp(-(d**2) / (2.0 * 1.6**2)), 0.0).astype(np.float32)

    det_trail = detect_and_mask_trails(with_trail, is_bayer=True, bayerpat="RGGB")
    assert det_trail.trail_detected is True
    recall = float(np.count_nonzero(det_trail.mask_full & trail_mask_gt)) / float(np.count_nonzero(trail_mask_gt))
    assert recall > 0.85


def test_terminal_fragment_extension_harmonic_convergence_and_denoising_defaults() -> None:
    """Verify broken terminal fragments extend cleanly, inpainting converges, and denoise_mode='off' by default."""
    assert ProcessRequest(upload_id="a" * 32).denoise_mode == "off"

    rng = np.random.default_rng(106)
    shape = (640, 640)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    sky = rng.normal(0.08, 0.0015, shape).astype(np.float32)

    # Long streak + short aligned tail fragment near image edge (gap 40 px)
    d = np.abs((yy - 50.0) * 0.707 - (xx - 50.0) * 0.707)
    t = (yy - 50.0) * 0.707 + (xx - 50.0) * 0.707
    seg = (((t >= 0.0) & (t <= 520.0)) | ((t >= 565.0) & (t <= 645.0))) & (d <= 5.0)
    sig = np.where(seg, 0.06 * np.exp(-(d**2) / (2.0 * 2.2**2)), 0.0).astype(np.float32)
    img = sky + sig

    det = detect_and_mask_trails(img, is_bayer=True, bayerpat="RGGB")
    assert det.trail_detected is True
    # Empirical width + terminal capture must cover into the tail fragment beyond t >= 565
    tail_gt = (t >= 575.0) & (t <= 635.0) & (d <= 2.0)
    assert np.count_nonzero(det.mask_full & tail_gt) > 0

    inp = inpaint_trail_mask(img, det.mask_full, is_bayer=True, bayerpat="RGGB")
    assert np.array_equal(img[~det.mask_full], inp.restored_image[~det.mask_full])
    # Converged interior residual median should lie tightly near 0.080 sky (not bright halo)
    assert abs(float(np.median(inp.restored_image[det.mask_full])) - 0.080) < 0.004
