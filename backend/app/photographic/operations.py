"""Conservative photographic enhancement operations preserving astronomical fidelity."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from app.processing.background import build_star_and_nebula_mask, correct_background
from app.processing.stars import estimate_background_noise


def _compute_luminance(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float32, copy=False)
    return (0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]).astype(np.float32)


def _apply_luminance_ratio(img: np.ndarray, old_lum: np.ndarray, new_lum: np.ndarray) -> np.ndarray:
    """Apply smooth luminance transformation without shifting RGB chromatic ratios."""
    if img.ndim == 2:
        return np.clip(new_lum, 0.0, 1.0).astype(np.float32)
    scale = np.where(old_lum > 1e-4, new_lum / np.maximum(old_lum, 1e-4), 1.0)
    # Tightly bound per-pixel scale to avoid amplify-clipping noise spikes or chromatic saturation shifts
    scale = np.clip(scale, 0.25, 2.5).astype(np.float32)
    out = np.clip(img * scale[..., None], 0.0, 1.0).astype(np.float32)
    # For near-zero dark pixels where ratio isn't informative, apply direct delta gently
    low_mask = old_lum <= 1e-4
    if np.any(low_mask):
        delta = np.clip(new_lum - old_lum, -0.1, 0.25).astype(np.float32)
        out[low_mask] = np.clip(img[low_mask] + delta[low_mask, None], 0.0, 1.0)
    return out


def reduce_noise_photographic(
    img: np.ndarray,
    *,
    strength: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Star- and detail-protected edge-preserving bilateral noise reduction."""
    s = float(np.clip(strength, 0.0, 1.0))
    lum = _compute_luminance(img)
    _, _, hf = estimate_background_noise(lum)
    # Build crisp compact-source protection mask so faint stars & narrow filaments keep >= 92% flux
    star_mask = build_star_and_nebula_mask(lum, star_snr=4.2, dilate_px=2)
    # Smooth protection transition: 0.10 blend weight inside bright stars, 1.0 * s in background/shadow
    blend = np.where(star_mask, 0.12 * s, s).astype(np.float32)

    sig_color = max(min((0.9 + 1.4 * s) * hf, 0.08), 2e-4)
    sig_space = 1.6 + 1.4 * s

    if img.ndim == 2:
        filtered = cv2.bilateralFilter(img.astype(np.float32, copy=False), d=5, sigmaColor=sig_color, sigmaSpace=sig_space)
        out = img * (1.0 - blend) + filtered * blend
        del filtered
    else:
        filtered = np.empty_like(img, dtype=np.float32)
        for c in range(3):
            filtered[..., c] = cv2.bilateralFilter(
                img[..., c].astype(np.float32, copy=False),
                d=5,
                sigmaColor=sig_color,
                sigmaSpace=sig_space,
            )
        out = img * (1.0 - blend[..., None]) + filtered * blend[..., None]
        del filtered

    del lum, star_mask, blend
    return np.clip(out, 0.0, 1.0).astype(np.float32), {
        "strength": round(s, 3),
        "sigma_color": round(float(sig_color), 5),
        "star_protection": True,
    }


def correct_photographic_background(
    img: np.ndarray,
    *,
    strength: float,
    image_category: str,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any] | None, str | None]:
    """Sky-protected background/vignetting flattening respecting nebulae and bright lunar frames."""
    if image_category in ("MOON_PLANETARY", "UNSUPPORTED_NON_ASTRONOMICAL"):
        return img, None, None, f"Skipped on {image_category}: frame lacks dark-sky reference."

    lum = _compute_luminance(img)
    frame_med = float(np.median(lum))
    source_mask = build_star_and_nebula_mask(lum, star_snr=3.5, dilate_px=4)
    sky_fraction = float(np.mean(~source_mask))
    del source_mask, lum

    if frame_med > 0.35 or sky_fraction < 0.22:
        return (
            img,
            None,
            None,
            f"Skipped because unobstructed dark-sky fraction ({sky_fraction * 100:.1f}%) is too small to model illumination without harming extended target signal.",
        )

    bg_res = correct_background(
        img,
        is_bayer=False,
        method="poly2",
        target_pedestal=None,
        clip_negative=True,
    )
    s = float(np.clip(strength, 0.0, 1.0))
    blended = np.clip(img * (1.0 - s) + np.clip(bg_res.corrected, 0.0, 1.0) * s, 0.0, 1.0).astype(
        np.float32
    )
    model = bg_res.background_model
    del bg_res
    return blended, model, {"strength": round(s, 3), "method": "poly2", "sky_fraction": round(sky_fraction, 3)}, None


def adjust_photographic_exposure(
    img: np.ndarray,
    *,
    strength: float,
) -> tuple[np.ndarray, dict[str, Any] | None, str | None]:
    """Highlight-safe shadow/midtone exposure lift preserving bright cores from clipping."""
    lum = _compute_luminance(img)
    max_rgb = np.max(img, axis=2) if img.ndim == 3 else lum
    clip_frac = float(np.mean(max_rgb >= 0.985))
    p50 = float(np.median(lum))
    p95 = float(np.percentile(lum, 95.0))
    p99 = float(np.percentile(lum, 99.0))

    if clip_frac > 0.025 or p95 > 0.82 or p99 >= 0.97:
        del lum, max_rgb
        return (
            img,
            None,
            f"Skipped positive exposure adjustment to protect highlights (clipped={clip_frac * 100:.2f}%, P95={p95:.2f}).",
        )

    if p50 > 0.28 and p95 > 0.55:
        del lum, max_rgb
        return (
            img,
            None,
            f"Skipped exposure lift because image tonal midpoint is already well-exposed (median={p50:.2f}).",
        )

    # Smooth highlight-compressed midtone/shadow lift: y = x + g * x * (1 - x)^2
    s = float(np.clip(strength, 0.0, 1.0))
    # Auto-scale headroom conservatively based on P99 headroom
    headroom = max(0.0, 0.94 - p99)
    gain = min(0.85 * s, 1.8 * headroom) if headroom > 0.05 else 0.20 * s
    if gain < 0.04:
        del lum, max_rgb
        return img, None, "Skipped exposure lift due to tight highlight headroom."

    # Keep shadow floor anchored gently to avoid raising dark sky gray wash
    shadow_weight = np.clip((lum - 0.015) / 0.12, 0.0, 1.0)
    new_lum = np.clip(lum + gain * shadow_weight * lum * ((1.0 - lum) ** 1.6), 0.0, 1.0).astype(np.float32)
    out = _apply_luminance_ratio(img, lum, new_lum)
    del lum, max_rgb, shadow_weight, new_lum
    return out, {"strength": round(s, 3), "effective_gain": round(gain, 3), "input_median": round(p50, 3)}, None


def balance_photographic_color(
    img: np.ndarray,
    *,
    strength: float,
    image_category: str,
) -> tuple[np.ndarray, dict[str, Any] | None, str | None]:
    """Damped color-channel balancing neutralizing sky background tint without shifting nebulae."""
    if img.ndim == 2 or img.shape[2] < 3:
        return img, None, "Skipped color balance on single-channel grayscale image."

    lum = _compute_luminance(img)
    s = float(np.clip(strength, 0.0, 1.0))

    if image_category not in ("MOON_PLANETARY", "UNSUPPORTED_NON_ASTRONOMICAL") and float(np.median(lum)) <= 0.35:
        # Dark-sky background neutralization: match R/G/B sky medians outside stars & nebulae
        source_mask = build_star_and_nebula_mask(lum, star_snr=3.5, dilate_px=4)
        sky_mask = ~source_mask
        if int(np.count_nonzero(sky_mask)) >= 256:
            meds = np.median(img[sky_mask], axis=0)
            target = float(np.median(meds))
            shifts = (target - meds) * (0.65 * s)
            # Tightly clamp shift to prevent introducing unnatural tints or crushing sky zero
            shifts = np.clip(shifts, -0.06, 0.06).astype(np.float32)
            max_shift = float(np.max(np.abs(shifts)))
            del source_mask, sky_mask, lum
            if max_shift < 0.002:
                return img, None, "Skipped color balance because RGB channels are already neutral."
            # Do not shift highlights equally; protect bright nebula & star cores gently
            out = np.clip(img + shifts[None, None, :] * (1.0 - 0.6 * img), 0.0, 1.0).astype(np.float32)
            return out, {"method": "sky_neutralization", "channel_shifts": [round(float(x), 4) for x in shifts]}, None
        del source_mask, sky_mask

    # Gentle damped gray-world scaling for Moon/bright scenes (strictly clamped [0.90, 1.12])
    means = np.mean(img[::2, ::2], axis=(0, 1))
    ref = float(np.median(means))
    raw_gains = np.where(means > 1e-4, ref / np.maximum(means, 1e-4), 1.0)
    gains = np.clip(1.0 + (raw_gains - 1.0) * (0.35 * s), 0.90, 1.12).astype(np.float32)
    del lum
    if float(np.max(np.abs(gains - 1.0))) < 0.008:
        return img, None, "Skipped color balance because RGB balance is already close to neutral."
    out = np.clip(img * gains[None, None, :], 0.0, 1.0).astype(np.float32)
    return out, {"method": "damped_gain_clamp", "gains": [round(float(g), 4) for g in gains]}, None


def enhance_photographic_contrast(
    img: np.ndarray,
    *,
    strength: float,
) -> tuple[np.ndarray, dict[str, Any] | None, str | None]:
    """Restrained midtone S-curve contrast preserving shadow floor & highlight ceiling."""
    lum = _compute_luminance(img)
    p05, p50, p95, p99 = np.percentile(lum, [5.0, 50.0, 95.0, 99.0])
    dr = float(p99 - p05)
    max_rgb = np.max(img, axis=2) if img.ndim == 3 else lum
    clip_frac = float(np.mean(max_rgb >= 0.985))
    del max_rgb

    if clip_frac > 0.03:
        del lum
        return img, None, f"Skipped contrast stretch because highlights are already clipped ({clip_frac * 100:.2f}%)."

    if dr > 0.72:
        del lum
        return img, None, f"Skipped contrast boost because tonal span (P5-P99={dr:.2f}) is already high."

    s = float(np.clip(strength, 0.0, 1.0))
    span = max(float(p95 - p05), 0.12)
    norm_u = np.clip((lum - p05) / span, 0.0, 1.0)
    # Gentle cosine S-curve centered around midtone without pulling highlights into 1.0 saturation
    s_curve = p05 + span * (0.5 - 0.5 * np.cos(np.pi * norm_u))
    # Blend very conservatively only over mid-high range while preserving deep sky anchor
    new_lum = np.clip(lum * (1.0 - 0.45 * s) + s_curve * (0.45 * s), 0.0, 1.0).astype(np.float32)
    out = _apply_luminance_ratio(img, lum, new_lum)
    del lum, norm_u, s_curve, new_lum
    return out, {"strength": round(s, 3), "input_dr_span": round(dr, 3)}, None


def sharpen_photographic_conservative(
    img: np.ndarray,
    *,
    strength: float,
) -> tuple[np.ndarray, dict[str, Any] | None, str | None]:
    """Halo-suppressed, noise-gated conservative luminance sharpening."""
    lum = _compute_luminance(img)
    _, _, hf = estimate_background_noise(lum)
    if hf > 0.025 and strength <= 0.35:
        del lum
        return (
            img,
            None,
            f"Skipped sharpening because high-frequency noise ({hf:.4f}) risks amplifying background grain.",
        )

    blurred = ndimage.gaussian_filter(lum, sigma=1.1, mode="mirror")
    detail = lum - blurred
    del blurred

    # Noise gate: do not sharpen sub-threshold background grain
    gate = np.clip((np.abs(detail) - 1.8 * hf) / max(1.8 * hf, 0.005), 0.0, 1.0)
    # Halo protection: attenuate undershoot (dark rings around stars) & bright saturation peaks
    detail_clamped = np.clip(detail, -0.025, 0.055)
    bright_protect = np.clip((0.92 - lum) / 0.25, 0.0, 1.0)

    s = float(np.clip(strength, 0.0, 1.0))
    # Cap actual sharpening multiplier conservatively so acutance improves without ringing
    amount = 0.55 * s
    new_lum = np.clip(lum + amount * gate * bright_protect * detail_clamped, 0.0, 1.0).astype(np.float32)
    out = _apply_luminance_ratio(img, lum, new_lum)
    del lum, detail, gate, detail_clamped, bright_protect, new_lum
    return out, {"strength": round(s, 3), "amount": round(amount, 3), "halo_and_noise_gated": True}, None
