"""Reversible noise-normalized asinh Bayer tensor transforms."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from app.processing.bayer import merge_rggb_bayer, split_rggb_bayer
from app.processing.stars import estimate_background_noise

ASINH_K = 3.0


@dataclass
class BayerTransformMeta:
    """Per-channel statistics required to invert normalized asinh tensors back to linear FITS."""

    medians: tuple[float, float, float, float]
    sigmas: tuple[float, float, float, float]
    scale_k: float = ASINH_K
    bayerpat: str = "RGGB"


def bayer_to_4ch(img2d: np.ndarray, bayerpat: str = "RGGB") -> np.ndarray:
    """Pack a 2D Bayer mosaic (H, W) into (4, H/2, W/2) float32 [R, G1, G2, B]."""
    planes = split_rggb_bayer(img2d, bayerpat=bayerpat)
    return np.stack([planes["R"], planes["G1"], planes["G2"], planes["B"]], axis=0).astype(np.float32)


def ch4_to_bayer(arr4: np.ndarray, bayerpat: str = "RGGB") -> np.ndarray:
    """Unpack (4, H/2, W/2) [R, G1, G2, B] back to a 2D Bayer mosaic (H, W)."""
    planes = {"R": arr4[0], "G1": arr4[1], "G2": arr4[2], "B": arr4[3]}
    return merge_rggb_bayer(planes, bayerpat=bayerpat)


def encode_bayer_asinh(
    arr4: np.ndarray,
    bayerpat: str = "RGGB",
    scale_k: float = ASINH_K,
) -> tuple[np.ndarray, BayerTransformMeta]:
    """Transform linear (4, h, w) Bayer planes to 5-channel noise-normalized asinh input.

    Channel 5 carries a constant log-noise conditioning map so a single lightweight model
    adapts smoothly from 60 ADU dark skies to 400 ADU moonlit skies.
    """
    _, h, w = arr4.shape
    z = np.empty((5, h, w), dtype=np.float32)
    meds: list[float] = []
    sigs: list[float] = []
    for c in range(4):
        med, _, hf = estimate_background_noise(arr4[c])
        sig = max(hf, 2e-4)
        meds.append(med)
        sigs.append(sig)
        z[c] = np.arcsinh((arr4[c] - np.float32(med)) / np.float32(scale_k * sig))

    mean_sig = float(np.mean(sigs))
    sigma_cond = float(np.clip(math.log10(mean_sig / 0.001), -1.0, 1.5))
    z[4] = sigma_cond

    meta = BayerTransformMeta(
        medians=(meds[0], meds[1], meds[2], meds[3]),
        sigmas=(sigs[0], sigs[1], sigs[2], sigs[3]),
        scale_k=scale_k,
        bayerpat=bayerpat,
    )
    return z, meta


def decode_bayer_asinh(
    z_out: np.ndarray,
    orig_arr4: np.ndarray,
    meta: BayerTransformMeta,
    star_protect_thresh: float = 0.85,
) -> np.ndarray:
    """Analytically invert normalized asinh back to linear Bayer flux.

    Preserves channel sky medians exactly and smoothly retains original observations
    above `star_protect_thresh` near saturation.
    """
    out = np.empty_like(orig_arr4, dtype=np.float32)
    for c in range(4):
        med = np.float32(meta.medians[c])
        sig = np.float32(meta.sigmas[c])
        k = np.float32(meta.scale_k)
        # Clamp z_out safely to avoid sinh overflow
        zc = np.clip(z_out[c], -10.0, 10.0)
        lin = med + (k * sig) * np.sinh(zc)
        # Preserve exact channel sky median so background zero-point does not drift
        out_med = np.float32(np.median(lin))
        lin = lin - (out_med - med)
        out[c] = lin

    if star_protect_thresh < 1.0:
        blend = np.clip((orig_arr4 - star_protect_thresh) / max(1.0 - star_protect_thresh, 1e-4), 0.0, 1.0)
        out = (1.0 - blend) * out + blend * orig_arr4
    return out.astype(np.float32, copy=False)
