"""Safe checkpoint loading, tiled Bayer AI inference, and classical denoisers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy import ndimage

from app.ml.transforms import bayer_to_4ch, ch4_to_bayer, decode_bayer_asinh, encode_bayer_asinh
from app.processing.bayer import merge_rggb_bayer, split_rggb_bayer
from app.processing.stars import estimate_background_noise


def classical_starlet_bayer(
    img: np.ndarray,
    bayerpat: str = "RGGB",
    scales: int = 3,
    thresh_k: tuple[float, ...] = (3.0, 2.0, 1.0),
) -> np.ndarray:
    """Isotropic B3-spline atrous wavelet soft-thresholding per Bayer subplane."""
    planes = split_rggb_bayer(img, bayerpat=bayerpat)
    k1d = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float32) / 16.0
    out: dict[str, np.ndarray] = {}
    for ch, pl in planes.items():
        cur = pl.astype(np.float32)
        details: list[np.ndarray] = []
        for s in range(scales):
            step = 2**s
            ker = np.zeros(4 * step + 1, dtype=np.float32)
            ker[0::step] = k1d
            sm = ndimage.convolve1d(
                ndimage.convolve1d(cur, ker, axis=0, mode="mirror"),
                ker,
                axis=1,
                mode="mirror",
            )
            w = cur - sm
            w_med = float(np.median(w))
            w_sig = float(np.median(np.abs(w - w_med))) * 1.4826
            t = thresh_k[s] * w_sig
            details.append(np.sign(w) * np.maximum(np.abs(w) - t, 0.0))
            cur = sm
        rec = cur.copy()
        for w in details:
            rec += w
        out[ch] = rec.astype(np.float32)
    return merge_rggb_bayer(out, bayerpat=bayerpat)


def classical_bilateral_bayer(
    img: np.ndarray,
    bayerpat: str = "RGGB",
    sigma_mult: float = 1.2,
) -> np.ndarray:
    """Edge-preserving bilateral filter tuned per Bayer subplane."""
    planes = split_rggb_bayer(img, bayerpat=bayerpat)
    out: dict[str, np.ndarray] = {}
    for ch, pl in planes.items():
        _, _, hf = estimate_background_noise(pl)
        out[ch] = cv2.bilateralFilter(
            pl.astype(np.float32),
            d=5,
            sigmaColor=float(max(hf * sigma_mult, 1e-5)),
            sigmaSpace=1.2,
        )
    return merge_rggb_bayer(out, bayerpat=bayerpat)


class BayerDenoiser:
    """Memory-bounded tiled inference wrapper for AstroClear Bayer denoising checkpoints."""

    def __init__(
        self,
        checkpoint_path: Path,
        arch: str | None = None,
        width: int | None = None,
        device: str = "cpu",
    ) -> None:
        import torch
        from app.ml.models import build_model

        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

        meta_path = ckpt_path.with_suffix(".json")
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))

        self.arch = arch or str(meta.get("arch", "nafnet_lite"))
        self.width = int(width or meta.get("width", 24))
        self.meta = meta
        self._torch = torch
        self.device = torch.device(device)

        self.model = build_model(self.arch, width=self.width).to(self.device)
        # Safe weights-only deserialization (prevents arbitrary pickle execution)
        state = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()

    def denoise_bayer(
        self,
        img2d: np.ndarray,
        bayerpat: str = "RGGB",
        tile_size: int = 512,
        overlap: int = 32,
        blend_strength: float = 1.0,
    ) -> np.ndarray:
        """Denoise a 2D Bayer mosaic using overlap-tiled inference in linear [0, 1] scale."""
        torch = self._torch
        if img2d.ndim != 2:
            raise ValueError(f"Expected 2D Bayer mosaic, got shape {img2d.shape}")

        arr4 = bayer_to_4ch(img2d, bayerpat=bayerpat)
        z_5ch, trans_meta = encode_bayer_asinh(arr4, bayerpat=bayerpat)
        _, h, w = z_5ch.shape

        with torch.inference_mode():
            # If image fits comfortably in one tile (padded to mult of 8), run single pass
            if h <= tile_size and w <= tile_size:
                pad_h = (8 - h % 8) % 8
                pad_w = (8 - w % 8) % 8
                inp = np.pad(z_5ch, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
                t_in = torch.from_numpy(inp[None, ...]).to(self.device)
                t_out = self.model(t_in).cpu().numpy()[0, :, :h, :w]
            else:
                t_out = np.zeros((4, h, w), dtype=np.float32)
                weight_acc = np.zeros((1, h, w), dtype=np.float32)
                stride = max(tile_size - overlap, 64)

                # Smooth cosine feathering window inside overlap borders
                wy = np.ones(tile_size, dtype=np.float32)
                wx = np.ones(tile_size, dtype=np.float32)
                if overlap > 0:
                    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)))
                    wy[:overlap] = ramp
                    wy[-overlap:] = ramp[::-1]
                    wx[:overlap] = ramp
                    wx[-overlap:] = ramp[::-1]
                win = np.outer(wy, wx)[None, :, :].astype(np.float32)

                ys = list(range(0, max(1, h - tile_size + 1), stride))
                if ys[-1] + tile_size < h:
                    ys.append(max(0, h - tile_size))
                xs = list(range(0, max(1, w - tile_size + 1), stride))
                if xs[-1] + tile_size < w:
                    xs.append(max(0, w - tile_size))

                for y0 in ys:
                    y1 = min(y0 + tile_size, h)
                    for x0 in xs:
                        x1 = min(x0 + tile_size, w)
                        patch = z_5ch[:, y0:y1, x0:x1]
                        ph, pw = patch.shape[1], patch.shape[2]
                        pad_h = (8 - ph % 8) % 8
                        pad_w = (8 - pw % 8) % 8
                        if pad_h or pad_w:
                            patch_p = np.pad(patch, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
                        else:
                            patch_p = patch
                        pred = self.model(torch.from_numpy(patch_p[None, ...]).to(self.device)).cpu().numpy()[0, :, :ph, :pw]
                        w_slice = win[:, :ph, :pw]
                        t_out[:, y0:y1, x0:x1] += pred * w_slice
                        weight_acc[:, y0:y1, x0:x1] += w_slice

                t_out /= np.maximum(weight_acc, 1e-6)

        lin_out = decode_bayer_asinh(t_out, arr4, trans_meta)
        if 0.0 <= blend_strength < 1.0:
            lin_out = (blend_strength * lin_out + (1.0 - blend_strength) * arr4).astype(np.float32)
        return ch4_to_bayer(lin_out, bayerpat=bayerpat)
