"""Optional denoising mode dispatcher with strict checkpoint compatibility checks."""

from __future__ import annotations

import hashlib
import hmac
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from app.ml.infer import BayerDenoiser

DenoiseMode = Literal["off", "classical_bilateral", "tiny_unet_n2n"]


class CheckpointUnavailableError(RuntimeError):
    """Raised when tiny_unet_n2n is requested without a valid compatible checkpoint."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


class DenoiserService:
    """Manages optional denoising modes without ever silently substituting models."""

    def __init__(
        self,
        checkpoint_path: Path,
        expected_sha256: str | None = None,
        *,
        allow_ml: bool = True,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.expected_sha256 = (expected_sha256 or "").strip().lower() or None
        self.allow_ml = allow_ml
        self._cached_denoiser: BayerDenoiser | None = None

    def get_capabilities(self) -> dict[str, Any]:
        ckpt_ok, reason, meta = self.check_checkpoint()
        return {
            "denoise_modes": {
                "off": {
                    "available": True,
                    "description": "No denoising applied; preserves exact calibrated/background-corrected linear data.",
                },
                "classical_bilateral": {
                    "available": True,
                    "description": "Fast per-Bayer edge-preserving bilateral filter (1.2 sigma_HF).",
                },
                "tiny_unet_n2n": {
                    "available": ckpt_ok,
                    "checkpoint_path": str(self.checkpoint_path) if self.allow_ml else None,
                    "reason": reason,
                    "model_meta": meta if ckpt_ok else None,
                    "description": "Self-supervised Neighbor2Neighbor residual U-Net in noise-normalized asinh Bayer space.",
                },
            }
        }

    def check_checkpoint(self) -> tuple[bool, str, dict[str, Any]]:
        if not self.allow_ml:
            return (
                False,
                "Tiny U-Net AI denoising is disabled in the hosted free deployment profile (512 MB RAM limit). Run locally with ASTROCLEAR_DEPLOYMENT_PROFILE=full to enable.",
                {},
            )
        if not self.checkpoint_path.is_file():
            return (
                False,
                f"Checkpoint not found at {self.checkpoint_path}. Train via scripts/train_and_evaluate_denoiser.py or select 'off' / 'classical_bilateral'.",
                {},
            )
        meta_path = self.checkpoint_path.with_suffix(".json")
        if not meta_path.is_file():
            return (
                False,
                f"Checkpoint metadata sidecar missing at {meta_path}; refusing unverified weights.",
                {},
            )
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("arch") != "tiny_unet":
                return False, f"Incompatible checkpoint architecture {meta.get('arch')!r} (expected 'tiny_unet').", {}
            if meta.get("splits_train_only") is not True:
                return False, "Checkpoint metadata lacks verified splits_train_only=true provenance.", {}
        except Exception as exc:
            return False, f"Failed to parse checkpoint metadata: {exc}", {}

        if self.expected_sha256 is not None:
            try:
                actual_sha = _sha256_file(self.checkpoint_path)
            except OSError as exc:
                return False, f"Failed to read checkpoint for SHA-256 check: {exc}", {}
            if not hmac.compare_digest(actual_sha, self.expected_sha256):
                return (
                    False,
                    "Checkpoint SHA-256 verification failed; refusing unverified weights.",
                    {},
                )

        return True, "Ready", {
            "arch": meta.get("arch"),
            "width": meta.get("width"),
            "params": meta.get("params"),
            "num_train_patches": meta.get("num_train_patches"),
        }

    def apply(
        self,
        img: np.ndarray,
        mode: DenoiseMode,
        bayerpat: str = "RGGB",
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if mode == "off":
            return img, {"mode": "off", "applied": False}

        if img.ndim != 2:
            raise ValueError(
                f"Denoising mode {mode!r} currently operates on 2D Bayer mosaics; got shape {img.shape}."
            )

        if mode == "classical_bilateral":
            from app.ml.infer import classical_bilateral_bayer

            out = classical_bilateral_bayer(img, bayerpat=bayerpat, sigma_mult=1.2)
            return out, {"mode": "classical_bilateral", "applied": True, "sigma_mult": 1.2}

        if mode == "tiny_unet_n2n":
            ok, reason, meta = self.check_checkpoint()
            if not ok:
                raise CheckpointUnavailableError(reason)
            if self._cached_denoiser is None:
                from app.ml.infer import BayerDenoiser

                self._cached_denoiser = BayerDenoiser(self.checkpoint_path)
            out = self._cached_denoiser.denoise_bayer(img, bayerpat=bayerpat)
            return out, {
                "mode": "tiny_unet_n2n",
                "applied": True,
                "checkpoint": self.checkpoint_path.name,
                "model_meta": meta,
            }

        raise ValueError(f"Unsupported denoise_mode={mode!r}")
