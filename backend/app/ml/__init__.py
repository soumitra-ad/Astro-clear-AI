"""Self-supervised Bayer-domain AI denoising and dataset split utilities (lazy-loaded)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BayerDenoiser": ("app.ml.infer", "BayerDenoiser"),
    "CANONICAL_TARGET_MAP": ("app.ml.splits", "CANONICAL_TARGET_MAP"),
    "MODEL_REGISTRY": ("app.ml.models", "MODEL_REGISTRY"),
    "NAFNetLiteBayer": ("app.ml.models", "NAFNetLiteBayer"),
    "SPLIT_ASSIGNMENT": ("app.ml.splits", "SPLIT_ASSIGNMENT"),
    "TinyUNetBayer": ("app.ml.models", "TinyUNetBayer"),
    "assert_target_disjoint": ("app.ml.splits", "assert_target_disjoint"),
    "bayer_to_4ch": ("app.ml.transforms", "bayer_to_4ch"),
    "build_model": ("app.ml.models", "build_model"),
    "ch4_to_bayer": ("app.ml.transforms", "ch4_to_bayer"),
    "classical_bilateral_bayer": ("app.ml.infer", "classical_bilateral_bayer"),
    "classical_starlet_bayer": ("app.ml.infer", "classical_starlet_bayer"),
    "decode_bayer_asinh": ("app.ml.transforms", "decode_bayer_asinh"),
    "encode_bayer_asinh": ("app.ml.transforms", "encode_bayer_asinh"),
    "get_split_files": ("app.ml.splits", "get_split_files"),
}

if TYPE_CHECKING:
    from app.ml.infer import BayerDenoiser, classical_bilateral_bayer, classical_starlet_bayer
    from app.ml.models import MODEL_REGISTRY, NAFNetLiteBayer, TinyUNetBayer, build_model
    from app.ml.splits import CANONICAL_TARGET_MAP, SPLIT_ASSIGNMENT, assert_target_disjoint, get_split_files
    from app.ml.transforms import bayer_to_4ch, ch4_to_bayer, decode_bayer_asinh, encode_bayer_asinh

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
