"""Self-supervised Bayer-domain AI denoising and dataset split utilities."""

from app.ml.infer import BayerDenoiser, classical_bilateral_bayer, classical_starlet_bayer
from app.ml.models import MODEL_REGISTRY, NAFNetLiteBayer, TinyUNetBayer, build_model
from app.ml.splits import CANONICAL_TARGET_MAP, SPLIT_ASSIGNMENT, assert_target_disjoint, get_split_files
from app.ml.transforms import bayer_to_4ch, ch4_to_bayer, decode_bayer_asinh, encode_bayer_asinh

__all__ = [
    "BayerDenoiser",
    "CANONICAL_TARGET_MAP",
    "MODEL_REGISTRY",
    "NAFNetLiteBayer",
    "SPLIT_ASSIGNMENT",
    "TinyUNetBayer",
    "assert_target_disjoint",
    "bayer_to_4ch",
    "build_model",
    "ch4_to_bayer",
    "classical_bilateral_bayer",
    "classical_starlet_bayer",
    "decode_bayer_asinh",
    "encode_bayer_asinh",
    "get_split_files",
]
