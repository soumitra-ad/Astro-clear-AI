#!/usr/bin/env python3
"""Verify an optional Tiny U-Net checkpoint for deployment readiness.

Validates:
1. Checkpoint `.pt` binary and `.json` metadata sidecar exist.
2. Sidecar metadata asserts `arch == "tiny_unet"` and `splits_train_only is True`.
3. Optional SHA-256 hex digest matches the `.pt` binary via constant-time compare.
4. `torch.load(..., weights_only=True)` succeeds and weights load into `build_model()`.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import os
import sys
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import torch  # noqa: E402

from app.ml.models import build_model  # noqa: E402
from app.services.denoiser_service import DenoiserService  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().lower()


def verify_checkpoint(checkpoint_path: Path, expected_sha256: str | None = None) -> dict[str, object]:
    service = DenoiserService(checkpoint_path, expected_sha256=expected_sha256)
    ok, reason, meta = service.check_checkpoint()
    if not ok:
        raise RuntimeError(reason)

    actual_sha = sha256_file(checkpoint_path)
    if expected_sha256 and not hmac.compare_digest(actual_sha, expected_sha256.strip().lower()):
        raise RuntimeError("SHA-256 digest mismatch.")

    meta_full = json.loads(checkpoint_path.with_suffix(".json").read_text(encoding="utf-8"))
    arch = str(meta_full.get("arch", ""))
    width = int(meta_full.get("width", 24))
    model = build_model(arch, width=width)
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()

    return {
        "status": "verified",
        "checkpoint": str(checkpoint_path),
        "sha256": actual_sha,
        "arch": arch,
        "width": width,
        "params": meta.get("params"),
        "splits_train_only": True,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify AstroClear Tiny U-Net checkpoint integrity.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(os.environ.get("ASTROCLEAR_CHECKPOINT_PATH", "checkpoints/tiny_unet_bayer_n2n.pt")),
        help="Path to the Tiny U-Net .pt checkpoint file.",
    )
    parser.add_argument(
        "--expected-sha256",
        type=str,
        default=os.environ.get("ASTROCLEAR_CHECKPOINT_SHA256", "") or None,
        help="Optional expected 64-char lowercase hex SHA-256 digest.",
    )
    args = parser.parse_args()

    try:
        report = verify_checkpoint(args.checkpoint, expected_sha256=args.expected_sha256)
    except Exception as exc:
        print(json.dumps({"status": "unavailable", "error": str(exc)}, indent=2))
        return 1

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
