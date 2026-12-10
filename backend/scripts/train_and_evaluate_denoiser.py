#!/usr/bin/env python3
"""
Level 5 — Reproducible Target-Disjoint Neighbor2Neighbor Training & Evaluation.

Trains TinyUNetBayer and NAFNetLiteBayer strictly on calibrated patches from the
14 TRAIN targets, selects the best model on the 4 VAL targets, and evaluates once
on the 4 held-out TEST targets (including an integer-aligned M33 20-frame clean
Bayer reference stack for valid PSNR and SSIM measurement).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from app.ml.infer import BayerDenoiser, classical_bilateral_bayer, classical_starlet_bayer
from app.ml.losses import neighbor2neighbor_loss
from app.ml.models import build_model
from app.ml.splits import CANONICAL_TARGET_MAP, SPLIT_ASSIGNMENT, assert_target_disjoint
from app.ml.transforms import bayer_to_4ch, encode_bayer_asinh
from app.processing import (
    AstroClearPipeline,
    CalibrationEngine,
    PipelineConfig,
    compute_preservation_metrics,
    split_rggb_bayer,
)

DEFAULT_DATASET_ROOT = Path(
    os.environ.get("ASTROCLEAR_DATASET_ROOT", "/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset")
)
DEFAULT_CKPT_DIR = Path(__file__).resolve().parents[1] / "checkpoints"
DEFAULT_EVAL_JSON = Path(__file__).resolve().parents[2] / "docs" / "level5_eval_results.json"


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _extract_train_patches(
    dataset_root: Path,
    pipe: AstroClearPipeline,
    patches_per_frame: int = 12,
    patch_size: int = 256,
    seed: int = 42,
) -> np.ndarray:
    """Extract calibrated, background-corrected 5x256x256 Bayer patches strictly from TRAIN targets."""
    assert_target_disjoint()
    rng = np.random.default_rng(seed)
    cfg = PipelineConfig(
        enable_calibration=True,
        strict_calibration=True,
        enable_background_correction=True,
        background_method="poly2",
        enable_trail_detection=True,
        enable_trail_removal=True,
        enable_quality_assessment=False,
    )

    train_folders = sorted(
        folder for folder, canon in CANONICAL_TARGET_MAP.items() if SPLIT_ASSIGNMENT[canon] == "train"
    )
    all_patches: list[np.ndarray] = []

    for folder in train_folders:
        files = sorted((dataset_root / folder).glob("*.fits"))
        # Pick 2 diverse frames per target (early & late in sequence, e.g. dark vs twilight in Cocoon)
        chosen = [files[0], files[-1]] if len(files) > 1 else [files[0]]
        for fp in chosen:
            assert SPLIT_ASSIGNMENT[CANONICAL_TARGET_MAP[fp.parent.name]] == "train"
            res = pipe.process_file(fp, cfg)
            arr4 = bayer_to_4ch(res.restored_data, "RGGB")
            z_5ch, _ = encode_bayer_asinh(arr4, "RGGB")
            _, h, w = z_5ch.shape

            # Mix center/high-activity crops (nebula/stars) and random sky crops
            for p_idx in range(patches_per_frame):
                if p_idx < 3:
                    y0 = int(rng.integers(max(1, h // 4), max(2, 3 * h // 4 - patch_size)))
                    x0 = int(rng.integers(max(1, w // 4), max(2, 3 * w // 4 - patch_size)))
                else:
                    y0 = int(rng.integers(0, h - patch_size + 1))
                    x0 = int(rng.integers(0, w - patch_size + 1))
                patch = z_5ch[:, y0 : y0 + patch_size, x0 : x0 + patch_size].copy()
                # Random D4 flip/rotation augmentation (preserves spatial independence)
                if rng.random() < 0.5:
                    patch = patch[:, ::-1, :].copy()
                if rng.random() < 0.5:
                    patch = patch[:, :, ::-1].copy()
                all_patches.append(patch)

    gc.collect()
    return np.stack(all_patches, axis=0).astype(np.float32)


def _train_one_model(
    arch: str,
    patches: np.ndarray,
    ckpt_dir: Path,
    epochs: int = 6,
    batch_size: int = 8,
    lr: float = 4e-4,
    width: int = 24,
    gamma: float = 2.0,
    star_weight: float = 0.35,
) -> dict[str, Any]:
    _set_seed(42)
    t0 = time.time()
    model = build_model(arch, width=width)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = patches.shape[0]
    epoch_losses: list[dict[str, float]] = []
    model.train()
    for ep in range(1, epochs + 1):
        perm = np.random.permutation(n)
        sums = {"total": 0.0, "rec": 0.0, "reg": 0.0, "star": 0.0}
        steps = 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            if len(idx) < 2:
                continue
            xb = torch.from_numpy(patches[idx])
            opt.zero_grad()
            loss, m = neighbor2neighbor_loss(model, xb, gamma=gamma, star_weight=star_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            for k in sums:
                sums[k] += m[k]
            steps += 1
        sched.step()
        avg = {k: round(v / max(steps, 1), 5) for k, v in sums.items()}
        avg["epoch"] = ep
        epoch_losses.append(avg)
        print(f"[{arch}] epoch {ep}/{epochs}: {avg}", flush=True)

    train_s = round(time.time() - t0, 2)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{arch}_bayer_n2n.pt"
    torch.save(model.state_dict(), ckpt_path)
    meta = {
        "arch": arch,
        "width": width,
        "params": n_params,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "gamma": gamma,
        "star_weight": star_weight,
        "num_train_patches": int(n),
        "train_seconds": train_s,
        "final_loss": epoch_losses[-1],
        "epoch_losses": epoch_losses,
        "splits_train_only": True,
    }
    ckpt_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {"ckpt_path": str(ckpt_path), **meta}


def _evaluate_methods_on_frames(
    dataset_root: Path,
    pipe: AstroClearPipeline,
    frame_specs: list[tuple[str, int]],
    methods: dict[str, Any],
) -> list[dict[str, Any]]:
    cfg = PipelineConfig(
        enable_calibration=True,
        strict_calibration=True,
        enable_background_correction=True,
        background_method="poly2",
        enable_trail_detection=True,
        enable_trail_removal=True,
        enable_quality_assessment=False,
    )
    rows: list[dict[str, Any]] = []
    for folder, idx in frame_specs:
        fp = sorted((dataset_root / folder).glob("*.fits"))[idx]
        res = pipe.process_file(fp, cfg)
        base = res.restored_data
        m_base = compute_preservation_metrics(base, base, is_bayer=True, bayerpat="RGGB")

        entry: dict[str, Any] = {
            "frame": f"{folder}_{idx:04d}",
            "split": SPLIT_ASSIGNMENT[CANONICAL_TARGET_MAP[folder]],
            "baseline": m_base.to_dict(),
            "methods": {},
        }
        for name, fn in methods.items():
            t0 = time.time()
            out = fn(base)
            dt = round(time.time() - t0, 3)
            m = compute_preservation_metrics(base, out, is_bayer=True, bayerpat="RGGB")
            d = m.to_dict()
            d["inference_seconds"] = dt
            d["noise_hf_reduction_ratio"] = round(
                m_base.bg_noise_hf_after / max(m.bg_noise_hf_after, 1e-8), 3
            )
            d["noise_mad_reduction_ratio"] = round(
                m_base.bg_noise_mad_after / max(m.bg_noise_mad_after, 1e-8), 3
            )
            entry["methods"][name] = d
        rows.append(entry)
    return rows


def _evaluate_m33_heldout_reference(
    dataset_root: Path,
    pipe: AstroClearPipeline,
    methods: dict[str, Any],
) -> dict[str, Any]:
    """Build an integer-aligned 20-frame clean Bayer reference stack on held-out M33
    (frames 20..39) and measure valid linear & asinh PSNR/SSIM on single sub frame 0."""
    cfg = PipelineConfig(
        enable_calibration=True,
        strict_calibration=True,
        enable_background_correction=True,
        background_method="poly2",
        enable_trail_detection=True,
        enable_trail_removal=True,
        enable_quality_assessment=False,
    )
    m33_files = sorted((dataset_root / "M33").glob("*.fits"))
    assert SPLIT_ASSIGNMENT[CANONICAL_TARGET_MAP["M33"]] == "test"

    res0 = pipe.process_file(m33_files[0], cfg)
    sub0 = res0.restored_data
    g0 = split_rggb_bayer(sub0, "RGGB")["G1"][250:1250, 250:1250]
    g0 = g0 - np.median(g0)
    f0 = np.fft.rfft2(g0)

    # Align frames 20..39 by exact integer subplane shifts (zero interpolation!)
    ref_paths = m33_files[20:40]
    _, h_sub, w_sub = bayer_to_4ch(sub0, "RGGB").shape
    aligned_stack = np.empty((len(ref_paths), h_sub * 2, w_sub * 2), dtype=np.float32)

    for i, fp in enumerate(ref_paths):
        r = pipe.process_file(fp, cfg)
        arr = r.restored_data
        gi = split_rggb_bayer(arr, "RGGB")["G1"][250:1250, 250:1250]
        gi = gi - np.median(gi)
        cc = np.fft.irfft2(f0 * np.conj(np.fft.rfft2(gi)))
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
        if iy > g0.shape[0] // 2:
            iy -= g0.shape[0]
        if ix > g0.shape[1] // 2:
            ix -= g0.shape[1]
        dy_full, dx_full = int(iy) * 2, int(ix) * 2
        # Integer even-pixel roll (preserve exact RGGB phase)
        rolled = np.roll(arr, shift=(-dy_full, -dx_full), axis=(0, 1))
        aligned_stack[i] = rolled

    # 3-sigma clipped mean across the 20 independent test frames
    med = np.median(aligned_stack, axis=0)
    mad = np.median(np.abs(aligned_stack - med[None, ...]), axis=0) * 1.4826
    keep = np.abs(aligned_stack - med[None, ...]) <= (3.0 * mad[None, ...] + 1e-6)
    cnt = np.sum(keep, axis=0)
    clean_ref = np.where(cnt > 0, np.sum(np.where(keep, aligned_stack, 0.0), axis=0) / np.maximum(cnt, 1), med)
    clean_ref = clean_ref.astype(np.float32)
    del aligned_stack
    gc.collect()

    # Interior ROI (avoid wrap-around borders from roll) on G1 subplane
    ref_g1 = split_rggb_bayer(clean_ref, "RGGB")["G1"][80:-80, 80:-80]
    sub0_g1 = split_rggb_bayer(sub0, "RGGB")["G1"][80:-80, 80:-80]

    # Asinh display stretch normalized to [0, 1] using reference black/white points
    vmin = float(np.percentile(ref_g1, 0.5))
    vmax = float(np.percentile(ref_g1, 99.8))
    ref_asinh = np.arcsinh(np.clip((ref_g1 - vmin) / max(vmax - vmin, 1e-5), 0.0, 1.0) / 0.08) / math.asinh(1.0 / 0.08)

    def _metrics_vs_ref(cand_2d: np.ndarray) -> dict[str, float]:
        c_g1 = split_rggb_bayer(cand_2d, "RGGB")["G1"][80:-80, 80:-80]
        psnr_lin = float(peak_signal_noise_ratio(ref_g1, c_g1, data_range=1.0))
        ssim_lin = float(structural_similarity(ref_g1, c_g1, data_range=1.0))
        c_asinh = np.arcsinh(np.clip((c_g1 - vmin) / max(vmax - vmin, 1e-5), 0.0, 1.0) / 0.08) / np.arcsinh(1.0 / 0.08)
        psnr_asinh = float(peak_signal_noise_ratio(ref_asinh, c_asinh, data_range=1.0))
        ssim_asinh = float(structural_similarity(ref_asinh, c_asinh, data_range=1.0))
        return {
            "psnr_linear_db": round(psnr_lin, 3),
            "ssim_linear": round(ssim_lin, 5),
            "psnr_asinh_db": round(psnr_asinh, 3),
            "ssim_asinh": round(ssim_asinh, 5),
        }

    results = {"m33_reference_frames": len(ref_paths), "baseline": _metrics_vs_ref(sub0), "methods": {}}
    for name, fn in methods.items():
        results["methods"][name] = _metrics_vs_ref(fn(sub0))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroClear AI Level 5 training and evaluation")
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--eval-json", type=Path, default=DEFAULT_EVAL_JSON)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    assert_target_disjoint()
    cal_dir = args.dataset_root / "Calibration_frames"
    cal_eng = CalibrationEngine(
        cal_dir / "Master_Dark.fit",
        cal_dir / "Master_Flat.fit",
        cal_dir / "Master_Bias.fit",
        dark_mode="auto",
        repair_hot_pixels=True,
    )
    pipe = AstroClearPipeline(calibrator=cal_eng)

    print("Extracting calibrated training patches strictly from 14 TRAIN targets...", flush=True)
    t_prep = time.time()
    patches = _extract_train_patches(args.dataset_root, pipe, patches_per_frame=12, patch_size=256)
    prep_s = round(time.time() - t_prep, 2)
    print(f"Prepared {patches.shape[0]} train patches {patches.shape} in {prep_s}s.", flush=True)

    train_runs = {}
    for arch in ("tiny_unet", "nafnet_lite"):
        train_runs[arch] = _train_one_model(
            arch=arch,
            patches=patches,
            ckpt_dir=args.ckpt_dir,
            epochs=args.epochs,
        )

    del patches
    gc.collect()

    unet_den = BayerDenoiser(Path(train_runs["tiny_unet"]["ckpt_path"]))
    naf_den = BayerDenoiser(Path(train_runs["nafnet_lite"]["ckpt_path"]))

    val_methods = {
        "classical_starlet": lambda img: classical_starlet_bayer(img, "RGGB"),
        "classical_bilateral_1.2": lambda img: classical_bilateral_bayer(img, "RGGB", sigma_mult=1.2),
        "tiny_unet_n2n": lambda img: unet_den.denoise_bayer(img, "RGGB"),
        "nafnet_lite_n2n": lambda img: naf_den.denoise_bayer(img, "RGGB"),
    }

    val_frames = [("M13", 0), ("Wizard_Nebula", 0), ("M82", 0), ("Trifid", 40)]
    print("Evaluating all candidates on 4 VAL targets...", flush=True)
    val_results = _evaluate_methods_on_frames(args.dataset_root, pipe, val_frames, val_methods)

    # Select best AI architecture on validation stability (noise reduction without false stars / FWHM bloat)
    def _val_score(mname: str) -> float:
        ratios = []
        penalties = 0.0
        for row in val_results:
            b = row["baseline"]
            m = row["methods"][mname]
            ratios.append(m["noise_hf_reduction_ratio"])
            star_drift = abs(m["star_count_after"] - b["star_count_after"]) / max(b["star_count_after"], 1)
            fwhm_drift = max(0.0, m["fwhm_after_px"] - b["fwhm_after_px"])
            flux_err = abs(1.0 - (m["faint_star_flux_ratio"] or 1.0))
            penalties += 2.0 * star_drift + 1.5 * fwhm_drift + 3.0 * flux_err
        return float(np.mean(ratios)) - penalties

    scores = {name: round(_val_score(name), 4) for name in ("tiny_unet_n2n", "nafnet_lite_n2n")}
    selected_name = max(scores, key=scores.get)  # type: ignore[arg-type]
    print(f"Validation selection scores: {scores} -> selected: {selected_name}", flush=True)

    test_methods = {
        "classical_bilateral_1.2": val_methods["classical_bilateral_1.2"],
        selected_name: val_methods[selected_name],
    }
    test_frames = [("M31", 0), ("Dumbbell", 0), ("Helix", 0), ("Traingulum", 0)]
    print("Evaluating selected model on held-out TEST targets...", flush=True)
    test_results = _evaluate_methods_on_frames(args.dataset_root, pipe, test_frames, test_methods)

    print("Evaluating M33 20-frame clean Bayer reference PSNR/SSIM...", flush=True)
    m33_ref_results = _evaluate_m33_heldout_reference(args.dataset_root, pipe, test_methods)

    summary = {
        "train_patch_prep_seconds": prep_s,
        "training_runs": train_runs,
        "validation_results": val_results,
        "validation_selection_scores": scores,
        "selected_model": selected_name,
        "test_results": test_results,
        "m33_reference_test": m33_ref_results,
    }
    args.eval_json.parent.mkdir(parents=True, exist_ok=True)
    args.eval_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved evaluation results to {args.eval_json}")


if __name__ == "__main__":
    main()
