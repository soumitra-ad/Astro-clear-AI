"""Reproducible Level 10 scientific evaluation & benchmarking orchestrator."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import astropy
import numpy as np
import torch
import yaml

# Resolve backend app imports cleanly without modifying backend source
EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from app.ml.splits import CANONICAL_TARGET_MAP, SPLIT_ASSIGNMENT, assert_target_disjoint, get_split_files
from app.processing import AstroClearPipeline, CalibrationEngine, PipelineConfig, load_fits
from app.processing.background import correct_background
from app.processing.bayer import split_rggb_bayer
from app.processing.trails import detect_and_mask_trails, inpaint_trail_mask
from app.services.denoiser_service import DenoiserService
from background_metrics import evaluate_background_correction
from calibration_metrics import evaluate_calibration_frame
from denoising_metrics import evaluate_denoiser_on_restored, evaluate_reference_psnr_ssim
from performance_metrics import benchmark_pipeline_stages
from photometry_metrics import evaluate_fixed_photometry
from trail_metrics import evaluate_real_trail_frame, evaluate_synthetic_trail_injection
from visualize_results import save_photometry_scatter_plot, save_stage_comparison_grid


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def _hardware_snapshot() -> dict[str, Any]:
    def _sysctl(key: str) -> str:
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True).strip()
        except Exception:
            return "unknown"

    mem_bytes = _sysctl("hw.memsize")
    ram_gb = round(int(mem_bytes) / (1024**3), 2) if mem_bytes.isdigit() else None
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "cpu_brand": _sysctl("machdep.cpu.brand_string"),
        "cpu_cores": _sysctl("hw.ncpu"),
        "ram_gb": ram_gb,
        "python": platform.python_version(),
        "astropy": astropy.__version__,
        "numpy": np.__version__,
        "torch": torch.__version__,
        "mps_available": bool(torch.backends.mps.is_available()),
    }


def _build_m33_clean_bayer_pair(
    dataset_root: Path,
    engine: CalibrationEngine,
    start_idx: int,
    end_idx: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an integer-aligned clean RGGB Bayer reference stack on held-out M33 test frames."""
    m33_files = sorted((dataset_root / "M33").glob("*.fits"))
    if len(m33_files) < end_idx:
        raise FileNotFoundError(f"Expected >= {end_idx} M33 raw .fits frames, found {len(m33_files)}")

    pipe = AstroClearPipeline(calibrator=engine)
    p_cfg = PipelineConfig(
        enable_calibration=True,
        strict_calibration=False,
        enable_background_correction=True,
        background_method="poly2",
        enable_trail_detection=True,
        enable_trail_removal=True,
        enable_quality_assessment=False,
    )
    sub0 = pipe.process_file(m33_files[0], p_cfg).restored_data
    g0 = split_rggb_bayer(sub0, "RGGB")["G1"][250:1250, 250:1250]
    g0 = g0 - np.median(g0)
    f0 = np.fft.rfft2(g0)

    ref_paths = m33_files[start_idx:end_idx]
    aligned = np.empty((len(ref_paths), sub0.shape[0], sub0.shape[1]), dtype=np.float32)
    for i, fp in enumerate(ref_paths):
        arr = pipe.process_file(fp, p_cfg).restored_data
        gi = split_rggb_bayer(arr, "RGGB")["G1"][250:1250, 250:1250]
        gi = gi - np.median(gi)
        cc = np.fft.irfft2(f0 * np.conj(np.fft.rfft2(gi)))
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
        if iy > g0.shape[0] // 2:
            iy -= g0.shape[0]
        if ix > g0.shape[1] // 2:
            ix -= g0.shape[1]
        # Even-pixel roll keeps RGGB mosaic phase intact without interpolation
        aligned[i] = np.roll(arr, shift=(-int(iy) * 2, -int(ix) * 2), axis=(0, 1))

    med = np.median(aligned, axis=0)
    mad = np.median(np.abs(aligned - med[None, ...]), axis=0) * 1.4826
    keep = np.abs(aligned - med[None, ...]) <= (3.0 * mad[None, ...] + 1e-6)
    cnt = np.sum(keep, axis=0)
    clean_ref = np.where(cnt > 0, np.sum(np.where(keep, aligned, 0.0), axis=0) / np.maximum(cnt, 1), med)
    return sub0, clean_ref.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="AstroClear AI Level 10/10.5 Evaluation Suite")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Optional output directory override (preserves prior Level 10 results).",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load((EVAL_DIR / "evaluation_config.yaml").read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)
    torch.manual_seed(seed)

    dataset_root = Path(cfg["dataset_root"])
    checkpoint_path = Path(cfg["checkpoint_path"])
    results_dir = Path(args.results_dir) if args.results_dir is not None else Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    log_path = results_dir / "evaluation.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_path, mode="w"), logging.StreamHandler()],
    )
    logger = logging.getLogger("astroclear.eval")

    assert_target_disjoint()
    split_counts = {sp: len(get_split_files(dataset_root, sp)) for sp in ("train", "val", "test")}
    logger.info("Verified dataset split counts: %s", split_counts)

    cal_dir = dataset_root / "Calibration_frames"
    engine = CalibrationEngine(
        master_dark_path=cal_dir / "Master_Dark.fit",
        master_flat_path=cal_dir / "Master_Flat.fit",
        master_bias_path=cal_dir / "Master_Bias.fit",
        dark_mode="auto",
        repair_hot_pixels=True,
    )
    denoiser = DenoiserService(checkpoint_path)
    ckpt_ok, ckpt_reason, ckpt_meta = denoiser.check_checkpoint()
    logger.info("Tiny U-Net checkpoint status: ok=%s reason=%s meta=%s", ckpt_ok, ckpt_reason, ckpt_meta)

    failures: list[dict[str, str]] = []
    cal_rows: list[dict[str, Any]] = []
    bg_rows: list[dict[str, Any]] = []
    syn_trail_rows: list[dict[str, Any]] = []
    real_trail_rows: list[dict[str, Any]] = []
    denoise_rows: list[dict[str, Any]] = []
    ref_psnr_rows: list[dict[str, Any]] = []

    # Cache calibrated & restored arrays per frame so denoising/background/trail compare identical inputs
    # without retaining all dataset frames simultaneously in RAM.
    logger.info("=== 1. Calibration Evaluation ===")
    for entry in cfg["calibration_eval"]["frames"]:
        fp = dataset_root / entry["rel_path"]
        try:
            row = evaluate_calibration_frame(fp, split=entry["split"], target=entry["target"], engine=engine)
            cal_rows.append(row.to_dict())
            logger.info("Calibrated %s: status=%s pedestal=%s hf=%.6f->%.6f t=%.3fs",
                        fp.name, row.calibration_status, row.pedestal_source,
                        row.bg_hf_before, row.bg_hf_after, row.runtime_s)
        except Exception as exc:
            logger.exception("Calibration eval failed on %s", fp)
            failures.append({"stage": "calibration", "frame": str(fp), "error": str(exc)})

    logger.info("=== 2. Background Gradient Correction Evaluation ===")
    for entry in cfg["calibration_eval"]["frames"]:
        fp = dataset_root / entry["rel_path"]
        try:
            raw, hdr, _ = load_fits(fp)
            bayerpat = str(hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"
            cal_res = engine.calibrate_array(raw, hdr, strict_incompatible=False, measure_stars=False)
            for method in cfg["background_eval"]["methods"]:
                bg_row = evaluate_background_correction(
                    cal_res.calibrated_bayer,
                    bayerpat=bayerpat,
                    split=entry["split"],
                    target=entry["target"],
                    frame_name=fp.name,
                    method=method,
                )
                bg_rows.append(bg_row.to_dict())
                logger.info("BG %s [%s]: grad_snr %.2f->%.2f uni %.5f->%.5f flux=%.4f ext=%.4f",
                            fp.name, method, bg_row.gradient_snr_before, bg_row.gradient_snr_after,
                            bg_row.sky_uniformity_std_before, bg_row.sky_uniformity_std_after,
                            bg_row.fixed_flux_ratio or -1.0, bg_row.extended_source_flux_ratio or -1.0)
        except Exception as exc:
            logger.exception("Background eval failed on %s", fp)
            failures.append({"stage": "background", "frame": str(fp), "error": str(exc)})

    logger.info("=== 3. Trail Detection & Removal Evaluation (Synthetic Injection + Real Controls/Proxies) ===")
        # A. Synthetic injection on clean calibrated+background-flattened copy of M13_0000 and M31_0000
    for idx_case, (rel_p, scenario, broken, amp) in enumerate([
        ("M13/2026-06-23_02-58-16__-10.00_60.00s_0000.fits", "bright_straight_val_M13", False, 0.055),
        ("M13/2026-06-23_02-58-16__-10.00_60.00s_0000.fits", "broken_moderate_val_M13", True, 0.035),
        ("M31/2026-07-13_03-17-55__-10.20_60.00s_0000.fits", "faint_straight_test_M31", False, 0.018),
    ]):
        fp = dataset_root / rel_p
        try:
            raw, hdr, _ = load_fits(fp)
            bayerpat = str(hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"
            cal_res = engine.calibrate_array(raw, hdr, strict_incompatible=False, measure_stars=False)
            bg_res = correct_background(cal_res.calibrated_bayer, bayerpat=bayerpat, method="poly2")
            syn_row, inj, pred_mask, rep = evaluate_synthetic_trail_injection(
                bg_res.corrected,
                bayerpat=bayerpat,
                frame_name=fp.name,
                scenario=scenario,
                broken=broken,
                amplitude=amp,
                seed=seed + idx_case,
            )
            syn_trail_rows.append(syn_row.to_dict())
            logger.info("Synthetic Trail [%s]: P=%.4f R=%.4f F1=%.4f IoU=%.4f PSNR %.2f->%.2f",
                        scenario, syn_row.precision, syn_row.recall, syn_row.f1_score,
                        syn_row.iou, syn_row.psnr_injected_db, syn_row.psnr_restored_db)
            if scenario == "broken_moderate_val_M13":
                save_stage_comparison_grid(
                    results_dir / "synthetic_trail_M13_grid.png",
                    panels=[
                        ("Clean Baseline", bg_res.corrected),
                        ("Injected Broken Trail", inj),
                        ("Trail Overlay", inj),
                        ("Harmonic Restored", rep),
                        ("DIFF:Residual vs Clean", rep),
                    ],
                    reference_img=bg_res.corrected,
                    bayerpat=bayerpat,
                    trail_mask=pred_mask,
                )
        except Exception as exc:
            logger.exception("Synthetic trail failed on %s", scenario)
            failures.append({"stage": "synthetic_trail", "frame": scenario, "error": str(exc)})

    # B. Clean real controls & Real trail candidate proxy runs
    for kind_key, label in (("clean_frames", "clean_control"), ("real_trail_frames", "real_trail_proxy")):
        for entry in cfg["trail_eval"][kind_key]:
            fp = dataset_root / entry["rel_path"]
            try:
                raw, hdr, _ = load_fits(fp)
                bayerpat = str(hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"
                cal_res = engine.calibrate_array(raw, hdr, strict_incompatible=False, measure_stars=False)
                bg_res = correct_background(cal_res.calibrated_bayer, bayerpat=bayerpat, method="poly2")
                r_row = evaluate_real_trail_frame(
                    bg_res.corrected, bayerpat=bayerpat, split=entry["split"],
                    frame_name=fp.name, kind=label,
                )
                real_trail_rows.append(r_row.to_dict())
                logger.info("Real Trail [%s] %s: trails=%d rec_px=%d flux=%.4f",
                            label, fp.name, r_row.trails_detected, r_row.reconstructed_pixel_count,
                            r_row.fixed_flux_ratio or -1.0)
            except Exception as exc:
                logger.exception("Real trail eval failed on %s", fp)
                failures.append({"stage": label, "frame": str(fp), "error": str(exc)})

    logger.info("=== 4. Denoising Comparison (Val + Held-Out Test + Level 8 Photometry Audit) ===")
    eval_list = [("val", p) for p in cfg["denoising_eval"]["val_frames"]] + [
        ("test", p) for p in cfg["denoising_eval"]["test_frames"]
    ]
    m31_scatter_series: list[tuple[str, list[float], list[float], tuple[int, int, int]]] = []

    for split_name, rel_p in eval_list:
        fp = dataset_root / rel_p
        try:
            raw, hdr, _ = load_fits(fp)
            bayerpat = str(hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"
            cal_res = engine.calibrate_array(raw, hdr, strict_incompatible=False, measure_stars=False)
            bg_res = correct_background(cal_res.calibrated_bayer, bayerpat=bayerpat, method="poly2")
            det = detect_and_mask_trails(bg_res.corrected, bayerpat=bayerpat)
            inp = inpaint_trail_mask(bg_res.corrected, det.mask_full, is_bayer=True, bayerpat=bayerpat)
            baseline = inp.restored_image

            mode_outputs: dict[str, np.ndarray] = {}
            for mode in cfg["denoising_eval"]["modes"]:
                d_row, d_out = evaluate_denoiser_on_restored(
                    baseline,
                    bayerpat=bayerpat,
                    split=split_name,
                    frame_name=fp.name,
                    mode=mode,
                    denoiser=denoiser,
                    reconstructed_mask=det.mask_full,
                    source_mask=bg_res.source_mask,
                )
                denoise_rows.append(d_row.to_dict())
                mode_outputs[mode] = d_out
                logger.info(
                    "Denoise %s [%s/%s]: bg_hf=%.5f dyn_stars=%d->%d (dyn_flux=%.4f) fixed_stars=%d->%d (new=%d) fixed_flux=%.4f (faint=%.4f bright=%.4f) ext=%.4f t=%.3fs",
                    fp.name, split_name, mode, d_row.bg_hf_after,
                    d_row.dynamic_stars_before, d_row.dynamic_stars_after,
                    d_row.dynamic_flux_ratio or -1.0,
                    d_row.fixed_stars_before, d_row.fixed_stars_after, d_row.fixed_new_detections,
                    d_row.fixed_flux_ratio_median or -1.0,
                    d_row.fixed_faint_ratio or -1.0,
                    d_row.fixed_bright_ratio or -1.0,
                    d_row.extended_source_flux_ratio or -1.0,
                    d_row.runtime_s,
                )
                if "0017.fits" in fp.name:
                    phot = evaluate_fixed_photometry(baseline, d_out, bayerpat=bayerpat)
                    color_map = {
                        "off": (148, 163, 184),
                        "classical_bilateral": (56, 189, 248),
                        "tiny_unet_n2n": (167, 139, 250),
                    }
                    m31_scatter_series.append(
                        (
                            f"{mode} (med={phot.fixed_aperture_flux_ratio_median})",
                            phot.matched_before_fluxes,
                            phot.matched_after_fluxes,
                            color_map[mode],
                        )
                    )

            # Generate visual comparisons for M31_0017 and Helix_0000 using IDENTICAL calibrated stretch bounds
            if "0017.fits" in fp.name or "Helix" in rel_p:
                tag = "M31_0017" if "0017.fits" in fp.name else "Helix_0000"
                save_stage_comparison_grid(
                    results_dir / f"{tag}_full_pipeline_grid.png",
                    panels=[
                        ("1. Raw Input", raw),
                        ("2. Calibrated", cal_res.calibrated_bayer),
                        ("3. BG Corrected (poly2)", bg_res.corrected),
                        ("4. Trail Overlay", bg_res.corrected),
                        ("5. Trail Restored (Off)", mode_outputs["off"]),
                        ("6. Classical Bilateral", mode_outputs["classical_bilateral"]),
                        ("7. Tiny U-Net (N2N)", mode_outputs["tiny_unet_n2n"]),
                        ("DIFF:Bilateral vs Off", mode_outputs["classical_bilateral"]),
                        ("DIFF:TinyUNet vs Off", mode_outputs["tiny_unet_n2n"]),
                    ],
                    reference_img=mode_outputs["off"],
                    bayerpat=bayerpat,
                    trail_mask=det.mask_full,
                )
                # Center 600x600 Bayer-aligned crop (300x300 RGB/Bayer half) for inspecting faint core & stars
                h, w = raw.shape
                cy, cx = h // 2, w // 2
                save_stage_comparison_grid(
                    results_dir / f"{tag}_center_crop_grid.png",
                    panels=[
                        ("Calibrated Center", cal_res.calibrated_bayer),
                        ("Restored (Off) Center", mode_outputs["off"]),
                        ("Classical Bilateral Center", mode_outputs["classical_bilateral"]),
                        ("Tiny U-Net (N2N) Center", mode_outputs["tiny_unet_n2n"]),
                    ],
                    reference_img=mode_outputs["off"],
                    bayerpat=bayerpat,
                    crop_box=(cy - 300, cy + 300, cx - 300, cx + 300),
                )
        except Exception as exc:
            logger.exception("Denoise eval failed on %s", fp)
            failures.append({"stage": "denoising", "frame": str(fp), "error": str(exc)})

    if m31_scatter_series:
        save_photometry_scatter_plot(results_dir / "M31_0017_photometry_scatter.png", m31_scatter_series)

    logger.info("=== 5. Valid Ground-Truth Reference Benchmarks (M33 20-Frame Stack + Synthetic Noise Ref) ===")
    try:
        m33_single, m33_clean = _build_m33_clean_bayer_pair(
            dataset_root,
            engine=engine,
            start_idx=int(cfg["denoising_eval"]["m33_reference_eval"]["clean_stack_start_idx"]),
            end_idx=int(cfg["denoising_eval"]["m33_reference_eval"]["clean_stack_end_idx"]),
        )
        m33_bayer = "RGGB"
        for mode in cfg["denoising_eval"]["modes"]:
            ref_row = evaluate_reference_psnr_ssim(
                "M33_sub0_vs_20frame_bayer_stack",
                noisy_bayer=m33_single,
                clean_ref_bayer=m33_clean,
                bayerpat=m33_bayer,
                mode=mode,
                denoiser=denoiser,
                interior_margin=160,
            )
            ref_psnr_rows.append(ref_row.to_dict())
            logger.info("M33 Reference [%s]: lin_PSNR=%.3f dB lin_SSIM=%.5f asinh_PSNR=%.3f dB asinh_SSIM=%.5f",
                        mode, ref_row.linear_psnr_db, ref_row.linear_ssim, ref_row.asinh_psnr_db, ref_row.asinh_ssim)
    except Exception as exc:
        logger.exception("M33 clean reference benchmark failed")
        failures.append({"stage": "m33_reference", "frame": "M33", "error": str(exc)})

    # Synthetic clean astronomical scene + Gaussian+Poisson noise (legitimate synthetic PSNR/SSIM)
    try:
        rng = np.random.default_rng(seed)
        sh = (512, 512)
        yy, xx = np.mgrid[0:sh[0], 0:sh[1]].astype(np.float32)
        clean_syn = np.full(sh, 0.04, dtype=np.float32)
        for _ in range(90):
            sy = float(rng.uniform(24, sh[0] - 24))
            sx = float(rng.uniform(24, sh[1] - 24))
            amp = float(rng.uniform(0.03, 0.65))
            sig = float(rng.uniform(1.6, 2.4))
            clean_syn += amp * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2.0 * sig**2))
        clean_syn += 0.035 * np.exp(-((yy - 256) ** 2 + (xx - 256) ** 2) / (2.0 * 48.0**2))
        noisy_syn = clean_syn + rng.normal(0.0, 0.0025, sh).astype(np.float32)
        for mode in cfg["denoising_eval"]["modes"]:
            syn_ref_row = evaluate_reference_psnr_ssim(
                "Synthetic_StarNebula_Ref",
                noisy_bayer=noisy_syn,
                clean_ref_bayer=clean_syn,
                bayerpat="RGGB",
                mode=mode,
                denoiser=denoiser,
                interior_margin=16,
            )
            ref_psnr_rows.append(syn_ref_row.to_dict())
            logger.info("Synthetic Reference [%s]: lin_PSNR=%.3f dB lin_SSIM=%.5f asinh_PSNR=%.3f dB asinh_SSIM=%.5f",
                        mode, syn_ref_row.linear_psnr_db, syn_ref_row.linear_ssim, syn_ref_row.asinh_psnr_db, syn_ref_row.asinh_ssim)
    except Exception as exc:
        logger.exception("Synthetic reference benchmark failed")
        failures.append({"stage": "synthetic_reference", "frame": "synthetic", "error": str(exc)})

    logger.info("=== 6. Repeated Stage-by-Stage Performance & Memory Benchmark ===")
    perf_row_dict: dict[str, Any] = {}
    try:
        rep_fp = dataset_root / cfg["performance_eval"]["representative_frame"]
        perf = benchmark_pipeline_stages(
            rep_fp, engine=engine, denoiser=denoiser, repeats=int(cfg["performance_eval"]["repeats"])
        )
        perf_row_dict = perf.to_dict()
        _write_csv(results_dir / "performance_metrics.csv", [perf_row_dict])
        logger.info("Performance (%dx repeats on %s): %s", perf.repeats, perf.frame_name, perf_row_dict)
    except Exception as exc:
        logger.exception("Performance benchmark failed")
        failures.append({"stage": "performance", "frame": cfg["performance_eval"]["representative_frame"], "error": str(exc)})

    # Persist structured CSVs and JSON
    _write_csv(results_dir / "calibration_metrics.csv", cal_rows)
    _write_csv(results_dir / "background_metrics.csv", bg_rows)
    _write_csv(results_dir / "trail_synthetic_metrics.csv", syn_trail_rows)
    _write_csv(results_dir / "trail_real_metrics.csv", real_trail_rows)
    _write_csv(results_dir / "denoising_metrics.csv", denoise_rows)
    _write_csv(results_dir / "reference_psnr_ssim.csv", ref_psnr_rows)

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "hardware": _hardware_snapshot(),
        "split_counts": split_counts,
        "target_split_assignment": SPLIT_ASSIGNMENT,
        "tiny_unet_checkpoint": {"available": ckpt_ok, "reason": ckpt_reason, "meta": ckpt_meta},
        "calibration_eval": cal_rows,
        "background_eval": bg_rows,
        "trail_synthetic_eval": syn_trail_rows,
        "trail_real_eval": real_trail_rows,
        "denoising_eval": denoise_rows,
        "reference_psnr_ssim": ref_psnr_rows,
        "performance_benchmark": perf_row_dict,
        "failures": failures,
    }
    (results_dir / "evaluation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Level 10 evaluation finished cleanly. Failures recorded: %d", len(failures))


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()
