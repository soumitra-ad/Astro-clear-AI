"""Level 18 — Scientific FITS, Photographic & Cross-Pipeline Validation Benchmark Runner.

Strict rules:
- Treat all original dataset FITS files as read-only.
- M33 held-out test data is NEVER used for tuning, model selection, or execution here.
- Reference PSNR/SSIM are computed ONLY when an exact clean synthetic ground-truth array exists.
- Real camera/FITS evaluations report honest proxy metrics without fabricated reference scores.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.adaptive import evaluate_adaptive_decision
from app.classification import classify_uploaded_image
from app.ingestion import ingest_image, preflight_validate_image
from app.api.schemas import ProcessRequest
from app.photographic import enhance_photographic_image, save_and_validate_photographic_artifact
from app.processing import (
    AstroClearPipeline,
    CalibrationEngine,
    PipelineConfig,
    compute_preservation_metrics,
    load_fits,
)
from app.processing.background import measure_plane_gradient
from app.processing.stars import estimate_background_noise
from app.quality import analyze_image_quality

DATASET_ROOT = ROOT_DIR.parent
OUT_DIR = ROOT_DIR / "evaluation" / "results_level18"
OUT_JSON = OUT_DIR / "level18_validation_results.json"


def _synthetic_fits_clean(h: int = 320, w: int = 320, seed: int = 18) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    clean = np.full((h, w), 0.04, dtype=np.float32)
    clean += (0.14 * np.exp(-((yy - h * 0.52) ** 2 + (xx - w * 0.48) ** 2) / (2 * 26.0**2))).astype(np.float32)
    for sy, sx in ((44, 52), (56, 220), (112, 92), (120, 240), (192, 64), (244, 180), (264, 96)):
        clean += (0.55 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 2.0**2))).astype(np.float32)
    return clean


def _synthetic_photo_clean(h: int = 320, w: int = 320) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.full((h, w), 0.06, dtype=np.float32)
    base += (0.18 * np.exp(-((yy - h * 0.5) ** 2 + (xx - w * 0.5) ** 2) / (2 * 28.0**2))).astype(np.float32)
    for sy, sx in ((40, 48), (60, 230), (110, 88), (180, 224), (240, 84), (260, 200)):
        base += (0.62 * np.exp(-((yy - sy) ** 2 + (xx - sx) ** 2) / (2 * 1.7**2))).astype(np.float32)
    rgb = np.stack([base * 1.04, base * 0.99, base * 0.95], axis=-1)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def run_scientific_fits_validation() -> dict[str, Any]:
    """Validate synthetic ground-truth FITS restoration and read-only permitted validation FITS."""
    results: dict[str, Any] = {
        "ground_truth_synthetic": {},
        "permitted_real_fits_proxy": [],
        "default_denoise_mode": ProcessRequest(upload_id="u" * 32).denoise_mode,
        "m33_excluded": True,
    }

    # 1. Synthetic Ground-Truth FITS Benchmark (valid reference exists -> PSNR/SSIM allowed)
    from astropy.io import fits as astro_fits

    clean = _synthetic_fits_clean(320, 320)
    rng = np.random.default_rng(18)
    noisy = clean + rng.normal(0.0, 0.004, size=clean.shape).astype(np.float32)
    # Add synthetic negative linear excursion and tilted gradient
    yy, xx = np.mgrid[0:320, 0:320].astype(np.float32)
    grad = 0.03 * (xx / 320.0 + 0.3 * yy / 320.0)
    noisy_grad = noisy + grad.astype(np.float32)
    noisy_grad[4, 4] = -0.04  # Negative linear residual check

    with tempfile.TemporaryDirectory() as td:
        p_in = Path(td) / "synth_fits.fits"
        hdr = astro_fits.Header({"SIMPLE": True, "BITPIX": -32, "NAXIS": 2, "BAYERPAT": "RGGB", "IMAGETYP": "LIGHT", "EXPTIME": 60.0})
        astro_fits.PrimaryHDU(data=noisy_grad, header=hdr).writeto(p_in)
        before_sha = hashlib.sha256(p_in.read_bytes()).hexdigest()

        tracemalloc.start()
        t0 = time.perf_counter()
        raw_s, hdr_s, _ = load_fits(p_in)
        pipe = AstroClearPipeline()
        cfg = PipelineConfig(
            enable_calibration=False,
            enable_background_correction=True,
            enable_trail_detection=True,
            enable_trail_removal=True,
        )
        run_res = pipe.process_array(raw_s, hdr_s, config=cfg, source_path=p_in, output_dir=Path(td) / "out")
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        _, peak_b = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert hashlib.sha256(p_in.read_bytes()).hexdigest() == before_sha
        restored = run_res.restored_data
        pm = run_res.preservation_metrics
        # Compare to clean shifted by median delta so constant pedestal difference is fair
        med_delta = float(np.median(restored) - np.median(clean))
        ref_aligned = np.clip(clean + med_delta, 0.0, 1.0)
        in_aligned = np.clip(noisy_grad, 0.0, 1.0)
        out_clipped = np.clip(restored, 0.0, 1.0)

        results["ground_truth_synthetic"] = {
            "metric_type": "GROUND_TRUTH_REFERENCE",
            "psnr_before_db": round(float(peak_signal_noise_ratio(ref_aligned, in_aligned, data_range=1.0)), 3),
            "psnr_after_db": round(float(peak_signal_noise_ratio(ref_aligned, out_clipped, data_range=1.0)), 3),
            "ssim_before": round(float(structural_similarity(ref_aligned, in_aligned, data_range=1.0)), 5),
            "ssim_after": round(float(structural_similarity(ref_aligned, out_clipped, data_range=1.0)), 5),
            "negative_pixels_preserved": bool(np.any(restored < 0.0)),
            "star_flux_ratio": round(float(pm.median_star_flux_ratio), 4) if pm else None,
            "bg_gradient_snr_before": round(float(pm.gradient_snr_before), 3) if pm else None,
            "bg_gradient_snr_after": round(float(pm.gradient_snr_after), 3) if pm else None,
            "runtime_ms": elapsed_ms,
            "peak_tracemalloc_mb": round(peak_b / (1024 * 1024), 2),
        }

    # 2. Permitted Read-Only Real Validation FITS (Proxy Metrics Only; Never M33!)
    val_frames = [
        ("val_clean", DATASET_ROOT / "M13" / "2026-06-23_02-58-16__-10.00_60.00s_0000.fits"),
        ("val_trail", DATASET_ROOT / "M13" / "2026-06-23_03-29-36__-10.00_60.00s_0031.fits"),
    ]
    cal_dir = DATASET_ROOT / "Calibration_frames"
    bias_p = cal_dir / "Master_Bias.fit" if (cal_dir / "Master_Bias.fit").is_file() else None
    dark_p = cal_dir / "Master_Dark.fit" if (cal_dir / "Master_Dark.fit").is_file() else None
    flat_p = cal_dir / "Master_Flat.fit" if (cal_dir / "Master_Flat.fit").is_file() else None

    for tag, fpath in val_frames:
        if not fpath.is_file():
            continue
        assert "M33" not in str(fpath)
        sha_before = hashlib.sha256(fpath.read_bytes()).hexdigest()

        with tempfile.TemporaryDirectory() as td:
            tracemalloc.start()
            t0 = time.perf_counter()
            raw_v, hdr_v, _ = load_fits(fpath)
            cal_eng = (
                CalibrationEngine(
                    master_bias_path=bias_p,
                    master_dark_path=dark_p,
                    master_flat_path=flat_p,
                )
                if any(p is not None for p in (bias_p, dark_p, flat_p))
                else None
            )
            pipe = AstroClearPipeline(calibrator=cal_eng)
            cfg = PipelineConfig(
                enable_calibration=cal_eng is not None,
                enable_background_correction=True,
                enable_trail_detection=True,
                enable_trail_removal=True,
            )
            run_res = pipe.process_array(raw_v, hdr_v, config=cfg, source_path=fpath, output_dir=Path(td) / "out")
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        assert hashlib.sha256(fpath.read_bytes()).hexdigest() == sha_before
        m = run_res.preservation_metrics
        assert m is not None
        results["permitted_real_fits_proxy"].append(
            {
                "tag": tag,
                "file": fpath.name,
                "metric_type": "PROXY_NO_GROUND_TRUTH",
                "calibration_status": run_res.calibration_status,
                "bg_hf_before": round(float(m.bg_noise_hf_before), 6),
                "bg_hf_after": round(float(m.bg_noise_hf_after), 6),
                "gradient_snr_before": round(float(m.gradient_snr_before), 3),
                "gradient_snr_after": round(float(m.gradient_snr_after), 3),
                "star_flux_ratio": round(float(m.median_star_flux_ratio), 4) if m.median_star_flux_ratio is not None else None,
                "extended_source_flux_ratio": round(float(m.extended_source_flux_ratio), 4) if m.extended_source_flux_ratio is not None else None,
                "trails_detected": int(run_res.trail_detection.trail_count) if run_res.trail_detection else 0,
                "reconstructed_px": int(m.reconstructed_pixel_count),
                "runtime_ms": elapsed_ms,
                "peak_tracemalloc_mb": round(peak_b / (1024 * 1024), 2),
                "raw_file_unchanged": True,
            }
        )

    return results


def run_photographic_validation() -> dict[str, Any]:
    """Validate JPEG, PNG, 16-bit TIFF enhancement across reference and proxy scenes."""
    results: dict[str, Any] = {
        "ground_truth_synthetic": {},
        "format_matrix": [],
    }

    clean_rgb = _synthetic_photo_clean(320, 320)
    rng = np.random.default_rng(18)
    noisy_rgb = np.clip(clean_rgb + rng.normal(0.0, 0.018, size=clean_rgb.shape), 0.0, 1.0).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        # 1. Ground-truth synthetic photographic PSNR/SSIM vs conservative enhancement
        tiff_clean_noise = Path(td) / "noisy_ref.tiff"
        tifffile.imwrite(tiff_clean_noise, np.round(noisy_rgb * 65535.0).astype(np.uint16))
        norm = ingest_image(
            tiff_clean_noise,
            display_filename="noisy_ref.tiff",
            max_width=4096,
            max_height=4096,
            max_pixels=4096 * 4096,
            max_processing_memory_mb=1024,
        )
        res = enhance_photographic_image(
            norm,
            source_path=tiff_clean_noise,
            mode="conservative",
            image_category="DEEP_SKY",
        )
        results["ground_truth_synthetic"] = {
            "metric_type": "GROUND_TRUTH_REFERENCE",
            "mode": "conservative",
            "psnr_before_db": round(float(peak_signal_noise_ratio(clean_rgb, noisy_rgb, data_range=1.0)), 3),
            "psnr_after_db": round(float(peak_signal_noise_ratio(clean_rgb, res.enhanced_data, data_range=1.0)), 3),
            "ssim_before": round(float(structural_similarity(clean_rgb, noisy_rgb, channel_axis=2, data_range=1.0)), 5),
            "ssim_after": round(float(structural_similarity(clean_rgb, res.enhanced_data, channel_axis=2, data_range=1.0)), 5),
            "bg_hf_before": round(float(estimate_background_noise(noisy_rgb[..., 1])[2]), 6),
            "bg_hf_after": round(float(estimate_background_noise(res.enhanced_data[..., 1])[2]), 6),
            "applied_operations": [o.operation_id for o in res.applied_operations],
            "skipped_operations": [o.operation_id for o in res.skipped_operations],
        }

        # 2. Format Matrix (JPEG, PNG RGBA, 16-bit TIFF)
        specs = [
            ("night_mobile.jpg", "JPEG", "MOBILE_ASTROPHOTOGRAPHY", "conservative", False),
            ("nebula_alpha.png", "PNG", "DEEP_SKY", "balanced", True),
            ("deepsky_16bit.tiff", "TIFF", "PROCESSED_TELESCOPE", "conservative", False),
        ]
        for fname, fmt, cat, mode, with_alpha in specs:
            fpath = Path(td) / fname
            if fmt == "JPEG":
                Image.fromarray(np.round(noisy_rgb * 255.0).astype(np.uint8)).save(fpath, format="JPEG", quality=92)
                out_ext = ".jpg"
            elif fmt == "PNG":
                rgba = np.dstack([np.round(noisy_rgb * 255.0).astype(np.uint8), np.full((320, 320), 220, dtype=np.uint8)])
                Image.fromarray(rgba, mode="RGBA").save(fpath, format="PNG")
                out_ext = ".png"
            else:
                tifffile.imwrite(fpath, np.round(noisy_rgb * 65535.0).astype(np.uint16))
                out_ext = ".tiff"

            orig_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            tracemalloc.start()
            t0 = time.perf_counter()
            norm_f = ingest_image(fpath, display_filename=fname, max_width=4096, max_height=4096, max_pixels=4096 * 4096, max_processing_memory_mb=1024)
            enh = enhance_photographic_image(norm_f, source_path=fpath, mode=mode, image_category=cat)
            out_p = save_and_validate_photographic_artifact(
                enh.enhanced_data,
                Path(td) / f"out_{fname}{out_ext}",
                alpha_channel=enh.alpha_channel,
                bit_depth=norm_f.bit_depth,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            _, peak_b = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            assert hashlib.sha256(fpath.read_bytes()).hexdigest() == orig_sha
            metrics = compute_preservation_metrics(
                before_img=norm_f.data,
                after_img=enh.enhanced_data,
                is_bayer=False,
            )
            results["format_matrix"].append(
                {
                    "file": fname,
                    "format": fmt,
                    "category": cat,
                    "mode": mode,
                    "metric_type": "PROXY_FORMAT_INTEGRITY",
                    "dimensions_preserved": enh.enhanced_data.shape[:2] == norm_f.data.shape[:2],
                    "alpha_preserved": (enh.alpha_channel is not None) if with_alpha else True,
                    "bg_hf_before": round(float(metrics.bg_noise_hf_before), 6),
                    "bg_hf_after": round(float(metrics.bg_noise_hf_after), 6),
                    "star_flux_ratio": round(float(metrics.median_star_flux_ratio), 4) if metrics.median_star_flux_ratio is not None else None,
                    "applied_count": len(enh.applied_operations),
                    "skipped_count": len(enh.skipped_operations),
                    "output_validated": enh.output_validation_passed and out_p.is_file(),
                    "runtime_ms": elapsed_ms,
                    "peak_tracemalloc_mb": round(peak_b / (1024 * 1024), 2),
                }
            )

    return results


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "level": 18,
        "scientific_fits_validation": run_scientific_fits_validation(),
        "photographic_validation": run_photographic_validation(),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "saved_to": str(OUT_JSON),
        "fits_gt": report["scientific_fits_validation"]["ground_truth_synthetic"],
        "fits_proxy_count": len(report["scientific_fits_validation"]["permitted_real_fits_proxy"]),
        "photo_gt": report["photographic_validation"]["ground_truth_synthetic"],
        "photo_formats": [r["format"] for r in report["photographic_validation"]["format_matrix"]],
    }, indent=2))


if __name__ == "__main__":
    main()
