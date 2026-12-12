# LEVEL 18 — Scientific & Photographic Validation Completion Report

**Project:** AstroClear AI (`AstroClearAI/`)  
**Level 16 Merge Commit (`main`):** `5374b98`  
**Level 18 Branch:** `feat/level-18-validation`  
**M33 Isolation:** Enforced (`M33` excluded from tuning, selection, and execution here)  
**Status:** Validated, documented, and awaiting review prior to merge.

---

## 1. Implementation Summary

Level 18 establishes an integrated cross-pipeline validation suite covering:
- **Reproducible Evaluation Harness:** `evaluation/run_level18_validation.py` generating `evaluation/results_level18/level18_validation_results.json`.
- **Automated Cross-Pipeline & Regression Pytest Suite:** `backend/tests/test_level18_validation.py`.

All existing Level 0–16 modules (`backend/app/processing/`, `backend/app/ml/`, `backend/app/photographic/`, `backend/app/adaptive/`, `backend/app/quality/`) remain preserved without duplication.

---

## 2. Methodology & Ground-Truth vs Proxy Distinction

- **Ground-Truth Reference Metrics (`GROUND_TRUTH_REFERENCE`):** Computed using `skimage.metrics.peak_signal_noise_ratio` and `structural_similarity` **strictly** against synthetic clean starfield/nebula arrays where an exact noise-free/gradient-free reference exists.
- **Proxy Metrics (`PROXY_NO_GROUND_TRUTH` / `PROXY_FORMAT_INTEGRITY`):** Computed on real read-only validation FITS exposures (`M13`) and photographic format captures (`.jpg`, `.png`, `.tiff`) without inventing ground-truth PSNR or SSIM. Measures background high-frequency noise (`bg_noise_hf`), gradient SNR, fixed-aperture star flux ratio, extended-source flux ratio, runtime, and peak `tracemalloc` allocation.

---

## 3. Observed Benchmark & Validation Results

### A. Scientific FITS Validation

| Benchmark | Type | PSNR Before -> After (dB) | SSIM Before -> After | Gradient SNR Before -> After | Star Flux Ratio | Runtime / Peak `tracemalloc` |
|---|---|---:|---:|---:|---:|---|
| Synthetic FITS Gradient+Noise | `GROUND_TRUTH_REFERENCE` | `39.987 -> 47.571` | `0.97151 -> 0.98271` | `5.797 -> 0.786` | `1.0008` | `120.39 ms` / `4.00 MB` |
| `M13` Clean (`0000.fits`, `PARTIALLY_CALIBRATED`) | `PROXY_NO_GROUND_TRUTH` | N/A | N/A | `0.130 -> 0.069` | `1.0000` | `3,854.61 ms` / `513.72 MB` |
| `M13` Trail (`0031.fits`, `2` trails / `73,818` px) | `PROXY_NO_GROUND_TRUTH` | N/A | N/A | `0.117 -> 0.079` | `1.0000` | `6,505.39 ms` / `827.17 MB` |

- Negative linear pixels preserved (`negative_pixels_preserved: true`), `BAYERPAT="RGGB"` & `EXPTIME` preserved, raw SHA-256 unchanged, `ProcessRequest.denoise_mode == "off"` confirmed.

### B. Photographic Validation

| Case / Format | Mode | Metric Type | Highlight / Key Finding | `bg_noise_hf` Before -> After | Star Flux Ratio | Runtime / Peak `tracemalloc` |
|---|---|---|---|---:|---:|---|
| Synthetic Clean Ref (`320×320` TIFF) | `conservative` | `GROUND_TRUTH_REFERENCE` | PSNR `34.902 -> 34.254` dB*, SSIM `0.74098 -> 0.75246` | `0.018056 -> 0.017008` | — | — |
| `night_mobile.jpg` (JPEG) | `conservative` | `PROXY_FORMAT_INTEGRITY` | `3` applied, `3` skipped, dims & JPEG decoded OK | `0.009101 -> 0.008428` | `1.0245` | `26.93 ms` / `7.43 MB` |
| `nebula_alpha.png` (RGBA PNG) | `balanced` | `PROXY_FORMAT_INTEGRITY` | Alpha channel preserved, `5` applied, `1` skipped | `0.018201 -> 0.016033` | `0.9985` | `155.54 ms` / `11.98 MB` |
| `deepsky_16bit.tiff` (16-bit TIFF) | `conservative` | `PROXY_FORMAT_INTEGRITY` | 16-bit depth preserved, validated on disk | `0.018054 -> 0.017008` | `1.0224` | `31.66 ms` / `7.45 MB` |

*\*Note on Reference PSNR vs SSIM:* Conservative tone/exposure lifting shifts global brightness away from the raw un-lifted pixels, lowering pixel-MSE PSNR (`-0.65 dB`) while increasing structural similarity (`+0.0115` SSIM) and lowering high-frequency dispersion.

### C. Cross-Pipeline Safety Verified (`backend/tests/test_level18_validation.py`)
- FITS blocked from `enhance_photographic_image` and `run_photographic_restoration` (`ValueError`).
- JPEG/PNG/TIFF blocked from `/api/v1/calibrate`, `CalibrationEngine`, and `tiny_unet_n2n` (`422`), even after manual category override to `FITS_TELESCOPE` (`format_precedence_applied=True`, `/adaptive/{id}/confirm` on `scientific_fits` returns `409 Conflict`).
- Scientific vs Photographic `QualityReport` metric key sets confirmed disjoint; `UNKNOWN_REVIEW_REQUIRED` gated behind `409` confirmation; `.heic`/`.dng` rejected (`415`); memory budget preflight enforces limits (`49.6 MB` minimum estimate for `120×120` 3-ch PNG rejects under `32 MB` cap and accepts under `128 MB` while rejecting `2500×2500`).

---

## 4. Test & Build Summary

- **Backend Full Suite (`uv run pytest -q`):** **83 passed, 0 failed in 48.71s** (zero skipped tests).
- **Frontend Checks:** `npm run lint` (`0`), `npx tsc --noEmit` (`0`), `npm run build` (`0`).

---

## 5. Changed Files

**Created:**
- `evaluation/run_level18_validation.py`
- `evaluation/results_level18/level18_validation_results.json`
- `backend/tests/test_level18_validation.py`
- `docs/LEVEL_18_COMPLETION_REPORT.md`

**Modified:** None (`backend/app/processing/`, `backend/app/ml/`, and earlier evaluation results untouched).

---

## 6. Known Limitations

1. **No Real-World Pixel Ground Truth:** Real telescope sub-frames (`M13`) and field smartphone photos lack distortion-free optical references, so real-frame quality must be interpreted strictly via proxy photometry, sky noise, and gradient metrics rather than PSNR/SSIM.
2. **Memory & Bit-Depth Tradeoffs:** Full-resolution `3008×3008` FITS restoration + trail inpainting peaked at `827.17 MB` Python traced allocation, confirming single-worker memory-budget bounds remain essential on constrained hosts, and 8-bit JPEGs remain limited by source quantization.
