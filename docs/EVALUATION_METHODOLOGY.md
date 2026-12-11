# AstroClear AI — Level 10 Evaluation Methodology

## 1. Scientific Integrity & Split Separation Policy
- **Read-Only Dataset Rule:** All evaluation reads directly from `/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset/` in read-only mode. Synthetic trail and reference-noise experiments operate solely on in-memory NumPy arrays copied from FITS images; no original dataset file is altered or overwritten.
- **Verified Target-Disjoint Split Counts (`backend/app/ml/splits.py`):**
  - `train`: `14` celestial targets, `560` raw `.fits` light frames (`Cocoon`, `Cresent_Nebula`, `Eagle_Nebula`, `Iris`, `Lagoon`, `M5`, `M12`, `M28`, `M51`, `M63_Sunflower`, `M71`, `M101`, `NGC6823`, `Pacman`). Never evaluated as generalization evidence.
  - `val`: `4` unseen targets, `200` raw `.fits` light frames (`M13`, `Wizard_Nebula`, `M82`, `Trifid`).
  - `test`: `4` held-out targets, `240` raw `.fits` light frames (`M31`, `M33 + Traingulum`, `Dumbbell + M27_Dumbbell`, `Helix`).
  - **M33 Leakage Policy:** `M33` remained untouched during Level 5 training and hyperparameter selection; it was used exclusively here as a held-out test clean-reference stack benchmark.

## 2. Evaluation Suites & Modules (`AstroClearAI/evaluation/`)
- **`photometry_metrics.py` (`evaluate_fixed_photometry`):** Resolves the Level 8 photometric anomaly by comparing two protocols side-by-side on identical `(G1 + G2)/2` Bayer luminance planes:
  1. *Dynamic Protocol (`detect_stars`)*: Re-thresholds both before and after images at `bg_med + 6.0 * bg_hf`, causing segmentation footprints and detection thresholds to shift whenever a denoiser reduces `bg_hf`.
  2. *Fixed-Threshold & Fixed-Aperture Protocol*: Detects stars once on the pre-denoising baseline at fixed `T_fixed = bg_med_before + 6.0 * bg_hf_before`, measures source counts and new detections above `T_fixed` in the processed frame, and integrates sky-subtracted flux inside identical circular apertures (`r_ap = 3.0` subgrid px, annulus `r_in = 5.0` to `r_out = 8.0` px) centered on fixed baseline coordinates. Reports overall median, bright quartile (`>= P75`), faint quartile (`<= P25`), P10, and P90 flux ratios.
- **`calibration_metrics.py`:** Runs `CalibrationEngine(dark_mode="auto", repair_hot_pixels=True)` against `Calibration_frames/{Master_Bias,Master_Dark,Master_Flat}.fit`, tracking actual calibration state (`PARTIALLY_CALIBRATED` vs `FULLY_CALIBRATED`), pedestal subtraction source, background MAD/std/HF noise, negative pixel preservation, and pedestal-compensated fixed-threshold star retention.
- **`background_metrics.py`:** Compares `poly2` and `poly3` background subtraction using identical star-and-nebula exclusion masks (`build_star_and_nebula_mask`), measuring 6×6 block sky uniformity (`sky_uniformity_std`), `gradient_ptp`, `gradient_snr`, unaffected sky HF ratio, fixed-aperture star flux ratio, and extended nebula/galaxy flux ratio.
- **`trail_metrics.py`:** Separates **(a) Synthetic Ground-Truth Injection** (fixed RNG seed `42`+case index on calibrated/sky-flattened copies: core Recall, 3-px tolerance-ribbon Precision, F1, IoU, bitwise equality outside mask, and ground-truth PSNR/SSIM via `skimage.metrics`), **(b) Clean Real-Frame FPR**, and **(c) Real Trail-Affected Proxy Metrics** (confident detections, reconstructed px/%, fixed photometry without GT masks).
- **`denoising_metrics.py`:** Compares `off`, `classical_bilateral`, and `tiny_unet_n2n` on identical Level 4 baseline outputs across `3` Val frames + `5` Test frames, plus two legitimate ground-truth PSNR/SSIM benchmarks (`M33` integer-aligned 20-frame clean Bayer stack `frames 20..39` vs `frame 0`, and `Synthetic_StarNebula_Ref` clean synthetic 512×512 star+nebula scene + Gaussian noise σ=0.0025).
- **`performance_metrics.py`:** Runs `3` full pipeline repeats on a representative `3008 × 3008` (`17.27 MiB`) real `.fits` frame (`M31_0017`), recording median stage latencies, Python `tracemalloc` heap peak, and OS `ru_maxrss` peak RSS.
- **`visualize_results.py`:** Uses **identical linear quantile + mild `asinh` stretch bounds** computed once from the baseline frame across all panels of a figure so visual comparisons never bias brightness across methods.

## 3. PSNR & SSIM Ground-Truth Classification
| Metric Category | Benchmarks Applied | Valid Reference Basis |
|---|---|---|
| **Ground-Truth Metrics** | `Synthetic Trail Injection` (3 cases), `M33_sub0_vs_20frame_bayer_stack`, `Synthetic_StarNebula_Ref` | Clean pre-injection image / integer-aligned 20-sub sigma-clipped stack / synthetic noiseless frame |
| **Proxy Metrics Only** | Single-frame `M13`, `Wizard_Nebula`, `M82`, `M31`, `Dumbbell`, `Helix`, `Traingulum` | No noiseless reference or manual pixel trail masks exist; PSNR/SSIM deliberately **NOT EVALUATED** |
