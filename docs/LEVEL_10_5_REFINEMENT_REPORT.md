# AstroClear AI — Level 10.5 Scientific Refinement Report

**Base Commit Verified:** `04ce2adaa324fd364c61c16637826a9044fc98f0` (Level 10)  
**Branch:** `feat/level-10-5-refinement`  
**Regression Artifact Directory:** `AstroClearAI/evaluation/results_level10_5/` (Level 10 `evaluation/results/` preserved intact).

---

## 1. Problems Audited & Root Causes Identified

1. **Photometric Discrepancy in Backend Metrics (`backend/app/processing/metrics.py`):**
   - `compute_preservation_metrics` compared before/after star fluxes by matching two independent calls to `detect_stars`, where detection thresholds shifted dynamically with `bg_med + 6.0 * bg_hf` and connected-component pixel footprints expanded outward whenever denoising lowered `bg_hf`. This caused artificial flux inflation (`+16.17%` for `classical_bilateral`, `+8.18%` for `tiny_unet_n2n` on `M31_0017`).
2. **Dense Globular Cluster Trail Failure (`backend/app/processing/trails.py`):**
   - On `bright_straight_val_M13` (`amp=0.055`), the diagonal trail merged with M13's central globular cluster stars after 3×3 binary closing (`comp 113: diag_bin=798.4, px=2729, elong=10.39, perp_full=66.21 px`), failing `perp <= 10.0 px`. Standard PCA covariance was tilted `~3–5°` by off-axis cluster stars, pulling fitted lines far outside the narrow trail spine.
3. **Partial / Missing Terminal Segments & Harmonic Residual (`Helix_0000`):**
   - Pixel-level inspection showed two independent factors:
     - Short collinear edge segments (`comp 182: diag_bin=22.5 < min_seed_diag 27.0`, `d_perp=2.17 px`, `ang_diff=0.44°`) were discarded before merging, leaving the lower-left edge `y=2584..2660` unmasked.
     - Unweighted binary-mask PCA centerline + fixed `half_width_px=6.0` on noisy bright wings (`mad=0.00505`) left adjacent elevated shoulder pixels (`0.139–0.147`) outside the mask at `y=2200`, while `n_iters=40` Jacobi diffusion slowly converged across thick strips.
4. **Denoising Default Safety (`off`):**
   - Confirmed `denoise_mode="off"` across backend schemas (`ProcessRequest`), `JobManager`, frontend state defaults (`DEFAULT_CONFIG`), and `.env.example`. Added an explicit UI photometric notice in `ProcessingControlsPanel.tsx`.

---

## 2. Changes Implemented

| Component | Refinement | Scope Guard |
|---|---|---|
| [`backend/app/processing/metrics.py`](../backend/app/processing/metrics.py) | Added `FixedApertureSummary` and `measure_fixed_aperture_series()` (identical baseline coordinates, identical circular `r_ap=3.0` / `r_in=5.0` / `r_out=8.0` subgrid radii, edge-truncation & saturation exclusion, faint/medium/bright regimes, unmatched source tracking, and MAD uncertainty). Updated `compute_preservation_metrics()` to use it. | Preserves existing `PreservationMetrics` keys; adds trailing optional fields. |
| [`evaluation/photometry_metrics.py`](../evaluation/photometry_metrics.py) | Refactored to call shared backend `measure_fixed_aperture_series()` (single source of truth; zero duplicated math). | Preserves Level 10 fields and adds full uncertainty/invalid counters. |
| [`backend/app/processing/trails.py`](../backend/app/processing/trails.py) | Added `_extract_dense_cluster_spine()` (deterministic coarse-to-fine 2D projection histogram peak + SNR-weighted corridor polish + `elong_c >= 14`, `perp_c <= 6.5`, `inlier_ratio >= 0.48`, and `±16 px` flank contrast drop), collinear terminal fragment attachment (only onto validated long seeds), `_estimate_empirical_half_width()`, and `n_iters=90` harmonic diffusion. | Validated strictly on `val` targets (`M13`, `M82`, `Wizard_Nebula`); never tuned on held-out `test` targets. |
| [`frontend/src/components/processing/ProcessingControlsPanel.tsx`](../frontend/src/components/processing/ProcessingControlsPanel.tsx) & [`.env.example`](../.env.example) | Added visible UI photometric caution notice under Denoising Options; documented safe `denoise_mode="off"` default in `.env.example`. | Zero change to model weights or API defaults. |
| [`evaluation/run_evaluation.py`](../evaluation/run_evaluation.py) & [`evaluation/denoising_metrics.py`](../evaluation/denoising_metrics.py) | Added `--results-dir` override so Level 10 `evaluation/results/` remains completely preserved; added `medium` quartile, `unmatched_before_sources`, `invalid_measurement_count`, and `flux_ratio_uncertainty` columns. | Preserves Level 10 reports and outputs. |

---

## 3. Limitations & Next Step (Level 11)
- **No Held-Out Tuning:** `Helix_0000` shoulder offset (`xm+1` left unmasked on one side of its bright `y=2200` wing due to unweighted binary-mask centerline fitting) remains partially visible as a faint ghost streak (`0.132` vs `0.127` sky); deliberately not over-tuned on a held-out test frame.
- **Ready for Level 11:** Production deployment packaging, Docker/backend hosting configuration, root `README.md` synthesis, and final release checklist.
