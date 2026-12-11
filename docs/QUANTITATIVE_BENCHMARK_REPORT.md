# AstroClear AI — Quantitative Benchmark Report (Level 10)

**Generated:** `evaluation_summary.json` · **Seed:** `42`  
**Environment:** Apple M5 (`10` CPU cores), `16.0 GiB` RAM, `macOS-27.2.1-arm64`, Python `3.12.16`, Astropy `6.1.7`, NumPy `2.2.6`, PyTorch `2.15.0` (CPU; `mps_available=False`).

---

## 1. Calibration Benchmark (`CalibrationEngine`, `dark_mode="auto"`)

Because `Master_Dark.fit` was captured at a different sensor temperature/compatibility profile than raw light frames in this dataset (Level 3 audit) and `Master_Flat.fit` dimensions/compatibility status gated flat application, the compatibility checker honestly classified all 5 evaluated frames as **`PARTIALLY_CALIBRATED`** (`pedestal_source="bias_pedestal"`, `pedestal_subtracted=0.042512`, `dark_current_subtracted=False`, `flat_applied=False`).

| Split | Frame | Hot Pixels | BG Median (`Before → After`) | BG MAD (`Before → After`) | BG HF (`Before → After`) | Neg Px (`After`) | Fixed Stars (`Before → After`) | Fixed Flux Ratio | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` | `M13_0000` | `447` | `0.046997 → 0.004515` | `0.001086 → 0.001048` | `0.000991 → 0.001004` | `1,784` | `1,132 → 1,133` | `0.9865` | `1.401s` |
| `val` | `Wizard_0000` | `521` | `0.048706 → 0.006246` | `0.001267 → 0.001289` | `0.001174 → 0.001188` | `338` | `4,365 → 4,394` | `1.0008` | `1.368s` |
| `test` | `M31_0000` | `505` | `0.048706 → 0.006226` | `0.002172 → 0.002125` | `0.001174 → 0.001186` | `839` | `1,527 → 1,477` | `0.9947` | `1.451s` |
| `test` | `M31_0017` | `462` | `0.049072 → 0.006585` | `0.002262 → 0.002175` | `0.001214 → 0.001221` | `566` | `1,480 → 1,490` | `0.9954` | `1.414s` |
| `test` | `Helix_0000` | `188` | `0.168884 → 0.126875` | `0.005972 → 0.005269` | `0.004957 → 0.005021` | `0` | `122 → 131` | `1.0033` | `1.425s` |

Negative read-noise pixels (`338–1,784` pixels on dark-sky fields) were preserved unclipped.

---

## 2. Background Gradient Correction (`poly2` vs `poly3`)

| Split | Frame | Method | Grad SNR (`Before → After`) | Sky Uniformity Std (`Before → After`) | Fixed Star Flux | Faint Star Flux | Ext. Source Flux | Sky HF Ratio | Runtime |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `val` | `M13_0000` | `poly2` | `0.130 → 0.069` | `0.000081 → 0.000054` | `1.0000` | `1.0000` | `1.0000` | `1.000` | `0.662s` |
| `val` | `M13_0000` | `poly3` | `0.130 → 0.067` | `0.000081 → 0.000054` | `1.0000` | `1.0000` | `1.0000` | `1.000` | `0.765s` |
| `val` | `Wizard_0000` | `poly2` | `0.260 → 0.152` | `0.000133 → 0.000085` | `1.0000` | `1.0000` | `1.0009` | `1.000` | `0.776s` |
| `val` | `Wizard_0000` | `poly3` | `0.260 → 0.158` | `0.000133 → 0.000082` | `1.0000` | `0.9999` | `1.0009` | `1.000` | `0.830s` |
| `test` | `M31_0000` | `poly2` | `2.325 → 1.319` | `0.001649 → 0.001172` | `0.9999` | `0.9989` | `0.9986` | `1.000` | `0.650s` |
| `test` | `M31_0000` | `poly3` | `2.325 → 1.181` | `0.001649 → 0.001127` | `1.0000` | `1.0002` | `0.9979` | `1.000` | `0.769s` |
| `test` | `M31_0017` | `poly2` | `2.205 → 1.233` | `0.001676 → 0.001206` | `1.0000` | `1.0015` | `0.9993` | `1.000` | `0.688s` |
| `test` | `M31_0017` | `poly3` | `2.205 → 1.096` | `0.001676 → 0.001154` | `1.0000` | `0.9994` | `0.9995` | `1.000` | `0.774s` |
| `test` | `Helix_0000` | `poly2` | `0.742 → 0.098` | `0.001446 → 0.000239` | `1.0000` | `1.0000` | `0.9993` | `1.000` | `0.740s` |
| `test` | `Helix_0000` | `poly3` | `0.742 → 0.086` | `0.001446 → 0.000223` | `1.0000` | `1.0000` | `0.9993` | `1.000` | `0.831s` |

Both `poly2` and `poly3` preserved star fluxes (`0.9999–1.0000`), faint star fluxes (`0.9989–1.0015`), extended sources (`0.9979–1.0009`), and untouched stochastic noise (`sky_pixel_hf_ratio = 1.000`), reducing sky non-uniformity by `33%–84%` on gradient-affected frames.

---

## 3. Satellite & Aircraft Trail Evaluation

### A. Synthetic Trail Injection (Ground-Truth Pixel Masks)
| Scenario | Frame | Amp | GT Px | Pred Px | Precision | Recall | F1 | IoU | Bitwise Equal Outside Mask | PSNR (`Inj → Rest`) dB | SSIM (`Inj → Rest`) | Near-Trail Flux |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `bright_straight_val_M13` | `M13_0000` | `0.055` | `18,337` | `0` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `True` | `38.052 → 38.052` | `0.99324 → 0.99324` | `1.0000` |
| `broken_moderate_val_M13` | `M13_0000` | `0.035` | `14,992` | `51,081` | `0.5429` | `0.9993` | `0.7036` | `0.5428` | `True` | `42.877 → 45.255` | `0.99540 → 0.99896` | `1.0000` |
| `faint_straight_test_M31` | `M31_0000` | `0.018` | `18,353` | `37,713` | `0.8653` | `0.9844` | `0.9210` | `0.8588` | `True` | `48.997 → 53.975` | `0.99607 → 0.99946` | `1.0000` |

**Honest Failure Finding:** In `bright_straight_val_M13`, the synthetic trail passed diagonally straight across the dense globular cluster core of `M13`; merging into bright star-cluster cores triggered the detector's compactness/linearity rejection, resulting in `0` detection (`0%` recall). In contrast, both the broken off-center `M13` trail and the faint `M31` trail achieved `98.4%–99.9%` recall with `+2.38 dB` and `+4.98 dB` ground-truth PSNR gains.

### B. Clean Real Controls & Real Trail Proxy Frames (No Pixel Ground Truth)
- **Clean Controls (`0 / 4` False Positives — `0.0%` FPR):** `M13_0000`, `M82_0000`, `M31_0000`, and `Dumbbell_0000` each returned `0` trails, `0` reconstructed pixels, and `1.0000` fixed star flux preservation.
- **Real Trail Candidates (`5 / 5` Detected — Proxy Metrics Only):**

| Split | Frame | Trails Detected | Confidences | Reconstructed Px (%) | Fixed Stars (`Before → After`) | Fixed Flux Ratio | Detect Time | Inpaint Time |
|---|---|---:|---|---:|---:|---:|---:|---:|
| `val` | `M13_0031` | `2` | `[0.9457, 0.9325]` | `73,814 (0.816%)` | `1,010 → 1,031` | `1.0000` | `0.200s` | `1.274s` |
| `val` | `M82_0014` | `2` | `[0.9158, 0.8610]` | `29,437 (0.325%)` | `242 → 245` | `1.0000` | `0.154s` | `1.255s` |
| `test` | `M31_0017` | `1` | `[0.9990]` | `53,941 (0.596%)` | `1,507 → 1,513` | `1.0000` | `0.145s` | `1.278s` |
| `test` | `Helix_0000` | `1` | `[0.7554]` | `13,182 (0.146%)` | `129 → 93` | `1.0000` | `0.156s` | `1.302s` |
| `test` | `Traingulum_0036` | `1` | `[0.6629]` | `38,967 (0.431%)` | `650 → 625` | `1.0000` | `0.168s` | `1.283s` |

*Visual verification on `Helix_0000_full_pipeline_grid.png` shows that only the outer portion of the lower-left bright trail was masked (`0.146%`), leaving a brighter inner segment unmasked.*

---

## 4. Repeated Stage-by-Stage Runtime & Memory Benchmark (`N=3` Repeats)
Frame: `M31_0017` (`3008 × 3008` RGGB Bayer, `17.27 MiB` on disk):

| Stage | Median Time (s) | Notes |
|---|---:|---|
| `load_fits` | `0.0123s` | Astropy HDU read |
| `calibrate` (`dark_mode="auto"`) | `1.4502s` | Master validation, bias pedestal subtraction, hot-pixel repair |
| `background` (`poly2`) | `0.7822s` | Shared G1 mask + 4-channel weighted polynomial fit |
| `trail_detect` | `0.1577s` | 2×2 ridge screening + collinear merge |
| `trail_inpaint` | `1.2706s` | 40-iteration Jacobi harmonic diffusion per Bayer plane |
| `denoise_classical_bilateral` | `0.2568s` | Fast per-Bayer OpenCV bilateral filter |
| `denoise_tiny_unet_n2n` | `2.9832s` | CPU tiled inference (`512 × 512`, 32-px cosine overlap) |
| **Total (`off`)** | **`3.6730s`** | Baseline scientific restoration |
| **Total (`classical_bilateral`)** | **`3.9298s`** | Baseline + classical bilateral |
| **Total (`tiny_unet_n2n`)** | **`6.6562s`** | Baseline + Tiny U-Net CPU |

- **Peak Traced Python Allocation (`tracemalloc`):** `480.01 MiB` during benchmark (`103.55 MiB` isolated bilateral, `277.13–277.27 MiB` isolated Tiny U-Net).
- **Process Peak RSS (`ru_maxrss`):** `5,334.59 MiB` cumulative across repeated cached PyTorch/OpenCV/NumPy arenas inside `16 GiB` host RAM.
