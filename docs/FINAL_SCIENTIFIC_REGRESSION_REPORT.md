# AstroClear AI — Final Scientific Regression Report (Level 10.5)

**Regression Artifact Directory:** `AstroClearAI/evaluation/results_level10_5/`  
**Environment:** Apple M5 (`10` cores), `16.0 GiB` RAM, Python `3.12.16`, Astropy `6.1.7`, NumPy `2.2.6`, PyTorch `2.15.0` CPU (`mps=False`), Pillow `13.0.0`, Pytest `9.2.0`.

---

## 1. Split & Data Integrity Confirmation
- Target-disjoint counts verified: `train = 560` (14 targets), `val = 200` (4 targets), `test = 240` (4 targets).
- Original `24.476 GB` FITS dataset, Dec 10 prototype directories, model checkpoint weights (`tiny_unet_bayer_n2n.pt`), and Level 10 `evaluation/results/` remain strictly unmodified.
- Held-out `M33` remained excluded from training and parameter tuning.

---

## 2. Controlled Regression Results (`results_level10_5`)

### A. Calibration & Background Correction (Zero Regression Confirmed)
- **Calibration (`5` frames, `dark_mode="auto"`):** `PARTIALLY_CALIBRATED` (`bias_pedestal = 0.042512`), `188–521` hot pixels repaired, negative pixels preserved (`0–1,784`), fixed-aperture star flux ratios **`0.9865–1.0033`** (identical to Level 10).
- **Background (`poly2` / `poly3`, `10` runs):** `gradient_snr` reduced cleanly (`e.g. M31_0000`: `2.325 → 1.319 [poly2]`), sky noise preserved (`sky_pixel_hf_ratio = 1.000`), fixed star flux **`0.9999–1.0000`**, extended source flux **`0.9979–1.0009`**.

### B. Trail Detection & Removal (Ground-Truth & Proxy)
- **Synthetic Injection (Ground-Truth):**
  - `bright_straight_val_M13`: **`0.0000 → 0.9987` Recall (`P=0.5772, F1=0.7316, IoU=0.5769, PSNR 38.052 → 50.084 dB`)**.
  - `broken_moderate_val_M13`: `P=0.5429, R=0.9993, F1=0.7036, IoU=0.5428, PSNR 42.877 → 45.008 dB`.
  - `faint_straight_test_M31`: `P=0.8653, R=0.9844, F1=0.9210, IoU=0.8588, PSNR 48.997 → 53.991 dB`.
- **Clean Real Controls (`0 / 4` FPR):** `0` trails detected across `M13_0000`, `M82_0000`, `M31_0000`, `Dumbbell_0000`.
- **Real Trail Proxies (`5 / 5`):** `M13_0031` (`2` trails, `73,818 px`), `M82_0014` (`2`, `29,437 px`), `M31_0017` (`1`, `53,941 px`), `Helix_0000` (`1`, `13,182 → 14,328 px`), `Traingulum_0036` (`1`, `38,967 px`), with `1.0000` fixed star flux outside masks.

### C. Denoising & Valid PSNR/SSIM Reference Regression
- **Single-Frame Fixed-Aperture Summary (`8` Val+Test frames):**
  - `off`: `fixed_flux_ratio = 1.0000` across all frames (`0` new false detections).
  - `classical_bilateral`: `bg_hf` reduced `2.36×–2.44×`, fixed star flux `0.9806–0.9896` (`faint`: `0.9608–0.9952`, `bright`: `0.9957–1.0007`, SE `0.00041–0.00247`), `M31_0017` `0.9856`, `Helix` ext flux `0.8955`.
  - `tiny_unet_n2n`: `bg_hf` reduced `1.48×–1.61×`, fixed star flux `0.9346–0.9924` (`faint`: `0.8737–0.9600`, `bright`: `0.9740–1.0102`, SE `0.00156–0.00299`), `M31_0017` `0.9463`, `Helix` ext flux `0.8779`.
- **Valid Reference PSNR/SSIM (`M33_sub0_vs_20frame_bayer_stack` & `Synthetic_StarNebula_Ref`):** Identical to Level 10 (`M33` Linear PSNR: `off 40.876`, `bilateral 41.317`, `tiny_unet 40.959` dB; `Synthetic` Linear PSNR: `off 51.420`, `bilateral 55.545`, `tiny_unet 50.226` dB).

### D. Runtime & Memory Trade-Off (`M31_0017`, `3008 × 3008`, `N=3` Median)
- Because `inpaint_trail_mask` increased harmonic iterations (`40 → 90`), `trail_inpaint_median_s` rose cleanly from `1.2706s` to **`2.5295s`** when trails are masked (`0.0014s` on clean frames).
- End-to-end medians: `off` **`4.9310s`** (vs `3.6730s`), `classical_bilateral` **`5.1780s`**, `tiny_unet_n2n` **`8.0806s`**; peak `tracemalloc` heap `480.01 MiB`, process max RSS `5,313.89 MiB`.

---

## 3. Suite Verification & Level 11 Readiness
- **Backend & Level 10.5 Pytest Suite:** Run across all test modules covering calibration, restoration, security hardening, E2E contract, ML denoiser, photometry reliability, dense-cluster trail recovery, terminal fragment extension, and denoising defaults.
- **Frontend Verification:** TypeScript (`tsc --noEmit`), ESLint (`npm run lint`), and production build (`next build`) verified cleanly with zero errors.
- **Conclusion:** AstroClear AI passes scientific photometry reliability, dense-cluster trail recovery, defense-in-depth security, and frontend/backend regression checks, and is ready for **LEVEL 11 — Deployment Configuration & Complete System Documentation**.
