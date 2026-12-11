# AstroClear AI — Scientific Limitations & Photometric Cautions

This document summarizes the measured scientific boundaries established across Levels 3, 4, 5, 10, and 10.5. AstroClear AI prioritizes transparent reporting over cosmetic claims.

---

## 1. Partial Calibration & Dark-Current Limitations
- **Master Calibration Compatibility (`backend/app/processing/compatibility.py`):** Applying a mismatched `Master_Dark` blindly injects wrong dark-current patterns or double-subtracts bias (`Dark = Bias + DarkCurrent`). Across audited dataset frames (`ZWO ASI533MC Pro`), `Master_Dark.fit` (`-10.2°C`, `60s`, median `0.042577`) showed only `0–3.8%` hot-pixel spatial overlap with inspected light frames and mismatched temperature on warm targets (`Iris_0000` at `+9.8°C`).
- **Bias Pedestal Fallback (`CALIBRATION_AUDIT.md`):** When `Master_Dark` fails compatibility checks and a validated `Master_Bias` (median `0.042512`) is supplied, `CalibrationEngine` subtracts the bias pedestal and repairs isolated hot pixels rather than forcing dark-current subtraction. Such outputs are explicitly tagged **`PARTIALLY_CALIBRATED`** with `dark_current_subtracted = False` in `audit.json` and the UI.
- **Residual Shot & Thermal Noise:** Single-exposure Poisson shot noise and unsubtracted dark current remain in `PARTIALLY_CALIBRATED` or `UNCALIBRATED` outputs when matching darks are absent.

---

## 2. Satellite Trail Detection & Harmonic Inpainting Boundaries
- **No Ground-Truth Masks on Real FITS Frames:** Real competition trail frames (`M31_0017`, `M13_0031`, `M82_0014`, `Helix_0000`, `Traingulum_0036`, `M63_Sunflower_0016`, etc.) lack manually drawn ground-truth pixel masks, so pixel-level precision/recall/IoU (`0.54–0.92` F1 on synthetic injections) is proven only on synthetic trail injections; real frames use clean-control FPR (`0 / 4` clean controls in Level 10.5 regression, `0 / 8` in Level 4) and masked pixel counts as proxies.
- **Ultra-Faint Streaks & Bright-Wing Shoulders (`Helix_0000`):** Very faint streaks falling below detection thresholds may remain unmasked, and on `Helix_0000` one bright shoulder edge (`xm+1` at `y~2200`) leaves a subtle faint ghost residual (`0.132` vs `0.127` sky) because parameters were deliberately frozen rather than over-tuned on the held-out test frame.
- **Harmonic Reconstruction Is Not Observational Recovery:** Harmonic diffusion smoothly interpolates masked trail strips per Bayer subplane using boundary Laplace relaxation (`n_iters=90`). If a trail crosses directly over a star or galaxy core, the occluded profile is replaced smoothly rather than restored from ground truth. Reconstructed pixels are explicitly flagged in `trail_mask.fits`, `reconstructed_regions`, and `audit.json`. Pixels outside the mask stay bit-for-bit identical (`fixed_star_flux_ratio = 1.0000`).

---

## 3. Optional Denoiser Photometric Attenuation (`classical_bilateral` & `tiny_unet_n2n`)
Level 10 and 10.5 fixed-aperture photometry (`r_ap=3.0`, `r_in=5.0`, `r_out=8.0` on identical pre-denoising centroids) revealed real photometric signal loss when optional denoising runs on single-exposure Bayer frames:

| Mode (8 Val+Test Frames, Level 10.5) | Background HF Noise Reduction | Fixed-Aperture Star Flux Ratio (Overall) | Faint-Star Flux Ratio | `Helix_0000` Extended-Source Flux Ratio | Default Status |
|---|---|---|---|---|---|
| **`off`** | `1.00×` (untouched) | **`1.0000`** | **`1.0000`** | **`1.0000`** | **Default (`on` / `off` = `off`)** |
| `classical_bilateral` | `2.36× – 2.44×` | `0.9806 – 0.9896` (`M31_0017`: `0.9856`) | `0.9608 – 0.9952` | `0.8955` (`-10.45%`) | Optional |
| `tiny_unet_n2n` | `1.48× – 1.61×` | `0.9346 – 0.9924` (`M31_0017`: `0.9463`) | `0.8737 – 0.9600` | `0.8779` (`-12.21%`) | Optional (requires verified checkpoint) |

- **Why `denoise_mode="off"` Is Default:** While both optional denoisers measurably lower sky high-frequency noise (and improve linear PSNR on `M33` vs. 20-frame clean stack: `off 40.876 dB` -> `tiny_unet 40.959 dB` -> `bilateral 41.317 dB`), they measurably attenuate faint stars (`~4–13%`) and diffuse nebula emission (`~10–12%` on `Helix_0000`). Keeping denoising disabled by default guarantees strict photometric fidelity (`1.0000` outside trail masks) unless a user explicitly opts in for visual smoothing.

---

## 4. Ground-Truth vs. Proxy Metrics & Dataset Scope
- **Reference Metrics (`PSNR` / `SSIM`):** Computed **only** where valid references exist (`M33` single sub vs. non-overlapping 20-frame stack, synthetic Star+Nebula phantom, and synthetic trail injections where the pre-trail image is retained). Never fabricated for ordinary single-frame targets.
- **M33 Isolation:** `M33/r_M33_*.fit` and `Traingulum` were held out exclusively as the test split and never used for training `tiny_unet_n2n.pt` or tuning Level 10.5 trail thresholds.
- **Sensor & Bit-Depth Scope:** Current ML model and Bayer splitting are calibrated and tested around 2D Bayer `RGGB` single-frame exposures (competition dataset: `ZWO ASI533MC Pro`, `3008×3008`, `60s`, `GAIN=200`, `OFFSET=70`). Monochrome/non-RGGB multi-channel FITS cubes behave differently or fallback cleanly without forcing AI denoising.
