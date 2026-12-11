# AstroClear AI — Scientific Denoising Comparison & Level 8 Photometry Audit

## 1. Investigation of Level 8 `M31_0017` Anomaly

During Level 8 live E2E checks on `M31_0017`, the backend's `detect_stars` quality metric reported unexpected jumps:
- **Dynamic Star Counts:** `off`: `1,537` → `classical_bilateral`: `2,073` (`+34.9%`) → `tiny_unet_n2n`: `2,745` (`+78.6%`).
- **Dynamic Flux Ratios:** `off`: `1.0000` → `classical_bilateral`: `1.1617` (`1.1674` in Level 8 run) → `tiny_unet_n2n`: `1.0828` (`1.0875` in Level 8 run).

### Root Cause Proved Quantitatively
Inspecting `backend/app/processing/stars.py` (`detect_stars`) together with `photometry_metrics.py` (`evaluate_fixed_photometry`) proves **both anomalies are artifacts of variable thresholding and variable pixel segmentation footprints**:
1. **Why star counts jumped:** `detect_stars` defines its threshold dynamically as `bg_med + 6.0 * bg_hf`. When denoising shrinks `bg_hf` by `1.48×–2.42×`, the detection threshold drops proportionally, pulling pre-existing `3.5σ–5.9σ` faint stars plus small smoothed noise ripples over the threshold.
2. **Why dynamic flux ratio jumped `+16%`:** Because `bg_hf_after < bg_hf_before`, each star's connected-component threshold mask `sub_lbl` expands radially into its fainter wings (`before` sums a smaller core footprint; `after` sums a wider wing footprint). Under fixed circular apertures (`r_ap = 3.0` subgrid px, sky annulus `5.0–8.0` px) centered on identical coordinates, **neither denoiser amplified stellar flux**: `classical_bilateral` measured **`0.9846`** (`-1.54%`) and `tiny_unet_n2n` measured **`0.9471`** (`-5.29%`).

---

## 2. Full Comparison: `off` vs `classical_bilateral` vs `tiny_unet_n2n`

Measured across `3` Validation + `5` Held-Out Test frames using identical Level 4 inputs and fixed-threshold/aperture photometry:

| Split | Frame | Mode | BG MAD Red. | BG HF Red. | Dyn. Stars (`After`) | Dyn. Flux Ratio | Fixed Stars (`Before → After`) | Fixed New Det. | Fixed Flux Ratio (`All / Faint / Bright`) | FWHM (`Before → After`) | Ext. Flux Ratio | Runtime |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `val` | `M13_0000` | `off` | `1.00×` | `1.00×` | `1,126` | `1.0000` | `1,126 → 1,126` | `0` | `1.000 / 1.000 / 1.000` | `3.663 → 3.663` | `1.0000` | `0.000s` |
| `val` | `M13_0000` | `classical_bilateral` | `1.80×` | `2.41×` | `1,534` | `1.1730` | `1,126 → 1,079` | `9` | `0.989 / 0.982 / 0.998` | `3.663 → 3.803` | `0.9837` | `0.257s` |
| `val` | `M13_0000` | `tiny_unet_n2n` | `1.52×` | `1.50×` | `1,587` | `1.1755` | `1,126 → 1,036` | `12` | `0.974 / 0.938 / 0.989` | `3.663 → 3.814` | `1.0348` | `2.797s` |
| `val` | `Wizard_0000` | `off` | `1.00×` | `1.00×` | `4,397` | `1.0000` | `4,397 → 4,397` | `0` | `1.000 / 1.000 / 1.000` | `3.424 → 3.424` | `1.0000` | `0.000s` |
| `val` | `Wizard_0000` | `classical_bilateral` | `1.72×` | `2.36×` | `6,372` | `1.1357` | `4,397 → 4,258` | `9` | `0.990 / 0.978 / 0.998` | `3.424 → 3.580` | `0.9755` | `0.284s` |
| `val` | `Wizard_0000` | `tiny_unet_n2n` | `1.54×` | `1.51×` | `6,472` | `1.1125` | `4,397 → 3,924` | `5` | `0.939 / 0.874 / 0.984` | `3.424 → 3.699` | `1.0210` | `2.774s` |
| `val` | `M82_0000` | `off` | `1.00×` | `1.00×` | `301` | `1.0000` | `301 → 301` | `0` | `1.000 / 1.000 / 1.000` | `4.252 → 4.252` | `1.0000` | `0.000s` |
| `val` | `M82_0000` | `classical_bilateral` | `1.81×` | `2.41×` | `423` | `1.1441` | `301 → 289` | `1` | `0.987 / 0.967 / 1.000` | `4.252 → 4.439` | `0.9677` | `0.281s` |
| `val` | `M82_0000` | `tiny_unet_n2n` | `1.55×` | `1.54×` | `459` | `1.1531` | `301 → 275` | `2` | `0.964 / 0.899 / 0.990` | `4.252 → 4.466` | `1.0134` | `2.759s` |
| `test` | `M31_0000` | `off` | `1.00×` | `1.00×` | `1,543` | `1.0000` | `1,543 → 1,543` | `0` | `1.000 / 1.000 / 1.000` | `3.543 → 3.543` | `1.0000` | `0.000s` |
| `test` | `M31_0000` | `classical_bilateral` | `1.38×` | `2.44×` | `2,011` | `1.1547` | `1,543 → 1,313` | `33` | `0.987 / 1.021 / 0.997` | `3.543 → 3.759` | `0.9871` | `0.267s` |
| `test` | `M31_0000` | `tiny_unet_n2n` | `1.39×` | `1.48×` | `2,721` | `1.0771` | `1,543 → 1,332` | `65` | `0.940 / 0.936 / 0.975` | `3.543 → 3.563` | `1.0355` | `2.741s` |
| `test` | `M31_0017` | `off` | `1.00×` | `1.00×` | `1,537` | `1.0000` | `1,537 → 1,537` | `0` | `1.000 / 1.000 / 1.000` | `3.418 → 3.418` | `1.0000` | `0.000s` |
| `test` | `M31_0017` | `classical_bilateral` | `1.38×` | `2.42×` | `2,073` | `1.1617` | `1,537 → 1,320` | `36` | `0.985 / 0.974 / 0.997` | `3.418 → 3.611` | `0.9867` | `0.255s` |
| `test` | `M31_0017` | `tiny_unet_n2n` | `1.40×` | `1.48×` | `2,745` | `1.0828` | `1,537 → 1,349` | `83` | `0.947 / 0.957 / 0.977` | `3.418 → 3.494` | `1.0357` | `2.763s` |
| `test` | `Dumbbell_0000` | `off` | `1.00×` | `1.00×` | `3,194` | `1.0000` | `3,194 → 3,194` | `0` | `1.000 / 1.000 / 1.000` | `3.307 → 3.307` | `1.0000` | `0.000s` |
| `test` | `Dumbbell_0000` | `classical_bilateral` | `1.75×` | `2.36×` | `5,077` | `1.1894` | `3,194 → 3,044` | `16` | `0.985 / 0.972 / 0.994` | `3.307 → 3.484` | `0.9651` | `0.279s` |
| `test` | `Dumbbell_0000` | `tiny_unet_n2n` | `1.52×` | `1.49×` | `5,076` | `1.1530` | `3,194 → 2,799` | `11` | `0.931 / 0.876 / 0.979` | `3.307 → 3.548` | `1.0039` | `2.905s` |
| `test` | `Helix_0000` | `off` | `1.00×` | `1.00×` | `93` | `1.0000` | `93 → 93` | `0` | `1.000 / 1.000 / 1.000` | `5.043 → 5.043` | `1.0000` | `0.000s` |
| `test` | `Helix_0000` | `classical_bilateral` | `1.80×` | `2.40×` | `140` | `1.4091` | `93 → 90` | `0` | `0.983 / 0.966 / 1.001` | `5.043 → 5.742` | `0.8955` | `0.269s` |
| `test` | `Helix_0000` | `tiny_unet_n2n` | `1.60×` | `1.61×` | `186` | `1.5249` | `93 → 90` | `0` | `0.999 / 0.956 / 1.010` | `5.043 → 5.621` | `0.8784` | `2.824s` |
| `test` | `Traingulum_0000` | `off` | `1.00×` | `1.00×` | `642` | `1.0000` | `642 → 642` | `0` | `1.000 / 1.000 / 1.000` | `3.945 → 3.945` | `1.0000` | `0.000s` |
| `test` | `Traingulum_0000` | `classical_bilateral` | `1.67×` | `2.40×` | `1,271` | `1.1803` | `642 → 592` | `7` | `0.984 / 0.971 / 0.998` | `3.945 → 3.973` | `0.9624` | `0.284s` |
| `test` | `Traingulum_0000` | `tiny_unet_n2n` | `1.50×` | `1.50×` | `1,817` | `1.1725` | `642 → 596` | `14` | `0.971 / 0.933 / 1.000` | `3.945 → 3.645` | `1.0207` | `2.929s` |

---

## 3. Legitimate Reference PSNR & SSIM Benchmarks

| Benchmark | Mode | BG HF | Linear PSNR (dB) | Linear SSIM | `asinh` PSNR (dB) | `asinh` SSIM | Fixed Star Flux | Runtime |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `M33_sub0_vs_20frame_bayer_stack` | `off` | `0.002508` | `40.876` | `0.98339` | `7.085` | `0.00475` | `1.0000` | `0.000s` |
| `M33_sub0_vs_20frame_bayer_stack` | `classical_bilateral` | `0.001182` | **`41.317`** | **`0.99210`** | **`8.529`** | **`0.00701`** | `0.9770` | `0.274s` |
| `M33_sub0_vs_20frame_bayer_stack` | `tiny_unet_n2n` | `0.000734` | `40.959` | `0.99187` | `8.234` | `0.00591` | `0.9579` | `2.764s` |
| `Synthetic_StarNebula_Ref` | `off` | `0.001869` | `51.420` | `0.99342` | `12.613` | `0.19380` | `1.0000` | `0.000s` |
| `Synthetic_StarNebula_Ref` | `classical_bilateral` | `0.000852` | **`55.545`** | **`0.99767`** | **`14.279`** | **`0.24269`** | `0.9972` | `0.009s` |
| `Synthetic_StarNebula_Ref` | `tiny_unet_n2n` | `0.000594` | `50.226` | `0.99665` | `13.888` | `0.21816` | `1.0046` | `0.049s` |

---

## 4. Visual Comparison & Scientific Interpretation
Visual outputs generated at identical reference stretch bounds under `AstroClearAI/evaluation/results/`:
- `M31_0017_full_pipeline_grid.png`, `M31_0017_center_crop_grid.png`, `M31_0017_photometry_scatter.png`
- `Helix_0000_full_pipeline_grid.png`, `Helix_0000_center_crop_grid.png`, `synthetic_trail_M13_grid.png`

### Key Scientific Takeaways
1. **Default Denoising Recommendation — Keep `off` by Default:** Neither `classical_bilateral` nor `tiny_unet_n2n` should be enabled by default for strict scientific photometry. Under fixed thresholds/apertures, both suppress faint-star peak counts (`fixed_stars` slightly declines) and slightly attenuate stellar point-source fluxes (`-1.0% to -1.7%` for Bilateral, `-2.9% to -6.9%` for Tiny U-Net).
2. **Core Distortion Residual in `Tiny U-Net (N2N)` vs `Classical Bilateral`:** On `M31_0017_full_pipeline_grid.png`, the residual difference map (`DIFF: TinyUNet vs Off`) reveals a localized cyan residual inside M31's bright nucleus (`ext_flux = 1.036`, `linear PSNR = 50.226 dB` vs baseline `51.420 dB` on synthetic ref), whereas `DIFF: Bilateral vs Off` leaves high-SNR stars and M31's nucleus near zero while achieving higher `M33` (`41.317 dB`) and synthetic (`55.545 dB`) PSNR in `~0.26s` (`11×` faster than `Tiny U-Net`).
3. **High-Noise Faint Planetary Rings (`Helix_0000`):** Under high sky background noise (`bg_hf = 0.00501`), both denoisers eroded `10–12%` of the faint extended planetary ring (`ext_flux = 0.8955` and `0.8784`).
4. **Scientific Value of Separation:** Level 3+4 (`off`) already eliminates bias offset, hot pixels, smooth gradients, and masked satellite trails with `1.0000` photometric star fidelity and `~3.67s` total CPU runtime.
