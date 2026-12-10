# AstroClear AI — Level 5 Baseline vs. Classical vs. AI Model Comparison

## 1. Training Configuration & Resource Usage
- **Hardware:** Apple M5, `16 GiB` RAM, PyTorch `2.15.0` CPU (`mps = False`).
- **Training Data (Zero Leakage):** `336` calibrated, `poly2`-flattened `5×256×256` RGGB `asinh` patches extracted strictly from `28` frames across the **`14` TRAIN targets** (`71.9 s` prep). Zero `val` or `test` frames used.
- **`TinyUNet-Bayer` (`width=24`):** `266,044` params, `6` epochs (`batch=8`, `lr=4e-4`, `γ=2.0`, `star_weight=0.35`), **`116.09 s`** wall time (`rec` loss `0.36578 → 0.31830`).
- **`NAFNet-Lite-Bayer` (`width=24`):** `256,492` params, `6` epochs, **`267.18 s`** wall time (`rec` loss `0.34306 → 0.27000`, `reg` rose to `0.17756`).

---

## 2. Validation Split Evaluation (`4` Unseen Targets — Model Selection)

| Target Frame | Method | `bg_hf` (`Reduction`) | `bg_mad` (`Reduction`) | Stars | Fixed-Ap. Flux (`med/p10`) | FWHM (px) | Ext. Flux Ratio | Inf. Time |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `M13_0000` | Level 4 Baseline | `0.001004` (`1.00×`) | `0.001045` (`1.00×`) | `1,126` | `1.000` | `3.663` | `1.000` | — |
| `M13_0000` | Classical Starlet | `0.000002` (`502×`) | `0.000109` (`9.59×`) | `4,568` | — | `5.566` | `0.969` | `0.53s` |
| `M13_0000` | Classical Bilateral (`1.2σ`) | `0.000416` (`2.41×`) | `0.000581` (`1.80×`) | `1,534` | `0.997 / 0.972` | `3.803` | `0.984` | `0.27s` |
| `M13_0000` | **`TinyUNet-Bayer` (N2N)** | `0.000670` (`1.50×`) | `0.000689` (`1.52×`) | `1,587` | `1.056 / 0.985` | `3.814` | **`1.035`** | `3.17s` |
| `M13_0000` | `NAFNet-Lite-Bayer` (N2N) | `0.000127` (`7.91×`) | `0.000191` (`5.47×`) | `2,189` | `0.870 / 0.833` | `4.346` | `0.868` | `4.14s` |
| `Wizard_0000` | Level 4 Baseline | `0.001188` (`1.00×`) | `0.001283` (`1.00×`) | `4,397` | `1.000` | `3.424` | `1.000` | — |
| `Wizard_0000` | Classical Starlet | `0.000008` (`148.5×`) | `0.000370` (`3.47×`) | `4,658` | — | `6.101` | `0.931` | `0.51s` |
| `Wizard_0000` | Classical Bilateral (`1.2σ`) | `0.000504` (`2.36×`) | `0.000748` (`1.72×`) | `6,372` | — | `3.580` | `0.976` | `0.29s` |
| `Wizard_0000` | **`TinyUNet-Bayer` (N2N)** | `0.000785` (`1.51×`) | `0.000832` (`1.54×`) | `6,472` | — | `3.699` | **`1.021`** | `3.16s` |
| `Wizard_0000` | `NAFNet-Lite-Bayer` (N2N) | `0.000160` (`7.43×`) | `0.000291` (`4.41×`) | `8,328` | — | `4.089` | `0.844` | `4.20s` |
| `M82_0000` | Level 4 Baseline | `0.001260` (`1.00×`) | `0.001276` (`1.00×`) | `301` | `1.000` | `4.252` | `1.000` | — |
| `M82_0000` | Classical Starlet | `0.000003` (`420×`) | `0.000107` (`11.9×`) | `6,543` | — | `4.908` | `0.918` | `0.56s` |
| `M82_0000` | Classical Bilateral (`1.2σ`) | `0.000524` (`2.41×`) | `0.000704` (`1.81×`) | `423` | `0.994 / 0.932` | `4.439` | `0.968` | `0.28s` |
| `M82_0000` | **`TinyUNet-Bayer` (N2N)** | `0.000819` (`1.54×`) | `0.000823` (`1.55×`) | `459` | `0.998 / 0.856` | `4.466` | **`1.013`** | `3.43s` |
| `M82_0000` | `NAFNet-Lite-Bayer` (N2N) | `0.000153` (`8.24×`) | `0.000217` (`5.88×`) | `648` | `0.885 / 0.807` | `4.964` | `0.847` | `5.36s` |
| `Trifid_0040` | Level 4 Baseline | `0.005381` (`1.00×`) | `0.005696` (`1.00×`) | `1,278` | `1.000` | `3.698` | `1.000` | — |
| `Trifid_0040` | Classical Starlet | `0.000017` (`316.5×`) | `0.001021` (`5.58×`) | `3,633` | — | `7.946` | `0.873` | `0.54s` |
| `Trifid_0040` | Classical Bilateral (`1.2σ`) | `0.002269` (`2.37×`) | `0.003318` (`1.72×`) | `2,186` | `0.995 / 0.970` | `3.862` | `0.955` | `0.29s` |
| `Trifid_0040` | **`TinyUNet-Bayer` (N2N)** | `0.003364` (`1.60×`) | `0.003609` (`1.58×`) | `2,842` | `1.042 / 0.987` | `3.900` | **`0.989`** | `3.38s` |
| `Trifid_0040` | `NAFNet-Lite-Bayer` (N2N) | `0.000679` (`7.93×`) | `0.001172` (`4.86×`) | `4,155` | `0.978 / 0.934` | `4.116` | `0.886` | `4.27s` |

**Validation Selection Result:** `TinyUNet-Bayer` (`score = -9.73`) outperformed `NAFNet-Lite-Bayer` (`score = -13.50`) and `Classical Starlet`. `NAFNet-Lite` and `Starlet` collapsed `bg_hf` aggressively, inflating false sky detections (`4,568–8,328` stars), widening `FWHM` (`+0.4–4.2 px`), and eroding extended nebula/star flux (`0.84–0.89`). `TinyUNet-Bayer` preserved extended-source flux (`0.989–1.035`), maintained 1:1 balanced `HF`/`MAD` reduction (`~1.50–1.60×`), and kept `bg_median` within `0.000004`.

---

## 3. Held-Out Test Split Evaluation (`4` Unseen Test Targets)

### A. Single-Frame Preservation Metrics
| Test Frame | Method | `bg_hf` (`Reduction`) | `bg_mad` (`Reduction`) | Stars | Fixed-Ap. Flux (`med/p10`) | FWHM (px) | Ext. Flux Ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| `M31_0000` | Level 4 Baseline | `0.001186` (`1.00×`) | `0.001665` (`1.00×`) | `1,543` | `1.000` | `3.543` | `1.000` |
| `M31_0000` | Classical Bilateral (`1.2σ`) | `0.000487` (`2.44×`) | `0.001206` (`1.38×`) | `2,011` | `0.996 / 0.975` | `3.759` | `0.987` |
| `M31_0000` | `TinyUNet-Bayer` (N2N) | `0.000803` (`1.48×`) | `0.001196` (`1.39×`) | `2,721` | `1.033 / 0.872` | **`3.563`** | **`1.036`** |
| `Dumbbell_0000` | Level 4 Baseline | `0.000990` (`1.00×`) | `0.001056` (`1.00×`) | `3,194` | `1.000` | `3.307` | `1.000` |
| `Dumbbell_0000` | Classical Bilateral (`1.2σ`) | `0.000419` (`2.36×`) | `0.000605` (`1.75×`) | `5,077` | — | `3.484` | `0.965` |
| `Dumbbell_0000` | `TinyUNet-Bayer` (N2N) | `0.000664` (`1.49×`) | `0.000693` (`1.52×`) | `5,076` | — | `3.548` | **`1.004`** |
| `Helix_0000` | Level 4 Baseline | `0.005011` (`1.00×`) | `0.005052` (`1.00×`) | `93` | `1.000` | `5.043` | `1.000` |
| `Helix_0000` | Classical Bilateral (`1.2σ`) | `0.002089` (`2.40×`) | `0.002803` (`1.80×`) | `140` | `0.987 / 0.939` | `5.742` | `0.895` |
| `Helix_0000` | `TinyUNet-Bayer` (N2N) | `0.003115` (`1.61×`) | `0.003154` (`1.60×`) | `186` | `1.033 / 0.945` | `5.621` | `0.879` |
| `Traingulum_0000` | Level 4 Baseline | `0.001079` (`1.00×`) | `0.001169` (`1.00×`) | `642` | `1.000` | `3.945` | `1.000` |
| `Traingulum_0000` | Classical Bilateral (`1.2σ`) | `0.000449` (`2.40×`) | `0.000699` (`1.67×`) | `1,271` | — | `3.973` | `0.962` |
| `Traingulum_0000` | `TinyUNet-Bayer` (N2N) | `0.000718` (`1.50×`) | `0.000781` (`1.50×`) | `1,817` | — | **`3.645`** | **`1.021`** |

### B. `M33` Integer-Aligned `20`-Frame Clean Reference Benchmark (Valid PSNR & SSIM)
Measured on `M33` single sub (`frame 0`) vs. an integer-aligned (`0`-interpolation RGGB) `20`-frame sigma-clipped stack (`frames 20..39`, interior `G1` ROI):

| Method | Linear PSNR (dB) | Linear SSIM | `asinh` PSNR (dB) | `asinh` SSIM |
|---|---:|---:|---:|---:|
| Level 4 Baseline (Un-denoised) | `40.082` | `0.98147` | `9.230` | `0.01333` |
| Classical Bilateral (`1.2σ`) | **`40.449`** | **`0.99016`** | `9.577` | **`0.03301`** |
| `TinyUNet-Bayer` (N2N) | `40.153` | `0.98993` | **`9.674`** | `0.03150` |

---

## 4. Honest Assessment & Known Limitations
1. **Dynamic Threshold Sensitivity (`star_count_after`):** Because `detect_stars` thresholds at `bg_med + 6·bg_hf`, lowering `bg_hf` by `1.5–2.4×` exposes fainter `4σ–5.9σ` sources plus residual sky fluctuations; fixed-aperture photometry confirms true star fluxes remain within `0.99–1.05×` for `Bilateral` and `TinyUNet-N2N`.
2. **`TinyUNet-N2N` vs. `Classical Bilateral (1.2σ)` Trade-off:** `TinyUNet-N2N` preserves extended nebula/galaxy flux slightly better (`1.004–1.036` vs `0.962–0.987` on dark/moderate targets) and yields higher `M33 asinh` PSNR (`9.674` vs `9.577 dB`), whereas `Classical Bilateral (1.2σ)` runs `~12×` faster on CPU (`0.27s` vs `3.3s`), keeps `p10` fixed-aperture flux tighter (`0.932–0.975`), and reaches higher `M33` linear PSNR (`40.449` vs `40.153 dB`). Both options (plus `off`) will be exposed transparently in the backend/UI.
3. **High-Background Faint Planetary Nebulae (`Helix_0000`):** Under heavy moonlit noise (`bg_hf = 0.005`), both denoisers smoothed part of `Helix`'s faint ring (`ext_ratio = 0.879–0.895`). Keeping AI denoising optional (`off` by default or user-selectable strength) protects faint low-SNR planetary rings.
4. **CPU Training Budget:** Training ran on CPU (`~116s` / `~267s` for `6` epochs on `336` patches). Longer multi-frame aligned training on GPU could further sharpen `TinyUNet` or `NAFNet`, though this lightweight model already generalizes across unseen `Val` and `Test` targets with zero data leakage.
