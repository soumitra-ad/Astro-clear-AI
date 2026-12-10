# AstroClear AI — Level 5 AI Model Research & Comparison Plan

## 1. Candidate Architectures & Methods Compared

| Candidate | Domain & Mechanism | Parameters | Why Evaluated |
|---|---|---:|---|
| **Level 4 Classical Baseline** | Calibrated + `poly2` BG + collinear trail inpainting (no denoiser) | 0 | Exact linear reference for noise floor, star count, FWHM, and extended flux |
| **Classical Starlet (À-trous B3)** | 3-scale undecimated isotropic wavelet soft-thresholding per Bayer subplane | 0 | Standard astronomical classical denoiser |
| **Classical Bilateral (Bayer)** | Edge-preserving spatial/range filter per Bayer subplane (`σ_c = 2.2·σ_HF`) | 0 | Fast classical edge-preserving baseline |
| **TinyUNet-Bayer (N2N)** | 3-level residual U-Net (`C=24→48→96`) on noise-normalized `asinh` RGGB (`4+1` ch) | ~110K | Simple, fast, low-memory convolutional encoder-decoder baseline |
| **NAFNet-Lite-Bayer (N2N)** | Nonlinear Activation Free residual block network (`C=24`, depth 2/2/2, SimpleGate + SCA) | ~130K | Modern lightweight restoration architecture without expensive spatial attention |

## 2. Why Bayer-Space Reversible `asinh` Residual Prediction?
1. **No Demosaic Noise Correlation:** Raw `3008×3008` frames are RGGB Bayer mosaics (`4×1504×1504`). Denoising before demosaicking prevents spatial noise correlation across R/G/B.
2. **Dynamic Range & Noise Regime Conditioning:** Raw sky noise spans `>6×` (`61–398 ADU`). Normalizing each subplane by $z_c = \operatorname{asinh}((x_c - m_c) / (3\sigma_c))$ + a noise-scale map $\tilde{\sigma}$ stabilizes gradients across both dark skies (`M101`) and bright moonlit skies (`Lagoon`, `Trifid`), and inverts analytically back to linear FITS space via $\hat{x}_c = m_c + 3\sigma_c \sinh(\hat{z}_c)$.
3. **Star & Sky Preservation Guard:**
   - Residual formulation ($\hat{z} = z + f_\theta(z, \tilde{\sigma})$) with `Neighbor2Neighbor` reconstruction + spatial-regularization loss ($\mathcal{L}_{\text{rec}} + \gamma \mathcal{L}_{\text{reg}}$) plus high-SNR structure preservation weight prevents blurring stars or smoothing faint nebulosity.
   - Bright near-saturated star cores (`> 0.85` linear) are smoothly blended back to exact calibrated observations so saturated cores are never altered.

## 3. Validation & Selection Protocol
- **Model Selection (Validation Split: `M13`, `Wizard_Nebula`, `M82`, `Trifid`):**
  Evaluate every candidate on identical Level 4 calibrated/restored inputs using `bg_noise_hf`, `bg_noise_mad`, `star_count`, `median_star_flux_ratio`, `faint_star_flux_ratio`, `median_FWHM`, `extended_source_flux_ratio`, and `gradient_snr`.
  A valid denoiser must reduce `bg_noise_hf` and `bg_noise_mad` **without** triggering false sky stars (a failure observed in aggressive classical Starlet/Bilateral), **without** bloating `FWHM`, and **without** eroding faint stars or nebulae (`flux_ratio ~ 0.95–1.05`).
- **Final Held-Out Test Evaluation (`M31`, `M33 + Traingulum`, `Dumbbell`, `Helix`):**
  Run once on the selected model, including **valid linear PSNR & SSIM** against an integer-aligned (`0`-interpolation RGGB) `M33` 20-frame clean stack reference.
