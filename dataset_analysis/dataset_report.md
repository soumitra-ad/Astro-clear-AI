# AstroClear AI — Re-Verified Dataset Audit Report

**Dataset Root:** `/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset`  
**Scan Runtime:** `180.86 s` (streaming, `memmap=False`, read-only)

## 1. File & Format Verification
- **Total Files:** `1,167`
- **Total Size:** `24,475,822,628` bytes (`24.476 GB` / `22.795 GiB`)
- **FITS/FIT Images:** `1,124` (`0` corrupted, `43` Siril sidecars)
- **Raw Light Frames:** `1,000` (`3008×3008`, `BITPIX=16`, `BZERO=32768`, `RGGB` Bayer, `GAIN=200`, `OFFSET=70`, `EXPTIME=60s`, `ZWO ASI533MC Pro`)

## 2. Folder Distribution
| Folder | Canonical Target | Files | Raw Lights | Total Bytes |
|---|---|---:|---:|---:|
| `Calibration_frames` | `Calibration_frames` | 3 | 0 | 108,596,160 |
| `Cocoon` | `TARGET_IC5146_COCOON` | 40 | 40 | 724,147,200 |
| `Cresent_Nebula` | `TARGET_NGC6888_CRESCENT` | 40 | 40 | 724,147,200 |
| `Dumbbell` | `TARGET_M27_DUMBBELL` | 40 | 40 | 724,147,200 |
| `Eagle_Nebula` | `TARGET_M16_EAGLE` | 40 | 40 | 724,147,200 |
| `Helix` | `TARGET_NGC7293_HELIX` | 40 | 40 | 724,147,200 |
| `Iris` | `TARGET_NGC7023_IRIS` | 40 | 40 | 724,147,200 |
| `Lagoon` | `TARGET_M8_LAGOON` | 40 | 40 | 724,147,200 |
| `M101` | `TARGET_M101_PINWHEEL` | 40 | 40 | 724,147,200 |
| `M12` | `TARGET_M12_CLUSTER` | 40 | 40 | 724,147,200 |
| `M13` | `TARGET_M13_CLUSTER` | 40 | 40 | 724,147,200 |
| `M27_Dumbbell` | `TARGET_M27_DUMBBELL` | 40 | 40 | 724,147,200 |
| `M28` | `TARGET_M28_CLUSTER` | 40 | 40 | 724,147,200 |
| `M31` | `TARGET_M31_ANDROMEDA` | 40 | 40 | 724,147,200 |
| `M33` | `TARGET_M33_TRIANGULUM` | 204 | 40 | 6,987,693,668 |
| `M5` | `TARGET_M5_CLUSTER` | 40 | 40 | 724,147,200 |
| `M51` | `TARGET_M51_WHIRLPOOL` | 40 | 40 | 724,147,200 |
| `M63_Sunflower` | `TARGET_M63_SUNFLOWER` | 40 | 40 | 724,147,200 |
| `M71` | `TARGET_M71_CLUSTER` | 40 | 40 | 724,147,200 |
| `M82` | `TARGET_M82_CIGAR` | 40 | 40 | 724,147,200 |
| `NGC6823` | `TARGET_NGC6823_CLUSTER` | 40 | 40 | 724,147,200 |
| `Pacman` | `TARGET_NGC281_PACMAN` | 40 | 40 | 724,147,200 |
| `Traingulum` | `TARGET_M33_TRIANGULUM` | 40 | 40 | 724,147,200 |
| `Trifid` | `TARGET_M20_TRIFID` | 80 | 80 | 1,448,294,400 |
| `Wizard_Nebula` | `TARGET_NGC7380_WIZARD` | 40 | 40 | 724,147,200 |

## 3. Raw Light Pixel & Quality Distributions (`1,000` Frames)
- **Frame Median (ADU):** min `3016.0`, median `3224.0`, max `11416.0`
- **High-Frequency Sky Noise (ADU):** min `61.0`, median `80.89`, max `397.82` (`>6×` dynamic noise range)
- **8×8 Gradient SNR:** min `0.68`, median `1.82`, max `18.46`
- **Estimated Star Count:** min `44`, median `1026`, max `5629`

## 4. Calibration Verification
- `Master_Bias.fit`: median `0.042512`, std `5e-05`, temp `+23.1°C`
- `Master_Dark.fit`: median `0.042577`, max `0.999954`, temp `-10.2°C`, `319` hot pixels, `1` hot-pixel overlaps with `M101`
- `Master_Flat.fit`: median `0.36316`, range `[0.237146, 0.459398]`, bias-subtracted median `0.320646`

## 5. Noise2Noise & Target-Disjoint Splits
- **M33 Registered Sequence:** `39` usable (`r_M33_00002..00040.fit`), `1` defective (`r_M33_00001.fit` sparse channels). `19 vs 19` split-half PSNR = `60.04 dB`.
- **Target-Disjoint Splits:** Train `14` targets (`560` frames), Val `4` targets (`200` frames), Test `4` targets (`240` frames). Zero target overlap and zero pixel-hash leakage verified.
