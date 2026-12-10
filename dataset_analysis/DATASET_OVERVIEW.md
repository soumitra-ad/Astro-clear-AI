# AstroClear AI — Verified Dataset Overview

**Verified Dataset Root:** `/Users/soumitraadak/Desktop/Cosmothon_2026_Dataset`  
**Verification Timestamp (UTC):** `2026-12-10T18:51:51.653522+00:00`

## Key Verified Metrics
- **Total Files:** `1,167` (`24.476 GB` / `22.795 GiB`, `24,475,822,628` bytes)
- **FITS/FIT Image Files:** `1,124` (`.fits`: `1000`, `.fit`: `124`)
- **Non-Image Sidecars:** `43` (`.lst`, `.seq`, `.txt` inside `M33/`)
- **Corrupted Images:** `0`
- **Unique Celestial Targets:** `22` across 24 target folders (`M33` + `Traingulum` share M33; `Dumbbell` + `M27_Dumbbell` share M27)
- **Calibration Masters:** `3` (`Master_Bias.fit`, `Master_Dark.fit`, `Master_Flat.fit`)
- **Pixel-Identical Duplicate Groups:** `40` pairs (`M33/M33_00001..00040.fit` match `M33/*.fits` pixel buffers; `0` byte-identical files)
- **Trail-Screened Raw Frames:** `13` candidate frames flagged by automated ridge/elongation screening

## Critical Calibration & Metadata Findings
1. **Master Dark contains bias pedestal:** Median `0.042577` vs Master Bias `0.042512` — never double-subtract bias.
2. **Master Dark hot-pixel unit mismatch:** `319` hot pixels in `Master_Dark.fit` have **`1/319`** overlap on `M101` (`Skywatcher Newt 8 F5` vs `GSO 6'' F-5`), requiring pedestal-safe scalar subtraction + per-Bayer hot-pixel repair rather than blind pixelwise subtraction.
3. **Master Flat is unnormalized and retains bias:** Median `0.36316` (`min=0.237146`, `max=0.459398`), dropping to `0.320646` after subtracting `Master_Bias`. Must subtract bias and normalize per Bayer subplane before dividing lights.
4. **Master Bias temperature mismatch:** Captured at `+23.1°C` vs `-10°C` lights.
5. **Iris thermal ramp:** `36/40` frames in `Iris/` differ by `>3°C` from `-10.2°C` (`+9.8°C` down to `-2.7°C`).
6. **Stale `OBJECT` headers:** Several folders (e.g., `Cresent_Nebula`, `Lagoon`, `Eagle_Nebula`, `M31`, `NGC6823`, `Traingulum`) carry wrong or blank `OBJECT` tags; always resolve targets via RA/Dec or canonical folder mapping.

## AI Suitability & Target-Disjoint Splits
- **M33 Noise2Noise Feasibility:** `39/40` valid RGB registered frames (`r_M33_00001.fit` automatically rejected as sparse Bayer-only). Equal `19 vs 19` interleaved split halves achieve inter-half PSNR **`60.04 dB`** on the central 512×512 crop (`σ_single=0.002909` → `σ_half=0.000691`).
- **Target-Disjoint Splits Verified:** `Train = 560` frames (`14` targets), `Val = 200` frames (`4` targets), `Test = 240` frames (`4` targets). Target overlap = `0`, cross-split pixel-hash overlap = `0`.
