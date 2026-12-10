# AstroClear AI — Level 5 Training Data & Leakage Audit

## 1. Level 4 Star-Count Audit (`Helix_0000` and `M63_Sunflower_0016`)
Empirical centroid-by-centroid comparison between post-background/pre-inpainting detections (`st_pre`), post-inpainting detections (`st_post`), and clean sibling frames (`Helix_0002`, `M63_Sunflower_0000`) inside the exact same `trail_detection.mask_full` coordinates confirmed:
- **`Helix_0000` (`129 → 93` stars after trail removal):**
  - `36 / 36` lost detections (`100%`) lay **directly inside `mask_full`**, `0` within `10 px`, and `0` far from the mask.
  - Evaluating the exact same mask region on clean sibling `Helix_0002` (`97` total stars) yielded **`0`** stars inside the mask.
  - **Conclusion:** All `36` removed detections in `Helix_0000` were false fragmented knots along the satellite trail, not real astronomical stars.
- **`M63_Sunflower_0016` (`268 → 162` stars after trail removal):**
  - `108` detections lay inside `mask_full` (`0` near mask, `4` faint `6σ`-borderline shifts outside vs `+6` borderline gains).
  - Evaluating the exact same mask region on clean sibling `M63_Sunflower_0000` (`184` total stars) yielded **`1`** real star inside the mask.
  - **Conclusion:** `~107 / 108` removed detections were satellite-trail fragments (`~1` real star overlapped the 12-px trail ribbon).

---

## 2. `M33` Registered Exposures & `19 vs 19` Independence Audit
Inspecting `M33/r_M33_*.fit`:
- **Valid frames:** `39 / 40` (`r_M33_00002.fit`–`r_M33_00040.fit`). `r_M33_00001.fit` is defective (sparse zeroed G/B channels).
- **Zero borders:** Outer registration margins contain `0.17%–4.73%` exact `0.0` pixels and must be excluded in evaluation.
- **Residual alignment error:** Cross-correlation of high-passed `19 vs 19` interleaved central `512×512` crops measured **`(0, 0)` pixel shift**.
- **Noise independence:** Non-overlapping consecutive frame differences (`(r2 - r4)` vs `(r3 - r5)`) measured Pearson correlation **`r = 0.0017`**, confirming independent frame-to-frame noise (`19 vs 19` split halves yield `60.04 dB` inter-half PSNR, single-frame `σ = 0.002909` → half-stack `σ = 0.000691`).
- **Crucial Leakage Decision:** Because `TARGET_M33_TRIANGULUM` (`M33/` + `Traingulum/`) belongs to the **held-out TEST split**, `M33/r_M33_*.fit` is **strictly excluded from training and hyperparameter tuning** and reserved solely as a held-out clean-reference test benchmark.

---

## 3. Target-Disjoint `14 / 4 / 4` Split Integrity
All `1,000` unique `RAW_LIGHT` frames (`3008×3008` RGGB, `60s`, `GAIN=200`, `OFFSET=70`) across `22` RA/Dec-verified celestial targets are partitioned with **zero target overlap** and **zero pixel-hash overlap**:
- **Train (`14` targets, `560` frames):** `Cocoon`, `Cresent_Nebula`, `Eagle_Nebula`, `Iris`, `Lagoon`, `M5`, `M12`, `M28`, `M51`, `M63_Sunflower`, `M71`, `M101`, `NGC6823`, `Pacman`.
- **Validation (`4` targets, `200` frames):** `M13`, `Wizard_Nebula`, `M82`, `Trifid` (used for model selection).
- **Test (`4` targets, `240` frames + `M33` registered sequence):** `M31`, `M33 + Traingulum`, `Dumbbell + M27_Dumbbell`, `Helix` (strictly held-out).
- **Excluded Duplicates:** `M33/M33_00001..00040.fit` (pixel-identical to `M33/*.fits`) are excluded from all splits.

---

## 4. Training Feasibility Justification
- Hardware: Apple M5, `16 GiB` RAM, PyTorch `2.15.0` CPU (`MPS` unavailable in sandbox; `4×128×128` mini-batch throughput `~28.6 ms/step`).
- Training a large supervised model from scratch is **not** justified (only `14` training fields, no external clean ground truth, and CPU compute budget).
- **Justified Approach:** Train lightweight (`~80K–160K` parameter) residual Bayer-domain denoisers using **self-supervised Neighbor2Neighbor (`N2N-Bayer`)** strictly on calibrated, background-flattened `4×256×256` RGGB patches from the `14` TRAIN targets, using reversible `asinh` noise-normalized residual prediction so linear sky levels and star fluxes remain preserved.
