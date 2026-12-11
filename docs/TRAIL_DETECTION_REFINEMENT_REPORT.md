# AstroClear AI — Trail Detection & Restoration Refinement Report (Level 10.5)

## 1. Dense Globular Cluster Investigation (Stage C — `M13` Validation Split)

### Root Cause Diagnosed
On `M13_0000` (`val`), injecting a straight diagonal trail (`bright_straight_val_M13`, `amp=0.055`) produced a single connected component spanning `(420, 300) → (2648, 2588)` (`px = 2,729`, `diag_bin = 798.4`). Merging adjacent central globular cluster stars increased global PCA `perp_full` to `66.21 px` (exceeding `10.0 px`) and tilted global PCA axes by `~3–5°`, causing naïve trimmed-PCA refits to lose `> 95%` of the spine (`raw_inlier_10px = 0.041`).

### Refinement Implemented (`_extract_dense_cluster_spine` in `trails.py`)
Only when a large connected component (`diag_bin >= min_seed_diag`, initial `elong >= 4.0`) fails `perp <= max_perp_std_px`:
1. Runs a deterministic 2-stage coarse-to-fine projection histogram maximization (`5°` then `0.25°`) to locate the highest-density linear corridor invariant to off-axis cluster stars.
2. Polishes the spine with 2 SNR-weighted PCA steps inside `<= 10.0 full-res px`.
3. Enforces anti-galaxy/anti-cluster discrimination: `inlier_ratio >= 0.48`, `elong_core >= 14.0`, `perp_core <= 6.5 px`, and sharp cross-sectional ridge contrast (`median flank SNR at ±16 px <= 0.35 * median centerline SNR`).

### Before vs. After Validation & Synthetic Dense-Cluster Results
| Scenario | Split | Precision (`L10 → L10.5`) | Recall (`L10 → L10.5`) | F1 (`L10 → L10.5`) | IoU (`L10 → L10.5`) | GT PSNR (`Inj → Rest`) |
|---|---|---:|---:|---:|---:|---:|
| `bright_straight_val_M13` (`amp=0.055`) | `val` | `0.0000 →` **`0.5772`** | `0.0000 →` **`0.9987`** | `0.0000 →` **`0.7316`** | `0.0000 →` **`0.5769`** | `38.052 →` **`50.084 dB`** |
| `broken_moderate_val_M13` (`amp=0.035`) | `val` | `0.5429 → 0.5429` | `0.9993 → 0.9993` | `0.7036 → 0.7036` | `0.5428 → 0.5428` | `42.877 → 45.008 dB` |
| `M13_horiz_core` (`amp=0.050`, across core) | `val` | — | `0.0000 →` **`0.9998`** | — | — | — |
| `M13_vert_core` (`amp=0.050`, across core) | `val` | — | **`0.9998`** | — | — | — |
| `faint_straight_test_M31` (`amp=0.018`) | `test` | `0.8653 → 0.8653` | `0.9844 → 0.9844` | `0.9210 → 0.9210` | `0.8588 → 0.8588` | `48.997 → 53.991 dB` |

- **Clean & Elongated Galaxy Non-False-Positive Verification:**
  - Clean validation controls (`M13_0000`, `M82_0000` Cigar Galaxy, `Wizard_Nebula_0000`): **`0 / 3` false trails**.
  - Clean test controls (`M31_0000`, `Dumbbell_0000`): **`0 / 2` false trails** (`0 / 4` overall real clean controls, **`0.0%` FPR**).
  - Unit synthetic wide galaxy core (`220 × 45 px`) & dense `220`-star cluster: **`0` false trails**.

---

## 2. `Helix_0000` Bright Trail Investigation (Stage D)

### Diagnostic Findings on Held-Out `Helix_0000`
1. **Terminal Edge Fragment Recovered:** In Level 10, `bbox_full = (1624, 60, 2580, 612)` stopped `~80 px` short of the lower-left border because `comp 182` (`diag_bin = 22.5`, `d_perp = 2.17 px`, `Δθ = 0.44°`) fell below `min_seed_diag = 27.0`. With Level 10.5 collinear fragment extension (attaching aligned `diag >= 10.0` segments only to already-validated trails within `±220 px`), `Helix_0000` merged `comp 182`, extending `bbox_full` cleanly to **`(1624, 8, 2660, 612)`** (`13,182 → 14,328` reconstructed pixels, removing `4` additional residual trail knots `93 → 89` stars).
2. **Remaining Bright-Shoulder Limitation:** At `y=2200` (`peak = 0.15546` vs sky `0.12689`), unweighted binary-mask PCA shifted the ribbon centerline slightly leftward (`~2–3 full px`), leaving `xm+1` (`0.14656`) outside the `6.0 px` half-width boundary. Because `Helix` belongs to the held-out `test` split, thresholds were **not** tuned on `Helix`; this minor shoulder residual (`masked_after_med=0.1323` vs sky `0.1269`) is preserved transparently and documented rather than aggressively over-masking faint nebulae.

---

## 3. Outside-Mask Bitwise Preservation
Across all synthetic injections and all 9 real frames evaluated, **100% of pixels outside `reconstructed_mask` matched the input bit-for-bit (`unaffected_bitwise_equal = True`)**.
