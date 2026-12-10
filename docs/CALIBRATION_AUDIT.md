# AstroClear AI — Focused Scientific Audit: Dark/Bias Calibration & Pedestal Fallback

## 1. Original Implementation vs. Scientific Issue
In the initial Level 3 `CalibrationEngine`:
- When `Master_Dark.fit` failed sensor-unit hot-pixel overlap (`0–3.8%` overlap across `GSO 6'' F-5` light frames) or thermal matching (`Iris` `+9.8°C` vs `-10.2°C`), `CalibrationEngine` subtracted `median(Master_Dark) = 0.042577` (`~2,790 ADU`) as a scalar pedestal.
- Additionally, when `Master_Dark` was `INCOMPATIBLE` (`EXPTIME` mismatch under `strict_incompatible=False`), the engine skipped **both** `Master_Dark` and `Master_Bias`, leaving the `~2,786 ADU` bias pedestal unsubtracted prior to flat-field division.
- Finally, immediate `np.clip(..., 0.0, None)` after subtraction truncated negative Gaussian noise/cold-pixel excursions (`596–1,967` pixels in dark-sky frames), hiding cold-pixel anomalies and slightly biasing low-signal noise tails upward.

### Why `median(Master_Dark)` Is Not Scientifically Justified as a General Bias Fallback
By physical sensor response:
$$\text{Dark}(T_{\text{dark}}, t_{\text{dark}}) = \text{Bias} + \text{DarkCurrent}(T_{\text{dark}}, t_{\text{dark}})$$
On this dataset's cooled `ZWO ASI533MC Pro` (`-10.2°C`, `60s`), `Master_Dark` (`0.042577`) differs from `Master_Bias` (`0.042512`) by only `+0.000066` (`+4.32 ADU`). However, subtracting `median(Master_Dark)` indiscriminately when `Master_Dark` is thermally or sensor-mismatched assumes $\text{DarkCurrent}(T_{\text{dark}}, t_{\text{dark}}) = \text{DarkCurrent}(T_{\text{light}}, t_{\text{light}})$, which fails for warm/mismatched frames (`Iris` at `+9.8°C` vs `-10.2°C`) or higher-dark-current sensors.

## 2. Corrected Scientifically Justified Fallback Hierarchy
`CalibrationEngine` (`AstroClearAI/backend/app/processing/calibrator.py`) now enforces:
1. **Compatible & Sensor-Matched `Master_Dark`:** Subtract pixel-wise via `ccdproc.subtract_dark` (subtracting `Master_Bias` first only if `detect_bias_pedestal_in_dark` shows `Master_Dark` does not already include bias).
2. **Mismatched or Incompatible `Master_Dark` + Validated `Master_Bias` Present:** Fall back to the **validated `Master_Bias`** (`ccdproc.subtract_bias` if same site/temp, or its robust scalar median `0.042512` when `Master_Bias` carries a temperature/site warning so foreign spatial read-noise patterns are not injected). Log `dark_current_subtracted = False` and document unsubtracted dark current in `audit.scientific_limitations`.
3. **Matched Exposure & Temperature `Master_Dark` (Hot-Pixel Mismatch Only) + No `Master_Bias`:** Subtract `median(Master_Dark)` as the matched-condition `Bias + mean_dark_current(T, t)` pedestal.
4. **Thermally/Exposure Mismatched `Master_Dark` + No `Master_Bias`:** Refuse under `strict_incompatible=True`, or skip both dark subtraction and flat-field division under `strict_incompatible=False` (preventing `(S + Bias)/Flat` inverse vignetting).
5. **Linear Signed Float32 Preservation (`clip_negative=False` default):** Avoid hard zero-clipping after subtraction so cold pixels and zero-mean noise tails stay intact.

## 3. Observed Real-FITS Calibration Comparison (Before vs. After)
Measured across actual read-only dataset frames (`Master_Bias` `0.042512`, `Master_Dark` `0.042577`, `Master_Flat` `0.363160`):
- **`M101_0000` (`-10.2°C`):** `bg_med` `0.047668 → 0.005194` (bias `0.042512` removed; `+4.13 ADU` higher than `0.042577` dark-median subtraction), `bg_hf` `0.001052 → 0.001054`, `452` hot pixels repaired, `988` negative pixels preserved unclipped (`0` when clipped), faint-star flux ratio `0.9644` (`n=44`), raw SHA-256 unchanged.
- **`Iris_0000` (`+9.8°C`, warm):** `bg_med` `0.047729 → 0.005266`, `bg_hf` `0.001052 → 0.001064`, `1,040` hot pixels repaired, `596` negative pixels preserved, faint-star flux ratio `1.0238` (`n=15`), `CCD-TEMP: WARN` + unsubtracted dark current logged.
- **`Iris_0038` (`-10.1°C`, cooled):** `bg_med` `0.046753 → 0.004275`, `bg_hf` `0.000971 → 0.000970`, `433` hot pixels repaired, `1,967` negative pixels preserved, faint-star flux ratio `1.0391` (`n=8`).
- **`Lagoon_0000` (`-10.2°C`, moonlit):** `bg_med` `0.181885 → 0.140157`, `bg_mad` `0.007511 → 0.006917` (vignetting flattened), `bg_hf` `0.005241 → 0.005326`, `208` hot pixels repaired, `0` negative pixels.
