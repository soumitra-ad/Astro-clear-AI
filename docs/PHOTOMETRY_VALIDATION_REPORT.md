# AstroClear AI — Fixed-Aperture Photometry Validation Report (Level 10.5)

## 1. Shared Implementation (`backend/app/processing/metrics.py`)

Both backend `/api/v1/compare/{job_id}` (`compute_preservation_metrics`) and the evaluation framework (`evaluation/photometry_metrics.py`) now share one canonical implementation: `measure_fixed_aperture_series()`.

### Photometric Protocol
- **Identical Coordinates:** Source centroids `(cy, cx)` are extracted once on the pre-processing `(G1 + G2)/2` luminance baseline above `bg_med_before + 6.0 * bg_hf_before`.
- **Identical Apertures & Sky Annuli:** Circular source aperture radius `r_ap = 3.0` subgrid pixels (`6.0` full-res pixels radius), local sky median annulus `r_in = 5.0` to `r_out = 8.0` subgrid pixels evaluated identically at `(cy, cx)` on `before` and `after` images.
- **Explicit Invalid Handling:** Apertures clipped at image edges (`edge_truncated_count`), containing non-finite values, or reaching saturation `>= 0.995` (`saturated_or_invalid_count`) or non-positive baseline flux (`<= 1e-4`) are counted explicitly in `invalid_measurement_count` and excluded from flux ratios.
- **Unmatched Reporting:** Both missing baseline sources (`unmatched_before_sources`) and new after-processing threshold crossings (`fixed_thresh_new_detections`) are reported explicitly.
- **Intensity Stratification & Uncertainty:** Reports faint (`<= P25`), medium (`P25–P75`), and bright (`>= P75`) median flux ratios, percentile spread (`P10`, `P25`, `P75`, `P90`), and standard error estimated from MAD (`mad_ratio / sqrt(N)`).

---

## 2. Controlled Synthetic Photometry Verification (`test_fixed_photometry_handles_known_scaling_edges_and_saturation`)
Tested on a `256 × 256` synthetic Bayer scene with known stars spanning faint (`0.08`), medium (`0.14–0.35`), and bright (`0.55`) amplitudes, an edge-truncated star at `(4.0, 128.0)`, a saturated star at `(200.0, 60.0)` (`amp=1.05`), and one star deleted post-scaling:
- Recovered exact synthetic `0.90×` scaling (`0.88 <= flux_ratio_median <= 0.92`).
- Flagged `edge_truncated_count >= 1`, flagged `unmatched_before_sources >= 1`, and excluded the saturated star cleanly.
- Verified backend `compute_preservation_metrics()` against `classical_bilateral` yields `0.93 <= median_star_flux_ratio <= 1.02` instead of dynamic `+16%` wing-expansion inflation.

---

## 3. Verified `M31_0017` Measurements (Held-Out Test Comparison)

| Mode | Dynamic Flux Ratio (Old `detect_stars`) | Fixed Aperture Matched (`N`) | Invalid / Edge / Sat (`Count`) | Unmatched Before / New Det. | Fixed Overall Flux (`± MAD SE`) | Faint (`<= P25`) | Medium (`P25–P75`) | Bright (`>= P75`) | `P10 / P90` Range |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `off` | `1.0000` | `1,280` | `254` | `0 / 0` | `1.0000 ± 0.00000` | `1.0000` | `1.0000` | `1.0000` | `1.0000 / 1.0000` |
| `classical_bilateral` | `1.1617` | `1,260` | `274` | `251 / 35` | **`0.9856 ± 0.00061`** | `0.9952` | `0.9770` | `0.9972` | `0.9250 / 1.0542` |
| `tiny_unet_n2n` | `1.0818` | `1,252` | `282` | `259 / 84` | **`0.9463 ± 0.00283`** | `0.9600` | `0.8932` | `0.9768` | `0.7078 / 1.0423` |

*(Note: Minor differences `0.9856` vs Level 10's `0.9846` come directly from using the expanded sample cap `max_stars_eval=1200` across `1,260` valid interior stars vs Level 10's `658`-star subsample + `14,328 px` vs `13,182 px` baseline mask consistency; both confirm the same physical attenuation vs dynamic inflation.)*

---

## 4. Photometric Conclusions
- **Dynamic Bug Eliminated from Backend API:** FastAPI `PreservationMetrics` now reflects true fixed-aperture photometry, preventing misleading `+8%–+16%` brightness artifacts in `/api/v1/compare/{job_id}`.
- **Safe Operational Guidance:** `classical_bilateral` introduces `-1.44%` median flux attenuation on `M31_0017` (`±0.00061` SE) with tight `P10–P90` scatter (`0.925–1.054`), whereas `tiny_unet_n2n` introduces `-5.37%` median attenuation (`-10.7%` on medium-quartile stars `0.8932`, `P10 = 0.7078`) — further confirming `denoise_mode="off"` as the scientifically required default.
