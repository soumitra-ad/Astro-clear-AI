# LEVEL 14 — Astronomical Image Quality Analyzer Completion Report

**Project:** AstroClear AI (`AstroClearAI/`)  
**Branch:** `feat/level-14-quality-analysis` (branched from merged `main` commit `b950054`)  
**Analyzer Version:** `quality-analyzer-v1.0.0`  
**Status:** Implemented, verified, and awaiting review prior to merge.

---

## 1. Architecture Overview

Level 14 introduces an explainable, non-destructive astronomical image quality analysis engine under `backend/app/quality/`, integrated with the FastAPI backend (`JobManager` + `/api/v1/quality/{upload_id}`) and rendered in the Next.js workspace (`QualityReportPanel.tsx`).

### Strict Path Separation

The analyzer dispatches strictly by underlying decoded format (`pipeline_kind` / `detected_format`) rather than trusting manual category guesses to mix calibration math:

- **Path A — Scientific FITS (`backend/app/quality/scientific.py`):** Evaluates linear raw/calibrated FITS images (`BITPIX` integer scaling aligned with `fits_io.py`, preserving negative float excursions and `RGGB` Bayer subplanes `0.5 * (G1 + G2)`). Never modifies uploaded files or duplicates Level 4 processing.
- **Path B — Photographic Luminance (`backend/app/quality/photographic.py`):** Evaluates tone-mapped `JPEG`, `PNG`, and `TIFF` photographs via Level 12 `load_photographic_image()` (preserving 16-bit TIFF/PNG dynamic range and EXIF orientation, bounding strided analysis resolution `<= 1536 px`). Explicitly disclaims equivalence to linear sensor ADU counts or electrons.

---

## 2. Quality Metrics, Mathematical Methods & Thresholds

Unavailable or statistically under-sampled indicators explicitly return `value="NOT_AVAILABLE"`, `applicable=False`, and `severity="not_measurable"` rather than silent `0` substitution.

### Path A: Scientific FITS Metrics (`SCIENTIFIC_WEIGHTS`)

| Metric Key | Method | Documented Thresholds | Heuristic Weight |
|---|---|---|---:|
| `background_noise` | 5-tap Laplacian MAD (`estimate_background_noise`) strictly on unmasked sky pixels (`~build_star_and_nebula_mask`) so nebulae/galaxies are not miscounted as noise | `<0.0025` Good \| `0.0025–0.0075` Needs attention \| `>0.0075` Poor | `0.20` |
| `background_uniformity` | `8×8` tile sky-median spread `(P95 − P05) / sky_MAD` over unmasked tiles (fallback `>=12` tiles, else `NOT_AVAILABLE`) | `<0.75` Good \| `0.75–2.0` Needs attention \| `>2.0` Poor | `0.20` |
| `star_sharpness_fwhm` | `2.3548 * sqrt(0.5 * (m_xx + m_yy))` on isolated, unsaturated, non-edge stars outside 4-px neighbor halos (`min 3` stars, else `NOT_AVAILABLE`) | `<=4.5 px` Good \| `4.5–7.0 px` Needs attention \| `>7.0 px` Poor | `0.22` |
| `star_elongation` | `sqrt(lambda1 / lambda2)` of `2×2` flux covariance on isolated `>=4 px` cores (`min 5` stars, else `NOT_AVAILABLE`) | `<=1.25` Good \| `1.25–1.55` Needs attention \| `>1.55` Poor | `0.18` |
| `exposure_clipping` | Saturation ceiling fraction (`>=0.995` or conservative float threshold) while explicitly reporting `negative(<0)` % | `<0.5%` Good \| `0.5–2.5%` Needs attention \| `>2.5%` Poor | `0.12` |
| `trail_indicators` | Direct reuse of Level 4 `detect_and_mask_trails` at native scale (`>=250 px` diagonal light frames, else `NOT_AVAILABLE`) | `0` Good \| `>=1` (`conf<0.75`) Needs attention \| `>=1` (`conf>=0.75`) Poor | `0.08` |
| `star_visibility` | 6σ compact peak count & `/MP` density (excluded on calibration masters; cautious note on hot pixels/HII knots) | `>=15` Good \| `3–14` Needs attention \| `<3` Poor | Advisory only |

### Path B: Photographic Metrics (`PHOTOGRAPHIC_WEIGHTS`)

| Metric Key | Method | Documented Thresholds | Heuristic Weight |
|---|---|---|---:|
| `photo_noise_indicator` | High-frequency dark-sky dispersion or flat-gradient `5×5` local std quantile | `<=0.008` Good \| `0.008–0.020` Needs attention \| `>0.020` Poor | `0.20` |
| `photo_sharpness` | Contrast-normalized Laplacian + Sobel focus index over active structure (`>=0.15 * peak_amp`), with optional isolated-point FWHM | `>=0.30` Good \| `0.16–0.30` Needs attention \| `<0.16` Poor | `0.25` |
| `photo_background_uniformity` | `P5–P95` variation across valid `8×8` dark-sky tiles (`NOT_AVAILABLE` when dark-sky `<20%` or `UNSUPPORTED_NON_ASTRONOMICAL`) | `<=0.035` Good \| `0.035–0.110` Needs attention \| `>0.110` Poor | `0.18` |
| `photo_exposure_clipping` | Channel-maximum highlight saturation fraction (`>=0.99` normalized ceiling) + shadow crush note | `<=0.5%` Good \| `0.5–3.0%` Needs attention \| `>3.0%` Poor | `0.15` |
| `photo_dynamic_range` | Normalized luminance tonal span `(P99.5 − P5)` | `>=0.40` Good \| `0.18–0.40` Needs attention \| `<0.18` Poor | `0.12` |
| `photo_trail_indicator` | Conservative linear ridge screening (`NOT_AVAILABLE` on `MOON_PLANETARY`, `UNSUPPORTED_NON_ASTRONOMICAL`, or `<250 px`) | `0` Good \| `>=1` low-conf Needs attention \| `>=1` high-conf Poor | `0.10` |
| `photo_star_visibility` | 6σ compact point count (explicitly disabled `NOT_AVAILABLE` on bright lunar/planetary/non-astro scenes) | `>=12` Good \| `3–11` Needs attention \| `<3` Poor | Advisory only |

---

## 3. Heuristic Scoring Policy & Safeguards

- **Formula:** `sum(weight_i * subscore_i) / sum(weight_i)` over measurable (`applicable=True` and non-`NOT_AVAILABLE`) metrics only.
- **Missing-Data Handling:** Missing or under-sampled metrics are listed in `missing_metric_keys` and excluded from both numerator and denominator. If measurable weight sum `< 0.40`, `heuristic_score.applicable=False` and `score_0_to_100="NOT_AVAILABLE"`.
- **Advisory Only:** Every `QualityRecommendation` provides evidence-backed guidance without auto-executing calibration, background extraction, trail removal, or denoising (Level 15 adaptive routing is deferred).

---

## 4. Backend & Frontend Integration

### Backend Changes
- `backend/app/quality/`: `models.py`, `scoring.py`, `scientific.py`, `photographic.py`, `analyzer.py`, `__init__.py`.
- `backend/app/services/job_manager.py`: Added `UploadRecord.quality_report`, category-override cache invalidation, TTL cleanup of pending quality tasks, and `async def analyze_upload_quality(...)` with single-flight per-upload deduplication (`self._quality_tasks`) bounded by `self._get_semaphore()`.
- `backend/app/api/routes/files.py` & `jobs.py` & `schemas.py`: Added authenticated `GET /POST /api/v1/quality/{upload_id}` (`X-AstroClear-Token` ownership verification, sanitized 422 errors, 404 expiry) and surfaced `quality_analyzer` metadata in `/api/v1/capabilities`.

### Frontend Changes
- `frontend/src/lib/types.ts` & `frontend/src/lib/api.ts`: Typed `QualityReport`, `QualityMetric`, `HeuristicScoreBreakdown`, `QualityRecommendation`, and `fetchUploadQuality`.
- `frontend/src/hooks/useAstroClearSession.ts`: Auto-runs quality analysis after `light` frame upload and refreshes when classification category is manually overridden.
- `frontend/src/components/workspace/QualityReportPanel.tsx` & `frontend/src/app/workspace/page.tsx`: Observatory dark-mode card presenting `Good` / `Needs attention` / `Poor` / `Not measurable` pills, documented thresholds, formula/weight transparency, warnings, evidence-backed recommendations, and limitations.

---

## 5. Observed Example Reports & Resource Benchmarks

All measurements recorded read-only on non-held-out targets (`M33` strictly excluded).

### Example A — Real Validation FITS (`M13/2026-06-23_02-58-16__-10.00_60.00s_0000.fits`, 3008×3008 RGGB)
- **Path / Runtime / Peak Python `tracemalloc`:** `scientific_fits`, `677.1 ms`, peak traced `194.6 MB` (`180.0 MB` declared estimate)
- **Heuristic Summary:** `91.4 / 100` (`good`)
- **Key Measured Indicators:**
  - `background_noise`: `0.000678 normalized_ADU_sigma` (`good`, `1,522,358` sky px)
  - `background_uniformity`: `0.634 SNR` (`good`, `60/64` sky tiles)
  - `star_sharpness_fwhm`: `3.606 px` (`good`, IQR `2.89–4.35 px`, `706` isolated stars)
  - `star_elongation`: `1.272 ratio` (`needs_attention`, `630` stars)
  - `exposure_clipping`: `0.0054%` (`good`)
  - `trail_indicators`: `0.0 trails` (`good`)
  - `star_visibility`: `1,132 candidates` (`good`, `~125.1/MP`)
- **Recommendations Generated:** `star_elongation_check` (`medium`), `fits_calibration_note` (`info`).

### Example B — Photographic Mobile Night JPEG (`640×640` synthetic starfield)
- **Path / Runtime / Peak Python `tracemalloc`:** `photographic`, `99.83 ms`, peak traced `25.65 MB` (`6.25 MB` declared estimate)
- **Heuristic Summary:** `86.0 / 100` (`good`), `confidence="low"` (explicitly cites 8-bit quantization & JPEG tone curve limitations).
- **FITS Calibration Recommendation Suppressed:** Verified (`frame_baseline_clean` only).

---

## 6. Verification & Regression Test Results

- **Backend Full Suite:** `uv run pytest -v` → **68 passed, 0 failed, 0 skipped in 47.46s** (includes all 12 tests in `tests/test_level14_quality_analyzer.py` covering synthetic clean, noisy, blurred, elongated, gradient, saturated/negative, trail, extended nebula masking, photographic/lunar `NOT_AVAILABLE`, sparse `NOT_AVAILABLE`, API ownership/security/dedup/override, and real read-only `M13` FITS integrity).
- **Frontend Checks:** `npm run lint` (ESLint exit 0), `tsc --noEmit` (exit 0), and `npm run build` (Next.js 16.5.1 production build exit 0).
- **Scientific Freeze Integrity:** Verified `backend/app/processing/`, `backend/app/ml/`, and `evaluation/` unchanged relative to `main`.

---

## 7. Known Limitations & Level 15 Notes

1. **Single-Frame Uncalibrated Scope:** Star visibility on uncalibrated raw FITS can include hot pixels or bright HII knots, and `BZERO/BSCALE` uint16 FITS frames require full array decoding (`memmap=False`) rather than partial mmap slicing.
2. **Photographic Non-Linearity:** Photographic dispersion, sharpness, and stretch span reflect in-camera tone mapping and JPEG quantization rather than linear sensor electron noise.
3. **Readiness for Level 15:** Structured metric keys (`background_uniformity`, `background_noise`, `trail_indicators`, `exposure_clipping`, `star_elongation`) and `QualityRecommendation.id` provide deterministic inputs for supervised user-confirmed pipeline presets in Level 15 without ever forcing automated edits.
