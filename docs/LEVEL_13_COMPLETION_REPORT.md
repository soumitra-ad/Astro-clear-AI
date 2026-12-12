# AstroClear AI — Level 13 Completion Report (Automatic Astronomical Image Classification)

**Base Commit Verified:** `ebfc4ad` (`main`, containing Level 12 merge `002e0f9`)  
**Feature Branch:** `feat/level-13-automatic-classification` (held unmerged pending user review and approval)

---

## 1. Architecture & Integration Overview

Level 13 introduces an extensible, deterministic, zero-external-API classification layer inside [`backend/app/classification/`](../backend/app/classification/):

- [`models.py`](../backend/app/classification/models.py): Extensible `ImageCategory` and `SuggestedPipeline` enums, `ClassificationResult` dataclass, `UserClassificationOverride` provenance record, `build_classification_envelope()`, and `recommend_pipeline()` routing table for Level 15.
- [`features.py`](../backend/app/classification/features.py): Low-memory (`<= 384 px`) thumbnail visual cue extractor (`extract_lightweight_visual_cues`) reading strided memmapped FITS arrays (`fits.open(..., memmap=True)`), Pillow `draft("L", ...)` downsampled JPEGs, and lazy TIFF/PNG thumbnails without full-resolution buffer allocation.
- [`classifier.py`](../backend/app/classification/classifier.py): Explainable rule engine (`classify_uploaded_image`, `classifier_version="rule-engine-v1.0.0"`) integrating directly with Level 12 `PreflightResult` header summaries without redundant file decoding.

Automatic classification executes lazily inside `JobManager.register_upload` on upload and is exposed on-demand and for user override via `/api/v1/classify/{upload_id}` and `/api/v1/classify/{upload_id}/override`. **Level 13 never executes processing automatically from classification alone** (reserving adaptive routing execution for Level 15).

---

## 2. Classification Categories & Rule Logic

| Category | Core Rule Criteria | Suggested Pipeline (Level 15 Advisory) |
|---|---|---|
| `FITS_TELESCOPE` | Verified FITS container with telescope/calibration/sensor headers (`BAYERPAT`, `INSTRUME`, `TELESCOP`, `EXPTIME`, `GAIN`, `CCD-TEMP`, `RA`/`DEC`, calibration `IMAGETYP`) | `scientific_fits_pipeline` (`Pipeline A`) |
| `PROCESSED_TELESCOPE` | Photographic capture with astro stacking/processing software EXIF (`Siril`, `PixInsight`, `DeepSkyStacker`, `N.I.N.A`, etc.), dedicated astro cam, long focal length (`>= 135mm`), or 16-bit dark-sky starfield without large diffuse core | `photographic_enhancement_pipeline` (`Pipeline B`) |
| `MOBILE_ASTROPHOTOGRAPHY` | Mobile device EXIF (`iPhone`, `Pixel`, `Samsung`, `Xiaomi`, etc., or mobile-scale focal length `<= 12mm`) **combined with** verified dark-sky framing (`dark_border_fraction >= 0.55`, `bg_median <= 0.30`) | `photographic_enhancement_pipeline` (`Pipeline B`) |
| `MOON_PLANETARY` | Lunar/planetary target header or planetary capture EXIF (`FireCapture`, `AutoStakkert`, `RegiStax`), or isolated circular bright disk (`1.2%–65%` frame area, circularity `>= 0.55`) inside a dark sky perimeter (`>= 0.72`) with sparse field stars (`<= 12`) | `photographic_enhancement_pipeline` |
| `DEEP_SKY` | Deep-sky catalog `OBJECT` FITS target (`M\d+`, `NGC`, `IC`, `Nebula`, `Galaxy`, `Cluster`, etc.), OR photographic astro metadata combined with starfield (`>= 6`) and extended diffuse core (`>= 2.5%` area) | `scientific_fits_pipeline` when linear FITS; `photographic_enhancement_pipeline` when photographic |
| `UNSUPPORTED_NON_ASTRONOMICAL` | Invalid preflight structure, OR photographic captures showing bright/non-night framing (`bg_median > 0.35` or `dark_border < 0.45`) lacking astro software/camera metadata (daylight bright specular points are explicitly rejected) | `unsupported` |
| `UNKNOWN_REVIEW_REQUIRED` | Stripped-metadata photographic captures, bare FITS missing telescope telemetry alongside non-dark-sky stats, or low-evidence dark frames (`requires_user_confirmation=True`) | `user_confirmation_required` |

---

## 3. Evidence & Conservative Confidence Methodology

- **Evidence Recorded:** File container type, dimensions, bit depth, FITS telemetry (`BAYERPAT`, `INSTRUME`, `TELESCOP`, `EXPTIME`, `GAIN`, `CCD-TEMP`, `OBJECT`, WCS), EXIF device/software/exposure/ISO/focal length, and `<= 384 px` structural cues (`bg_median`, `dark_border_fraction`, `compact_point_count`, `bright_disk_area_frac`, `diffuse_core_fraction`).
- **Confidence Calibration (`rule_based_heuristic_not_calibrated_probability`):** Scores are deterministically bounded inside `[0.15, 0.94]` and accompanied by an explicit `confidence_basis` field and UI disclaimer noting that scores represent rule-based heuristic strength rather than calibrated statistical probabilities.
- **Preserved Overrides:** `override_upload_classification` stores manual selections (`UserClassificationOverride`) separately from `UploadRecord.auto_classification`, returning both `original_classification` and `user_override` cleanly.

---

## 4. API & Frontend Changes

### Backend Endpoints (`prefix = /api/v1`)
- `POST /api/v1/upload` & `POST /api/v1/upload/batch`: Now include `classification` in `UploadResponse`.
- `GET /api/v1/metadata/{upload_id}`: Includes `classification` in `MetadataResponse`.
- `GET` & `POST /api/v1/classify/{upload_id}`: Owner-authenticated endpoint returning full `ClassificationResponse` (`confidence_basis`, `evidence`, `warnings`, `requires_user_confirmation`, `suggested_pipeline`, `pipeline_rationale`, `overridden`, `original_classification`, `user_override`).
- `PUT /api/v1/classify/{upload_id}/override`: Owner-authenticated override preserving original auto classification (`400` invalid ID, `401/403` auth failure, `422` invalid category).
- `GET /api/v1/capabilities`: Exposes `classifier.version` and `classifier.categories`.

### Frontend Workspace UI
- Created [`ImageClassificationCard.tsx`](../frontend/src/components/workspace/ImageClassificationCard.tsx): Displays category badge, confidence bar + heuristic disclaimer, evidence list, metadata chips, warnings/confirmation alert, advisory pipeline recommendation, original vs. overridden status provenance, and manual override form.
- Updated [`types.ts`](../frontend/src/lib/types.ts), [`api.ts`](../frontend/src/lib/api.ts), [`useAstroClearSession.ts`](../frontend/src/hooks/useAstroClearSession.ts), and [`workspace/page.tsx`](../frontend/src/app/workspace/page.tsx).

---

## 5. Verification Results (Latest Post-Edit Run)

- **Backend Pytest Suite (`uv run pytest -v`):** **`56 passed, 3 warnings` in `46.64s`** (all 51 Level 1–12 tests + 5 comprehensive Level 13 test functions covering all 7 categories, misleading extensions, bright daytime glints, bare FITS headers, permitted `M13` validation FITS excluding `M33`, override provenance, pipeline routing, and API security).
- **Frontend Verification (`npx tsc --noEmit && npm run lint && npm run build`):** Exited **`0`** (`0` TypeScript errors, `0` ESLint errors/warnings, all 6 static Next.js `16.5.1` routes built cleanly).
- **Scientific & Data Integrity:** `backend/app/processing/`, `backend/app/ml/`, `evaluation/`, original dataset, and held-out `M33` remained untouched.

---

## 6. Known Limitations & Future Improvements

- **Rule-Based Boundaries:** Stacked telescope JPEGs whose EXIF metadata was stripped by messaging/social apps will conservatively classify as `UNKNOWN_REVIEW_REQUIRED` (`requires_user_confirmation=True`) rather than guessing.
- **Planetary/Deep-Sky FITS Targets:** Deep-sky vs. planetary FITS sub-classification relies primarily on standard `OBJECT`/`IMAGETYP` keywords when disk geometry is subtle or cropped; missing target keywords fall back safely to `FITS_TELESCOPE`.
- **In-Memory Override Persistence:** Like `UploadRecord`, classification overrides live in single-worker process memory until TTL cleanup (`Level 20` will add persistent database storage).
- **Roadmap Alignment:** Next step (upon approval) is **Level 14 — Image Quality Analyzer**, followed by **Level 15 — Adaptive Processing Engine** consuming Level 13 routing outputs.
