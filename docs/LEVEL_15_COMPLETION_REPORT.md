# LEVEL 15 — Adaptive Processing Engine & Intelligent Pipeline Routing Completion Report

**Project:** AstroClear AI (`AstroClearAI/`)  
**Level 14 Merge Commit (`main`):** `f8780ea`  
**Level 15 Feature Branch:** `feat/level-15-adaptive-processing`  
**Engine Version:** `adaptive-engine-v1.0.0`  
**Status:** Implemented, verified, and awaiting review prior to merge.

---

## 1. Architecture Overview

Level 15 adds a non-executing adaptive routing and recommendation layer (`backend/app/adaptive/`) connecting Level 12 universal ingestion, Level 13 classification + overrides, and Level 14 quality diagnostics to the workspace controls cleanly:

- `backend/app/adaptive/models.py`: Typed Pydantic contracts (`AdaptiveDecision`, `RecommendedOperation`, `AdaptiveConfirmRequest`, `AdaptivePipelineRoute`).
- `backend/app/adaptive/router.py`: Format-precedent pipeline router (`resolve_pipeline_route`) guaranteeing photographic images never enter scientific FITS calibration or Tiny U-Net RGGB inference.
- `backend/app/adaptive/recommendations.py`: Plain-language, evidence-driven recommendation generator (`build_adaptive_operations`) translating Level 14 quality metrics into concrete benefits, risks/limitations, supported flags, and safe defaults (`denoise_mode="off"`).
- `backend/app/adaptive/decision_engine.py`: Orchestrator (`evaluate_adaptive_decision`) combining classification, confidence, quality availability, and `DenoiserService` checkpoint readiness into a non-executing preview.
- `backend/app/adaptive/service.py`: User confirmation validator (`apply_adaptive_confirmation`) rejecting invalid transitions (`409 Conflict` if confirming `scientific_fits` on photographic files or trying to confirm a rejected frame).

---

## 2. Routing Logic & Format Precedence

| Effective Category | Actual Format Kind | Selected Pipeline | Execution Gate / Rule |
|---|---|---|---|
| `FITS_TELESCOPE` | `scientific_fits` | `scientific_fits` | Allowed (unless low confidence / trail / missing quality triggers confirmation) |
| `FITS_TELESCOPE` (override) | `photographic` | `photographic` | **Format precedence overrides category**; FITS calibration blocked; confirmation required |
| `PROCESSED_TELESCOPE` | `photographic` | `photographic` | Allowed via Pipeline B without FITS calibration |
| `MOBILE_ASTROPHOTOGRAPHY` | `photographic` | `photographic` | Allowed via Pipeline B with tone-mapped caveats |
| `MOON_PLANETARY` | `photographic` | `photographic` | Allowed via Pipeline B with sky-background extraction skipped |
| `DEEP_SKY` | `scientific_fits` | `scientific_fits` | Allowed via Pipeline A |
| `DEEP_SKY` | `photographic` | `photographic` | Allowed via Pipeline B without FITS calibration |
| `UNKNOWN_REVIEW_REQUIRED` | Any valid | `confirmation_required` | **Blocked until user confirms safe pipeline** |
| `UNSUPPORTED_NON_ASTRONOMICAL` / invalid | Any | `rejected` | **Hard rejected** from both pipelines |

---

## 3. Quality-Driven Recommendation Logic

- **Calibration (`fits_calibration` / `fits_calibration_blocked`):** Supported strictly on light FITS exposures; explicitly marked `supported=False` on JPEG/PNG/TIFF captures and master frames.
- **Background Extraction (`background_extraction`):** Enabled in `suggested_process_config` when background uniformity is `needs_attention` or `poor` (`poly2` with star/nebula masking), and disabled cleanly on lunar/planetary targets lacking unobstructed sky.
- **Trail Inspection (`trail_inspection_removal`) vs Elongation (`star_elongation_notice`):** Suggests harmonic repair when linear streak indicators `>= 1` while requiring user confirmation and warning that inpainted pixels are interpolated estimates. Tracking elongation adds a clear advisory (`supported=False`) without warping stars.
- **Noise Reduction (`noise_reduction`):** Keeps `denoise_mode="off"` by default even when noise is elevated, requiring explicit opt-in and citing faint-star attenuation tradeoffs (~1.5% bilateral, ~4–5% Tiny U-Net). Restricts Tiny U-Net suggestions to verified FITS RGGB checkpoints.
- **Unrecoverable Optical Losses (`sharpness_limitation_notice`, `highlight_clipping_notice`):** Clearly labeled `supported=False` so users understand sharpening/deconvolution and saturated highlight recovery are not applied.

---

## 4. Authenticated API Endpoints

- `GET /api/v1/adaptive/{upload_id}` and `POST /api/v1/adaptive/{upload_id}` (`?refresh=bool`): Computes or returns the cached `AdaptiveDecision` preview using `X-AstroClear-Token` ownership validation and per-upload single-flight task deduplication (`JobManager._adaptive_tasks`). Never launches processing jobs.
- `POST /api/v1/adaptive/{upload_id}/confirm`: Records explicit user confirmation (`AdaptiveConfirmRequest`) while enforcing format safety (`409` on FITS pipeline attempts over photographic data or rejected frames).
- `POST /api/v1/process`: Added `enforce_adaptive_confirmation` guard flag (enabled by the workspace UI) plus unconditional rejection (`422`) for `UNSUPPORTED_NON_ASTRONOMICAL` uploads.
- `GET /api/v1/capabilities`: Exposes `adaptive_engine` version and supported route identifiers.

Also cleaned a duplicate `/quality/{upload_id}` route block in `backend/app/api/routes/files.py`.

---

## 5. Frontend Workspace Integration

- Added typed `AdaptiveDecision` / `RecommendedOperation` API bindings in `frontend/src/lib/types.ts`, `frontend/src/lib/api.ts`, and `frontend/src/hooks/useAstroClearSession.ts`.
- Created `frontend/src/components/workspace/AdaptiveRoutingPanel.tsx` and mounted it below `QualityReportPanel` in `frontend/src/app/workspace/page.tsx`, displaying detected category, format-precedence badges, quality summary, selected pipeline, plain-language operation cards (Supported vs Not Applied / Advisory), confirmation buttons when required, and a non-executing **Apply Recommended Settings** helper (`denoiseMode` remains `"off"`).

---

## 6. Observed Decision Examples

### Example A — Real `M13` Validation FITS (`3008×3008` RGGB, `FITS_TELESCOPE`)
- `selected_pipeline`: `"scientific_fits"`, `execution_allowed`: `true`
- `supported_operations`: `["fits_calibration", "background_extraction", "trail_inspection_removal", "classical_bilateral_denoising"]`
- `unsupported_operations`: `["star_shape_deconvolution", "tiny_unet_ai_denoising"]`
- `operations_requiring_confirmation`: `[]`
- `recommended_operation_ids`: `["fits_calibration", "background_extraction", "star_elongation_notice", "noise_reduction"]`
- `suggested_process_config`: `enable_calibration=true`, `enable_background_correction=true` (`poly2`), `enable_trail_detection=true`, `enable_trail_removal=false`, `denoise_mode="off"`.

### Example B — Format Safety Precedence Override (`FITS_TELESCOPE` on PNG) & Conflict Rejection
- When a `PNG` photo is manually overridden to `FITS_TELESCOPE`, `actual_pipeline_kind="photographic"` overrides the category: `selected_pipeline="photographic"`, `format_precedence_applied=true`, `requires_confirmation=true`, `enable_calibration=false`, `tiny_unet_allowed=false`. Attempting `POST /api/v1/adaptive/{id}/confirm` with `selected_pipeline="scientific_fits"` returns HTTP `409 Conflict` rather than silently altering the user's pipeline.

---

## 7. Verification Results

- **Backend Full Test Suite (`uv run pytest -v`):** **73 passed, 0 failed, 0 skipped** (includes all 5 tests in `tests/test_level15_adaptive_processing.py` covering all categories, `.fits`/`.fit`/`.fts`/`.jpg`/`.png`/`.tiff`, format precedence, confirmation enforcement, `operations_requiring_confirmation`, missing metrics, low confidence, ownership security, zero auto-execution, and read-only `M13` validation with `M33` excluded).
- **Frontend Checks:** `npm run lint` (ESLint exit `0`), `npx tsc --noEmit` (exit `0`), and `npm run build` (Next.js 16.5.1 production build exit `0`).
- **Frozen Scientific Code:** `backend/app/processing/`, `backend/app/ml/`, and `evaluation/` untouched.

---

## 8. Changed Files

**Created:**
- `backend/app/adaptive/__init__.py`
- `backend/app/adaptive/models.py`
- `backend/app/adaptive/router.py`
- `backend/app/adaptive/recommendations.py`
- `backend/app/adaptive/decision_engine.py`
- `backend/app/adaptive/service.py`
- `backend/tests/test_level15_adaptive_processing.py`
- `frontend/src/components/workspace/AdaptiveRoutingPanel.tsx`
- `docs/LEVEL_15_COMPLETION_REPORT.md`

**Modified:**
- `backend/app/api/routes/files.py`
- `backend/app/api/routes/jobs.py`
- `backend/app/api/schemas.py`
- `backend/app/services/job_manager.py`
- `frontend/src/app/workspace/page.tsx`
- `frontend/src/hooks/useAstroClearSession.ts`
- `frontend/src/lib/api.ts`
- `frontend/src/lib/types.ts`

---

## 9. Known Limitations

1. **Direct CLI / Legacy Compatibility:** Direct callers to `POST /api/v1/process` that omit `enforce_adaptive_confirmation=true` retain Level 12–14 compatibility (still strictly enforcing format calibration blocks, Tiny U-Net FITS exclusivity, and unsupported frame rejection), whereas UI/adaptive callers enforce confirmation gates explicitly.
2. **In-Memory Single-Worker State:** Adaptive confirmation states live on `JobManager._uploads` matching the existing single-worker deployment constraint.
3. **Rule-Based Thresholds:** Pipeline and operation suggestions remain transparent heuristics anchored to Level 13 confidence (`0.65` confirmation threshold) and Level 14 severity bands; they do not predict post-restoration SNR or perform Level 16+ batch scheduling.
