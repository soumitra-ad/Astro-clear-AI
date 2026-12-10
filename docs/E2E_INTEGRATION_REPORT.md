# AstroClear AI — Level 8 End-to-End Integration Report

## 1. Pre-Implementation Schema & CORS Audit Findings Resolved

1. **`dark_mode` Request Schema Alignment:**
   - Inspected `backend/app/api/schemas.py` (`CalibrateRequest` and `ProcessRequest`), which defines `dark_mode: Literal["auto", "pedestal", "pixelwise", "off"] = "auto"`.
   - Aligned `DarkMode` in `frontend/src/lib/types.ts` and `frontend/src/components/processing/ProcessingControlsPanel.tsx` to send `"auto" | "pedestal" | "pixelwise" | "off"` instead of mismatched labels.
2. **Local Origin & Preflight CORS Alignment:**
   - Updated `ASTROCLEAR_CORS_ORIGINS` default in `backend/app/config.py` and `.env.example` from `"http://localhost:3000"` to `"http://localhost:3000,http://127.0.0.1:3000"`, and added explicit `"OPTIONS"` to `CORSMiddleware` allowed methods in `backend/app/main.py`.
3. **Upload Session Lifecycle, Re-validation, Replacement, and Compatibility Checks:**
   - `FitsUploadZone.tsx` and `useAstroClearSession.ts` fetch `/api/v1/metadata/{upload_id}` across all roles (`light`, `bias`, `dark`, `flat`), share one in-memory `X-AstroClear-Token` owner token per browser session, support **Re-validate** (`POST /api/v1/validate/{upload_id}`), **Replace**, and **Remove** actions before job submission, and surface pre-submission header compatibility warnings (dimensions, Bayer pattern, GAIN, OFFSET, CCD temperature, and exposure differences).
4. **Calibrate-Only Comparison Metrics & Audit Limitations:**
   - Added typed `CalibrateMetrics` support alongside `PreservationMetrics` in `FitsComparisonViewer.tsx`, displaying calibration `before_stars`, `after_stars`, `pedestal_subtracted`, `pedestal_source`, `hot_pixel_count`, `reconstruction_notice`, and `scientific_limitations`.
5. **Async Job Lifecycle, Deduplication & Expiry Recovery:**
   - Added synchronous `submitLockRef` + `isSubmittingJob` guard to prevent duplicate submissions.
   - Polls `/api/v1/status/{job_id}` every 1500 ms with per-job `job_token`, handles transient poll errors cleanly, stops immediately on terminal states (`completed`, `failed`, `cancelled`), handles HTTP `401`/`403`/`404` session/TTL expiry gracefully, and never prints or persists plaintext tokens in URLs, logs, DOM text, or `localStorage`.

## 2. Live FastAPI Real-FITS E2E Verification (`http://127.0.0.1:8000`)

Tested with `Origin: http://127.0.0.1:3000` against `uvicorn app.main:app` using real held-in `M31` frame `2026-07-13_03-35-06__-10.00_60.00s_0017.fits` (`3008 × 3008`, `RGGB`), `.fts` probe/upload copies, and `Calibration_frames` (`Master_Bias.fit`, `Master_Dark.fit`, `Master_Flat.fit`), with `M33` remaining untouched:

- **CORS `OPTIONS /api/v1/upload` & `/health`:** HTTP 200 with `Access-Control-Allow-Origin: http://127.0.0.1:3000`.
- **`GET /api/v1/capabilities`:** Verified `off` (`available: true`), `classical_bilateral` (`available: true`), and `tiny_unet_n2n` (`available: true`, `arch: tiny_unet`, `width: 24`, `params: 266044`, `num_train_patches: 336`).
- **Session Isolation (`X-AstroClear-Token`):** Cross-session metadata lookup returned `403`, and querying a job with the upload `owner_token` instead of `job_token` returned `403`.
- **`POST /api/v1/calibrate` (`dark_mode="auto"`):** Completed (`PARTIALLY_CALIBRATED`, `pedestal_subtracted=0.042512`, `pedestal_source="bias_pedestal"`, `hot_pixel_count=462`, `before_stars=1480 → after_stars=1497`).
- **`POST /api/v1/process` (`M31_0017.fits`, `poly2` + trail removal):**
  - `off`: `stars=1497 → 1537`, `flux_ratio=1.0012`, `bg_noise_hf=0.00122 → 0.00121`, `reconstructed_px=53941`.
  - `classical_bilateral`: `stars=1497 → 2073`, `flux_ratio=1.1674`, `bg_noise_hf=0.00122 → 0.00050`, `reconstructed_px=53941`.
  - `tiny_unet_n2n`: `stars=1497 → 2745`, `flux_ratio=1.0875`, `bg_noise_hf=0.00122 → 0.00082`, `reconstructed_px=53941`; all 8 generated deliverables (`before_preview.png`, `after_preview.png`, `trail_overlay.png`, `trail_mask.fits`, `calibrated.fits`, `restored.fits`, `background_model.fits`, `audit.json`) downloaded and passed binary/FITS/PNG/JSON validation.
- **Job Cancellation (`DELETE /api/v1/jobs/{job_id}`):** Confirmed clean `{"status": "cancelled"}` response.

## 3. Known Limitations

- Interactive DOM click-through inside Google Chrome could not be executed in this environment because Chrome remote debugging (`DevToolsActivePort`) was unavailable; all API/CORS/JSON contracts and rendered SSR HTML routes were verified programmatically against live `uvicorn` and `next start`.
- `Tiny U-Net AI` denoising remains strictly optional (`denoise_mode="off"` by default); if deployed without `tiny_unet_bayer_n2n.pt`, `/api/v1/capabilities` reports `available: false` and the frontend disables selection rather than substituting models.
