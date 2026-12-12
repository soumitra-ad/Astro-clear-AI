# LEVEL 16 — Photographic Image Enhancement Engine Completion Report

**Project:** AstroClear AI (`AstroClearAI/`)  
**Level 15 Merge Commit (`main`):** `11a4010`  
**Level 16 Branch:** `feat/level-16-photographic-enhancement`  
**Engine Version:** `photographic-engine-v1.0.0`  
**Status:** Implemented, verified, and awaiting review prior to merge.

---

## 1. Architecture & Supported Formats

Level 16 extends AstroClear AI with a dedicated, non-destructive photographic enhancement package (`backend/app/photographic/`) operating exclusively on Level 12 verified photographic captures (`JPEG`/`JPG`, `PNG`, `TIFF`/`TIF`), while preserving the scientific FITS pipeline (`Pipeline A`) completely untouched and leaving `HEIC`/`HEIF`/`DNG` unsupported.

- `backend/app/photographic/models.py`: Contracts (`EnhancementMode = "conservative" | "balanced" | "custom"`, `PhotographicCustomParams`, `AppliedOperationRecord`, `SkippedOperationRecord`, `PhotographicEnhancementResult`).
- `backend/app/photographic/operations.py`: Six conservative NumPy/OpenCV/SciPy photographic algorithms with explicit star/nebula/highlight safety guards.
- `backend/app/photographic/presets.py`: Connects Level 13 categories, Level 14 quality severity indicators, and Level 15 adaptive advice to concrete defaults (`conservative` default).
- `backend/app/photographic/io_utils.py`: Preserves EXIF-oriented alpha channels (`RGBA`/`LA` PNG and 16-bit TIFF), writes `restored.png`, `restored.tiff`, and `restored.jpg`, and re-decodes every output file on disk to validate finiteness, geometry, and integrity.
- `backend/app/photographic/engine.py`: Bounded, cancellable orchestrator (`enhance_photographic_image`) keeping original uploads bit-for-bit untouched.

---

## 2. Enhancement Operations & Safety Safeguards

1. **Noise Reduction (`reduce_noise_photographic`):** Edge-preserving `cv2.bilateralFilter` blended through a `build_star_and_nebula_mask(star_snr=4.2)` protection map (`0.12` max blend on compact star cores, `1.0` in background grain) so faint stars retain peak structure.
2. **Background & Illumination Correction (`correct_photographic_background`):** Reuses Level 4 star/nebula-masked `poly2` surface subtraction (`correct_background`) blended conservatively (`0.45` conservative, `0.75` balanced). Automatically **skipped** on `MOON_PLANETARY`, bright frames (`median > 0.35`), or frames with `<22%` unobstructed dark sky.
3. **Highlight-Safe Exposure Adjustment (`adjust_photographic_exposure`):** Automatically **skipped** when highlights already clip (`>2.5%`), `P95 > 0.82`, `P99 >= 0.97`, or midpoint `> 0.28` with bright upper tail. Otherwise lifts dark/midtone shadow luminance smoothly without clipping stars.
4. **Conservative Color Balance (`balance_photographic_color`):** Uses sky-background channel neutralization (`[-0.06, +0.06]` damped shift outside stars/nebulae) on dark-sky RGB frames, or tightly clamped (`[0.90, 1.12]`) damped balance on bright scenes; skipped on grayscale or already-neutral frames.
5. **Contrast & Dynamic Range (`enhance_photographic_contrast`):** Applies a gentle midtone cosine S-curve in luminance space while preserving RGB ratios and skipping clipped (`>3%`) or already wide dynamic range (`>0.72`) images.
6. **Conservative Sharpening (`sharpen_photographic_conservative`):** Disabled by default in `conservative` mode (`sharpening=False`). In `balanced` or `custom` mode, applies noise-gated, halo-undershoot-clamped (`[-0.025, 0.055]`), highlight-protected luminance acutance refinement and skips automatically when high-frequency noise risks grain amplification.

---

## 3. Modes & Defaults

- **`conservative` (Default):** Minimal intervention; skips sharpening by default and skips background flattening unless uneven gradient is present.
- **`balanced`:** Moderate star-protected denoising, sky gradient flattening, highlight-safe exposure lift, color neutrality, contrast stretch, and mild acutance when background noise permits.
- **`custom`:** User-selectable per-operation checkboxes and bounded `[0.05, 1.0]` strength sliders.

---

## 4. Backend & Frontend Integration

- **Backend API (`backend/app/api/schemas.py`, `backend/app/services/job_manager.py`, `backend/app/api/routes/jobs.py`):**
  - Reuses the authenticated async `JobManager` (`POST /api/v1/process` -> `GET /api/v1/status/{id}` -> `GET /api/v1/compare/{id}` -> `GET /api/v1/download/{id}/{artifact}`).
  - Returns `job_id`, `processing_mode`, `applied_operations`, `skipped_operations`, `warnings`, `processing_duration_ms`, `primary_artifact` / `output_artifact_url`, and `output_validation_status = "VALIDATED"`.
  - Allowlists `"restored.jpg"` alongside `"restored.png"` and `"restored.tiff"` and advertises `photographic_engine` in `/api/v1/capabilities`.
- **Workspace UI (`ProcessingControlsPanel.tsx`, `JobStatusResults.tsx`, `useAstroClearSession.ts`, `types.ts`):**
  - Renders Photographic Enhancement Mode selector (`Conservative` default, `Balanced`, `Custom` with toggles & sliders), job progress, applied vs skipped operation breakdown, before/after comparison viewer, limitations, and authenticated enhanced download.

---

## 5. Observed Benchmarks, Verification & Examples

- **`1500×1500` Mobile Night JPEG Benchmark (`mode="conservative"`):**
  - **Duration:** `618.21 ms`
  - **Peak `tracemalloc` Allocation:** `163.1 MB`
  - **Applied:** `["noise_reduction", "exposure_adjustment", "contrast_enhancement"]`
  - **Skipped:** `["background_correction", "color_balance", "sharpening"]`
  - **Validated Output Size:** `680,782` bytes (re-decoded via Pillow cleanly).
- **Full Backend Pytest Suite (`uv run pytest -v`):** **78 passed, 0 failed, 0 skipped in 49.51s** (includes all 5 multi-scenario tests in `tests/test_level16_photographic_enhancement.py` covering noisy starfields, low-light mobile captures, nebula/gradient preservation, lunar skip, overexposed skip, low contrast, JPEG/PNG/TIFF, RGBA alpha preservation, 16-bit TIFF, corrupt rejection, original SHA-256 invariance, job cancellation, invalid ownership `401/403`, and `1 MB` memory budget rejection).
- **Frontend Checks:** `npm run lint` (`0`), `npx tsc --noEmit` (`0`), `npm run build` (`0`).
- **Frozen Scientific FITS Pipeline:** Zero diff in `backend/app/processing/`, `backend/app/ml/`, or `evaluation/`.

---

## 6. Changed Files

**Created:**
- `backend/app/photographic/__init__.py`
- `backend/app/photographic/models.py`
- `backend/app/photographic/operations.py`
- `backend/app/photographic/presets.py`
- `backend/app/photographic/io_utils.py`
- `backend/app/photographic/engine.py`
- `backend/tests/test_level16_photographic_enhancement.py`
- `docs/LEVEL_16_COMPLETION_REPORT.md`

**Modified:**
- `backend/app/api/schemas.py`
- `backend/app/api/routes/jobs.py`
- `backend/app/services/job_manager.py`
- `frontend/src/lib/types.ts`
- `frontend/src/hooks/useAstroClearSession.ts`
- `frontend/src/components/processing/ProcessingControlsPanel.tsx`
- `frontend/src/components/processing/JobStatusResults.tsx`

---

## 7. Known Limitations

1. **8-Bit Source Quantization:** Compressed 8-bit JPEG uploads cannot support aggressive shadow lifting without posterization; Level 16 caps conservative gains automatically and preserves 16-bit TIFF/grayscale PNG depth where uploaded.
2. **Sharpness Scope:** Conservative sharpening improves edge acutance on focused captures only; optical blur or camera motion cannot recover lost physical detail.
3. **Unsupported Formats:** `HEIC`/`HEIF` and camera `DNG` remain disabled cleanly until dedicated native decoders are integrated and verified.
