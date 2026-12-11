# AstroClear AI — Level 12 Completion Report (Universal Image Ingestion & Free-Tier Resource Protection)

**Base Commit Verified:** `46c17f2` (`main` — Level 11)  
**Feature Branch:** `feat/level-12-universal-ingestion` (left unmerged pending user review & approval)

---

## 1. Summary of Verified Formats & Decoder Audit

| Format | Pipeline Routing | Decoder Stack & License Audit | Level 12 Status |
|---|---|---|---|
| **FITS / FIT / FTS** | Pipeline A (`scientific_fits`) | `Astropy 6.1.7` (BSD-3-Clause) | **Verified & Supported** (preserves headers, Bayer RGGB, negative floats, and calibration) |
| **TIFF / TIF** | Pipeline B (`photographic`) | `tifffile 2026.11.26` (281 KB pure-Python BSD-3, preserves 16-bit RGB) + `Pillow 13.0.0` (`libtiff`) | **Verified & Supported** |
| **JPEG / JPG** | Pipeline B (`photographic`) | `Pillow 13.0.0` (`jpg`, MIT/HPND) + `ImageCms` sRGB + EXIF orientation transpose | **Verified & Supported** |
| **PNG** | Pipeline B (`photographic`) | `Pillow 13.0.0` (`zlib`) preserving 8-bit RGB and 16-bit grayscale (`I;16`) | **Verified & Supported** |
| **HEIC / HEIF** | Rejected (`415`) | Requires `pillow-heif` bundling native `libheif` + `x265`/`libde265`/`aom` (3–9 MB wheel, HEVC codec license/RAM weight) | **Intentionally Disabled** with export guidance |
| **DNG** | Rejected (`415`) | Requires `rawpy` bundling native `LibRaw` C++ (2–15 MB wheel, LGPL 2.1 / CDDL 1.0 dual license); disguised TIFF DNG tag `50706` also rejected | **Intentionally Disabled** with export guidance |

---

## 2. Files Created and Modified

### Created
- [`backend/app/ingestion/__init__.py`](../backend/app/ingestion/__init__.py) — Exports universal preflight, normalized image contract, and Pipeline B dispatcher.
- [`backend/app/ingestion/models.py`](../backend/app/ingestion/models.py) — `PipelineKind`, `SupportedImageFormat`, `PreflightResult`, and `NormalizedImage` contract (prepared for Level 13 classification & Level 15 adaptive engine).
- [`backend/app/ingestion/preflight.py`](../backend/app/ingestion/preflight.py) — Extension allowlist, magic-byte validation, DNG-in-TIFF guard, decompression-bomb cap, header-first geometry validation, EXIF/ICC header reader, and conservative RAM estimation (`estimate_processing_memory_bytes`).
- [`backend/app/ingestion/photographic.py`](../backend/app/ingestion/photographic.py) — Bit-depth-preserving loader for 16-bit TIFF/PNG and 8-bit JPEG/PNG, EXIF orientation alignment, and safe ICC sRGB normalization.
- [`backend/app/ingestion/service.py`](../backend/app/ingestion/service.py) — `ingest_image`, `run_photographic_restoration` (Pipeline B without FITS `CalibrationEngine`), and `save_photographic_output`.
- [`backend/tests/test_level12_universal_ingestion.py`](../backend/tests/test_level12_universal_ingestion.py) — Covers all 18 required Level 12 test cases plus active/daily quota enforcement.
- [`docs/LEVEL_12_COMPLETION_REPORT.md`](./LEVEL_12_COMPLETION_REPORT.md) — This report.

### Modified
- [`backend/app/config.py`](../backend/app/config.py), [`.env.example`](../.env.example), [`backend/.env.example`](../backend/.env.example) — Added configurable limits (`ASTROCLEAR_MAX_FILES_PER_JOB=2`, `ASTROCLEAR_MAX_COMBINED_UPLOAD_MB=64`, `ASTROCLEAR_MAX_ACTIVE_JOBS_PER_USER=1`, `ASTROCLEAR_MAX_DAILY_JOBS_PER_USER=5`, `ASTROCLEAR_MAX_IMAGE_PIXELS=38000000`, `ASTROCLEAR_MAX_PROCESSING_MEMORY_MB=1536`, `ASTROCLEAR_UVICORN_WORKERS=1`).
- [`backend/app/security/validation.py`](../backend/app/security/validation.py) & [`backend/app/security/__init__.py`](../backend/app/security/__init__.py) — Extended streaming upload & preflight guard across verified FITS and photographic formats.
- [`backend/app/services/preview.py`](../backend/app/services/preview.py) & [`backend/app/services/__init__.py`](../backend/app/services/__init__.py) — Added natural-contrast photographic preview & trail overlay renderers without breaking 2D FITS stretched previews.
- [`backend/app/services/job_manager.py`](../backend/app/services/job_manager.py) — Added Pipeline A vs. B separation, per-job file/byte limits, active/daily user quota enforcement, and allowlisted `restored.png` / `restored.tiff` outputs.
- [`backend/app/api/schemas.py`](../backend/app/api/schemas.py), [`backend/app/api/routes/files.py`](../backend/app/api/routes/files.py), [`backend/app/api/routes/jobs.py`](../backend/app/api/routes/jobs.py) — Added `POST /api/v1/upload/batch`, Pipeline/format metadata fields, and dynamic `/api/v1/capabilities` limits.
- [`frontend/src/lib/types.ts`](../frontend/src/lib/types.ts), [`frontend/src/hooks/useAstroClearSession.ts`](../frontend/src/hooks/useAstroClearSession.ts), [`frontend/src/components/workspace/FitsUploadZone.tsx`](../frontend/src/components/workspace/FitsUploadZone.tsx), [`frontend/src/components/processing/ProcessingControlsPanel.tsx`](../frontend/src/components/processing/ProcessingControlsPanel.tsx), [`frontend/src/components/processing/JobStatusResults.tsx`](../frontend/src/components/processing/JobStatusResults.tsx), [`frontend/src/app/workspace/page.tsx`](../frontend/src/app/workspace/page.tsx) — Updated upload UI for up to 2 files across verified formats, displayed restrictions/EXIF/bit-depth metadata, and automatically surfaced Pipeline B notices/disables.
- [`README.md`](../README.md), [`docs/ARCHITECTURE.md`](./ARCHITECTURE.md), [`docs/DEPLOYMENT_GUIDE.md`](./DEPLOYMENT_GUIDE.md), [`docs/FINAL_SUBMISSION_CHECKLIST.md`](./FINAL_SUBMISSION_CHECKLIST.md) — Updated formats, free-tier safeguards, and Render Free cautions.

---

## 3. Free-Tier Restrictions, Memory Guard & Limitations

- **Implemented Configurable Defaults:** `2` files/job (`max_files_per_job`), `64 MB` per file (`max_upload_mb`), `64 MB` combined (`max_combined_upload_mb`), `1` active job per user (`max_active_jobs_per_user`), `5` accepted jobs per UTC day per user (`max_daily_jobs_per_user`), `38,000,000` max pixels, `1,536 MB` estimated RAM budget, `1` worker (`--workers 1`).
- **Legacy `/api/v1/calibrate` Note:** Preserved backward compatibility for Level 6/8 3-file (`light+bias+flat`) scientific calibration tests on `/calibrate`, while strictly rejecting photographic files and still enforcing `64 MB` combined size and active/daily user quotas; `/upload/batch` and `/process` enforce `max_files_per_job=2`.
- **Render Free Tier Warning:** Official Render Free specs provide only **`512 MB` RAM, `0.1 CPU`, 15-minute idle spin-down, and ~1 minute cold start**, whereas Level 10.5 measured `~480 MiB` peak Python heap and `~5.3 GiB` cumulative process RSS across M5 benchmarks. These Level 12 limits **protect against accidental abuse**, NOT to guarantee Render Free survival on large FITS frames.

---

## 4. Verification Results

- **Backend Pytest (`uv run pytest -v`):** **`51 passed, 3 warnings` in `46.35s`** (all 45 prior tests + 6 new Level 12 integration/unit test functions covering all 18 scenarios; 0 failures).
- **Frontend Verification (`npx tsc --noEmit && npm run lint && npm run build`):** **`0` TypeScript errors, `0` ESLint errors/warnings, Next.js `16.5.1` production build exited `0`** across all 6 static routes.
- **Safety Boundaries Preserved:** Level 1–11 scientific processing, trained weights, Level 10/10.5 evaluations, `M33` isolation, original `24.476 GB` dataset, and external repos (`TALUS`, `calibration_engine/`) remained completely untouched.
