# AstroClear AI — Backend API, Async Jobs & Security Architecture

## 1. Local Development Setup
```bash
cd AstroClearAI/backend
uv sync --python 3.12
# Optional: train the lightweight Tiny U-Net N2N checkpoint strictly on the 14 TRAIN targets:
# uv run python scripts/train_and_evaluate_denoiser.py --epochs 6
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
OpenAPI docs (enabled when `ASTROCLEAR_ENV=development`): `http://127.0.0.1:8000/docs`.

---

## 2. Modular API Endpoints (`prefix = /api/v1`)
1. `POST /api/v1/upload` — Streams FITS/FIT/FTS upload (`1 MB` chunks), validates size, magic bytes (`SIMPLE  =`), dimensions, and finiteness; stores with server-side UUID under `tmp_jobs/uploads/<upload_id>/input.fits` (`0o600`) and returns `upload_id` + `owner_token`.
2. `POST /api/v1/validate` & `POST /api/v1/validate/{upload_id}` — Validates FITS primary HDU, `BITPIX`, dimensions, and pixel finiteness (direct check discards file immediately).
3. `GET /api/v1/metadata/{upload_id}` — Returns sanitized FITS metadata (`INSTRUME`, `TELESCOP`, `EXPTIME`, `GAIN`, `OFFSET`, `CCD-TEMP`, `BAYERPAT`, `RA`, `DEC`, `DATE-OBS`) and non-mutating sky/noise/star summary.
4. `POST /api/v1/calibrate` — Submits an async Level 3 `CalibrationEngine` job (`202 Accepted` + `job_id` + `job_token`).
5. `POST /api/v1/process` — Submits an async Level 3 + Level 4 + optional Level 5 (`off` | `classical_bilateral` | `tiny_unet_n2n`) restoration job (`202 Accepted` + `job_id` + `job_token`).
6. `GET /api/v1/status/{job_id}` — Reports async job `status` (`queued`, `running`, `completed`, `failed`, `cancelled`), `progress` (`0–100`), `stage`, `available_artifacts`, and `error`.
7. `GET /api/v1/compare/{job_id}` — Returns before/after `PreservationMetrics`, `calibration_status` (`FULLY_CALIBRATED` / `PARTIALLY_CALIBRATED` / `UNCALIBRATED`), `reconstructed_regions`, `scientific_limitations`, `audit_report`, and preview download paths.
8. `GET /api/v1/download/{job_id}/{artifact_name}` — Streams allowlisted artifacts (`restored.fits`, `calibrated.fits`, `background_model.fits`, `trail_mask.fits`, `audit.json`, `before_preview.png`, `after_preview.png`, `trail_overlay.png`) with `Content-Disposition: attachment`.
- Supporting endpoints: `GET /api/v1/capabilities` (denoise mode readiness) and `DELETE /api/v1/jobs/{job_id}` (job cancellation and temp file purge).

---

## 3. Checkpoint Placement & Denoising Policy
- **Expected Checkpoint Location:** `ASTROCLEAR_CHECKPOINT_PATH` (default `./checkpoints/tiny_unet_bayer_n2n.pt`) paired with its metadata sidecar `./checkpoints/tiny_unet_bayer_n2n.json`.
- **Verification on Load:** `DenoiserService.check_checkpoint()` verifies both files exist, checks `arch == "tiny_unet"` and `splits_train_only == True`, and loads tensors with `torch.load(..., weights_only=True)` to prevent arbitrary pickle execution.
- **No Silent Fallback:** Requesting `denoise_mode="tiny_unet_n2n"` when the checkpoint is missing or invalid fails explicitly with HTTP `422` (`CheckpointUnavailableError`) rather than silently substituting `classical_bilateral`.
- **Git Exclusion:** `.pt` checkpoints are excluded in `.gitignore`; Python backend hosting must mount or generate `checkpoints/tiny_unet_bayer_n2n.{pt,json}` if `tiny_unet_n2n` is enabled.

---

## 4. Defense-in-Depth Security Controls & Deployment Separation
- **Upload & Path Protection:** Extension allowlist (`.fits`, `.fit`, `.fts`), `SIMPLE  =` magic-byte check, streaming `64 MB` limit, `6144×6144` max dimensions, `0o600` non-executable storage outside public directories, server-side UUID directories, and `Path.resolve().is_relative_to(...)` traversal checks.
- **Ownership Isolation:** Per-upload and per-job cryptographically random `owner_token` (`secrets.token_urlsafe(32)`), stored only as SHA-256 hash and verified via `hmac.compare_digest`.
- **Execution & Memory Bounds:** `asyncio.Semaphore(max_concurrent_jobs=2)` + `asyncio.to_thread` + `job_timeout_seconds=120` keep memory bounded on 16 GiB RAM and prevent event-loop blocking. Automatic TTL cleanup (`job_ttl_seconds=3600`) purges expired uploads and jobs.
- **HTTP Hardening:** Strict CORS allowlist, per-IP sliding-window rate limiter (`429`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, `Content-Security-Policy: default-src 'none'`, and sanitized 500 error responses.
- **Deployment Architecture:** Frontend (`AstroClearAI/frontend/`) deploys to Vercel; Python backend (`AstroClearAI/backend/`) deploys independently to a persistent/container Python host (Render, Fly.io, Cloud Run, or dedicated VM) with `NEXT_PUBLIC_API_BASE_URL` pointing to the backend URL. Large FITS processing never runs inside Vercel serverless functions.
