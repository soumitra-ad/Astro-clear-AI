# AstroClear AI — Security Audit, Dependency Verification & Data Retention Report

## 1. Documented Defense-in-Depth Controls

> **Scope Statement:** No software system is "hacker-proof." This document records the specific security controls implemented, verified, and tested in AstroClear AI across Level 6 and Level 9.

### A. File Upload & FITS Validation (`backend/app/security/validation.py`)
- **Extension Allowlist & Path Traversal Rejection:** Accepts only `.fits`, `.fit`, `.fts`. Rejects null bytes (`\x00`, `%00`), control characters, slashes, backslashes, and `..` segments before streaming. Storage locations use server-generated `uuid4().hex` directories verified via `ensure_within_base()`.
- **Streaming Byte Limit & Signature Check:** Streams uploads in 1 MiB chunks (`max_upload_mb = 64`), inspects `SIMPLE  =` FITS primary signature on the first chunk, requires minimum 2880-byte FITS header block, and assigns `0o600` non-executable permissions outside public web roots.
- **Header-First Decompression / Allocation Bomb Protection (Level 9):** `validate_fits_structure` inspects HDU count (`MAX_FITS_HDUS = 16`) and primary header dimensions (`NAXIS`, `NAXIS1`, `NAXIS2`, `NAXIS3`) **before** accessing `hdul[0].data`, preventing crafted tiny headers with massive pixel dimensions from allocating multi-gigabyte pixel arrays. Rejects empty multi-extension compressed primary HDUs, non-2D/3D arrays, and non-finite (`NaN`/`Inf`) buffers.
- **Error Path Sanitization (Level 9):** `sanitize_error_text()` masks internal host filesystem paths in HTTP 400/422 validation errors and asynchronous `job.error` messages.

### B. API Security & Session Isolation (`backend/app/security/{auth,middleware}.py`, `main.py`)
- **Per-Session & Per-Job Ownership Isolation:** Uploads generate/bind a high-entropy `owner_token`, and each async job issues a separate `job_token`; stored token hashes use SHA-256 and constant-time comparison (`hmac.compare_digest`). Tokens are accepted only via headers (`X-AstroClear-Token` or `Authorization: Bearer`), never stored in URL query strings, `localStorage`, or visible UI.
- **Allowlisted Artifacts:** `/api/v1/download/{job_id}/{artifact_name}` strictly restricts downloads to `ALLOWLISTED_ARTIFACTS` inside `job.output_dir` with attachment headers.
- **Security Headers & CORS:** `SecurityHeadersMiddleware` applies `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`, and `Content-Security-Policy: default-src 'none'` on API JSON/file endpoints (`frontend/vercel.json` sets browser headers for Next.js routes). `CORSMiddleware` restricts origins to `ASTROCLEAR_CORS_ORIGINS`.
- **Production Swagger Lockout & Rate Limiting:** `/docs` is automatically disabled (`docs_url=None`) when `ASTROCLEAR_ENV != "development"`, and `RateLimitMiddleware` enforces sliding-window per-IP request limits (excluding `/health` and `/api/v1/capabilities`).

### C. Safe Deserialization & Bounded Processing (`backend/app/ml/infer.py`, `job_manager.py`)
- **Zero `pickle` / `yaml.load` / `subprocess` / `eval`:** Static scans confirmed none of these primitives exist across `backend/app/` or `frontend/src/`.
- **Weights-Only PyTorch Loading:** Model inference uses `torch.load(ckpt_path, map_location=device, weights_only=True)` plus explicit `.json` sidecar schema validation (`arch == "tiny_unet"`, `splits_train_only == True`).
- **Job Isolation & Resource Bounds:** `JobManager` isolates `uploads/` and `jobs/<job_id>/{work,outputs}`, limits concurrency via `ASTROCLEAR_MAX_CONCURRENT_JOBS` (`2`), enforces `ASTROCLEAR_JOB_TIMEOUT_SECONDS` (`120s`), and synchronizes worker-thread completion before cleaning cancelled job directories.

## 2. Dependency & Secret Verification

- **Frontend (`npm audit`):** Verified **0 known vulnerabilities** across 610 npm dependencies (`package-lock.json` committed).
- **Backend (`uvx pip-audit`):** Initial audit identified 78 CVEs across `pillow==11.3.0` (including `CVE-2026-40192` FITS decompression bomb) and `pytest==8.4.2` (`CVE-2025-71176`). Upgraded `backend/pyproject.toml` and `backend/uv.lock` to **`pillow==13.0.0`** and **`pytest==9.2.0`**, after which `uvx pip-audit` reported **`No known vulnerabilities found`** across all 89 resolved packages.
- **Secret Hygiene:** Verified only `.env.example` templates are tracked in Git; no real `.env`, API keys, or secrets exist in tracked files or frontend source.

## 3. Privacy & Data Retention Policy

- **Local-First & Zero External AI Transfer:** Raw competition FITS files (`24.476 GB` dataset) and uploaded frames remain strictly local to the server; Ink Garden contextual assistance runs client-side with zero external LLM transfer.
- **Automatic TTL Purge:** Uploaded frames and completed/failed job artifacts in `ASTROCLEAR_TEMP_DIR` expire automatically after `ASTROCLEAR_JOB_TTL_SECONDS` (`3600s` default) via `JobManager.cleanup_expired()`, and `DELETE /api/v1/jobs/{job_id}` immediately cancels running tasks and removes job directories.

## 4. Known Remaining Limitations

- Rate limiting and job/upload registries are stored in-memory for single-process deployment; multi-worker horizontal backend scaling requires Redis-backed rate limiting and shared object/job state.
- `RateLimitMiddleware` reads `request.client.host`; deployments behind reverse proxies must configure trusted forwarded IP handling carefully.
- Per-file CPU/RAM cgroup limits depend on the Python host container configuration (`max_upload_mb`, `max_image_width/height`, and `job_timeout_seconds` enforce application-level bounds).
