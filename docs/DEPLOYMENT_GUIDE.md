# AstroClear AI — Deployment Guide

This guide covers separate deployment of the **Next.js frontend (Vercel)** and the **FastAPI scientific processing backend (Python container host)** without modifying scientific behavior or committing secrets/checkpoints.

---

## 1. Critical Deployment Architecture Rules

1. **Do NOT deploy the FastAPI backend inside Vercel Serverless Functions.**
   - Official Vercel Serverless Functions enforce a **4.5 MB** default request body limit (with an opt-in 20 MiB Node.js beta), whereas AstroClear AI accepts up to **64 MB** FITS frames (`3008×3008` ~17.3 MiB real dataset frames, up to `6144×6144`) alongside `astropy`, `opencv-python-headless`, and `torch` CPU processing (`~4.9s–8.1s` per 3008×3008 frame on Apple M5 CPU).
2. **Run the FastAPI backend with `--workers 1` on a single replica.**
   - `JobManager` keeps upload ownership (`_uploads`) and async job status/tokens (`_jobs`) in process memory, and `RateLimitMiddleware` keeps per-IP sliding windows in memory.
   - Running `--workers > 1` or horizontally scaling across multiple containers causes HTTP `404` errors on `/status`, `/compare`, and `/download` as requests hit different workers.
3. **Never bundle the 24.476 GB competition dataset or private `.env` files.**
   - `.gitignore` and `backend/.dockerignore` exclude raw FITS files, `.env` files, `tmp_jobs/`, and `.pt` checkpoints.

---

## 2. Hosting Compatibility Comparison (Python Backend)

Based on official provider documentation checked at release time (`Render`, `Railway`, `Fly.io`, `Google Cloud Run`):

| Platform | Container / Python 3.12 Support | Memory & CPU Limits | Timeout & Storage Behavior | Suitability for AstroClear MVP |
|---|---|---|---|---|
| **Render** ([docs](https://render.com/docs/docker), [pricing](https://render.com/pricing)) | Native Docker & Python support (`$PORT` injected). | Free tier (`512 MB` RAM, spins down after 15 min idle) is **insufficient** for PyTorch + 3008×3008 FITS processing. Paid plans scale from `512 MB` (`$7/mo`) upward (`2 GB+` recommended). Optional persistent disks available on paid tiers. | Always-on paid web service avoids idle spin-down killing in-memory jobs. Single instance matches `--workers 1`. | **Recommended for straightforward MVP deployment** when provisioned with `>= 2–4 GiB` RAM on a single paid instance (and optional persistent mount if `/tmp_jobs` must survive restarts). |
| **Railway** ([docs](https://docs.railway.com/reference/pricing)) | Native `Dockerfile` deployment (`$PORT` injected). | Free/trial (`0.5–1 GB` RAM, sleeps on idle) is **too small** for peak `tiny_unet_n2n` jobs. Hobby (`$5/mo` base + usage) supports up to `8 GB` RAM / `8 vCPU` per replica. | Persistent volumes supported; usage-billed RAM (`$10/GB/mo`) & vCPU (`$20/vCPU/mo`). Single replica (`numReplicas = 1`) works cleanly. | **Strong alternative** (`$5/mo` Hobby + ~2–4 GiB provisioned memory, 1 replica, optional volume at `/app/tmp_jobs`). |
| **Fly.io** ([docs](https://fly.io/docs/about/pricing/)) | Runs `backend/Dockerfile` as a single Fly Machine (`--workers 1`). | Shared 256 MB VMs are insufficient; requires `2 GB–4 GB` RAM (`~$6/GB/mo` extra RAM). Persistent Volumes (`$0.15/GB/mo`). | Supports single pinned Machine (`auto_stop_machines = false`) so in-memory jobs stay alive. | **Viable alternative** for operators comfortable with `flyctl` Machine & volume configuration. |
| **Google Cloud Run** ([docs](https://cloud.google.com/run/docs/configuring/memory-limits), [pricing](https://cloud.google.com/run/pricing)) | Runs `backend/Dockerfile` up to `32 GiB` RAM / `8 vCPU`. | Free allowance exists (360k GiB-s, 180k vCPU-s/mo), scale-to-zero by default. | **Caveat:** Ephemeral container filesystem & request-scoped CPU throttling unless `min-instances=1` + `no-cpu-throttling` are enabled; background `asyncio.to_thread` jobs die if an instance scales down or exceeds request timeout. | **Conditional:** Requires `max-instances=1`, `min-instances=1`, `no-cpu-throttling` (CPU always allocated), which increases always-on cost. |

> **Resource Sizing & Free-Tier Caution (Observed Benchmarks vs. Render Free):**
> - Official Render Free specs provide **`512 MB` RAM, `0.1 CPU`, 15-minute idle spin-down, and ~1 minute cold starts** ([Render Docs](https://render.com/docs/free)). Meanwhile, Level 10.5 evaluation measured **`480.01 MiB` peak traced Python heap** and **`~5.3 GiB` cumulative process RSS** during repeated `3008 × 3008` benchmarks on Apple M5.
> - **Level 12 adds initial application limits** (`max_files_per_job=2`, `max_upload_mb=64`, `max_combined_upload_mb=64`, `max_active_jobs_per_user=1`, `max_daily_jobs_per_user=5`, `max_processing_memory_mb=1536`), but these limits **do NOT guarantee Render Free compatibility** for large FITS or PyTorch jobs without risking container OOM kills. For reliable production operation, provision **at least `2 GiB` RAM (`4 GiB` strongly recommended)** and **`>= 2 GiB` writable temp disk**, or lower `ASTROCLEAR_MAX_PROCESSING_MEMORY_MB` strictly to match host RAM.

---

## 3. Part A — Deploying the Backend (`AstroClearAI/backend/`)

### 3.1 Build & Verify Container Locally (Pre-Deployment Check)
Using [`backend/Dockerfile`](../backend/Dockerfile) and [`backend/.dockerignore`](../backend/.dockerignore):

```bash
cd AstroClearAI/backend
docker build -t astroclear-backend:local .
docker run --rm -p 8000:8000 \
  -e ASTROCLEAR_ENV=production \
  -e ASTROCLEAR_CORS_ORIGINS=http://localhost:3000 \
  -e ASTROCLEAR_MAX_CONCURRENT_JOBS=1 \
  astroclear-backend:local
```

Startup command inside `Dockerfile` automatically honors provider `$PORT` and enforces single-worker execution:
```sh
exec /app/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers
```

### 3.2 Backend Environment Variables
Configure from [`backend/.env.example`](../backend/.env.example) (placeholders only — never commit real `.env` files):

| Variable | Recommended Production Value | Notes |
|---|---|---|
| `ASTROCLEAR_ENV` | `production` | Disables Swagger UI (`/docs`) and Redoc in production. |
| `ASTROCLEAR_HOST` | `0.0.0.0` | Bind container interface. |
| `ASTROCLEAR_PORT` | `8000` (or platform `$PORT`) | Container start command prefers `${PORT:-8000}`. |
| `ASTROCLEAR_TEMP_DIR` | `/app/tmp_jobs` | Mount a writable disk here if persistence across deploys is desired. Ephemeral disk wipes in-flight jobs and downloads upon restart! |
| `ASTROCLEAR_CORS_ORIGINS` | `https://<your-project>.vercel.app` | **Exact** frontend origin(s), comma-separated, no trailing `/`, never `*`. |
| `ASTROCLEAR_MAX_UPLOAD_MB` | `64` | Individual file size cap (MB). |
| `ASTROCLEAR_MAX_COMBINED_UPLOAD_MB` | `64` | Combined byte limit per job (MB). |
| `ASTROCLEAR_MAX_FILES_PER_JOB` | `2` | Maximum files accepted per batch/process job. |
| `ASTROCLEAR_MAX_ACTIVE_JOBS_PER_USER` | `1` | Active (`queued`/`running`) job limit per user. |
| `ASTROCLEAR_MAX_DAILY_JOBS_PER_USER` | `5` | Accepted jobs per user per UTC day. |
| `ASTROCLEAR_MAX_IMAGE_WIDTH` / `HEIGHT` | `6144` | Prevents header dimension bombs. |
| `ASTROCLEAR_MAX_IMAGE_PIXELS` | `38000000` | Pixel ceiling enforced before decoding. |
| `ASTROCLEAR_MAX_PROCESSING_MEMORY_MB` | `1536` | Estimated full-res working memory rejection ceiling (MB). |
| `ASTROCLEAR_UVICORN_WORKERS` | `1` | Single worker mandatory for in-memory job/quota state. |
| `ASTROCLEAR_MAX_CONCURRENT_JOBS` | `1` (2 GiB RAM) or `2` (4+ GiB RAM) | Bounds peak RAM usage. |
| `ASTROCLEAR_JOB_TIMEOUT_SECONDS` | `120` | Cancels runaway processing threads. |
| `ASTROCLEAR_JOB_TTL_SECONDS` | `3600` | Purges completed uploads/artifacts after 1 hour. |
| `ASTROCLEAR_RATE_LIMIT_PER_MINUTE` | `60` | Sliding window per client IP (`/health` and `/capabilities` exempt). |
| `ASTROCLEAR_CHECKPOINT_PATH` | `/app/checkpoints/tiny_unet_bayer_n2n.pt` | Optional. If omitted or unverified, `tiny_unet_n2n` reports unavailable cleanly. |
| `ASTROCLEAR_CHECKPOINT_SHA256` | `7bd421322f3984212720da431ec34b3ddc6ab53dc2a1cba78ef4725bd350288e` | Optional lowercase SHA-256 digest verified at capability check/load (`weights_only=True`). |

---

## 4. Part B — Optional Tiny U-Net Checkpoint Handling

Model weights (`*.pt`) are intentionally excluded from Git and Docker build context (`.gitignore`, `.dockerignore`).

1. **Without external checkpoint (Default Safe Fallback):**
   - `GET /api/v1/capabilities` returns `"tiny_unet_n2n": {"available": false, "reason": "Checkpoint not found ..."}`.
   - Frontend automatically disables the Tiny U-Net radio option and leaves `denoise_mode="off"` and `classical_bilateral` working cleanly without silently substituting models.
2. **With verified external checkpoint (Optional):**
   - Transfer both `tiny_unet_bayer_n2n.pt` and `tiny_unet_bayer_n2n.json` from a trusted release artifact bucket or persistent volume mount into `/app/checkpoints/` (never download arbitrary unverified URLs).
   - Verify integrity before booting Uvicorn using [`backend/scripts/verify_checkpoint.py`](../backend/scripts/verify_checkpoint.py):
     ```bash
     /app/.venv/bin/python scripts/verify_checkpoint.py \
       --checkpoint /app/checkpoints/tiny_unet_bayer_n2n.pt \
       --expected-sha256 7bd421322f3984212720da431ec34b3ddc6ab53dc2a1cba78ef4725bd350288e
     ```
   - Set `ASTROCLEAR_CHECKPOINT_SHA256` on the host so [`DenoiserService.check_checkpoint()`](../backend/app/services/denoiser_service.py) rejects tampered or mismatched weights alongside `arch == "tiny_unet"`, `splits_train_only == true`, and `torch.load(..., weights_only=True)`.

---

## 5. Part C — Deploying the Frontend (`AstroClearAI/frontend/` on Vercel)

1. Connect the repository in Vercel with **Root Directory** set to `AstroClearAI/frontend` (or `frontend/` if `AstroClearAI` is the repo root).
2. Vercel automatically detects Next.js (`frontend/vercel.json` sets security headers `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy`, `Permissions-Policy`).
3. Set the required Vercel Environment Variable (for Preview & Production):
   - `NEXT_PUBLIC_API_BASE_URL` = `https://<your-hosted-fastapi-domain>` (no trailing slash).
   - Do **not** set any private backend keys on Vercel; ownership tokens are generated dynamically per session on the backend.
   - If `NEXT_PUBLIC_API_BASE_URL` is omitted in a remote production build, [`src/lib/api.ts`](../frontend/src/lib/api.ts) refuses to silently call `127.0.0.1:8000` and instructs the operator to configure the backend URL.
4. Deploy the frontend, copy the resulting `https://<app>.vercel.app` origin, and add it to the backend's `ASTROCLEAR_CORS_ORIGINS`.

---

## 6. Post-Deployment Smoke-Test Checklist (Run After Approval)

Execute these checks immediately once both services are deployed:

1. **Frontend Load:** Open `https://<frontend-domain>/`, `/workspace`, and `/assistant` on desktop and mobile; verify hero image renders and zero console errors appear.
2. **Backend Health:** `curl -fsS https://<backend-domain>/health` returns `{"status":"ok","service":"AstroClear AI","version":"0.2.0"}` and `/docs` returns `404` (production lockout).
3. **Capabilities:** `curl -fsS https://<backend-domain>/api/v1/capabilities` confirms `off.available == true`, `classical_bilateral.available == true`, and expected `tiny_unet_n2n.available` state.
4. **CORS Preflight:** Confirm browser requests from `https://<frontend-domain>` receive `Access-Control-Allow-Origin: https://<frontend-domain>` and `PATCH`/`*` origins are rejected.
5. **Upload & Validation:** Upload a small synthetic or approved `.fits` Light frame via `/workspace`; verify `EXPTIME`, `NAXIS1/2`, and `BAYERPAT` metadata appear cleanly.
6. **Async Processing (`denoise_mode="off"`):** Submit job, verify `queued -> running -> completed` progress polling stops cleanly at `completed`.
7. **Compare & Download:** Verify Before/After slider renders PNG previews, `fixed_star_flux_ratio = 1.0000` appears, and downloading `restored.fits` + `audit.json` succeeds.
8. **Cleanup / Cancellation:** Delete or cancel a test job (`DELETE /api/v1/jobs/{job_id}`) and verify subsequent `/download/{job_id}/restored.fits` returns `404` (disk files purged; queued/running jobs transition to `cancelled`).
9. **Oversize Rejection:** Attempt uploading a >64 MB file or renamed `.txt` -> `.fits` and confirm HTTP rejection (`413` / `400`).

---

## 7. Rollback Procedure

- **Frontend (Vercel):** Promote the immediately preceding healthy deployment in the Vercel Dashboard **Deployments** tab (instant alias rollback).
- **Backend (Render / Railway / Fly / Cloud Run):** Redeploy the previous container image tag or Git commit, clear stale files inside `ASTROCLEAR_TEMP_DIR`, and temporarily remove `ASTROCLEAR_CHECKPOINT_PATH` / disable Tiny U-Net if an artifact mismatch occurs (safe fallback retains `off` and `classical_bilateral`).
