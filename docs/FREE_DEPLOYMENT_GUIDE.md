# AstroClear AI — Free Vercel + Render Deployment Guide

## 1. Hosting Architecture (Strictly Free Tier)

- **Frontend:** Vercel Hobby (`AstroClearAI/frontend`, Next.js App Router)
- **Backend:** Render Free Python Web Service (`AstroClearAI/backend` via `AstroClearAI/render.yaml` & `backend/Dockerfile`)
- **Paid Services Used:** None (no Render persistent disk, no external databases, no paid AI APIs)

## 2. Deployment Profile Separation (`full` vs `free`)

| Capability | Local Default (`ASTROCLEAR_DEPLOYMENT_PROFILE=full`) | Hosted Render Free (`ASTROCLEAR_DEPLOYMENT_PROFILE=free`) |
| --- | --- | --- |
| Upload size cap | `64 MB` | `5 MB` |
| Image dimensions cap | `6144 × 6144` (`38M` px) | `1024 × 1024` (`1,048,576` px) |
| Processing memory budget | `1536 MB` | `256 MB` |
| Active / concurrent jobs | `1` per user / `2` global | `1` per user / `1` global |
| Uvicorn workers | `1` | `1` |
| Job TTL | `3600s` | `1800s` (plus immediate purge on cancel/fail/sleep) |
| FITS header, metadata, classify & quality | Enabled | Enabled |
| Full FITS calibration & restoration | Enabled | Disabled (`422` explanation; run locally in `full` mode) |
| Tiny U-Net PyTorch AI denoiser | Enabled (with verified SHA-256 checkpoint) | Disabled (`torch` not imported) |
| Photographic enhancement (JPEG/PNG/TIFF) | Enabled | Enabled (up to `1024 × 1024`) |

### Measured RSS Benchmarks (`ASTROCLEAR_DEPLOYMENT_PROFILE=free`)

Measured locally in Python 3.12 with `resource.getrusage(RUSAGE_SELF).ru_maxrss`:
- **FastAPI Startup (`app.main`):** `162.19 MB` (`torch_loaded=False`, `ccdproc_loaded=False`)
- **Full `1024×1024` RGB PNG flow** (upload → quality → adaptive → balanced photographic enhancement → download): **`356.95 MB` peak RSS**
- **Full `1024×1024` RGB TIFF flow with trail detection & removal:** **`422.53 MB` peak RSS**

Both remain within the `512 MB` Render Free container RAM ceiling. Temporary job files are stored in `/app/tmp_jobs` on ephemeral disk and purged on completion/failure/restart.

## 3. Deploy Backend First on Render Free

1. Push the `AstroClearAI` repository to GitHub/GitLab.
2. In Render Dashboard, select **New → Blueprint** and choose the repository containing `render.yaml` (or **New → Web Service** with Docker context `./backend` and Dockerfile `./backend/Dockerfile`, Instance Type **Free**).
3. Confirm Render sets:
   - `ASTROCLEAR_DEPLOYMENT_PROFILE=free`
   - `ASTROCLEAR_ENV=production`
   - `ASTROCLEAR_TEMP_DIR=/app/tmp_jobs`
   - Health Check Path: `/health`
4. Initially leave `ASTROCLEAR_CORS_ORIGINS` as your target Vercel origin (e.g. `https://astroclear-ai.vercel.app`), then update it once Vercel finishes deploying if the Vercel domain differs.
5. Verify `/health` returns `{"status":"ok","service":"AstroClear AI",...}` and `/api/v1/capabilities` shows `"deployment_profile":"free"`.

> **Cold-Start Behavior:** Render Free spins down after **15 minutes** of inactivity; the first request after sleep takes ~30–60 seconds while the container wakes. Ephemeral `/app/tmp_jobs` files are lost on sleep or restart.

## 4. Deploy Frontend on Vercel Hobby

1. Create/connect Vercel project (`astroclear-ai`) on the **Hobby** plan with Root Directory `frontend` (Next.js auto-detected).
2. Set production environment variable:
   - `NEXT_PUBLIC_API_BASE_URL=https://<your-render-service>.onrender.com` (no trailing slash).
3. Trigger production deployment (`vercel --prod` or push to `main`).
4. Ensure Render's `ASTROCLEAR_CORS_ORIGINS` matches the exact Vercel production `https://...vercel.app` origin (comma-separated if using custom/preview URLs, no `*`, no trailing slash).

## 5. Keeping Full Local Scientific Power

To run full scientific FITS calibration, 6144px mosaics, and PyTorch Tiny U-Net locally:

```bash
cd backend
ASTROCLEAR_DEPLOYMENT_PROFILE=full .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
