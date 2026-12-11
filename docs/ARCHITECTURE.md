# AstroClear AI — System Architecture

AstroClear AI separates its web interface from scientific FITS computation across a two-tier deployment boundary:

1. **Frontend (`AstroClearAI/frontend/`):** Next.js 16 App Router (React 19, TypeScript, Tailwind CSS v4, shadcn/ui) deployed on **Vercel**.
2. **Backend (`AstroClearAI/backend/`):** Python 3.12 + FastAPI + Astropy + ccdproc + NumPy/SciPy/OpenCV + PyTorch CPU inference deployed independently as a single-worker Docker container (`--workers 1`).

Heavy FITS uploads (up to `64 MB`, `6144 × 6144`) stream directly from the browser to the FastAPI backend rather than routing through Vercel Serverless Functions (which have a `4.5 MB` default request body limit).

---

## 1. End-to-End Architecture Diagram

```mermaid
flowchart TD
    User["Astronomer / Judge Browser"] -->|"HTTPS Pages & Assets"| Vercel["Vercel Frontend (Next.js App Router)"]
    User -->|"Multipart FITS Upload + X-AstroClear-Token"| API["FastAPI Backend (Uvicorn --workers 1)"]
    API --> Sec["Security Layer: RateLimitMiddleware + SecurityHeadersMiddleware + CORSMiddleware"]
    Sec --> Val["Streaming Validation: Extension, 64 MB Cap, SIMPLE=, Header-First HDU/NAXIS"]
    Val --> Store["Isolated Temp Storage: ASTROCLEAR_TEMP_DIR/uploads & jobs (0o600)"]
    API -->|"asyncio.Semaphore(2) + asyncio.to_thread"| Pipe["Scientific Pipeline (Level 3 -> 4 -> 5)"]
    Pipe --> Cal["Level 3: CalibrationEngine (Bias/Dark/Flat Compatibility & Hot Pixels)"]
    Cal --> Bg["Level 4: Star/Nebula-Masked IRLS Background Fitting (poly2/poly3/RBF)"]
    Bg --> Trail["Level 4: Collinear Trail Detection + Bayer Harmonic Inpainting"]
    Trail --> Den["Level 5 Optional Denoiser (off default | classical_bilateral | tiny_unet_n2n)"]
    Den --> Metrics["Shared Fixed-Aperture Photometry & Audit Provenance (metrics.py)"]
    Metrics --> Artifacts["Allowlisted Outputs: FITS, Masks, Previews, audit.json"]
    API -->|"Poll /status, Fetch /compare, Stream /download"| User
```

---

## 2. Frontend Architecture (`AstroClearAI/frontend/`)

| Layer | Responsibility | Key Files |
|---|---|---|
| **Landing & Navigation** | Presents actual scientific capabilities, workflow, integrity commitments, and supplied astronomy hero visual (`media_1796927167370_63ff2cb5.jpg`). | [`src/app/page.tsx`](../frontend/src/app/page.tsx), [`src/components/landing/`](../frontend/src/components/landing/) |
| **Main Workspace** | Upload Light + optional Bias/Dark/Flat masters, metadata display, processing controls, live job progress/cancellation, before/after comparison slider, and authenticated downloads. | [`src/app/workspace/page.tsx`](../frontend/src/app/workspace/page.tsx), [`src/components/workspace/`](../frontend/src/components/workspace/) |
| **Contextual Assistant** | Client-side astrophotography guide explaining FITS headers, calibration, trails, and denoising choices over the Ink Garden `<AsciiArt />` visual (not an external LLM chatbot). | [`src/app/assistant/page.tsx`](../frontend/src/app/assistant/page.tsx), [`src/components/assistant/AssistantWorkspace.tsx`](../frontend/src/components/assistant/AssistantWorkspace.tsx), [`src/components/ui/ink-garden.tsx`](../frontend/src/components/ui/ink-garden.tsx) |
| **API Client & Session State** | Keeps `ownerToken` and per-job `jobToken` strictly in React memory (never persisted to `localStorage`, URLs, or DOM); checks `NEXT_PUBLIC_API_BASE_URL` cleanly in production. | [`src/lib/api.ts`](../frontend/src/lib/api.ts), [`src/hooks/useAstroClearSession.ts`](../frontend/src/hooks/useAstroClearSession.ts), [`src/lib/types.ts`](../frontend/src/lib/types.ts) |

---

## 3. Backend Architecture & Async Job Lifecycle (`AstroClearAI/backend/`)

### A. API Surface (`/api/v1`)
- `GET /health`: Service readiness probe (exempt from rate limiting).
- `GET /api/v1/capabilities`: Reports denoising mode readiness (`off`, `classical_bilateral`, `tiny_unet_n2n`), verified/unsupported image formats, and active upload/resource limits.
- `POST /api/v1/upload` & `POST /api/v1/upload/batch`: Stream FITS (`.fits`/`.fit`/`.fts`) and verified photographic formats (`.tif`/`.tiff`, `.jpg`/`.jpeg`, `.png`) in 1 MiB chunks (`max_upload_mb=64`, `max_combined_upload_mb=64`, `max_files_per_job=2`), check magic bytes and header dimensions/RAM budget before pixel allocation, store `0o600` files under `tmp_jobs/uploads/<upload_id>/input<ext>`, and return `upload_id` + `owner_token`.
- `POST /api/v1/validate` & `POST /api/v1/validate/{upload_id}`: Runs structural, decompression-bomb, and RAM budget preflight validation.
- `GET /api/v1/metadata/{upload_id}`: Reads FITS telemetry headers OR photographic EXIF/ICC/bit-depth metadata and non-mutating sky/star statistics.
- `POST /api/v1/calibrate` & `POST /api/v1/process`: Enforce per-user concurrency (`1` active job) and daily UTC quota (`5` accepted jobs/day), route Pipeline A vs. Pipeline B strictly (`calibrate` rejects photographic captures), and return `202 Accepted` + `job_id` + `job_token`.
- `GET /api/v1/status/{job_id}`: Reports `queued | running | completed | failed | cancelled`, `progress` (`0–100`), `stage`, `available_artifacts`, and sanitized `error`.
- `GET /api/v1/compare/{job_id}`: Returns structured `PreservationMetrics` (including shared fixed-aperture flux ratios), `pipeline_kind`, `calibration_status` (`FULLY_CALIBRATED` / `PARTIALLY_CALIBRATED` / `UNCALIBRATED` / `NOT_APPLICABLE`), `reconstructed_regions`, `scientific_limitations`, and `audit_report`.
- `GET /api/v1/download/{job_id}/{artifact_name}`: Streams allowlisted outputs (`restored.fits`, `restored.png`, `restored.tiff`, `calibrated.fits`, `background_model.fits`, `trail_mask.fits`, `audit.json`, `before_preview.png`, `after_preview.png`, `trail_overlay.png`).
- `DELETE /api/v1/jobs/{job_id}`: Signals cancellation, waits for active worker thread completion (`worker_done`), and purges temporary files.

### B. Dual Processing Pipelines & Ingestion Interface (`app/ingestion/`)
- **`NormalizedImage` & `PreflightResult` Contract:** Standardizes ingested FITS and photographic buffers cleanly for future Level 13 (Automatic Image Classification) and Level 15 (Adaptive Processing Engine) modules.
- **Pipeline A (`scientific_fits`):** Unchanged Level 3 `CalibrationEngine` + Level 4 background/trail/harmonic restoration + optional Level 5 denoiser (`off` default), keeping negative signed linear pixels intact without resolution downscaling.
- **Pipeline B (`photographic`):** Safe Pillow/tifffile decode (preserving 16-bit PNG/TIFF dynamic range), EXIF orientation transposition, embedded ICC sRGB alignment where applicable, background/trail restoration, and natural sRGB/16-bit PNG/TIFF outputs—**never** invoking FITS calibration or RGGB Bayer Tiny U-Net inference.

---

## 4. Storage, Concurrency, and State Constraints

- **In-Memory Registries (`JobManager`):** `_uploads`, `_jobs`, `_daily_job_counts`, plus `RateLimitMiddleware._hits` live inside Python process memory, synchronized by `threading.Lock` and `asyncio.Semaphore(max_concurrent_jobs)`.
- **Level 12 Resource & Quota Guards:** Default `max_files_per_job=2`, `max_upload_mb=64`, `max_combined_upload_mb=64`, `max_active_jobs_per_user=1`, `max_daily_jobs_per_user=5`, `max_image_pixels=38_000_000`, and `max_processing_memory_mb=1536` protect single-worker deployments from abuse or silent OOM bombs. Note that Render Free (`512 MB` RAM, `0.1` CPU) cannot safely guarantee full-resolution FITS/ML execution without stricter RAM budgets or `>= 2–4 GiB` RAM containers.
- **Single-Worker Requirement:** Production deployments **must** run `uvicorn --workers 1` with a single instance; multiple processes or multiple autoscaled replicas do not share `_uploads`/`_jobs` or rate-limit counters.
- **Temporary Isolation & TTL Cleanup:** Uploads and job folders are stored under `ASTROCLEAR_TEMP_DIR` (`0o600` files, path-traversal guarded via `ensure_within_base`) and removed after `ASTROCLEAR_JOB_TTL_SECONDS` (`3600s`) or explicit `DELETE`.
- **Minimal Evolution Path (Out of MVP Scope):** Scaling beyond 1 instance later would require shared object storage (e.g., S3-compatible bucket) for FITS/outputs and a shared key-value/DB store (e.g., Redis/PostgreSQL) for job metadata, rate limits, and worker queues.
