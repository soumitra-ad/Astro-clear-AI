# AstroClear AI

**Cosmothon Problem Statement 03:** *AI model for astrophotography post-processing and calibration.*

AstroClear AI is a full-stack scientific astrophotography processing platform built to calibrate raw FITS sub-exposures, extract sky background gradients without erasing diffuse nebulae, detect and harmonically mask satellite/aircraft trails, quantify star and extended-source photometric preservation, and provide strictly optional self-supervised Bayer denoising (`off` by default).

---

## Visual Overview

| Astronomy Workspace Hero | Level 10.5 Full Pipeline (`M31_0017`) |
|---|---|
| ![AstroClear AI Hero — Big Ear Radio Telescope](frontend/public/images/hero-big-ear.jpg) | ![M31_0017 Full Pipeline Benchmark](evaluation/results_level10_5/M31_0017_full_pipeline_grid.png) |

> Additional quantitative comparison plots live under [`evaluation/results_level10_5/`](evaluation/results_level10_5/M31_0017_photometry_scatter.png).

---

## Core Features

- **Universal Two-Pipeline Ingestion (`app/ingestion/`):**
  - **Pipeline A (Scientific Linear FITS):** Supports `.fits`, `.fit`, `.fts` via `Astropy 6.1.7`, preserving original FITS headers, `BAYERPAT` layouts, negative linear pixels, scientific calibration, trail removal, and optional denoising.
  - **Pipeline B (Photographic Captures):** Supports `.tif`/`.tiff` (including 16-bit RGB/grayscale lossless via `tifffile 2026.11.26` + `Pillow 13.0.0`), `.jpg`/`.jpeg`, and `.png` with EXIF orientation alignment, ICC color profile respect, and strict isolation from FITS `CalibrationEngine`. (`HEIC/HEIF` and `DNG` remain explicitly unsupported with `415` guidance because native `libheif` and `LibRaw` codecs are not bundled in Level 12.)
- **Free-Tier Resource Protection & Preflight RAM Guard:** Configurable limits (`2` files/job, `64 MB` single & combined upload cap, `1` active job/user, `5` accepted jobs/UTC day/user, single worker `--workers 1`, header-first geometry & pixel/RAM estimation before decoding full arrays, and automatic temp file cleanup).
- **Scientific FITS Calibration (`CalibrationEngine`):** Validates primary FITS HDUs (`BITPIX`, dimensions, finiteness), preserves raw `BAYERPAT` RGGB layouts and signed linear floats (`clip_negative=False`), detects bias pedestals inside `Master_Dark` to avoid double subtraction, rejects or flags incompatible calibration masters (`EXPTIME`, `CCD-TEMP`, `GAIN`, `OFFSET`, `INSTRUME`, hot-pixel overlap), normalizes `Master_Flat` after bias removal, and repairs isolated hot pixels with full provenance.
- **Star- & Nebula-Protected Background Extraction:** Builds a shared luminance exclusion mask over compact stars and extended emission on `G1` before fitting per-Bayer-channel iteratively-reweighted least squares sky models (`poly2`, `poly3`, or `rbf`), exporting `background_model.fits` separately.
- **Satellite & Aircraft Trail Detection + Bayer Repair:** Multi-scale ridge detection (`2×2`-binned SNR boosting), dense globular cluster spine extraction (`_extract_dense_cluster_spine`), collinear segment merging, and `90`-iteration Bayer-subplane Jacobi harmonic inpainting that leaves pixels outside `trail_mask.fits` bit-for-bit identical.
- **Optional Denoising (`denoise_mode="off"` Default):**
  - `off` (default): Leaves calibrated and trail-restored linear data unaltered (`1.0000` fixed-aperture star flux).
  - `classical_bilateral`: Fast per-Bayer bilateral filter (`1.2 * sigma_HF`) with zero model files required.
  - `tiny_unet_n2n`: Lightweight 266K-parameter Neighbor2Neighbor residual U-Net trained strictly on the 14 target-disjoint `TRAIN` targets (`512×512` tiled CPU inference loaded with `torch.load(..., weights_only=True)` + optional SHA-256 verification). Never substituted silently when unavailable.
- **Photometric Preservation Metrics (`measure_fixed_aperture_series`):** Evaluates identical pre-processing centroids with identical `r_ap=3.0` / `r_in=5.0` / `r_out=8.0` circular subgrid apertures across faint, medium, and bright magnitude quartiles.
- **Defense-in-Depth Web Workspace & Contextual Assistant:**
  - Interactive Next.js Workspace (`/workspace`) with Light/Bias/Dark/Flat session uploads, live progress polling, Before/After slider, Trail Overlay, Zoom/Fit controls, and authenticated downloads.
  - Contextual Assistant (`/assistant`) powered by client-side guide cards over the Ink Garden `<AsciiArt />` visual (strictly no user image transmission to external LLMs).

---

## Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | Next.js `16.5.1` (App Router), React `19.3.1`, TypeScript `^5`, Tailwind CSS `4.3.3`, shadcn/ui, Lucide React, Framer Motion |
| **Backend API** | FastAPI, Uvicorn (`--workers 1`), Pydantic v2 / pydantic-settings |
| **Scientific Processing** | Python `3.12`, Astropy, ccdproc, NumPy, SciPy, OpenCV (`opencv-python-headless`), scikit-image, Pillow `>=13.0.0`, `tifffile` |
| **Optional ML** | PyTorch CPU (`TinyUNetBayer`, `weights_only=True`) |
| **Package & Test Tooling** | `uv` (`pyproject.toml`, `uv.lock`), `pytest >=9.0.3`, `npm` (`package-lock.json`), ESLint, Docker |

---

## Repository Structure

```text
AstroClearAI/
├── backend/
│   ├── app/
│   │   ├── api/            # FastAPI routes, Pydantic schemas, auth dependencies
│   │   ├── ingestion/      # Level 12 universal format preflight, photographic loader & Pipeline B
│   │   ├── ml/             # TinyUNetBayer / NAFNet-lite definitions & safe inference
│   │   ├── processing/     # Level 3 calibration, Level 4 background/trails, metrics
│   │   ├── security/       # Token auth, streaming FITS/image guard, rate limit & headers
│   │   └── services/       # Async JobManager (with quotas) and DenoiserService
│   ├── scripts/            # Dataset verifier, N2N trainer, verify_checkpoint.py
│   ├── tests/              # Calibration, restoration, ML, security, E2E, deployment tests
│   ├── Dockerfile          # Single-worker production container (--workers 1)
│   ├── .dockerignore
│   ├── .env.example
│   ├── pyproject.toml
│   └── uv.lock
├── frontend/
│   ├── public/images/      # Supplied hero astronomy visual (hero-big-ear.jpg)
│   ├── src/
│   │   ├── app/            # /, /workspace, /assistant routes
│   │   ├── components/     # Landing, Workspace, Processing, Image Viewer, Assistant, ui/
│   │   ├── hooks/          # In-memory session & async job polling hook
│   │   └── lib/            # Typed API client & types
│   ├── .env.example
│   ├── next.config.ts
│   ├── package.json
│   └── vercel.json         # Security headers & iad1 Vercel config
├── evaluation/             # Level 10/10.5 benchmark runner, manifests & saved results
├── docs/                   # Architecture, Deployment, Security, Science & Evaluation reports
├── .env.example
└── .gitignore              # Excludes datasets, .fits/.pt binaries, tmp_jobs/, real .env
```

---

## Installation & Environment Configuration

### Prerequisites
- **Python 3.12** and [`uv`](https://docs.astral.sh/uv/)
- **Node.js >= 20** and `npm`

### 1. Environment Files
Copy templates for local development (never commit real `.env` files):

```bash
cd AstroClearAI
cp .env.example .env
cp frontend/.env.example frontend/.env.local
```

Key environment variables:
- `NEXT_PUBLIC_API_BASE_URL`: Set to `http://127.0.0.1:8000` locally, or your hosted HTTPS FastAPI backend URL on Vercel.
- `ASTROCLEAR_CORS_ORIGINS`: Comma-separated allowed frontend origins (e.g. `http://localhost:3000,http://127.0.0.1:3000`).
- `ASTROCLEAR_CHECKPOINT_PATH`: Optional path to `tiny_unet_bayer_n2n.pt` (kept outside Git).
- `ASTROCLEAR_CHECKPOINT_SHA256`: Optional 64-char SHA-256 hex digest verified prior to checkpoint load.

### 2. Backend Setup
```bash
cd AstroClearAI/backend
uv sync --python 3.12
```

### 3. Frontend Setup
```bash
cd AstroClearAI/frontend
npm ci
```

---

## Running Locally

Start the **FastAPI backend** in terminal 1:
```bash
cd AstroClearAI/backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1 --reload
```
API docs in development mode: `http://127.0.0.1:8000/docs` (automatically disabled when `ASTROCLEAR_ENV=production`).

Start the **Next.js frontend** in terminal 2:
```bash
cd AstroClearAI/frontend
npm run dev
```
Open `http://127.0.0.1:3000` (or `http://localhost:3000`).

---

## Testing & Verification

### Backend Tests (`pytest`)
```bash
cd AstroClearAI/backend
uv run pytest -v
```
Covers FITS calibration math, scalar bias fallbacks, Bayer separation, dense-cluster trail recovery, shared fixed-aperture photometry, Tiny U-Net verification, upload bomb/traversal security, end-to-end async workflow, and deployment defaults.

### Frontend Checks (`tsc`, `eslint`, `next build`)
```bash
cd AstroClearAI/frontend
npx tsc --noEmit
npm run lint
npm run build
```

---

## Deployment Architecture Overview

AstroClear AI must be deployed across **two separate hosts**:
1. **Vercel (`AstroClearAI/frontend/`):** Serves the Next.js App Router UI, static visuals, and client uploads directly to the backend (`NEXT_PUBLIC_API_BASE_URL`). Never runs Python FITS processing inside Vercel Serverless Functions (`4.5 MB` body limit).
2. **Python Container Host (`AstroClearAI/backend/`):** Runs `backend/Dockerfile` (`--workers 1 --proxy-headers`) on a single instance with at least `2–4 GiB` RAM (Render, Railway, Fly.io, or Cloud Run). A single worker is mandatory because job registries and rate limits are stored in-memory.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/DEPLOYMENT_GUIDE.md`](docs/DEPLOYMENT_GUIDE.md), [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md), and [`docs/FINAL_SUBMISSION_CHECKLIST.md`](docs/FINAL_SUBMISSION_CHECKLIST.md).

---

## Scientific Limitations Summary

- **Partial Calibration:** When supplied dark masters mismatch sensor temperature or hot-pixel signatures, `CalibrationEngine` falls back to validated bias subtraction and tags outputs as `PARTIALLY_CALIBRATED` (`dark_current_subtracted = False`).
- **Harmonic Trail Repair:** Diffusion interpolates masked trail stripes cleanly inside each Bayer plane rather than reconstructing occulted ground-truth stars; repaired regions are explicitly recorded in `trail_mask.fits` and `audit.json`.
- **Optional Denoisers Attenuate Signal:** Both `classical_bilateral` and `tiny_unet_n2n` measurably reduce sky high-frequency noise (`2.4×` and `1.5×`) at the cost of faint-star attenuation (`~4–13%`) and extended-nebula dimming (`~10–12%` on `Helix_0000`). Consequently, **`denoise_mode` remains `"off"` by default**.
- **Reference Metrics Policy:** `PSNR` and `SSIM` are reported strictly where valid references exist (`M33` clean sub-stack or synthetic injections) and are never fabricated on single real exposures.

See [`docs/SCIENTIFIC_LIMITATIONS.md`](docs/SCIENTIFIC_LIMITATIONS.md) for full quantitative evidence from Levels 3–10.5.

---

## Data Protection & Isolation

- The original `24.476 GB` competition dataset is treated as **strictly read-only**, never copied into `backend/` or `frontend/`, and excluded from Git and Docker images.
- `M33` registered frames remain strictly held out as an evaluation-only test reference and were never used in training or threshold tuning.
