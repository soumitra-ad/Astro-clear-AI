# AstroClear AI — Final Project Architecture (Level 21)

AstroClear AI separates interactive Next.js visualization from memory-bounded astronomical processing across a two-tier architecture designed for independent Vercel + single-worker Python hosting.

## 1. Implemented Scope vs. Deferred Scope

- **Completed & Integrated (Levels 0–16, 18, 21):**
  - **Dataset Audit & Target-Disjoint Splits (Levels 1–2, 5):** Read-only `24.476 GB` FITS audit, strict target-disjoint train/val/test separation, held-out `M33` test isolation.
  - **Scientific FITS Pipeline A (Levels 3–5, 10–10.5):** `CalibrationEngine` (pedestal/dark/flat compatibility & hot-pixel repair), star/nebula-masked IRLS background flattening (`poly2`/`poly3`/`rbf`), collinear trail detection + Bayer harmonic inpainting, optional denoising (`off` default | `classical_bilateral` | SHA-256-verified CPU `tiny_unet_n2n`), and fixed-aperture `PreservationMetrics`.
  - **FastAPI Security & Async Jobs (Levels 6, 9, 11):** Single-worker async `JobManager`, 64 MB chunked streaming validation, `0o600` temp isolation, SHA-256 `owner_token`/`job_token` HMAC authentication, security headers, CORS allowlist, TTL cleanup.
  - **Universal Ingestion & Intelligence (Levels 12–16, 18):**
    - `backend/app/ingestion/`: Format-safe FITS + TIFF/JPEG/PNG decoding (16-bit depth, EXIF orientation, ICC alignment, RAM bomb guards, free-tier quotas).
    - `backend/app/classification/`: 7-category deterministic rule classifier + manual override envelope.
    - `backend/app/quality/`: Dual-path Level 14 quality diagnostics (`scientific_fits` vs `photographic`) with `NOT_AVAILABLE` honesty and transparent heuristic scoring.
    - `backend/app/adaptive/`: Level 15 format-precedent routing engine & explicit user confirmation gates (`409 Conflict` when unconfirmed or conflicting).
    - `backend/app/photographic/`: Level 16 conservative enhancement engine (`conservative` default, `balanced`, `custom`) with alpha/16-bit preservation and round-trip decode validation.
    - `evaluation/run_level18_validation.py`: Ground-truth synthetic vs real-FITS proxy benchmarks.
  - **Frontend Workspace (Levels 7–8, 12–16):** Next.js 16 App Router (`/`, `/workspace`, `/assistant`) with Tailwind v4, comparison slider, Ink Garden visual background, quality/classification/adaptive panels, and photographic controls.
- **Formally Deferred Future Enhancements (Not Implemented Here):**
  - **Level 17:** Batch multi-frame stacking / advanced registration expansion.
  - **Level 19:** Dedicated mobile-first layout redesign sprint (excluded by competition scope change).
  - **Level 20:** Extended multi-tenant cloud persistence & queued external worker tier.

---

## 2. End-to-End Request Flow

```mermaid
flowchart TD
    UI["Next.js Workspace (/, /workspace, /assistant)"] -->|"Upload + X-AstroClear-Token"| API["FastAPI (/api/v1, --workers 1)"]
    API --> Preflight["Level 12 Preflight (Magic Bytes, Max 64 MB, RAM Budget)"]
    Preflight --> Classify["Level 13 Classifier + Manual Override"]
    Classify --> Quality["Level 14 Quality Analyzer (FITS vs Photographic)"]
    Quality --> Adaptive["Level 15 Adaptive Router (Format Precedence + Confirmation)"]
    Adaptive -->|"Pipeline A: Linear FITS"| Sci["Levels 3-5 FITS Calibration -> Background -> Trails -> Off Default"]
    Adaptive -->|"Pipeline B: JPEG/PNG/TIFF"| Photo["Level 16 Photographic Engine (Conservative Default, Alpha/16-bit Safe)"]
    Sci --> Artifacts["Authenticated Outputs & audit.json (/compare, /download)"]
    Photo --> Artifacts
```
