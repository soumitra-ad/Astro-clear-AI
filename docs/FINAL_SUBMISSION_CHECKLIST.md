# AstroClear AI — Final Submission Checklist

Status reflects verification within `AstroClearAI/` as of Level 11 preparation. Live cloud production deployment items remain unchecked pending explicit user approval.

---

## 1. Technical & Architectural Readiness
- [x] Separate Git repository initialized in `AstroClearAI/` with baseline and per-level history preserved (`e46f9a4` present in ancestry).
- [x] Python 3.12 backend pinned with `pyproject.toml` and `uv.lock`; dependencies audited (`uvx pip-audit`: 0 CVEs in Level 9).
- [x] Next.js 16 + TypeScript + Tailwind CSS v4 + shadcn/ui frontend builds cleanly with `package-lock.json` (`npm audit`: 0 CVEs in Level 9).
- [x] Heavy image processing isolated on FastAPI Python backend; Vercel serves UI/static assets only.
- [x] Universal ingestion verified for `.fits/.fit/.fts` (Pipeline A) and `.tif/.tiff`, `.jpg/.jpeg`, `.png` (Pipeline B) with explicit `415` rejection for unbundled `HEIC/HEIF` and `DNG`.
- [x] Free-tier limits (`2` files/job, `64 MB` single & combined, `1` active job/user, `5` daily jobs/user) and header-first RAM estimation guard active.
- [x] `backend/Dockerfile`, `backend/.dockerignore`, `backend/.env.example`, and `backend/scripts/verify_checkpoint.py` created and verified.
- [x] `frontend/vercel.json` security headers and `NEXT_PUBLIC_API_BASE_URL` production guard verified (never falls back to localhost on remote hosts).
- [x] Full backend test suite (`51 passed`) passes after Level 12 additions.
- [x] Frontend `tsc --noEmit`, `npm run lint` (`0` errors, `0` warnings), and `npm run build` pass after Level 12 additions.

## 2. Scientific Integrity & Evaluation Readiness
- [x] Scientific processing algorithms, trained weights, photometry logic, and Level 10/10.5 evaluation outputs preserved unmodified.
- [x] Calibration enforces bias/dark/flat compatibility and labels `FULLY_CALIBRATED`, `PARTIALLY_CALIBRATED`, and `UNCALIBRATED` honestly.
- [x] `denoise_mode="off"` confirmed as default across backend schemas, pipeline, frontend UI, `.env.example`, and docs.
- [x] Optional Tiny U-Net (`tiny_unet_n2n`) fails explicitly (`422`) when checkpoint is absent or unverified; never silently substitutes `classical_bilateral`.
- [x] Held-out `M33` test sequence excluded from model training and trail/threshold tuning.
- [x] `docs/SCIENTIFIC_LIMITATIONS.md` documents photometric attenuation, partial calibration, inpainting bounds, and proxy vs. ground-truth metrics truthfully.

## 3. Security & Privacy Readiness
- [x] Streaming 64 MB upload limit, `.fits`/`.fit`/`.fts`/`.tif`/`.tiff`/`.jpg`/`.jpeg`/`.png` allowlist, format magic-byte verification, decompression-bomb guard, and header-first RAM estimation active.
- [x] Path traversal blocked (`validate_resource_id`, `ensure_within_base`), files written `0o600` outside public directories.
- [x] Per-session `owner_token` and per-job `job_token` hashed with SHA-256 and verified via `hmac.compare_digest` from request headers only.
- [x] Safe PyTorch deserialization (`weights_only=True`) + `.json` provenance validation + optional `ASTROCLEAR_CHECKPOINT_SHA256` verification.
- [x] Error path sanitization, strict CORS allowlist (`allow_credentials=False`, explicit origins), security headers, and production `/docs` lockout enabled.
- [x] Original 24.476 GB competition dataset untouched, read-only, and excluded from Git and Docker images; no `.env` secrets or `.pt` binaries committed.

## 4. Documentation & Presentation Readiness
- [x] [`README.md`](../README.md) rewritten for complete end-to-end onboarding, commands, architecture, and limitations.
- [x] [`docs/ARCHITECTURE.md`](./ARCHITECTURE.md) created with Mermaid system diagram and single-worker constraints.
- [x] [`docs/DEPLOYMENT_GUIDE.md`](./DEPLOYMENT_GUIDE.md) created covering Vercel, Python container hosts, optional checkpoint mounting, smoke tests, and rollback.
- [x] [`docs/SCIENTIFIC_LIMITATIONS.md`](./SCIENTIFIC_LIMITATIONS.md) created using Level 10/10.5 data as source of truth.
- [x] [`docs/DEMO_GUIDE.md`](./DEMO_GUIDE.md) created with 10-step walkthrough and client-side assistant disclosure.

## 5. Pending User Approval (Live Production Execution)
- [ ] Approve target Python container host (Render Starter/Standard 2–4 GiB, Railway Hobby, Fly.io, or Cloud Run) and provisioning budget.
- [ ] Run live container backend deployment (`uvicorn ... --workers 1`) and verify `/health` and `/api/v1/capabilities`.
- [ ] Deploy `frontend/` to Vercel with `NEXT_PUBLIC_API_BASE_URL` pointing to the live HTTPS backend URL.
- [ ] Set `ASTROCLEAR_CORS_ORIGINS` on backend to the deployed Vercel URL and execute all 9 smoke tests in [`docs/DEPLOYMENT_GUIDE.md`](./DEPLOYMENT_GUIDE.md#6-post-deployment-smoke-test-checklist-run-after-approval).
