# AstroClear AI

**Cosmothon Problem Statement 03:** AI model for astrophotography post-processing and calibration.

## Project Isolation & Data Protection
- This repository is an independent project (`AstroClearAI/`) with its own Git history, Python environment, and frontend workspace.
- Original competition datasets and external repositories are treated as strictly **read-only** and are excluded from version control via `.gitignore`.

## Structure (Baseline — Level 1)
- `backend/` — FastAPI service, scientific FITS calibration/restoration modules, security controls, and tests (Python 3.12 via `uv`).
- `frontend/` — Next.js + TypeScript + Tailwind CSS + shadcn/ui application (to be initialized in Level 7).
- `docs/` — Architecture, security, and dataset documentation.

## Quick Verification (Backend)
```bash
cd backend
uv run pytest
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```
