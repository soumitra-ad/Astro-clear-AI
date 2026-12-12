# AstroClear AI — Final Competition Demo Guide

This guide walks judges cleanly through both verified end-to-end processing journeys locally (no cloud deployment or external APIs required).

---

## 1. Local Startup Commands

### Terminal 1 — FastAPI Backend (`--workers 1`)
```bash
cd AstroClearAI/backend
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```
Verify readiness: `curl http://127.0.0.1:8000/health` (`{"status": "ok"}`).

### Terminal 2 — Next.js Frontend
```bash
cd AstroClearAI/frontend
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000 npm run dev
```
Open: `http://127.0.0.1:3000` (Landing page -> **Launch Workspace** -> `/workspace`).

---

## 2. Demo Journey A — Scientific FITS Frame
1. Upload a scientific `.fits` / `.fit` / `.fts` Light exposure (and optional Bias/Dark/Flat master).
2. Inspect extracted FITS metadata (`BAYERPAT`, `EXPTIME`, dimensions, negative-pixel telemetry).
3. Review Level 13 Classification (`FITS_TELESCOPE` or `DEEP_SKY`) and test optional manual override (preserving original auto classification).
4. Review Level 14 **Pre-Enhancement Quality Report** (`Path A: Scientific FITS`, MAD noise, gradient SNR, isolated FWHM/elongation, trails, heuristic disclaimer).
5. Review Level 15 **Adaptive Processing Plan** (`Pipeline A — Scientific FITS`, `denoise_mode="off"` preserved by default; confirm if prompted).
6. Click **Run Full Pipeline**, monitor live progress, inspect before/after comparison slider + preservation metrics, and save `restored.fits` + `audit.json`.

---

## 3. Demo Journey B — Photographic JPEG / PNG / TIFF Frame
1. Upload a night-sky `.jpg`, `.png` (including `RGBA` transparency), or 16-bit `.tiff`.
2. Observe Level 13–15 safety enforcement: FITS calibration & Tiny U-Net remain cleanly disabled/blocked (`Format Safety Precedence` prevents calibration even if manually classified as `FITS_TELESCOPE`).
3. Inspect Level 14 **Photographic Quality Report** and confirm Level 15 routing (`Pipeline B — Photographic`).
4. In **Photographic Enhancement Mode**, keep **Conservative** default (or try **Balanced** / **Custom** sliders) and click **Run Photographic Enhancement**.
5. Review Applied vs. Skipped operation audit (`Output: VALIDATED`), slide original vs. enhanced preview, and download `restored.jpg` / `restored.png` / `restored.tiff`.

---

## 4. Scope Note
Levels **17, 19, and 20** (advanced multi-frame batching, dedicated mobile-first UI redesign, and multi-tenant external worker queues) are intentionally deferred outside this submission sprint.
