# AstroClear AI — Frontend Setup & Vercel Deployment Guide

## Architecture Summary

`AstroClearAI/frontend/` is a Next.js App Router + TypeScript + Tailwind CSS + shadcn/ui application designed for Vercel deployment while keeping heavy astronomical FITS calibration, background modeling, trail inpainting, and optional Tiny U-Net denoising on a separately hosted Python FastAPI backend (`AstroClearAI/backend/`).

### Key Routes

- `/` — Landing Page featuring the Big Ear archival hero plate (`public/images/hero-big-ear.jpg`), pipeline capabilities overview, 6-stage reproducible workflow, and scientific integrity guarantees.
- `/workspace` — Main astrophotography studio (`Overview`, `New Processing`, `My Images`, `Processing History`, `Settings`) with drag-and-drop `.fits` / `.fit` / `.fts` upload, role association (`Light`, `Bias`, `Dark`, `Flat`), interactive before/after comparison slider + zoom, optional denoising selector (`Off`, `Classical Bilateral`, `Tiny U-Net AI` gated by live `/api/v1/capabilities`), asynchronous job status polling, and authenticated artifact downloads.
- `/assistant` — Contextual workflow guide integrating `src/components/ui/ink-garden.tsx` (`AsciiArt`) as a reduced-motion-aware translucent background. Labeled explicitly as a client-side guide with no external LLM connection.

## Local Development

```bash
cd AstroClearAI/frontend
cp .env.example .env.local
# Ensure NEXT_PUBLIC_API_BASE_URL points to your running FastAPI server (default http://127.0.0.1:8000)
npm install
npm run dev
```

Open `http://127.0.0.1:3000`.

### Quality Checks

```bash
npx tsc --noEmit
npm run lint
npm run build
```

## Vercel Deployment Instructions

1. Import the `AstroClearAI` repository in Vercel and set **Root Directory** to `frontend`.
2. Framework preset: **Next.js** (automatically reads `frontend/vercel.json` security headers and `package.json` scripts).
3. Configure Environment Variables in Vercel:
   - `NEXT_PUBLIC_API_BASE_URL` = HTTPS origin of the separately hosted FastAPI backend (e.g., `https://api.your-astroclear-backend.example`).
4. Ensure the backend `ASTROCLEAR_CORS_ORIGINS` allows the Vercel production and preview origins.
5. Deploy (`vercel` or Git push). Do **not** route multi-megabyte FITS processing into Vercel serverless functions; browser uploads and polling communicate directly with the FastAPI backend via `NEXT_PUBLIC_API_BASE_URL`.
