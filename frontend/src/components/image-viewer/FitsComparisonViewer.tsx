"use client";

import { useState } from "react";
import {
  AlertTriangle,
  Eye,
  Maximize2,
  SlidersHorizontal,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import type { PreviewObjectUrls } from "@/hooks/useAstroClearSession";
import type {
  CalibrateMetrics,
  CompareResponse,
  PreservationMetrics,
  SessionImageRecord,
  WorkspaceJobRecord,
} from "@/lib/types";

type ViewerMode = "slider" | "side-by-side" | "before" | "after" | "trail";

interface FitsComparisonViewerProps {
  selectedImage: SessionImageRecord | null;
  activeJob: WorkspaceJobRecord | null;
  previewUrls: PreviewObjectUrls;
  previewLoading: boolean;
  backendOffline: boolean;
}

function isPreservationMetrics(
  metrics: CompareResponse["metrics"] | undefined,
): metrics is PreservationMetrics {
  return Boolean(
    metrics &&
      typeof metrics === "object" &&
      "star_count_before" in metrics &&
      "bg_noise_hf_before" in metrics,
  );
}

function isCalibrateMetrics(
  metrics: CompareResponse["metrics"] | undefined,
): metrics is CalibrateMetrics {
  return Boolean(
    metrics &&
      typeof metrics === "object" &&
      "pedestal_source" in metrics &&
      "hot_pixel_count" in metrics,
  );
}

export function FitsComparisonViewer({
  selectedImage,
  activeJob,
  previewUrls,
  previewLoading,
  backendOffline,
}: FitsComparisonViewerProps) {
  const [viewerMode, setViewerMode] = useState<ViewerMode>("slider");
  const [splitPct, setSplitPct] = useState<number>(50);
  const [zoom, setZoom] = useState<number>(1);

  const hasComparisonPreviews = Boolean(previewUrls.before && previewUrls.after);
  const compare = activeJob?.compare;
  const metrics = isPreservationMetrics(compare?.metrics)
    ? compare.metrics
    : null;
  const calMetrics =
    !metrics && isCalibrateMetrics(compare?.metrics) ? compare.metrics : null;

  return (
    <section
      aria-label="FITS image comparison viewer"
      className="flex flex-col gap-4 rounded-lg border border-border/80 bg-[#0c111c] p-4"
    >
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-border/70 pb-3">
        <div className="flex flex-wrap items-center gap-1.5" role="group" aria-label="Viewer mode">
          {(
            [
              { id: "slider", label: "Before / After Slider" },
              { id: "side-by-side", label: "Side-by-Side" },
              { id: "before", label: "Original" },
              { id: "after", label: "Restored" },
              ...(previewUrls.trailOverlay
                ? [{ id: "trail" as const, label: "Trail Mask Overlay" }]
                : []),
            ] as { id: ViewerMode; label: string }[]
          ).map((mode) => (
            <button
              key={mode.id}
              type="button"
              onClick={() => setViewerMode(mode.id)}
              className={cn(
                "rounded-md border px-2.5 py-1 text-xs font-medium transition-colors",
                viewerMode === mode.id
                  ? "border-sky-400/50 bg-sky-400/15 text-sky-200"
                  : "border-border bg-secondary/40 text-slate-300 hover:bg-secondary",
              )}
            >
              {mode.label}
            </button>
          ))}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.5, Number((z - 0.25).toFixed(2))))}
            aria-label="Zoom out"
            className="inline-flex size-7 items-center justify-center rounded border border-border bg-secondary/50 text-slate-200 hover:bg-secondary"
          >
            <ZoomOut className="size-3.5" aria-hidden="true" />
          </button>
          <span className="w-12 text-center font-mono text-xs text-slate-300">
            {Math.round(zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(4, Number((z + 0.25).toFixed(2))))}
            aria-label="Zoom in"
            className="inline-flex size-7 items-center justify-center rounded border border-border bg-secondary/50 text-slate-200 hover:bg-secondary"
          >
            <ZoomIn className="size-3.5" aria-hidden="true" />
          </button>
          <button
            type="button"
            onClick={() => setZoom(1)}
            aria-label="Fit to screen"
            className="inline-flex h-7 items-center gap-1 rounded border border-border bg-secondary/50 px-2 text-xs text-slate-200 hover:bg-secondary"
          >
            <Maximize2 className="size-3" aria-hidden="true" />
            Fit
          </button>
        </div>
      </div>

      {/* Viewport */}
      <div className="relative min-h-[340px] w-full overflow-auto rounded-lg border border-border/80 bg-[#05070c]">
        {previewLoading ? (
          <div className="flex h-[360px] flex-col items-center justify-center gap-2 text-sm text-slate-300">
            <Eye className="size-6 animate-pulse text-sky-300" aria-hidden="true" />
            <p>Loading stretched PNG previews via authenticated session token…</p>
          </div>
        ) : hasComparisonPreviews && viewerMode === "slider" ? (
          <div className="space-y-3 p-3">
            <div
              className="relative mx-auto overflow-hidden rounded border border-slate-800 bg-black"
              style={{ width: `${zoom * 100}%`, maxWidth: zoom === 1 ? "100%" : "none" }}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={previewUrls.before!}
                alt="Original pre-restoration FITS preview"
                className="block h-auto w-full select-none"
              />
              <div
                className="pointer-events-none absolute inset-0"
                style={{
                  clipPath: `inset(0 0 0 ${splitPct}%)`,
                }}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={previewUrls.after!}
                  alt="Restored post-processing FITS preview"
                  className="block h-full w-full object-cover select-none"
                />
              </div>
              <div
                aria-hidden="true"
                className="pointer-events-none absolute inset-y-0 w-0.5 bg-sky-400 shadow-[0_0_8px_rgba(56,189,248,0.85)]"
                style={{ left: `${splitPct}%` }}
              />
              <span className="pointer-events-none absolute top-2 left-2 rounded bg-black/75 px-2 py-0.5 font-mono text-[11px] text-slate-200">
                Original
              </span>
              <span className="pointer-events-none absolute top-2 right-2 rounded bg-sky-950/85 px-2 py-0.5 font-mono text-[11px] text-sky-200">
                Processed
              </span>
            </div>

            <div className="flex items-center gap-3 rounded-md border border-border/70 bg-[#090d16] px-3 py-2">
              <label
                htmlFor="before-after-split-range"
                className="inline-flex shrink-0 items-center gap-1.5 font-mono text-xs text-slate-300"
              >
                <SlidersHorizontal className="size-3.5 text-sky-300" aria-hidden="true" />
                Split {splitPct}%
              </label>
              <input
                id="before-after-split-range"
                type="range"
                min={0}
                max={100}
                value={splitPct}
                onChange={(e) => setSplitPct(Number(e.target.value))}
                aria-label="Before and after comparison split percentage"
                className="h-2 w-full cursor-ew-resize accent-sky-400"
              />
            </div>
          </div>
        ) : hasComparisonPreviews && viewerMode === "side-by-side" ? (
          <div className="grid gap-3 p-3 md:grid-cols-2">
            <figure className="space-y-1.5">
              <figcaption className="font-mono text-xs text-slate-400">
                Original Frame
              </figcaption>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={previewUrls.before!}
                alt="Original FITS observation"
                style={{ transform: `scale(${zoom})`, transformOrigin: "top left" }}
                className="w-full rounded border border-slate-800 bg-black"
              />
            </figure>
            <figure className="space-y-1.5">
              <figcaption className="font-mono text-xs text-sky-300">
                Processed Output
              </figcaption>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={previewUrls.after!}
                alt="Processed FITS output"
                style={{ transform: `scale(${zoom})`, transformOrigin: "top left" }}
                className="w-full rounded border border-slate-800 bg-black"
              />
            </figure>
          </div>
        ) : previewUrls.before && viewerMode === "before" ? (
          <div className="p-3">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={previewUrls.before}
              alt="Original FITS frame preview"
              style={{ width: `${zoom * 100}%`, maxWidth: zoom === 1 ? "100%" : "none" }}
              className="mx-auto rounded border border-slate-800 bg-black"
            />
          </div>
        ) : previewUrls.after && viewerMode === "after" ? (
          <div className="p-3">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={previewUrls.after}
              alt="Restored FITS frame preview"
              style={{ width: `${zoom * 100}%`, maxWidth: zoom === 1 ? "100%" : "none" }}
              className="mx-auto rounded border border-slate-800 bg-black"
            />
          </div>
        ) : previewUrls.trailOverlay && viewerMode === "trail" ? (
          <div className="p-3">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img
              src={previewUrls.trailOverlay}
              alt="Detected satellite trail overlay mask"
              style={{ width: `${zoom * 100}%`, maxWidth: zoom === 1 ? "100%" : "none" }}
              className="mx-auto rounded border border-slate-800 bg-black"
            />
          </div>
        ) : (
          <div className="flex h-[360px] flex-col items-center justify-center px-6 text-center">
            <p className="text-sm font-medium text-slate-200">
              {selectedImage
                ? `Selected frame "${selectedImage.display_filename}" ready for processing`
                : "No FITS preview loaded yet"}
            </p>
            <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
              {backendOffline
                ? "The Python FastAPI backend is not reachable at the configured URL. AstroClear AI never fabricates previews or scientific measurements while offline."
                : "Upload a Light FITS frame and run Calibration or Full Restoration to render authenticated linear-stretch comparisons and trail overlays."}
            </p>
          </div>
        )}
      </div>

      {/* Metadata & Metrics Strip */}
      <div className="grid gap-4 lg:grid-cols-2">
        <div className="rounded-md border border-border/70 bg-[#090d16] p-3">
          <div className="flex items-center justify-between pb-2">
            <h3 className="font-mono text-xs tracking-wider text-slate-300 uppercase">
              FITS Header &amp; Telemetry
            </h3>
            {selectedImage ? (
              <Badge variant="outline" className="border-slate-700 font-mono text-[10px]">
                BITPIX {selectedImage.header_summary.bitpix}
              </Badge>
            ) : null}
          </div>
          {selectedImage ? (
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Target</dt>
                <dd className="truncate font-mono text-slate-200">
                  {selectedImage.header_summary.object_hdr ?? "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Dimensions</dt>
                <dd className="font-mono text-slate-200">
                  {selectedImage.header_summary.width}×{selectedImage.header_summary.height}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Exposure</dt>
                <dd className="font-mono text-slate-200">
                  {selectedImage.header_summary.exptime_s !== null
                    ? `${selectedImage.header_summary.exptime_s} s`
                    : "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Sensor Temp</dt>
                <dd className="font-mono text-slate-200">
                  {selectedImage.header_summary.ccd_temp_c !== null
                    ? `${selectedImage.header_summary.ccd_temp_c} °C`
                    : "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Gain / Offset</dt>
                <dd className="font-mono text-slate-200">
                  {selectedImage.header_summary.gain ?? "—"} /{" "}
                  {selectedImage.header_summary.offset ?? "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Bayer</dt>
                <dd className="font-mono text-violet-300">
                  {selectedImage.header_summary.bayerpat ?? "Mono / Unspecified"}
                </dd>
              </div>
              {selectedImage.quick_metrics ? (
                <>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Est. Stars</dt>
                    <dd className="font-mono text-sky-300">
                      {selectedImage.quick_metrics.star_count_est ?? "—"}
                    </dd>
                  </div>
                  <div className="flex justify-between gap-2">
                    <dt className="text-slate-500">Raw HF Noise</dt>
                    <dd className="font-mono text-slate-200">
                      {selectedImage.quick_metrics.bg_noise_hf !== null
                        ? selectedImage.quick_metrics.bg_noise_hf.toFixed(6)
                        : "—"}
                    </dd>
                  </div>
                </>
              ) : null}
            </dl>
          ) : (
            <p className="text-xs text-slate-500">
              Select an uploaded FITS file to inspect header keys, Bayer pattern, and pixel bounds.
            </p>
          )}
        </div>

        <div className="rounded-md border border-border/70 bg-[#090d16] p-3">
          <div className="flex items-center justify-between pb-2">
            <h3 className="font-mono text-xs tracking-wider text-slate-300 uppercase">
              Preservation Metrics
            </h3>
            {compare ? (
              <Badge
                variant="outline"
                className="border-sky-400/35 font-mono text-[10px] text-sky-300"
              >
                {compare.calibration_status}
              </Badge>
            ) : null}
          </div>
          {metrics ? (
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Stars (Before → After)</dt>
                <dd className="font-mono text-slate-200">
                  {metrics.star_count_before} → {metrics.star_count_after}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Star Flux Ratio</dt>
                <dd className="font-mono text-emerald-300">
                  {metrics.median_star_flux_ratio.toFixed(4)}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">FWHM (px)</dt>
                <dd className="font-mono text-slate-200">
                  {metrics.fwhm_before_px.toFixed(2)} → {metrics.fwhm_after_px.toFixed(2)}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Gradient SNR</dt>
                <dd className="font-mono text-slate-200">
                  {metrics.gradient_snr_before.toFixed(2)} →{" "}
                  {metrics.gradient_snr_after.toFixed(2)}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">BG HF Noise</dt>
                <dd className="font-mono text-sky-300">
                  {metrics.bg_noise_hf_before.toFixed(5)} →{" "}
                  {metrics.bg_noise_hf_after.toFixed(5)}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Reconstructed Px</dt>
                <dd className="font-mono text-amber-300">
                  {metrics.reconstructed_pixel_count.toLocaleString()} (
                  {metrics.reconstructed_pct.toFixed(3)}%)
                </dd>
              </div>
            </dl>
          ) : calMetrics ? (
            <dl className="grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Stars (Before → After)</dt>
                <dd className="font-mono text-slate-200">
                  {calMetrics.before_stars ?? "—"} → {calMetrics.after_stars ?? "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Pedestal Subtracted</dt>
                <dd className="font-mono text-emerald-300">
                  {calMetrics.pedestal_subtracted !== null
                    ? calMetrics.pedestal_subtracted.toFixed(6)
                    : "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Pedestal Source</dt>
                <dd className="truncate font-mono text-slate-200">
                  {calMetrics.pedestal_source ?? "—"}
                </dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-slate-500">Hot Pixels Repaired</dt>
                <dd className="font-mono text-sky-300">
                  {calMetrics.hot_pixel_count ?? 0}
                </dd>
              </div>
            </dl>
          ) : (
            <p className="text-xs text-slate-500">
              Quantitative star flux, FWHM, background MAD, and reconstruction percentages populate
              here from the completed job&apos;s audit output.
            </p>
          )}
        </div>
      </div>

      {compare?.reconstruction_notice ? (
        <div className="flex items-start gap-2 rounded-md border border-amber-400/25 bg-amber-400/8 px-3 py-2 text-xs text-amber-200">
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-400" aria-hidden="true" />
          <p>{compare.reconstruction_notice}</p>
        </div>
      ) : null}

      {compare?.scientific_limitations && compare.scientific_limitations.length > 0 ? (
        <div className="space-y-1 rounded-md border border-slate-700/80 bg-[#090d16] px-3 py-2.5 text-xs text-slate-300">
          <p className="font-mono text-[11px] text-slate-400 uppercase">
            Audit &amp; Scientific Limitations
          </p>
          <ul className="list-disc space-y-1 pl-4 text-xs text-slate-300">
            {compare.scientific_limitations.map((limitation) => (
              <li key={limitation}>{limitation}</li>
            ))}
          </ul>
        </div>
      ) : null}
    </section>
  );
}
