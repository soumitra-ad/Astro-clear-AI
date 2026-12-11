"use client";

import { useEffect, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Clock,
  Download,
  Loader2,
  XCircle,
} from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import type { JobStatusValue, WorkspaceJobRecord } from "@/lib/types";

const ARTIFACT_LABELS: Record<string, string> = {
  "calibrated.fits": "Calibrated Linear FITS",
  "restored.fits": "Restored Linear FITS",
  "restored.png": "Restored Lossless PNG",
  "restored.tiff": "Restored 16-bit TIFF",
  "background_model.fits": "Sky Background Model FITS",
  "trail_mask.fits": "Binary Trail Mask FITS",
  "audit.json": "Processing Audit Provenance JSON",
  "before_preview.png": "Original Preview (PNG)",
  "after_preview.png": "Processed Preview (PNG)",
  "trail_overlay.png": "Satellite Trail Overlay (PNG)",
};

const STATUS_DISPLAY: Record<
  JobStatusValue,
  { label: string; style: string }
> = {
  queued: {
    label: "Queued",
    style: "border-slate-500/40 bg-slate-500/10 text-slate-300",
  },
  running: {
    label: "Running",
    style: "border-sky-400/40 bg-sky-400/10 text-sky-300",
  },
  completed: {
    label: "Completed",
    style: "border-emerald-400/40 bg-emerald-400/10 text-emerald-300",
  },
  failed: {
    label: "Failed",
    style: "border-red-400/40 bg-red-400/10 text-red-300",
  },
  cancelled: {
    label: "Cancelled",
    style: "border-amber-400/40 bg-amber-400/10 text-amber-300",
  },
};

interface JobStatusResultsProps {
  activeJob: WorkspaceJobRecord | null;
  onCancelJob: (job: WorkspaceJobRecord) => Promise<void>;
  onDownloadArtifact: (
    job: WorkspaceJobRecord,
    artifactName: string,
  ) => Promise<void>;
}

export function JobStatusResults({
  activeJob,
  onCancelJob,
  onDownloadArtifact,
}: JobStatusResultsProps) {
  const [nowSeconds, setNowSeconds] = useState<number>(0);
  const [downloadingName, setDownloadingName] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const isRunning =
    activeJob?.status === "queued" || activeJob?.status === "running";

  useEffect(() => {
    if (!isRunning) return;
    const id = window.setInterval(() => {
      setNowSeconds(Date.now() / 1000);
    }, 500);
    return () => window.clearInterval(id);
  }, [isRunning]);

  if (!activeJob) {
    return (
      <section
        aria-label="Job status and deliverables"
        className="rounded-lg border border-border/80 bg-[#0c111c] p-4 text-xs text-slate-400"
      >
        <p className="font-semibold text-slate-200">
          Job Progress &amp; Outputs
        </p>
        <p className="mt-1">
          Submit a calibration or restoration job to monitor live progress stages and download
          generated FITS, masks, previews, and audit provenance.
        </p>
      </section>
    );
  }

  const startBase = activeJob.started_at ?? activeJob.created_at;
  const elapsedSeconds = Math.max(
    0,
    (activeJob.finished_at ?? (nowSeconds > 0 ? nowSeconds : startBase)) - startBase,
  );
  const statusMeta = STATUS_DISPLAY[activeJob.status];

  const handleDownload = async (artifactName: string) => {
    setDownloadError(null);
    setDownloadingName(artifactName);
    try {
      await onDownloadArtifact(activeJob, artifactName);
    } catch (err) {
      setDownloadError(
        err instanceof Error ? err.message : "Download failed.",
      );
    } finally {
      setDownloadingName(null);
    }
  };

  return (
    <section
      aria-label="Job status and deliverables"
      className="space-y-4 rounded-lg border border-border/80 bg-[#0c111c] p-4"
    >
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-border/70 pb-3">
        <div className="space-y-0.5">
          <div className="flex items-center gap-2">
            <h2 className="text-sm font-semibold text-slate-100">
              Job{" "}
              <span className="font-mono text-sky-300">{activeJob.job_id}</span>
            </h2>
            <Badge variant="outline" className={cn("font-mono text-[10px]", statusMeta.style)}>
              {statusMeta.label}
            </Badge>
          </div>
          <p className="text-xs text-slate-400">
            Input: <span className="font-mono text-slate-300">{activeJob.input_filename}</span>{" "}
            · Mode: <span className="font-mono text-slate-300">{activeJob.kind}</span> ·
            Denoise: <span className="font-mono text-slate-300">{activeJob.denoise_mode}</span>
          </p>
        </div>

        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1 font-mono text-xs text-slate-300">
            <Clock className="size-3.5 text-slate-400" aria-hidden="true" />
            {elapsedSeconds.toFixed(1)} s
          </span>
          {isRunning ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => void onCancelJob(activeJob)}
              className="h-7 border-red-400/35 bg-red-500/10 text-xs text-red-200 hover:bg-red-500/20"
            >
              <XCircle className="mr-1 size-3.5" aria-hidden="true" />
              Cancel
            </Button>
          ) : null}
        </div>
      </div>

      {/* Progress */}
      <div className="space-y-1.5">
        <div className="flex items-center justify-between text-xs">
          <span className="inline-flex items-center gap-1.5 text-slate-300">
            {isRunning ? (
              <Loader2 className="size-3.5 animate-spin text-sky-300" aria-hidden="true" />
            ) : activeJob.status === "completed" ? (
              <CheckCircle2 className="size-3.5 text-emerald-400" aria-hidden="true" />
            ) : null}
            Stage: <span className="font-mono text-slate-100">{activeJob.stage}</span>
          </span>
          <span className="font-mono text-sky-300">
            {Math.round(activeJob.progress)}%
          </span>
        </div>
        <Progress value={activeJob.progress} />
      </div>

      {activeJob.error ? (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-md border border-red-400/35 bg-red-500/10 p-3 text-xs text-red-200"
        >
          <AlertCircle className="mt-0.5 size-4 shrink-0 text-red-400" aria-hidden="true" />
          <p>{activeJob.error}</p>
        </div>
      ) : null}

      {/* Returned Backend Artifacts Only */}
      {activeJob.available_artifacts.length > 0 ? (
        <div className="space-y-2 border-t border-border/70 pt-3">
          <div className="flex items-center justify-between">
            <h3 className="font-mono text-xs tracking-wider text-slate-300 uppercase">
              Returned Artifacts ({activeJob.available_artifacts.length})
            </h3>
            {downloadError ? (
              <span className="text-xs text-red-300">{downloadError}</span>
            ) : null}
          </div>

          <div className="grid gap-2 sm:grid-cols-2">
            {activeJob.available_artifacts.map((artifact) => (
              <div
                key={artifact}
                className="flex items-center justify-between gap-2 rounded-md border border-border/70 bg-[#090d16] px-3 py-2"
              >
                <div className="min-w-0">
                  <p className="truncate text-xs font-medium text-slate-200">
                    {ARTIFACT_LABELS[artifact] ?? artifact}
                  </p>
                  <p className="truncate font-mono text-[11px] text-slate-400">
                    {artifact}
                  </p>
                </div>
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  disabled={downloadingName === artifact}
                  onClick={() => void handleDownload(artifact)}
                  className="h-7 shrink-0 border-slate-700 bg-slate-900 text-xs text-slate-200 hover:bg-slate-800"
                >
                  <Download className="mr-1 size-3" aria-hidden="true" />
                  {downloadingName === artifact ? "…" : "Save"}
                </Button>
              </div>
            ))}
          </div>
        </div>
      ) : null}
    </section>
  );
}
