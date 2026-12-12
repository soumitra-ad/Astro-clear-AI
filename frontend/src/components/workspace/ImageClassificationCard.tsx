"use client";

import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Compass,
  Info,
  Layers,
  Pencil,
  ShieldAlert,
} from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type {
  ClassificationEnvelope,
  ImageCategory,
  SessionImageRecord,
} from "@/lib/types";

const CATEGORY_LABELS: Record<ImageCategory, string> = {
  FITS_TELESCOPE: "FITS Telescope Frame",
  PROCESSED_TELESCOPE: "Processed Telescope Photo",
  MOBILE_ASTROPHOTOGRAPHY: "Mobile Astrophotography",
  MOON_PLANETARY: "Moon & Planetary",
  DEEP_SKY: "Deep Sky Target",
  UNSUPPORTED_NON_ASTRONOMICAL: "Unsupported / Non-Astronomical",
  UNKNOWN_REVIEW_REQUIRED: "Unknown — Review Required",
};

const PIPELINE_LABELS: Record<string, string> = {
  scientific_fits_pipeline: "Pipeline A — Scientific FITS",
  photographic_enhancement_pipeline: "Pipeline B — Photographic Enhancement",
  user_confirmation_required: "Confirmation Required Before Processing",
  unsupported: "Unsupported — Do Not Process",
};

const ALL_CATEGORIES: ImageCategory[] = [
  "FITS_TELESCOPE",
  "PROCESSED_TELESCOPE",
  "MOBILE_ASTROPHOTOGRAPHY",
  "MOON_PLANETARY",
  "DEEP_SKY",
  "UNKNOWN_REVIEW_REQUIRED",
  "UNSUPPORTED_NON_ASTRONOMICAL",
];

interface ImageClassificationCardProps {
  image: SessionImageRecord;
  backendOffline: boolean;
  onOverrideClassification: (
    uploadId: string,
    category: ImageCategory,
    reason?: string,
  ) => Promise<void>;
}

export function ImageClassificationCard({
  image,
  backendOffline,
  onOverrideClassification,
}: ImageClassificationCardProps) {
  const cls: ClassificationEnvelope | undefined = image.classification;
  const [overrideOpen, setOverrideOpen] = useState(false);
  const [draftCategory, setDraftCategory] = useState<ImageCategory>(
    cls?.classification ?? "UNKNOWN_REVIEW_REQUIRED",
  );
  const [draftReason, setDraftReason] = useState("");
  const [saving, setSaving] = useState(false);
  const [overrideError, setOverrideError] = useState<string | null>(null);

  if (!cls) return null;

  const confPct = Math.round(cls.confidence * 100);
  const isUnsupported = cls.classification === "UNSUPPORTED_NON_ASTRONOMICAL";
  const needsConfirm = cls.requires_user_confirmation && !cls.overridden;

  const handleSaveOverride = async () => {
    setSaving(true);
    setOverrideError(null);
    try {
      await onOverrideClassification(
        image.upload_id,
        draftCategory,
        draftReason.trim() || undefined,
      );
      setOverrideOpen(false);
      setDraftReason("");
    } catch (err) {
      setOverrideError(
        err instanceof Error ? err.message : "Failed to save classification override.",
      );
    } finally {
      setSaving(false);
    }
  };

  return (
    <section
      aria-label="Automatic image classification"
      className="space-y-3 rounded-lg border border-border/80 bg-[#0c111c] p-4"
    >
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-border/70 pb-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Compass className="size-4 text-sky-300" aria-hidden="true" />
            <h2 className="text-sm font-semibold text-slate-100">
              Automatic Image Classification
            </h2>
            <Badge
              variant="outline"
              className={cn(
                "font-mono text-[11px]",
                isUnsupported
                  ? "border-red-400/40 bg-red-500/10 text-red-200"
                  : needsConfirm
                    ? "border-amber-400/40 bg-amber-400/10 text-amber-200"
                    : "border-sky-400/40 bg-sky-400/10 text-sky-200",
              )}
            >
              {CATEGORY_LABELS[cls.classification] ?? cls.classification}
            </Badge>
            {cls.overridden ? (
              <Badge
                variant="outline"
                className="border-violet-400/40 bg-violet-400/10 font-mono text-[10px] text-violet-200"
              >
                USER OVERRIDE
              </Badge>
            ) : null}
          </div>
          <p className="font-mono text-[11px] text-slate-400">
            {image.display_filename} · {cls.classifier_version}
          </p>
        </div>

        <Button
          type="button"
          size="sm"
          variant="outline"
          disabled={backendOffline}
          onClick={() => {
            setDraftCategory(cls.classification);
            setOverrideOpen((v) => !v);
          }}
          className="h-8 border-slate-700 bg-slate-900 text-xs text-slate-200 hover:bg-slate-800"
        >
          <Pencil className="mr-1.5 size-3.5" aria-hidden="true" />
          {overrideOpen ? "Close Override" : "Correct Category"}
        </Button>
      </div>

      {/* Confidence + Suggested Pipeline Grid */}
      <div className="grid gap-3 md:grid-cols-2">
        <div className="space-y-2 rounded-md border border-border/70 bg-[#090d16] p-3">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">
              Rule-Based Confidence
            </span>
            <span className="font-mono text-sky-300">{confPct}%</span>
          </div>
          <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={cn(
                "h-full transition-all",
                isUnsupported
                  ? "bg-red-400"
                  : confPct >= 75
                    ? "bg-sky-400"
                    : "bg-amber-400",
              )}
              style={{ width: `${Math.min(100, Math.max(4, confPct))}%` }}
            />
          </div>
          <p className="flex items-start gap-1.5 text-[11px] text-slate-400">
            <Info className="mt-0.5 size-3 shrink-0 text-slate-400" aria-hidden="true" />
            <span>
              Heuristic rule score — not a statistically calibrated probability.
            </span>
          </p>
        </div>

        <div className="space-y-1.5 rounded-md border border-border/70 bg-[#090d16] p-3">
          <div className="flex items-center gap-1.5 text-xs font-medium text-slate-300">
            <Layers className="size-3.5 text-violet-300" aria-hidden="true" />
            <span>Suggested Pipeline (Advisory)</span>
          </div>
          <p className="font-mono text-xs text-violet-200">
            {PIPELINE_LABELS[cls.suggested_pipeline] ?? cls.suggested_pipeline}
          </p>
          <p className="text-[11px] leading-relaxed text-slate-400">
            {cls.pipeline_rationale}
          </p>
        </div>
      </div>

      {/* Preserved Original vs Override banner */}
      {cls.overridden && cls.original_classification ? (
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-violet-400/30 bg-violet-500/10 px-3 py-2 text-xs text-violet-100">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="size-4 shrink-0 text-violet-300" aria-hidden="true" />
            <span>
              Manual selection:{" "}
              <strong className="font-mono">{cls.classification}</strong> · Original
              auto-detection preserved:{" "}
              <code className="font-mono text-violet-200">
                {cls.original_classification.classification}
              </code>{" "}
              ({Math.round(cls.original_classification.confidence * 100)}%)
            </span>
          </div>
          {cls.user_override?.override_reason ? (
            <span className="font-mono text-[11px] text-violet-200/90">
              Reason: {cls.user_override.override_reason}
            </span>
          ) : null}
        </div>
      ) : null}

      {/* Confirmation or Unsupported notice */}
      {needsConfirm ? (
        <div
          role="status"
          className="flex items-start gap-2 rounded-md border border-amber-400/35 bg-amber-400/10 px-3 py-2 text-xs text-amber-100"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-amber-300" aria-hidden="true" />
          <p>
            Confirmation recommended before processing: metadata or framing cues are
            incomplete/ambiguous. Review the evidence below or click{" "}
            <span className="font-semibold">Correct Category</span>.
          </p>
        </div>
      ) : null}

      {isUnsupported ? (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-md border border-red-400/35 bg-red-500/10 px-3 py-2 text-xs text-red-100"
        >
          <ShieldAlert className="mt-0.5 size-4 shrink-0 text-red-400" aria-hidden="true" />
          <p>
            Classified as unsupported or non-astronomical. AstroClear recommends not running
            astrophotography enhancement unless you intentionally override this category.
          </p>
        </div>
      ) : null}

      {/* Evidence + Detected Metadata + Warnings */}
      <div className="grid gap-3 md:grid-cols-2">
        <div className="space-y-1.5 rounded-md border border-border/70 bg-[#090d16] p-3 text-xs">
          <p className="font-semibold text-slate-200">
            Why This Category Was Selected
          </p>
          <ul className="list-disc space-y-1 pl-4 text-[11px] text-slate-300">
            {cls.evidence.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="space-y-2 rounded-md border border-border/70 bg-[#090d16] p-3 text-xs">
          <p className="font-semibold text-slate-200">
            Detected Metadata &amp; Warnings
          </p>
          <div className="flex flex-wrap gap-1.5 font-mono text-[10px] text-slate-300">
            <span className="rounded border border-slate-700 px-1.5 py-0.5">
              Format: {image.detected_format}
            </span>
            <span className="rounded border border-slate-700 px-1.5 py-0.5">
              {image.header_summary.width}×{image.header_summary.height}
            </span>
            {image.header_summary.bit_depth ? (
              <span className="rounded border border-slate-700 px-1.5 py-0.5">
                {image.header_summary.bit_depth}-bit
              </span>
            ) : null}
            {image.header_summary.bayerpat ? (
              <span className="rounded border border-slate-700 px-1.5 py-0.5 text-violet-300">
                Bayer: {image.header_summary.bayerpat}
              </span>
            ) : null}
            {image.header_summary.instrume ? (
              <span className="rounded border border-slate-700 px-1.5 py-0.5">
                {image.header_summary.instrume}
              </span>
            ) : null}
            {image.header_summary.telescop ? (
              <span className="rounded border border-slate-700 px-1.5 py-0.5">
                {image.header_summary.telescop}
              </span>
            ) : null}
          </div>

          {cls.warnings.length > 0 ? (
            <ul className="list-disc space-y-1 pl-4 text-[11px] text-amber-200/90">
              {cls.warnings.map((w) => (
                <li key={w}>{w}</li>
              ))}
            </ul>
          ) : (
            <p className="text-[11px] text-slate-400">
              No metadata or dynamic-range warnings flagged for this category.
            </p>
          )}
        </div>
      </div>

      {/* Inline Manual Override Form */}
      {overrideOpen ? (
        <div className="space-y-3 rounded-md border border-sky-400/30 bg-[#090d16] p-3 text-xs">
          <div className="grid gap-3 sm:grid-cols-2">
            <label className="block space-y-1">
              <span className="text-[11px] text-slate-300">
                Override Image Category
              </span>
              <select
                value={draftCategory}
                onChange={(e) => setDraftCategory(e.target.value as ImageCategory)}
                className="w-full rounded border border-border bg-[#0c111c] px-2.5 py-1.5 text-xs text-slate-100"
              >
                {ALL_CATEGORIES.map((cat) => (
                  <option key={cat} value={cat}>
                    {CATEGORY_LABELS[cat]} ({cat})
                  </option>
                ))}
              </select>
            </label>
            <label className="block space-y-1">
              <span className="text-[11px] text-slate-300">
                Optional Note / Reason
              </span>
              <input
                type="text"
                maxLength={240}
                value={draftReason}
                onChange={(e) => setDraftReason(e.target.value)}
                placeholder="e.g., Stacked DSLR nebula export"
                className="w-full rounded border border-border bg-[#0c111c] px-2.5 py-1.5 text-xs text-slate-100"
              />
            </label>
          </div>
          {overrideError ? (
            <p className="text-[11px] text-red-300">{overrideError}</p>
          ) : null}
          <div className="flex justify-end gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              onClick={() => setOverrideOpen(false)}
              className="h-8 text-xs"
            >
              Cancel
            </Button>
            <Button
              type="button"
              size="sm"
              disabled={saving || backendOffline}
              onClick={() => void handleSaveOverride()}
              className="h-8 bg-sky-400 text-xs font-semibold text-slate-950 hover:bg-sky-300"
            >
              {saving ? "Saving…" : "Save Manual Override"}
            </Button>
          </div>
        </div>
      ) : null}
    </section>
  );
}
