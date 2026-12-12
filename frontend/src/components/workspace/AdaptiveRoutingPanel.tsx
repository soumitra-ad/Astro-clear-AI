"use client";

import { useState } from "react";
import {
  AlertTriangle,
  Ban,
  CheckCircle2,
  GitBranch,
  Info,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
} from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type {
  AdaptiveDecision,
  AdaptivePipelineRoute,
  PipelineKind,
  SessionImageRecord,
} from "@/lib/types";

interface AdaptiveRoutingPanelProps {
  image: SessionImageRecord;
  backendOffline: boolean;
  onRefreshDecision: (uploadId: string, refresh?: boolean) => Promise<void>;
  onConfirmDecision: (
    uploadId: string,
    selectedPipeline?: PipelineKind | null,
    note?: string,
  ) => Promise<void>;
  onApplyRecommendedConfig: (decision: AdaptiveDecision) => void;
}

const ROUTE_STYLE: Record<
  AdaptivePipelineRoute,
  { badge: string; label: string }
> = {
  scientific_fits: {
    badge: "border-sky-500/35 bg-sky-500/10 text-sky-300",
    label: "Pipeline A — Scientific FITS",
  },
  photographic: {
    badge: "border-violet-500/35 bg-violet-500/10 text-violet-300",
    label: "Pipeline B — Photographic",
  },
  confirmation_required: {
    badge: "border-amber-500/35 bg-amber-500/10 text-amber-300",
    label: "Confirmation Required",
  },
  rejected: {
    badge: "border-rose-500/35 bg-rose-500/10 text-rose-300",
    label: "Rejected — Blocked",
  },
};

export function AdaptiveRoutingPanel({
  image,
  backendOffline,
  onRefreshDecision,
  onConfirmDecision,
  onApplyRecommendedConfig,
}: AdaptiveRoutingPanelProps) {
  const decision: AdaptiveDecision | null | undefined = image.adaptive_decision;
  const [appliedBanner, setAppliedBanner] = useState(false);

  if (image.role !== "light") {
    return null;
  }

  const isFitsFile = decision?.actual_pipeline_kind === "scientific_fits";

  return (
    <section
      aria-label="Adaptive processing routing and recommendations"
      className="rounded-xl border border-slate-800/80 bg-[#0c111c]/90 p-5 shadow-lg shadow-black/30"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <GitBranch className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold tracking-tight text-slate-100">
              Adaptive Processing Plan & Routing
            </h2>
            {decision ? (
              <Badge
                variant="outline"
                className={cn("text-[11px]", ROUTE_STYLE[decision.selected_pipeline].badge)}
              >
                {ROUTE_STYLE[decision.selected_pipeline].label}
              </Badge>
            ) : null}
            {decision?.format_precedence_applied ? (
              <Badge
                variant="outline"
                className="border-amber-500/35 bg-amber-500/10 text-[11px] text-amber-300"
              >
                Format Safety Precedence Active
              </Badge>
            ) : null}
            {decision?.confirmed_by_user ? (
              <Badge
                variant="outline"
                className="border-emerald-500/35 bg-emerald-500/10 text-[11px] text-emerald-300"
              >
                User Confirmed
              </Badge>
            ) : null}
          </div>
          <p className="text-xs text-slate-400">
            Format-safe pipeline routing from image classification + Level 14 diagnostics. Preview
            only — never starts processing without your action.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {decision && decision.selected_pipeline !== "rejected" && decision.execution_allowed ? (
            <Button
              type="button"
              variant="outline"
              size="sm"
              disabled={backendOffline}
              onClick={() => {
                onApplyRecommendedConfig(decision);
                setAppliedBanner(true);
                window.setTimeout(() => setAppliedBanner(false), 3000);
              }}
              className="h-8 border-sky-500/40 bg-sky-500/10 text-xs text-sky-200 hover:bg-sky-500/20"
            >
              <SlidersHorizontal className="mr-1.5 h-3.5 w-3.5" />
              {appliedBanner ? "Applied to Pipeline Controls" : "Apply Recommended Settings"}
            </Button>
          ) : null}
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={backendOffline || Boolean(image.adaptive_loading)}
            onClick={() => void onRefreshDecision(image.upload_id, true)}
            className="h-8 border-slate-700 bg-slate-900/70 text-xs text-slate-200 hover:bg-slate-800"
          >
            <RefreshCw
              className={cn("mr-1.5 h-3.5 w-3.5", image.adaptive_loading && "animate-spin")}
            />
            {image.adaptive_loading ? "Evaluating…" : "Refresh Plan"}
          </Button>
        </div>
      </div>

      {image.adaptive_error ? (
        <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          {image.adaptive_error}
        </div>
      ) : null}

      {image.adaptive_loading && !decision ? (
        <div className="mt-4 rounded-lg border border-slate-800 bg-[#090d16] p-4 text-xs text-slate-400">
          Evaluating format precedence, classification confidence, and quality diagnostics…
        </div>
      ) : null}

      {decision ? (
        <div className="mt-4 space-y-4">
          {/* Routing Summary & Quality Overview */}
          <div className="grid gap-3 md:grid-cols-12">
            <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3.5 md:col-span-7">
              <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
                {decision.selected_pipeline === "rejected" ? (
                  <Ban className="h-4 w-4 text-rose-400" />
                ) : decision.requires_confirmation && !decision.confirmed_by_user ? (
                  <AlertTriangle className="h-4 w-4 text-amber-400" />
                ) : (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                )}
                <span>{decision.pipeline_label}</span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                {decision.routing_rationale}
              </p>
              <div className="mt-2.5 flex flex-wrap gap-2 text-[11px] text-slate-400">
                <span className="rounded border border-slate-800 bg-slate-900/80 px-2 py-0.5 font-mono">
                  Category: {decision.effective_category}
                </span>
                <span className="rounded border border-slate-800 bg-slate-900/80 px-2 py-0.5 font-mono">
                  Format: {decision.detected_format} ({decision.actual_pipeline_kind})
                </span>
                <span className="rounded border border-slate-800 bg-slate-900/80 px-2 py-0.5 font-mono">
                  Confidence: {Math.round(decision.classification_confidence * 100)}%
                </span>
              </div>
            </div>

            <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3.5 md:col-span-5">
              <div className="flex items-center justify-between text-xs font-medium text-slate-200">
                <span className="flex items-center gap-1.5">
                  <Info className="h-3.5 w-3.5 text-sky-400" />
                  Quality Input Summary
                </span>
                {decision.heuristic_score !== null && decision.heuristic_score !== undefined ? (
                  <span className="font-mono text-xs text-slate-300">
                    Heuristic: {decision.heuristic_score}
                  </span>
                ) : null}
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                {decision.quality_summary}
              </p>
              {decision.missing_metric_keys.length > 0 ? (
                <p className="mt-2 text-[11px] text-slate-400">
                  Unavailable metrics: {decision.missing_metric_keys.join(", ")}
                </p>
              ) : null}
            </div>
          </div>

          {/* Explicit User Confirmation Controls when required */}
          {decision.selected_pipeline !== "rejected" &&
          decision.requires_confirmation &&
          !decision.confirmed_by_user ? (
            <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 p-3.5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="space-y-1">
                  <div className="flex items-center gap-2 text-xs font-semibold text-amber-200">
                    <ShieldCheck className="h-4 w-4 text-amber-300" />
                    User Confirmation Required Before Execution
                  </div>
                  <ul className="list-disc space-y-0.5 pl-4 text-xs text-amber-100/90">
                    {decision.confirmation_reasons.map((r, i) => (
                      <li key={`${i}-${r.slice(0, 16)}`}>{r}</li>
                    ))}
                  </ul>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  {isFitsFile ? (
                    <Button
                      type="button"
                      size="sm"
                      disabled={backendOffline || Boolean(image.adaptive_loading)}
                      onClick={() =>
                        void onConfirmDecision(
                          image.upload_id,
                          "scientific_fits",
                          "Confirmed Scientific FITS route in workspace.",
                        )
                      }
                      className="h-8 bg-sky-600 text-xs text-white hover:bg-sky-500"
                    >
                      Confirm Scientific FITS Pipeline
                    </Button>
                  ) : null}
                  <Button
                    type="button"
                    size="sm"
                    disabled={backendOffline || Boolean(image.adaptive_loading)}
                    onClick={() =>
                      void onConfirmDecision(
                        image.upload_id,
                        "photographic",
                        "Confirmed Photographic route in workspace.",
                      )
                    }
                    className="h-8 bg-violet-600 text-xs text-white hover:bg-violet-500"
                  >
                    Confirm Photographic Pipeline
                  </Button>
                </div>
              </div>
            </div>
          ) : null}

          {/* Warnings */}
          {decision.warnings.length > 0 ? (
            <div className="rounded-lg border border-amber-500/25 bg-amber-500/5 px-3.5 py-2.5">
              <ul className="space-y-1">
                {decision.warnings.map((w, idx) => (
                  <li
                    key={`${idx}-${w.slice(0, 18)}`}
                    className="flex items-start gap-2 text-xs text-amber-200"
                  >
                    <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
                    <span>{w}</span>
                  </li>
                ))}
              </ul>
            </div>
          ) : null}

          {/* Recommended & Unsupported Operations Grid */}
          {decision.recommended_operations.length > 0 ? (
            <div>
              <h3 className="mb-2 text-xs font-medium uppercase tracking-wider text-slate-400">
                Quality-Based Operation Guidance
              </h3>
              <div className="grid gap-3 md:grid-cols-2">
                {decision.recommended_operations.map((op) => (
                  <div
                    key={op.operation_id}
                    className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-100">{op.label}</span>
                      <div className="flex items-center gap-1.5">
                        {op.recommended_enabled ? (
                          <Badge
                            variant="outline"
                            className="border-emerald-500/35 bg-emerald-500/10 text-[10px] text-emerald-300"
                          >
                            Suggested On
                          </Badge>
                        ) : null}
                        <Badge
                          variant="outline"
                          className={cn(
                            "text-[10px]",
                            op.supported
                              ? "border-slate-700 bg-slate-800/80 text-slate-300"
                              : "border-amber-500/35 bg-amber-500/10 text-amber-300",
                          )}
                        >
                          {op.supported ? "Supported" : "Not Applied / Advisory"}
                        </Badge>
                      </div>
                    </div>

                    <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                      {op.explanation}
                    </p>

                    {op.evidence.length > 0 ? (
                      <div className="mt-2 flex flex-wrap gap-1">
                        {op.evidence.map((ev, i) => (
                          <span
                            key={`${i}-${ev.slice(0, 12)}`}
                            className="rounded border border-slate-800 bg-slate-900/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300"
                          >
                            {ev}
                          </span>
                        ))}
                      </div>
                    ) : null}

                    <div className="mt-2.5 space-y-1 border-t border-slate-800/70 pt-2 text-[11px]">
                      <p className="text-sky-300/90">Benefit: {op.expected_benefit}</p>
                      <p className="text-slate-400">Limitation: {op.risk_or_limitation}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}
