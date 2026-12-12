"use client";

import { useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  Info,
  Lightbulb,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import { cn } from "cn";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import type {
  MetricSeverity,
  QualityMetric,
  QualityReport,
  RecommendationPriority,
  SessionImageRecord,
} from "@/lib/types";

interface QualityReportPanelProps {
  image: SessionImageRecord;
  backendOffline: boolean;
  onRefreshQuality: (uploadId: string, refresh?: boolean) => Promise<void>;
}

const SEVERITY_META: Record<
  MetricSeverity,
  { label: string; badgeClass: string; barClass: string }
> = {
  good: {
    label: "Good",
    badgeClass: "border-emerald-500/35 bg-emerald-500/10 text-emerald-300",
    barClass: "bg-emerald-400",
  },
  needs_attention: {
    label: "Needs attention",
    badgeClass: "border-amber-500/35 bg-amber-500/10 text-amber-300",
    barClass: "bg-amber-400",
  },
  poor: {
    label: "Poor",
    badgeClass: "border-rose-500/35 bg-rose-500/10 text-rose-300",
    barClass: "bg-rose-400",
  },
  not_measurable: {
    label: "Not measurable",
    badgeClass: "border-slate-700 bg-slate-800/70 text-slate-400",
    barClass: "bg-slate-600",
  },
};

const PRIORITY_STYLE: Record<RecommendationPriority, string> = {
  high: "border-rose-500/35 bg-rose-500/10 text-rose-300",
  medium: "border-amber-500/35 bg-amber-500/10 text-amber-300",
  low: "border-sky-500/35 bg-sky-500/10 text-sky-300",
  info: "border-slate-700 bg-slate-800/70 text-slate-300",
};

function formatMetricValue(metric: QualityMetric): string {
  if (!metric.applicable || metric.value === "NOT_AVAILABLE" || metric.value === null) {
    return "NOT_AVAILABLE";
  }
  if (typeof metric.value === "number") {
    const unit = metric.unit && metric.unit !== "NOT_AVAILABLE" ? ` ${metric.unit}` : "";
    return `${metric.value}${unit}`;
  }
  return String(metric.value);
}

function severityBarWidth(severity: MetricSeverity): string {
  switch (severity) {
    case "good":
      return "w-full";
    case "needs_attention":
      return "w-3/5";
    case "poor":
      return "w-1/4";
    default:
      return "w-0";
  }
}

export function QualityReportPanel({
  image,
  backendOffline,
  onRefreshQuality,
}: QualityReportPanelProps) {
  const report: QualityReport | null | undefined = image.quality_report;
  const [showLimitations, setShowLimitations] = useState(false);
  const [showFormula, setShowFormula] = useState(false);

  if (image.role !== "light") {
    return null;
  }

  return (
    <section
      aria-label="Pre-enhancement astronomical image quality report"
      className="rounded-xl border border-slate-800/80 bg-[#0c111c]/90 p-5 shadow-lg shadow-black/30"
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <Activity className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold tracking-tight text-slate-100">
              Pre-Enhancement Quality Report
            </h2>
            {report ? (
              <Badge
                variant="outline"
                className={cn(
                  "text-[11px]",
                  report.analysis_type === "scientific_fits"
                    ? "border-sky-500/35 bg-sky-500/10 text-sky-300"
                    : "border-violet-500/35 bg-violet-500/10 text-violet-300",
                )}
              >
                {report.analysis_type === "scientific_fits"
                  ? "Path A: Scientific FITS"
                  : "Path B: Photographic Luminance"}
              </Badge>
            ) : null}
            {report ? (
              <Badge
                variant="outline"
                className="border-slate-700 bg-slate-900/80 text-[11px] text-slate-300"
              >
                Confidence: {report.confidence}
              </Badge>
            ) : null}
          </div>
          <p className="text-xs text-slate-400">
            Explainable single-frame quality diagnostics on{" "}
            <span className="font-mono text-slate-300">{image.display_filename}</span>. Advisory
            only — does not automatically run calibration or denoising.
          </p>
        </div>

        <div className="flex items-center gap-2">
          {report ? (
            <span className="text-[11px] font-mono text-slate-500">
              {report.runtime_ms.toFixed(0)} ms · ~{report.memory_estimate_mb.toFixed(0)} MB est.
            </span>
          ) : null}
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={backendOffline || Boolean(image.quality_loading)}
            onClick={() => void onRefreshQuality(image.upload_id, true)}
            className="h-8 border-slate-700 bg-slate-900/70 text-xs text-slate-200 hover:bg-slate-800"
          >
            <RefreshCw
              className={cn("mr-1.5 h-3.5 w-3.5", image.quality_loading && "animate-spin")}
            />
            {image.quality_loading ? "Analyzing…" : report ? "Re-analyze" : "Run Quality Check"}
          </Button>
        </div>
      </div>

      {image.quality_error ? (
        <div className="mt-3 flex items-start gap-2 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
          <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{image.quality_error}</span>
        </div>
      ) : null}

      {image.quality_loading && !report ? (
        <div className="mt-4 rounded-lg border border-slate-800 bg-[#090d16] p-4 text-xs text-slate-400">
          Running non-destructive pixel and source profile diagnostics…
        </div>
      ) : null}

      {report ? (
        <div className="mt-4 space-y-4">
          {/* Overall assessment + internal heuristic summary */}
          <div className="grid gap-3 md:grid-cols-12">
            <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3.5 md:col-span-8">
              <div className="flex items-center gap-2 text-xs font-medium text-slate-200">
                {report.heuristic_score.assessment_band === "good" ? (
                  <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                ) : report.heuristic_score.assessment_band === "poor" ? (
                  <AlertTriangle className="h-4 w-4 text-rose-400" />
                ) : (
                  <Info className="h-4 w-4 text-amber-400" />
                )}
                <span>Overall Assessment</span>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                {report.overall_assessment}
              </p>

              {report.warnings.length > 0 ? (
                <ul className="mt-2.5 space-y-1">
                  {report.warnings.map((w, idx) => (
                    <li
                      key={`${idx}-${w.slice(0, 20)}`}
                      className="flex items-start gap-1.5 text-[11px] text-amber-300"
                    >
                      <AlertTriangle className="mt-0.5 h-3 w-3 shrink-0" />
                      <span>{w}</span>
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>

            <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3.5 md:col-span-4">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                  Heuristic Summary
                </span>
                <Badge
                  variant="outline"
                  className={cn(
                    "text-[10px]",
                    SEVERITY_META[report.heuristic_score.assessment_band].badgeClass,
                  )}
                >
                  {SEVERITY_META[report.heuristic_score.assessment_band].label}
                </Badge>
              </div>
              <div className="mt-1.5 flex items-baseline gap-1.5">
                <span className="font-mono text-2xl font-semibold text-slate-100">
                  {report.heuristic_score.applicable
                    ? report.heuristic_score.score_0_to_100
                    : "N/A"}
                </span>
                {report.heuristic_score.applicable ? (
                  <span className="text-xs text-slate-500">/ 100 (heuristic)</span>
                ) : null}
              </div>
              <p className="mt-1.5 text-[11px] leading-snug text-slate-400">
                {report.heuristic_score.disclaimer}
              </p>
              <button
                type="button"
                onClick={() => setShowFormula((s) => !s)}
                className="mt-2 inline-flex items-center gap-1 text-[11px] text-sky-400 hover:text-sky-300"
              >
                {showFormula ? (
                  <ChevronUp className="h-3 w-3" />
                ) : (
                  <ChevronDown className="h-3 w-3" />
                )}
                {showFormula ? "Hide weights & formula" : "Inspect weights & formula"}
              </button>
              {showFormula ? (
                <div className="mt-2 space-y-1.5 border-t border-slate-800 pt-2 text-[10px] text-slate-400">
                  <p>{report.heuristic_score.formula}</p>
                  <div className="flex flex-wrap gap-1">
                    {Object.entries(report.heuristic_score.weights).map(([k, w]) => (
                      <span
                        key={k}
                        className="rounded border border-slate-800 bg-slate-900/90 px-1.5 py-0.5 font-mono text-slate-300"
                      >
                        {k}: {Math.round(w * 100)}%
                      </span>
                    ))}
                  </div>
                  {report.heuristic_score.missing_metric_keys.length > 0 ? (
                    <p className="text-slate-500">
                      Excluded (NOT_AVAILABLE):{" "}
                      {report.heuristic_score.missing_metric_keys.join(", ")}
                    </p>
                  ) : null}
                </div>
              ) : null}
            </div>
          </div>

          {/* Individual Metrics Grid */}
          <div>
            <div className="mb-2 flex items-center justify-between">
              <h3 className="text-xs font-medium uppercase tracking-wider text-slate-400">
                Measured Indicators & Documented Thresholds
              </h3>
              <span className="font-mono text-[11px] text-slate-500">
                {report.analyzer_version}
              </span>
            </div>
            <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
              {report.metrics.map((metric) => {
                const meta = SEVERITY_META[metric.severity];
                return (
                  <div
                    key={metric.key}
                    className="flex flex-col justify-between rounded-lg border border-slate-800/80 bg-[#090d16] p-3"
                  >
                    <div>
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-xs font-medium text-slate-200">{metric.name}</span>
                        <Badge variant="outline" className={cn("shrink-0 text-[10px]", meta.badgeClass)}>
                          {meta.label}
                        </Badge>
                      </div>

                      <div className="mt-1.5 font-mono text-sm font-semibold text-slate-100">
                        {formatMetricValue(metric)}
                      </div>

                      <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800/90">
                        <div className={cn("h-full rounded-full transition-all", meta.barClass, severityBarWidth(metric.severity))} />
                      </div>

                      <p className="mt-2 text-[11px] leading-snug text-slate-300">
                        {metric.interpretation}
                      </p>
                    </div>

                    <div className="mt-2.5 space-y-1 border-t border-slate-800/70 pt-2 text-[10px] text-slate-500">
                      {metric.thresholds ? (
                        <div className="font-mono text-slate-400">{metric.thresholds}</div>
                      ) : null}
                      <div>
                        Method: {metric.method}
                        {metric.sample_count !== null ? ` (n=${metric.sample_count.toLocaleString()})` : ""}
                        {" · "}Confidence: {metric.confidence}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Recommendations */}
          {report.recommendations.length > 0 ? (
            <div className="rounded-lg border border-slate-800/80 bg-[#090d16] p-3.5">
              <div className="mb-2.5 flex items-center gap-2 text-xs font-medium text-slate-200">
                <Lightbulb className="h-4 w-4 text-sky-400" />
                <span>Evidence-Backed Recommendations</span>
              </div>
              <div className="grid gap-2.5 md:grid-cols-2">
                {report.recommendations.map((rec) => (
                  <div
                    key={rec.id}
                    className="rounded-md border border-slate-800 bg-[#0c111c] p-3"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium text-slate-100">{rec.title}</span>
                      <Badge
                        variant="outline"
                        className={cn("text-[10px] uppercase", PRIORITY_STYLE[rec.priority])}
                      >
                        {rec.priority}
                      </Badge>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-400">{rec.rationale}</p>
                    <p className="mt-1.5 text-[11px] text-sky-300/90">
                      Guidance: {rec.suggested_action}
                    </p>
                  </div>
                ))}
              </div>
            </div>
          ) : null}

          {/* Limitations & Method Transparency */}
          <div className="rounded-lg border border-slate-800/70 bg-[#090d16]/70 px-3.5 py-2.5">
            <button
              type="button"
              onClick={() => setShowLimitations((s) => !s)}
              className="flex w-full items-center justify-between text-xs text-slate-300 hover:text-slate-100"
            >
              <span className="flex items-center gap-1.5">
                <HelpCircle className="h-3.5 w-3.5 text-slate-400" />
                Measurement Limitations & Scientific Scope ({report.limitations.length})
              </span>
              {showLimitations ? (
                <ChevronUp className="h-3.5 w-3.5 text-slate-400" />
              ) : (
                <ChevronDown className="h-3.5 w-3.5 text-slate-400" />
              )}
            </button>
            {showLimitations ? (
              <ul className="mt-2.5 list-disc space-y-1 pl-4 text-[11px] text-slate-400">
                {report.limitations.map((lim, idx) => (
                  <li key={`${idx}-${lim.slice(0, 20)}`}>{lim}</li>
                ))}
              </ul>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  );
}
