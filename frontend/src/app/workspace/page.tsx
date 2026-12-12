"use client";

import { useState } from "react";
import Link from "next/link";
import {
  Activity,
  CheckCircle2,
  Cpu,
  FileImage,
  History,
  ServerOff,
  Settings2,
} from "lucide-react";
import { Navbar } from "@/components/layout/Navbar";
import {
  WorkspaceSidebar,
  type WorkspaceSection,
} from "@/components/workspace/WorkspaceSidebar";
import {
  FitsUploadZone,
  formatBytes,
} from "@/components/workspace/FitsUploadZone";
import { ImageClassificationCard } from "@/components/workspace/ImageClassificationCard";
import { QualityReportPanel } from "@/components/workspace/QualityReportPanel";
import { AdaptiveRoutingPanel } from "@/components/workspace/AdaptiveRoutingPanel";
import { FitsComparisonViewer } from "@/components/image-viewer/FitsComparisonViewer";
import { ProcessingControlsPanel } from "@/components/processing/ProcessingControlsPanel";
import { JobStatusResults } from "@/components/processing/JobStatusResults";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { useAstroClearSession } from "@/hooks/useAstroClearSession";

export default function WorkspacePage() {
  const [section, setSection] = useState<WorkspaceSection>("new-processing");
  const session = useAstroClearSession();
  const [urlDraft, setUrlDraft] = useState(session.apiBaseUrl);

  const selectedLight = session.selectedLight;
  const activeBias =
    session.images.find((i) => i.upload_id === session.config.biasUploadId) ??
    null;
  const activeDark =
    session.images.find((i) => i.upload_id === session.config.darkUploadId) ??
    null;
  const activeFlat =
    session.images.find((i) => i.upload_id === session.config.flatUploadId) ??
    null;

  const isBackendOffline = session.backendState === "offline";

  const isRunningJob =
    session.isSubmittingJob ||
    session.activeJob?.status === "queued" ||
    session.activeJob?.status === "running";

  return (
    <div className="flex min-h-screen flex-col bg-[#070a10]">
      <Navbar />

      <div className="flex flex-1 flex-col lg:flex-row">
        <WorkspaceSidebar
          activeSection={section}
          onSelectSection={setSection}
          backendState={session.backendState}
          backendVersion={session.backendVersion}
          onRefreshConnection={() => void session.refreshConnection()}
        />

        <main
          id="main-content"
          className="flex-1 overflow-x-hidden p-4 sm:p-6 lg:p-7"
        >
          {/* Checking / waking banner (Render Free cold start) */}
          {session.backendState === "checking" ? (
            <div
              role="status"
              className="mb-5 flex items-center gap-2.5 rounded-lg border border-sky-400/30 bg-sky-500/10 px-4 py-2.5 text-xs text-sky-100"
            >
              <span className="size-2 animate-pulse rounded-full bg-sky-400" />
              <p>
                Connecting to processing backend{session.apiBaseUrl ? ` (${session.apiBaseUrl})` : ""}. Free-tier instances sleep
                after 15 minutes of inactivity and may take 30–60s to wake.
              </p>
            </div>
          ) : null}

          {/* Hosted free-tier restrictions banner */}
          {session.backendState === "online" &&
          session.capabilities?.hosted_restrictions?.is_free_tier ? (
            <div
              role="note"
              className="mb-5 rounded-lg border border-sky-400/25 bg-sky-500/8 px-4 py-3 text-xs text-slate-200"
            >
              <p className="font-semibold text-sky-300">
                Hosted Free Tier Active (512 MB RAM · Ephemeral Storage)
              </p>
              <p className="mt-1 leading-relaxed text-slate-300">
                {session.capabilities.hosted_restrictions.notice ||
                  `Uploads capped at ${session.capabilities.limits?.max_upload_mb ?? 5} MB and ${session.capabilities.limits?.max_image_width ?? 1024}×${session.capabilities.limits?.max_image_height ?? 1024} px. Temporary job artifacts are cleared on completion or backend sleep.`}
              </p>
            </div>
          ) : null}

          {/* Connection Banner when offline */}
          {isBackendOffline ? (
            <div
              role="status"
              className="mb-5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-400/35 bg-amber-400/10 px-4 py-3 text-xs text-amber-100"
            >
              <div className="flex items-start gap-2.5">
                <ServerOff
                  className="mt-0.5 size-4 shrink-0 text-amber-300"
                  aria-hidden="true"
                />
                <div>
                  <p className="font-semibold">
                    Processing Backend Offline
                    {session.apiBaseUrl ? ` (${session.apiBaseUrl})` : ""}
                  </p>
                  <p className="mt-0.5 text-amber-200/85">
                    {session.backendMessage} Preview, validation, and job
                    controls remain honest and will activate automatically once
                    FastAPI is reachable.
                  </p>
                </div>
              </div>
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => void session.refreshConnection()}
                className="h-8 border-amber-400/40 bg-amber-950/50 text-xs text-amber-100 hover:bg-amber-900/60"
              >
                Retry Connection
              </Button>
            </div>
          ) : null}

          {section === "overview" ? (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h1 className="text-2xl font-semibold tracking-tight text-slate-100">
                    Workspace Overview
                  </h1>
                  <p className="text-sm text-slate-400">
                    Live backend capability report, active session frames, and job telemetry.
                  </p>
                </div>
                <Button
                  type="button"
                  onClick={() => setSection("new-processing")}
                  className="bg-sky-400 font-semibold text-slate-950 hover:bg-sky-300"
                >
                  Start New Processing
                </Button>
              </div>

              <div className="grid gap-4 sm:grid-cols-3">
                <Card className="border-border/80 bg-[#0c111c]">
                  <CardHeader className="pb-2">
                    <CardTitle className="flex items-center gap-2 text-xs font-mono text-slate-400 uppercase">
                      <Activity className="size-3.5 text-sky-300" aria-hidden="true" />
                      Backend API
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <p className="text-lg font-semibold text-slate-100 capitalize">
                      {session.backendState}
                    </p>
                    <p className="mt-1 truncate font-mono text-xs text-slate-400">
                      {session.apiBaseUrl}
                    </p>
                  </CardContent>
                </Card>

                <Card className="border-border/80 bg-[#0c111c]">
                  <CardHeader className="pb-2">
                    <CardTitle className="flex items-center gap-2 text-xs font-mono text-slate-400 uppercase">
                      <FileImage className="size-3.5 text-sky-300" aria-hidden="true" />
                      Session Frames
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <p className="text-lg font-semibold text-slate-100">
                      {session.images.length} uploaded
                    </p>
                    <p className="mt-1 text-xs text-slate-400">
                      {session.jobs.length} processing job(s) recorded
                    </p>
                  </CardContent>
                </Card>

                <Card className="border-border/80 bg-[#0c111c]">
                  <CardHeader className="pb-2">
                    <CardTitle className="flex items-center gap-2 text-xs font-mono text-slate-400 uppercase">
                      <Cpu className="size-3.5 text-violet-300" aria-hidden="true" />
                      Tiny U-Net AI Denoiser
                    </CardTitle>
                  </CardHeader>
                  <CardContent>
                    <p className="text-lg font-semibold text-slate-100">
                      {session.capabilities?.denoise_modes?.tiny_unet_n2n?.available
                        ? "Checkpoint Available"
                        : isBackendOffline
                          ? "Unverified (Offline)"
                          : "Checkpoint Unavailable"}
                    </p>
                    <p className="mt-1 text-xs text-slate-400">
                      {session.capabilities?.denoise_modes?.tiny_unet_n2n?.reason ||
                        "Optional Bayer Neighbor2Neighbor denoiser"}
                    </p>
                  </CardContent>
                </Card>
              </div>
            </div>
          ) : null}

          {section === "new-processing" ? (
            <div className="space-y-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h1 className="text-xl font-semibold tracking-tight text-slate-100">
                    Astrophotography Processing Studio
                  </h1>
                  <p className="text-xs text-slate-400">
                    Upload Light &amp; calibration FITS frames, verify telemetry, and run isolated
                    calibration, background modeling, trail removal, and optional denoising.
                  </p>
                </div>
                <Link
                  href="/assistant"
                  className="text-xs font-medium text-violet-300 underline underline-offset-4 hover:text-violet-200"
                >
                  Need help with calibration or metrics?
                </Link>
              </div>

              <FitsUploadZone
                backendOffline={isBackendOffline}
                limits={session.capabilities?.limits}
                uploadProgress={session.uploadProgress}
                uploadingRole={session.uploadingRole}
                uploadError={session.uploadError}
                onDismissError={() => session.setUploadError(null)}
                onUploadFile={session.handleUploadFile}
                onUploadFiles={session.handleUploadFiles}
                sessionSlots={{
                  light: selectedLight,
                  bias: activeBias,
                  dark: activeDark,
                  flat: activeFlat,
                }}
                onRevalidateUpload={session.revalidateUpload}
                onRemoveUpload={session.removeUpload}
              />

              {selectedLight?.classification ? (
                <ImageClassificationCard
                  image={selectedLight}
                  backendOffline={isBackendOffline}
                  onOverrideClassification={session.overrideImageClassification}
                />
              ) : null}

              {selectedLight ? (
                <QualityReportPanel
                  image={selectedLight}
                  backendOffline={isBackendOffline}
                  onRefreshQuality={session.analyzeImageQuality}
                />
              ) : null}

              {selectedLight ? (
                <AdaptiveRoutingPanel
                  image={selectedLight}
                  backendOffline={isBackendOffline}
                  onRefreshDecision={session.refreshAdaptiveDecision}
                  onConfirmDecision={session.confirmAdaptivePlan}
                  onApplyRecommendedConfig={session.applyAdaptiveSuggestion}
                />
              ) : null}

              <div className="grid items-start gap-5 xl:grid-cols-12">
                <div className="space-y-5 xl:col-span-8">
                  <FitsComparisonViewer
                    selectedImage={selectedLight}
                    activeJob={session.activeJob}
                    previewUrls={session.previewUrls}
                    previewLoading={session.previewLoading}
                    backendOffline={isBackendOffline}
                  />
                  <JobStatusResults
                    activeJob={session.activeJob}
                    onCancelJob={session.cancelActiveJob}
                    onDownloadArtifact={session.downloadArtifact}
                  />
                </div>

                <div className="xl:col-span-4">
                  <ProcessingControlsPanel
                    config={session.config}
                    onChange={session.setConfig}
                    capabilities={session.capabilities}
                    images={session.images}
                    selectedLightId={selectedLight?.upload_id ?? null}
                    compatibilityWarnings={session.compatibilityWarnings}
                    backendOffline={isBackendOffline}
                    jobSubmitError={session.jobSubmitError}
                    isSubmittingDisabled={Boolean(isRunningJob)}
                    onSubmitProcess={() => void session.submitJob("process")}
                    onSubmitCalibrate={() => void session.submitJob("calibrate")}
                  />
                </div>
              </div>
            </div>
          ) : null}

          {section === "my-images" ? (
            <div className="space-y-4">
              <div>
                <h1 className="text-xl font-semibold text-slate-100">
                  My Session Images
                </h1>
                <p className="text-xs text-slate-400">
                  All FITS files uploaded under the current session token.
                </p>
              </div>

              {session.images.length === 0 ? (
                <div className="rounded-lg border border-border/80 bg-[#0c111c] p-8 text-center text-sm text-slate-400">
                  No FITS frames uploaded in this session yet. Switch to{" "}
                  <button
                    type="button"
                    onClick={() => setSection("new-processing")}
                    className="text-sky-300 underline"
                  >
                    New Processing
                  </button>{" "}
                  to upload Light or Master frames.
                </div>
              ) : (
                <div className="grid gap-3 md:grid-cols-2">
                  {session.images.map((img) => {
                    const isSelected = img.upload_id === selectedLight?.upload_id;
                    return (
                      <div
                        key={img.upload_id}
                        className="flex flex-col justify-between gap-3 rounded-lg border border-border/80 bg-[#0c111c] p-4"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <p className="truncate font-mono text-sm font-medium text-slate-100">
                              {img.display_filename}
                            </p>
                            <p className="mt-0.5 text-xs text-slate-400">
                              {formatBytes(img.size_bytes)} ·{" "}
                              {img.header_summary.width}×{img.header_summary.height} ·{" "}
                              {img.header_summary.bayerpat ?? "Mono"}
                            </p>
                          </div>
                          <Badge variant="outline" className="font-mono text-[10px]">
                            {img.role.toUpperCase()}
                          </Badge>
                        </div>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span
                            className={
                              img.validation_state === "expired"
                                ? "inline-flex items-center gap-1 text-xs text-amber-300"
                                : "inline-flex items-center gap-1 text-xs text-emerald-300"
                            }
                          >
                            <CheckCircle2 className="size-3.5" aria-hidden="true" />
                            {img.validation_state === "expired"
                              ? "Expired / Re-upload"
                              : img.validation_state === "revalidating"
                                ? "Validating…"
                                : `Valid ${img.detected_format}`}
                          </span>
                          <div className="flex items-center gap-2">
                            <Button
                              type="button"
                              size="sm"
                              variant="outline"
                              disabled={isBackendOffline}
                              onClick={() => void session.revalidateUpload(img.upload_id)}
                              className="h-7 text-xs"
                            >
                              Validate
                            </Button>
                            {img.role === "light" ? (
                              <Button
                                type="button"
                                size="sm"
                                variant={isSelected ? "default" : "outline"}
                                onClick={() => {
                                  session.setSelectedLightId(img.upload_id);
                                  setSection("new-processing");
                                }}
                                className="h-7 text-xs"
                              >
                                {isSelected ? "Selected Light" : "Use in Studio"}
                              </Button>
                            ) : null}
                            <Button
                              type="button"
                              size="sm"
                              variant="outline"
                              onClick={() => session.removeUpload(img.upload_id)}
                              className="h-7 border-red-400/35 text-xs text-red-200 hover:bg-red-500/20"
                            >
                              Remove
                            </Button>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : null}

          {section === "history" ? (
            <div className="space-y-4">
              <div>
                <h1 className="text-xl font-semibold text-slate-100">
                  Processing History
                </h1>
                <p className="text-xs text-slate-400">
                  Select a completed or queued job to inspect its previews, metrics, and artifacts.
                </p>
              </div>

              {session.jobs.length === 0 ? (
                <div className="rounded-lg border border-border/80 bg-[#0c111c] p-8 text-center text-sm text-slate-400">
                  No jobs submitted yet in this browser session.
                </div>
              ) : (
                <div className="space-y-2.5">
                  {session.jobs.map((job) => (
                    <div
                      key={job.job_id}
                      className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-border/80 bg-[#0c111c] px-4 py-3"
                    >
                      <div className="space-y-0.5">
                        <div className="flex items-center gap-2">
                          <History className="size-3.5 text-sky-300" aria-hidden="true" />
                          <span className="font-mono text-xs text-sky-300">
                            {job.job_id}
                          </span>
                          <Badge variant="outline" className="font-mono text-[10px]">
                            {job.status}
                          </Badge>
                        </div>
                        <p className="text-xs text-slate-400">
                          {job.input_filename} · {job.kind} · denoise={job.denoise_mode}
                        </p>
                      </div>
                      <Button
                        type="button"
                        size="sm"
                        variant="outline"
                        onClick={() => {
                          session.selectJob(job.job_id);
                          setSection("new-processing");
                        }}
                        className="h-8 text-xs"
                      >
                        Inspect Job
                      </Button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : null}

          {section === "settings" ? (
            <div className="max-w-xl space-y-4">
              <div className="flex items-center gap-2">
                <Settings2 className="size-5 text-sky-300" aria-hidden="true" />
                <h1 className="text-xl font-semibold text-slate-100">
                  Backend Connection Settings
                </h1>
              </div>

              <div className="space-y-3 rounded-lg border border-border/80 bg-[#0c111c] p-4 text-xs">
                <label className="block space-y-1.5">
                  <span className="font-medium text-slate-200">
                    FastAPI Backend Base URL
                  </span>
                  <input
                    type="url"
                    value={urlDraft}
                    onChange={(e) => setUrlDraft(e.target.value)}
                    placeholder="https://api.your-astroclear-backend.example"
                    className="w-full rounded-md border border-border bg-[#070a10] px-3 py-2 font-mono text-xs text-slate-100"
                  />
                </label>
                <p className="text-slate-400">
                  Configured environment default uses{" "}
                  <code className="font-mono text-slate-300">
                    NEXT_PUBLIC_API_BASE_URL
                  </code>
                  . FITS image processing always executes on the Python backend, never inside
                  Vercel serverless functions.
                </p>
                <Button
                  type="button"
                  onClick={() => {
                    session.setApiBaseUrl(urlDraft.trim());
                    void session.refreshConnection(urlDraft.trim());
                  }}
                  className="h-9 bg-sky-400 font-semibold text-slate-950 hover:bg-sky-300"
                >
                  Apply &amp; Test Backend Connection
                </Button>
              </div>
            </div>
          ) : null}
        </main>
      </div>
    </div>
  );
}
