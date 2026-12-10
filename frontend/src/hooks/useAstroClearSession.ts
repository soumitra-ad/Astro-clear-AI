"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  AstroClearApiError,
  checkBackendHealth,
  deleteOrCancelJob,
  downloadArtifactToDisk,
  fetchAuthenticatedArtifactBlob,
  fetchCapabilities,
  fetchJobCompare,
  fetchJobStatus,
  fetchUploadMetadata,
  getApiBaseUrl,
  startCalibrationJob,
  startProcessJob,
  uploadFitsFile,
} from "@/lib/api";
import type {
  BackgroundMethod,
  CapabilitiesResponse,
  DarkMode,
  DenoiseMode,
  FrameRole,
  SessionImageRecord,
  WorkspaceJobRecord,
} from "@/lib/types";

export interface ProcessingConfigState {
  enableCalibration: boolean;
  useDefaultMasters: boolean;
  strictCalibration: boolean;
  darkMode: DarkMode;
  repairHotPixels: boolean;
  biasUploadId: string | null;
  darkUploadId: string | null;
  flatUploadId: string | null;
  enableBackgroundCorrection: boolean;
  backgroundMethod: BackgroundMethod;
  enableTrailDetection: boolean;
  enableTrailRemoval: boolean;
  trailSnrThresh: number;
  denoiseMode: DenoiseMode;
}

export interface PreviewObjectUrls {
  before: string | null;
  after: string | null;
  trailOverlay: string | null;
}

const DEFAULT_CONFIG: ProcessingConfigState = {
  enableCalibration: true,
  useDefaultMasters: true,
  strictCalibration: false,
  darkMode: "auto",
  repairHotPixels: true,
  biasUploadId: null,
  darkUploadId: null,
  flatUploadId: null,
  enableBackgroundCorrection: true,
  backgroundMethod: "poly2",
  enableTrailDetection: true,
  enableTrailRemoval: true,
  trailSnrThresh: 3.8,
  denoiseMode: "off", // Optional AI/denoising must never auto-select
};

function revokeUrls(urls: PreviewObjectUrls) {
  if (urls.before) URL.revokeObjectURL(urls.before);
  if (urls.after) URL.revokeObjectURL(urls.after);
  if (urls.trailOverlay) URL.revokeObjectURL(urls.trailOverlay);
}

export function useAstroClearSession() {
  const [apiBaseUrl, setApiBaseUrl] = useState<string>(() => getApiBaseUrl());
  const [backendState, setBackendState] = useState<
    "checking" | "online" | "offline"
  >("checking");
  const [backendVersion, setBackendVersion] = useState<string | null>(null);
  const [backendMessage, setBackendMessage] = useState<string>(
    "Checking backend connection…",
  );
  const [capabilities, setCapabilities] = useState<CapabilitiesResponse | null>(
    null,
  );

  const [ownerToken, setOwnerToken] = useState<string | null>(null);
  const [images, setImages] = useState<SessionImageRecord[]>([]);
  const [selectedLightId, setSelectedLightId] = useState<string | null>(null);

  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [uploadingRole, setUploadingRole] = useState<FrameRole | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const [config, setConfig] = useState<ProcessingConfigState>(DEFAULT_CONFIG);
  const [jobs, setJobs] = useState<WorkspaceJobRecord[]>([]);
  const [activeJobId, setActiveJobId] = useState<string | null>(null);
  const [jobSubmitError, setJobSubmitError] = useState<string | null>(null);

  const [previewUrls, setPreviewUrls] = useState<PreviewObjectUrls>({
    before: null,
    after: null,
    trailOverlay: null,
  });
  const [previewLoading, setPreviewLoading] = useState(false);

  const previewUrlsRef = useRef<PreviewObjectUrls>(previewUrls);

  useEffect(() => {
    previewUrlsRef.current = previewUrls;
  }, [previewUrls]);

  useEffect(() => {
    return () => {
      revokeUrls(previewUrlsRef.current);
    };
  }, []);

  const probeConnection = useCallback(async (targetUrl: string) => {
    try {
      const [health, caps] = await Promise.all([
        checkBackendHealth(targetUrl),
        fetchCapabilities(targetUrl),
      ]);
      setBackendState("online");
      setBackendVersion(health.version);
      setCapabilities(caps);
      setBackendMessage(`Connected to ${health.service} v${health.version}`);
      if (!caps?.denoise_modes?.tiny_unet_n2n?.available) {
        setConfig((prev) =>
          prev.denoiseMode === "tiny_unet_n2n"
            ? { ...prev, denoiseMode: "off" }
            : prev,
        );
      }
    } catch (err) {
      setBackendState("offline");
      setBackendVersion(null);
      setCapabilities(null);
      setConfig((prev) =>
        prev.denoiseMode === "tiny_unet_n2n"
          ? { ...prev, denoiseMode: "off" }
          : prev,
      );
      const message =
        err instanceof AstroClearApiError
          ? err.message
          : `Backend unreachable at ${targetUrl}.`;
      setBackendMessage(message);
    }
  }, []);

  const refreshConnection = useCallback(
    async (overrideUrl?: string) => {
      const targetUrl = (overrideUrl ?? apiBaseUrl).trim() || getApiBaseUrl();
      setBackendState("checking");
      await probeConnection(targetUrl);
    },
    [apiBaseUrl, probeConnection],
  );

  useEffect(() => {
    const targetUrl = apiBaseUrl.trim() || getApiBaseUrl();
    const timer = window.setTimeout(() => {
      void probeConnection(targetUrl);
    }, 0);
    return () => window.clearTimeout(timer);
  }, [apiBaseUrl, probeConnection]);

  const handleUploadFile = useCallback(
    async (file: File, role: FrameRole) => {
      setUploadError(null);
      const lower = file.name.toLowerCase();
      if (
        !lower.endsWith(".fits") &&
        !lower.endsWith(".fit") &&
        !lower.endsWith(".fts")
      ) {
        setUploadError(
          `Unsupported file extension for "${file.name}". Upload a .fits, .fit, or .fts FITS astronomical frame.`,
        );
        return;
      }

      setUploadingRole(role);
      setUploadProgress(0);
      try {
        const res = await uploadFitsFile(file, role, {
          ownerToken,
          baseUrlOverride: apiBaseUrl,
          onProgress: (pct) => setUploadProgress(pct),
        });

        const nextOwnerToken = ownerToken ?? res.owner_token;
        setOwnerToken(nextOwnerToken);

        let quickMetrics = undefined;
        if (role === "light") {
          try {
            const meta = await fetchUploadMetadata(
              res.upload_id,
              nextOwnerToken,
              apiBaseUrl,
            );
            quickMetrics = meta.quick_metrics;
          } catch {
            // Quick metrics stay optional if metadata summary succeeded
          }
        }

        const record: SessionImageRecord = {
          upload_id: res.upload_id,
          owner_token: nextOwnerToken,
          display_filename: res.display_filename,
          role: res.role,
          size_bytes: res.size_bytes,
          header_summary: res.header_summary,
          quick_metrics: quickMetrics,
          uploaded_at: Date.now(),
        };

        setImages((prev) => [record, ...prev]);

        if (role === "light") {
          setSelectedLightId(res.upload_id);
        } else if (role === "bias") {
          setConfig((prev) => ({ ...prev, biasUploadId: res.upload_id }));
        } else if (role === "dark") {
          setConfig((prev) => ({ ...prev, darkUploadId: res.upload_id }));
        } else if (role === "flat") {
          setConfig((prev) => ({ ...prev, flatUploadId: res.upload_id }));
        }
      } catch (err) {
        const message =
          err instanceof AstroClearApiError
            ? err.message
            : "Upload failed due to an unexpected error.";
        setUploadError(message);
      } finally {
        setUploadingRole(null);
        setUploadProgress(null);
      }
    },
    [apiBaseUrl, ownerToken],
  );

  const loadJobPreviews = useCallback(
    async (job: WorkspaceJobRecord) => {
      if (!job.compare) return;
      setPreviewLoading(true);
      try {
        const [beforeBlob, afterBlob, overlayBlob] = await Promise.all([
          job.available_artifacts.includes("before_preview.png")
            ? fetchAuthenticatedArtifactBlob(
                job.job_id,
                "before_preview.png",
                job.job_token,
                apiBaseUrl,
              ).catch(() => null)
            : Promise.resolve(null),
          job.available_artifacts.includes("after_preview.png")
            ? fetchAuthenticatedArtifactBlob(
                job.job_id,
                "after_preview.png",
                job.job_token,
                apiBaseUrl,
              ).catch(() => null)
            : Promise.resolve(null),
          job.available_artifacts.includes("trail_overlay.png")
            ? fetchAuthenticatedArtifactBlob(
                job.job_id,
                "trail_overlay.png",
                job.job_token,
                apiBaseUrl,
              ).catch(() => null)
            : Promise.resolve(null),
        ]);

        const nextUrls: PreviewObjectUrls = {
          before: beforeBlob ? URL.createObjectURL(beforeBlob) : null,
          after: afterBlob ? URL.createObjectURL(afterBlob) : null,
          trailOverlay: overlayBlob ? URL.createObjectURL(overlayBlob) : null,
        };

        revokeUrls(previewUrlsRef.current);
        setPreviewUrls(nextUrls);
      } finally {
        setPreviewLoading(false);
      }
    },
    [apiBaseUrl],
  );

  const activeJob =
    jobs.find((item) => item.job_id === activeJobId) ?? jobs[0] ?? null;

  useEffect(() => {
    if (
      !activeJob ||
      (activeJob.status !== "queued" && activeJob.status !== "running")
    ) {
      return;
    }

    let cancelled = false;
    const poll = async () => {
      try {
        const statusRes = await fetchJobStatus(
          activeJob.job_id,
          activeJob.job_token,
          apiBaseUrl,
        );
        if (cancelled) return;

        let compareData = activeJob.compare;
        if (statusRes.status === "completed" && !compareData) {
          compareData = await fetchJobCompare(
            activeJob.job_id,
            activeJob.job_token,
            apiBaseUrl,
          );
        }

        if (cancelled) return;

        const updatedJob: WorkspaceJobRecord = {
          ...activeJob,
          status: statusRes.status,
          progress: statusRes.progress,
          stage: statusRes.stage,
          started_at: statusRes.started_at,
          finished_at: statusRes.finished_at,
          available_artifacts: statusRes.available_artifacts,
          error: statusRes.error,
          compare: compareData,
        };

        setJobs((prev) =>
          prev.map((item) =>
            item.job_id === updatedJob.job_id ? updatedJob : item,
          ),
        );

        if (statusRes.status === "completed" && compareData) {
          void loadJobPreviews(updatedJob);
        }
      } catch (err) {
        if (cancelled) return;
        const msg =
          err instanceof AstroClearApiError
            ? err.message
            : "Failed to poll job status.";
        setJobs((prev) =>
          prev.map((item) =>
            item.job_id === activeJob.job_id ? { ...item, error: msg } : item,
          ),
        );
      }
    };

    const timer = window.setInterval(() => {
      void poll();
    }, 900);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJob, apiBaseUrl, loadJobPreviews]);

  const submitJob = useCallback(
    async (kind: "process" | "calibrate") => {
      setJobSubmitError(null);
      if (!selectedLightId || !ownerToken) {
        setJobSubmitError(
          "Upload and select a Light frame first before starting processing.",
        );
        return;
      }

      const selectedImage = images.find(
        (img) => img.upload_id === selectedLightId,
      );

      try {
        const created =
          kind === "calibrate"
            ? await startCalibrationJob(
                {
                  upload_id: selectedLightId,
                  bias_upload_id: config.biasUploadId,
                  dark_upload_id: config.darkUploadId,
                  flat_upload_id: config.flatUploadId,
                  use_default_masters: config.useDefaultMasters,
                  dark_mode: config.darkMode,
                  repair_hot_pixels: config.repairHotPixels,
                  strict_calibration: config.strictCalibration,
                },
                ownerToken,
                apiBaseUrl,
              )
            : await startProcessJob(
                {
                  upload_id: selectedLightId,
                  bias_upload_id: config.biasUploadId,
                  dark_upload_id: config.darkUploadId,
                  flat_upload_id: config.flatUploadId,
                  use_default_masters: config.useDefaultMasters,
                  enable_calibration: config.enableCalibration,
                  strict_calibration: config.strictCalibration,
                  dark_mode: config.darkMode,
                  repair_hot_pixels: config.repairHotPixels,
                  enable_background_correction:
                    config.enableBackgroundCorrection,
                  background_method: config.backgroundMethod,
                  enable_trail_detection: config.enableTrailDetection,
                  enable_trail_removal: config.enableTrailRemoval,
                  trail_snr_thresh: config.trailSnrThresh,
                  denoise_mode: config.denoiseMode,
                },
                ownerToken,
                apiBaseUrl,
              );

        revokeUrls(previewUrlsRef.current);
        setPreviewUrls({ before: null, after: null, trailOverlay: null });

        const newRecord: WorkspaceJobRecord = {
          job_id: created.job_id,
          job_token: created.job_token,
          kind: created.kind,
          input_filename: selectedImage?.display_filename ?? selectedLightId,
          status: created.status,
          progress: 0,
          stage: "queued",
          created_at: Date.now() / 1000,
          started_at: null,
          finished_at: null,
          available_artifacts: [],
          error: null,
          denoise_mode: kind === "calibrate" ? "off" : config.denoiseMode,
        };

        setJobs((prev) => [newRecord, ...prev]);
        setActiveJobId(created.job_id);
      } catch (err) {
        const msg =
          err instanceof AstroClearApiError
            ? err.message
            : "Could not submit job to backend.";
        setJobSubmitError(msg);
      }
    },
    [apiBaseUrl, config, images, ownerToken, selectedLightId],
  );

  const selectJob = useCallback(
    (jobId: string) => {
      setActiveJobId(jobId);
      const found = jobs.find((item) => item.job_id === jobId);
      if (found?.compare) {
        void loadJobPreviews(found);
      } else {
        revokeUrls(previewUrlsRef.current);
        setPreviewUrls({ before: null, after: null, trailOverlay: null });
      }
    },
    [jobs, loadJobPreviews],
  );

  const cancelActiveJob = useCallback(
    async (job: WorkspaceJobRecord) => {
      try {
        const res = await deleteOrCancelJob(
          job.job_id,
          job.job_token,
          apiBaseUrl,
        );
        setJobs((prev) =>
          prev.map((item) =>
            item.job_id === job.job_id
              ? {
                  ...item,
                  status:
                    res.status === "cancelled" ? "cancelled" : item.status,
                  stage: res.status,
                }
              : item,
          ),
        );
      } catch (err) {
        const msg =
          err instanceof AstroClearApiError
            ? err.message
            : "Unable to cancel job.";
        setJobSubmitError(msg);
      }
    },
    [apiBaseUrl],
  );

  const downloadArtifact = useCallback(
    async (job: WorkspaceJobRecord, artifactName: string) => {
      await downloadArtifactToDisk(
        job.job_id,
        artifactName,
        job.job_token,
        apiBaseUrl,
      );
    },
    [apiBaseUrl],
  );

  return {
    apiBaseUrl,
    setApiBaseUrl,
    backendState,
    backendVersion,
    backendMessage,
    capabilities,
    refreshConnection,
    ownerToken,
    images,
    selectedLightId,
    setSelectedLightId,
    uploadProgress,
    uploadingRole,
    uploadError,
    setUploadError,
    handleUploadFile,
    config,
    setConfig,
    jobs,
    activeJob,
    selectJob,
    submitJob,
    cancelActiveJob,
    downloadArtifact,
    jobSubmitError,
    previewUrls,
    previewLoading,
  };
}
