"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AstroClearApiError,
  checkBackendHealth,
  confirmAdaptiveDecision,
  deleteOrCancelJob,
  downloadArtifactToDisk,
  fetchAdaptiveDecision,
  fetchAuthenticatedArtifactBlob,
  fetchCapabilities,
  fetchJobCompare,
  fetchJobStatus,
  fetchUploadMetadata,
  fetchUploadQuality,
  getApiBaseUrl,
  overrideUploadClassification,
  startCalibrationJob,
  startProcessJob,
  uploadFitsFile,
  validateUploadById,
} from "@/lib/api";
import type {
  AdaptiveDecision,
  BackgroundMethod,
  CapabilitiesResponse,
  DarkMode,
  DenoiseMode,
  EnhancementMode,
  FrameRole,
  ImageCategory,
  PhotographicCustomParams,
  PipelineKind,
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
  photographicMode: EnhancementMode;
  photographicParams: PhotographicCustomParams;
}

export interface PreviewObjectUrls {
  before: string | null;
  after: string | null;
  trailOverlay: string | null;
}

const DEFAULT_PHOTO_PARAMS: PhotographicCustomParams = {
  noise_reduction: true,
  noise_strength: 0.35,
  background_correction: true,
  background_strength: 0.45,
  exposure_adjustment: true,
  exposure_strength: 0.30,
  color_balance: true,
  color_strength: 0.30,
  contrast_enhancement: true,
  contrast_strength: 0.25,
  sharpening: false,
  sharpen_strength: 0.18,
};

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
  denoiseMode: "off", // Optional AI denoising defaults strictly to OFF
  photographicMode: "conservative",
  photographicParams: { ...DEFAULT_PHOTO_PARAMS },
};

const POLL_INTERVAL_MS = 1500;
const MAX_CONSECUTIVE_POLL_ERRORS = 6;

function revokeUrls(urls: PreviewObjectUrls) {
  if (urls.before) URL.revokeObjectURL(urls.before);
  if (urls.after) URL.revokeObjectURL(urls.after);
  if (urls.trailOverlay) URL.revokeObjectURL(urls.trailOverlay);
}

function isTokenOrExpiryStatus(status: number): boolean {
  return status === 401 || status === 403 || status === 404;
}

export function computeCompatibilityWarnings(
  light: SessionImageRecord | null,
  bias: SessionImageRecord | null,
  dark: SessionImageRecord | null,
  flat: SessionImageRecord | null,
  config: ProcessingConfigState,
): string[] {
  if (!light || !config.enableCalibration) return [];
  const warnings: string[] = [];
  const lh = light.header_summary;

  const checkCommon = (label: string, master: SessionImageRecord) => {
    const mh = master.header_summary;
    if (mh.width !== lh.width || mh.height !== lh.height) {
      warnings.push(
        `${label} dimensions (${mh.width}×${mh.height}) do not match Light (${lh.width}×${lh.height}); calibration will reject it cleanly.`,
      );
    }
    if (
      lh.bayerpat &&
      mh.bayerpat &&
      lh.bayerpat.toUpperCase() !== mh.bayerpat.toUpperCase()
    ) {
      warnings.push(
        `${label} Bayer pattern (${mh.bayerpat}) differs from Light (${lh.bayerpat}).`,
      );
    }
    if (lh.gain !== null && mh.gain !== null && lh.gain !== mh.gain) {
      warnings.push(
        `${label} GAIN (${mh.gain}) differs from Light GAIN (${lh.gain}).`,
      );
    }
    if (lh.offset !== null && mh.offset !== null && lh.offset !== mh.offset) {
      warnings.push(
        `${label} OFFSET (${mh.offset}) differs from Light OFFSET (${lh.offset}).`,
      );
    }
  };

  if (bias) {
    checkCommon("Master Bias", bias);
    if (
      lh.ccd_temp_c !== null &&
      bias.header_summary.ccd_temp_c !== null &&
      Math.abs(lh.ccd_temp_c - bias.header_summary.ccd_temp_c) > 2.5
    ) {
      warnings.push(
        `Master Bias sensor temp (${bias.header_summary.ccd_temp_c}°C) differs from Light (${lh.ccd_temp_c}°C). Pedestal check will apply safely.`,
      );
    }
  }

  if (dark) {
    checkCommon("Master Dark", dark);
    if (
      lh.ccd_temp_c !== null &&
      dark.header_summary.ccd_temp_c !== null &&
      Math.abs(lh.ccd_temp_c - dark.header_summary.ccd_temp_c) > 2.0
    ) {
      warnings.push(
        `Master Dark temp (${dark.header_summary.ccd_temp_c}°C) differs from Light (${lh.ccd_temp_c}°C) by > 2°C. Pixelwise dark current subtraction may be rejected unless compatible.`,
      );
    }
    if (
      lh.exptime_s !== null &&
      dark.header_summary.exptime_s !== null &&
      Math.abs(lh.exptime_s - dark.header_summary.exptime_s) > 0.5
    ) {
      warnings.push(
        `Master Dark exposure (${dark.header_summary.exptime_s}s) differs from Light (${lh.exptime_s}s).`,
      );
    }
  }

  if (flat) {
    checkCommon("Master Flat", flat);
  }

  if (!bias && !dark && !flat && !config.useDefaultMasters) {
    warnings.push(
      "No master Bias, Dark, or Flat assigned and server default masters are disabled — output will be UNCALIBRATED.",
    );
  }

  return warnings;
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

  // Kept strictly in memory (never exposed in DOM, URLs, logs, or localStorage)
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
  const [isSubmittingJob, setIsSubmittingJob] = useState(false);

  const [previewUrls, setPreviewUrls] = useState<PreviewObjectUrls>({
    before: null,
    after: null,
    trailOverlay: null,
  });
  const [previewLoading, setPreviewLoading] = useState(false);

  const previewUrlsRef = useRef<PreviewObjectUrls>(previewUrls);
  const submitLockRef = useRef(false);
  const consecutivePollErrorsRef = useRef(0);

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

  const handleUploadFiles = useCallback(
    async (incomingFiles: File[], role: FrameRole) => {
      setUploadError(null);
      if (incomingFiles.length === 0) return;

      const maxFiles = capabilities?.limits?.max_files_per_job ?? 2;
      const maxSingleMb = capabilities?.limits?.max_upload_mb ?? 64;
      const maxCombinedMb = capabilities?.limits?.max_combined_upload_mb ?? 64;

      if (incomingFiles.length > maxFiles) {
        setUploadError(
          `Received ${incomingFiles.length} files. Maximum ${maxFiles} image files per processing job are allowed.`,
        );
        return;
      }

      const supportedExts = [
        ".fits",
        ".fit",
        ".fts",
        ".tif",
        ".tiff",
        ".jpg",
        ".jpeg",
        ".png",
      ];
      let combinedBytes = 0;
      for (const file of incomingFiles) {
        const lower = file.name.toLowerCase();
        if (lower.endsWith(".heic") || lower.endsWith(".heif")) {
          setUploadError(
            `Unsupported format for "${file.name}". HEIC/HEIF requires native codecs not bundled in Level 12; export to PNG, JPEG, 16-bit TIFF, or FITS.`,
          );
          return;
        }
        if (lower.endsWith(".dng")) {
          setUploadError(
            `Unsupported format for "${file.name}". Adobe DNG RAW requires LibRaw not bundled in Level 12; convert to 16-bit TIFF or linear FITS.`,
          );
          return;
        }
        if (!supportedExts.some((ext) => lower.endsWith(ext))) {
          setUploadError(
            `Unsupported file extension for "${file.name}". Allowed formats: .fits, .fit, .fts, .tif, .tiff, .jpg, .jpeg, .png.`,
          );
          return;
        }
        if (file.size > maxSingleMb * 1024 * 1024) {
          setUploadError(
            `File "${file.name}" exceeds the ${maxSingleMb} MB individual file limit.`,
          );
          return;
        }
        combinedBytes += file.size;
      }

      if (combinedBytes > maxCombinedMb * 1024 * 1024) {
        setUploadError(
          `Combined size (${(combinedBytes / (1024 * 1024)).toFixed(1)} MB) exceeds the ${maxCombinedMb} MB combined job limit.`,
        );
        return;
      }

      let activeOwnerToken = ownerToken;
      for (let idx = 0; idx < incomingFiles.length; idx += 1) {
        const file = incomingFiles[idx];
        const targetRole: FrameRole =
          idx === 0 ? role : role === "light" ? "dark" : role;
        setUploadingRole(targetRole);
        setUploadProgress(0);
        try {
          const res = await uploadFitsFile(file, targetRole, {
            ownerToken: activeOwnerToken,
            baseUrlOverride: apiBaseUrl,
            onProgress: (pct) => setUploadProgress(pct),
          });

          activeOwnerToken = activeOwnerToken ?? res.owner_token;
          setOwnerToken(activeOwnerToken);

          let quickMetrics = undefined;
          let refreshedHeader = res.header_summary;
          let classification = res.classification ?? undefined;
          try {
            const meta = await fetchUploadMetadata(
              res.upload_id,
              activeOwnerToken,
              apiBaseUrl,
            );
            quickMetrics = meta.quick_metrics;
            refreshedHeader = meta.header_summary;
            if (meta.classification) {
              classification = meta.classification;
            }
          } catch {
            // Keep upload summary even if optional quick telemetry call fails
          }

          const pipelineKind =
            res.pipeline_kind ?? refreshedHeader.pipeline_kind ?? "scientific_fits";
          const detectedFormat =
            res.detected_format ?? refreshedHeader.detected_format ?? "FITS";

          const record: SessionImageRecord = {
            upload_id: res.upload_id,
            display_filename: res.display_filename,
            role: res.role,
            size_bytes: res.size_bytes,
            pipeline_kind: pipelineKind,
            detected_format: detectedFormat,
            header_summary: refreshedHeader,
            quick_metrics: quickMetrics,
            classification,
            quality_report: null,
            quality_loading: targetRole === "light",
            quality_error: null,
            adaptive_decision: null,
            adaptive_loading: targetRole === "light",
            adaptive_error: null,
            validation_state: refreshedHeader.valid ? "valid" : "expired",
            uploaded_at: Date.now(),
          };

          setImages((prev) => [record, ...prev]);

          if (targetRole === "light" && activeOwnerToken) {
            const tok = activeOwnerToken;
            const uid = res.upload_id;
            void fetchUploadQuality(uid, tok, false, apiBaseUrl)
              .then((report) => {
                setImages((prev) =>
                  prev.map((item) =>
                    item.upload_id === uid
                      ? { ...item, quality_report: report, quality_loading: false, quality_error: null }
                      : item,
                  ),
                );
              })
              .catch((qErr) => {
                const msg =
                  qErr instanceof AstroClearApiError
                    ? qErr.message
                    : "Quality analysis unavailable for this upload.";
                setImages((prev) =>
                  prev.map((item) =>
                    item.upload_id === uid
                      ? { ...item, quality_loading: false, quality_error: msg }
                      : item,
                  ),
                );
              })
              .finally(() => {
                void fetchAdaptiveDecision(uid, tok, false, apiBaseUrl)
                  .then((dec) => {
                    setImages((prev) =>
                      prev.map((item) =>
                        item.upload_id === uid
                          ? { ...item, adaptive_decision: dec, adaptive_loading: false, adaptive_error: null }
                          : item,
                      ),
                    );
                  })
                  .catch((aErr) => {
                    const msg =
                      aErr instanceof AstroClearApiError
                        ? aErr.message
                        : "Adaptive routing preview unavailable.";
                    setImages((prev) =>
                      prev.map((item) =>
                        item.upload_id === uid
                          ? { ...item, adaptive_loading: false, adaptive_error: msg }
                          : item,
                      ),
                    );
                  });
              });
          }

          if (targetRole === "light") {
            setSelectedLightId(res.upload_id);
            if (pipelineKind === "photographic") {
              setConfig((prev) => ({
                ...prev,
                enableCalibration: false,
                useDefaultMasters: false,
                biasUploadId: null,
                darkUploadId: null,
                flatUploadId: null,
                denoiseMode:
                  prev.denoiseMode === "tiny_unet_n2n"
                    ? "off"
                    : prev.denoiseMode,
              }));
            }
          } else if (targetRole === "bias") {
            setConfig((prev) => ({ ...prev, biasUploadId: res.upload_id }));
          } else if (targetRole === "dark") {
            setConfig((prev) => ({ ...prev, darkUploadId: res.upload_id }));
          } else if (targetRole === "flat") {
            setConfig((prev) => ({ ...prev, flatUploadId: res.upload_id }));
          }
        } catch (err) {
          if (err instanceof AstroClearApiError && isTokenOrExpiryStatus(err.status)) {
            setUploadError(
              "Session ownership token could not be verified or expired on backend. Cleared session token — retry upload to start a fresh session.",
            );
            setOwnerToken(null);
          } else {
            const message =
              err instanceof AstroClearApiError
                ? err.message
                : "Upload failed due to an unexpected error.";
            setUploadError(message);
          }
          break;
        } finally {
          setUploadingRole(null);
          setUploadProgress(null);
        }
      }
    },
    [apiBaseUrl, capabilities, ownerToken],
  );

  const handleUploadFile = useCallback(
    async (file: File, role: FrameRole) => {
      await handleUploadFiles([file], role);
    },
    [handleUploadFiles],
  );

  const revalidateUpload = useCallback(
    async (uploadId: string) => {
      if (!ownerToken) return;
      setUploadError(null);
      setImages((prev) =>
        prev.map((item) =>
          item.upload_id === uploadId
            ? { ...item, validation_state: "revalidating" }
            : item,
        ),
      );
      try {
        const res = await validateUploadById(uploadId, ownerToken, apiBaseUrl);
        setImages((prev) =>
          prev.map((item) =>
            item.upload_id === uploadId
              ? {
                  ...item,
                  header_summary: res.summary,
                  validation_state: res.valid ? "valid" : "expired",
                }
              : item,
          ),
        );
      } catch (err) {
        if (err instanceof AstroClearApiError && isTokenOrExpiryStatus(err.status)) {
          setImages((prev) =>
            prev.map((item) =>
              item.upload_id === uploadId
                ? { ...item, validation_state: "expired" }
                : item,
            ),
          );
          setUploadError(
            "This uploaded frame expired (TTL exceeded) or belongs to a different session. Please upload it again.",
          );
        } else {
          setUploadError(
            err instanceof AstroClearApiError
              ? err.message
              : "Re-validation failed.",
          );
        }
      }
    },
    [apiBaseUrl, ownerToken],
  );

  const removeUpload = useCallback(
    (uploadId: string) => {
      setImages((prev) => {
        const remaining = prev.filter((item) => item.upload_id !== uploadId);
        if (selectedLightId === uploadId) {
          const nextLight = remaining.find((i) => i.role === "light");
          setSelectedLightId(nextLight ? nextLight.upload_id : null);
        }
        return remaining;
      });
      setConfig((prev) => ({
        ...prev,
        biasUploadId: prev.biasUploadId === uploadId ? null : prev.biasUploadId,
        darkUploadId: prev.darkUploadId === uploadId ? null : prev.darkUploadId,
        flatUploadId: prev.flatUploadId === uploadId ? null : prev.flatUploadId,
      }));
    },
    [selectedLightId],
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
      consecutivePollErrorsRef.current = 0;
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
        consecutivePollErrorsRef.current = 0;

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
        if (err instanceof AstroClearApiError && isTokenOrExpiryStatus(err.status)) {
          setJobs((prev) =>
            prev.map((item) =>
              item.job_id === activeJob.job_id
                ? {
                    ...item,
                    status: "failed",
                    stage: "expired_or_unauthorized",
                    error:
                      "Job record expired on the server (TTL reached) or access token was rejected.",
                  }
                : item,
            ),
          );
          return;
        }

        consecutivePollErrorsRef.current += 1;
        if (consecutivePollErrorsRef.current >= MAX_CONSECUTIVE_POLL_ERRORS) {
          const msg =
            err instanceof AstroClearApiError
              ? err.message
              : "Lost contact with backend while polling job status.";
          setJobs((prev) =>
            prev.map((item) =>
              item.job_id === activeJob.job_id
                ? { ...item, status: "failed", stage: "connection_lost", error: msg }
                : item,
            ),
          );
        }
      }
    };

    const timer = window.setInterval(() => {
      void poll();
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [activeJob, apiBaseUrl, loadJobPreviews]);

  const submitJob = useCallback(
    async (kind: "process" | "calibrate") => {
      if (submitLockRef.current) return;
      submitLockRef.current = true;
      setIsSubmittingJob(true);
      setJobSubmitError(null);

      try {
        if (!selectedLightId || !ownerToken) {
          setJobSubmitError(
            "Upload and select a Light frame first before starting processing.",
          );
          return;
        }

        const selectedImage = images.find(
          (img) => img.upload_id === selectedLightId,
        );
        const isPhotographic = selectedImage?.pipeline_kind === "photographic";

        if (kind === "calibrate" && isPhotographic) {
          setJobSubmitError(
            "FITS calibration applies only to linear FITS/FIT/FTS captures, not photographic JPEG/PNG/TIFF files.",
          );
          return;
        }

        const attachedRefs = [
          selectedLightId,
          ...(isPhotographic
            ? []
            : [config.biasUploadId, config.darkUploadId, config.flatUploadId]),
        ].filter((id): id is string => Boolean(id));
        const uniqueAttached = Array.from(new Set(attachedRefs));
        const maxFiles = capabilities?.limits?.max_files_per_job ?? 2;
        if (kind === "process" && uniqueAttached.length > maxFiles) {
          setJobSubmitError(
            `Maximum ${maxFiles} image files per processing job (${uniqueAttached.length} selected). Unassign an extra calibration master first.`,
          );
          return;
        }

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
                  bias_upload_id: isPhotographic ? null : config.biasUploadId,
                  dark_upload_id: isPhotographic ? null : config.darkUploadId,
                  flat_upload_id: isPhotographic ? null : config.flatUploadId,
                  use_default_masters: isPhotographic
                    ? false
                    : config.useDefaultMasters,
                  enable_calibration: isPhotographic
                    ? false
                    : config.enableCalibration,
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
                  enforce_adaptive_confirmation: Boolean(selectedImage?.adaptive_decision),
                  photographic_mode: isPhotographic ? config.photographicMode : "conservative",
                  photographic_params:
                    isPhotographic && config.photographicMode === "custom"
                      ? config.photographicParams
                      : null,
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
        if (err instanceof AstroClearApiError && isTokenOrExpiryStatus(err.status)) {
          setJobSubmitError(
            "Selected upload expired on the backend or belongs to another session. Re-upload the frame and try again.",
          );
          if (selectedLightId) {
            setImages((prev) =>
              prev.map((item) =>
                item.upload_id === selectedLightId
                  ? { ...item, validation_state: "expired" }
                  : item,
              ),
            );
          }
        } else {
          const msg =
            err instanceof AstroClearApiError
              ? err.message
              : "Could not submit job to backend.";
          setJobSubmitError(msg);
        }
      } finally {
        submitLockRef.current = false;
        setIsSubmittingJob(false);
      }
    },
    [apiBaseUrl, capabilities, config, images, ownerToken, selectedLightId],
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

  const selectedLight =
    images.find((i) => i.upload_id === selectedLightId) ??
    images.find((i) => i.role === "light") ??
    null;

  const analyzeImageQuality = useCallback(
    async (uploadId: string, refresh = true) => {
      if (!ownerToken) return;
      setImages((prev) =>
        prev.map((item) =>
          item.upload_id === uploadId
            ? { ...item, quality_loading: true, quality_error: null }
            : item,
        ),
      );
      try {
        const report = await fetchUploadQuality(uploadId, ownerToken, refresh, apiBaseUrl);
        setImages((prev) =>
          prev.map((item) =>
            item.upload_id === uploadId
              ? { ...item, quality_report: report, quality_loading: false, quality_error: null }
              : item,
          ),
        );
      } catch (err) {
        const message =
          err instanceof AstroClearApiError ? err.message : "Quality analysis failed.";
        setImages((prev) =>
          prev.map((item) =>
            item.upload_id === uploadId
              ? { ...item, quality_loading: false, quality_error: message }
              : item,
          ),
        );
      }
    },
    [apiBaseUrl, ownerToken],
  );

  const refreshAdaptiveDecision = useCallback(
    async (uploadId: string, refresh = true) => {
      if (!ownerToken) return;
      setImages((prev) =>
        prev.map((item) =>
          item.upload_id === uploadId
            ? { ...item, adaptive_loading: true, adaptive_error: null }
            : item,
        ),
      );
      try {
        const dec = await fetchAdaptiveDecision(uploadId, ownerToken, refresh, apiBaseUrl);
        setImages((prev) =>
          prev.map((item) =>
            item.upload_id === uploadId
              ? { ...item, adaptive_decision: dec, adaptive_loading: false, adaptive_error: null }
              : item,
          ),
        );
      } catch (err) {
        const msg =
          err instanceof AstroClearApiError ? err.message : "Adaptive decision failed.";
        setImages((prev) =>
          prev.map((item) =>
            item.upload_id === uploadId
              ? { ...item, adaptive_loading: false, adaptive_error: msg }
              : item,
          ),
        );
      }
    },
    [apiBaseUrl, ownerToken],
  );

  const confirmAdaptivePlan = useCallback(
    async (
      uploadId: string,
      selectedPipeline?: PipelineKind | null,
      note?: string,
    ) => {
      if (!ownerToken) return;
      setImages((prev) =>
        prev.map((item) =>
          item.upload_id === uploadId
            ? { ...item, adaptive_loading: true, adaptive_error: null }
            : item,
        ),
      );
      try {
        const updated = await confirmAdaptiveDecision(
          uploadId,
          ownerToken,
          {
            confirm: true,
            selected_pipeline: selectedPipeline ?? null,
            acknowledged_warnings: true,
            note: note ?? null,
          },
          apiBaseUrl,
        );
        setImages((prev) =>
          prev.map((item) =>
            item.upload_id === uploadId
              ? { ...item, adaptive_decision: updated, adaptive_loading: false, adaptive_error: null }
              : item,
          ),
        );
      } catch (err) {
        const msg =
          err instanceof AstroClearApiError ? err.message : "Confirmation could not be recorded.";
        setImages((prev) =>
          prev.map((item) =>
            item.upload_id === uploadId
              ? { ...item, adaptive_loading: false, adaptive_error: msg }
              : item,
          ),
        );
      }
    },
    [apiBaseUrl, ownerToken],
  );

  const applyAdaptiveSuggestion = useCallback(
    (decision: AdaptiveDecision) => {
      const cfg = decision.suggested_process_config || {};
      const isPhoto = decision.actual_pipeline_kind === "photographic";
      setConfig((prev) => ({
        ...prev,
        enableCalibration: isPhoto ? false : Boolean(cfg.enable_calibration ?? prev.enableCalibration),
        useDefaultMasters: isPhoto ? false : prev.useDefaultMasters,
        biasUploadId: isPhoto ? null : prev.biasUploadId,
        darkUploadId: isPhoto ? null : prev.darkUploadId,
        flatUploadId: isPhoto ? null : prev.flatUploadId,
        enableBackgroundCorrection: Boolean(
          cfg.enable_background_correction ?? prev.enableBackgroundCorrection,
        ),
        backgroundMethod:
          cfg.background_method === "poly3" || cfg.background_method === "rbf"
            ? cfg.background_method
            : "poly2",
        enableTrailDetection: Boolean(
          cfg.enable_trail_detection ?? prev.enableTrailDetection,
        ),
        enableTrailRemoval: Boolean(
          cfg.enable_trail_removal ?? prev.enableTrailRemoval,
        ),
        denoiseMode: "off", // Keep safe scientific default until user opts in manually
      }));
    },
    [],
  );

  const overrideImageClassification = useCallback(
    async (uploadId: string, category: ImageCategory, reason?: string) => {
      if (!ownerToken) {
        throw new Error("Session token unavailable for overriding classification.");
      }
      const updated = await overrideUploadClassification(
        uploadId,
        category,
        ownerToken,
        reason,
        apiBaseUrl,
      );
      setImages((prev) =>
        prev.map((item) =>
          item.upload_id === uploadId
            ? { ...item, classification: updated, quality_report: null, adaptive_decision: null }
            : item,
        ),
      );
      await analyzeImageQuality(uploadId, true);
      await refreshAdaptiveDecision(uploadId, true);
    },
    [analyzeImageQuality, apiBaseUrl, ownerToken, refreshAdaptiveDecision],
  );

  const compatibilityWarnings = useMemo(() => {
    const bias = images.find((i) => i.upload_id === config.biasUploadId) ?? null;
    const dark = images.find((i) => i.upload_id === config.darkUploadId) ?? null;
    const flat = images.find((i) => i.upload_id === config.flatUploadId) ?? null;
    return computeCompatibilityWarnings(selectedLight, bias, dark, flat, config);
  }, [images, selectedLight, config]);

  return {
    apiBaseUrl,
    setApiBaseUrl,
    backendState,
    backendVersion,
    backendMessage,
    capabilities,
    refreshConnection,
    images,
    selectedLightId,
    setSelectedLightId,
    selectedLight,
    uploadProgress,
    uploadingRole,
    uploadError,
    setUploadError,
    handleUploadFile,
    handleUploadFiles,
    analyzeImageQuality,
    refreshAdaptiveDecision,
    confirmAdaptivePlan,
    applyAdaptiveSuggestion,
    overrideImageClassification,
    revalidateUpload,
    removeUpload,
    config,
    setConfig,
    compatibilityWarnings,
    jobs,
    activeJob,
    selectJob,
    submitJob,
    isSubmittingJob,
    cancelActiveJob,
    downloadArtifact,
    jobSubmitError,
    previewUrls,
    previewLoading,
  };
}
