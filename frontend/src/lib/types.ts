export type FrameRole = "light" | "bias" | "dark" | "flat";

export type DarkMode = "auto" | "pedestal" | "pixelwise" | "off";

export type BackgroundMethod = "poly2" | "poly3" | "rbf";

export type DenoiseMode = "off" | "classical_bilateral" | "tiny_unet_n2n";

export type JobStatusValue =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled";

export type PipelineKind = "scientific_fits" | "photographic";

export type CalibrationStatusValue =
  | "FULLY_CALIBRATED"
  | "PARTIALLY_CALIBRATED"
  | "UNCALIBRATED"
  | "NOT_APPLICABLE";

export interface HealthResponse {
  status: string;
  service: string;
  version: string;
}

export interface DenoiseModeInfo {
  available: boolean;
  description: string;
  checkpoint_path?: string;
  reason?: string;
  model_meta?: {
    arch?: string;
    width?: number;
    params?: number;
    num_train_patches?: number;
    [key: string]: unknown;
  } | null;
}

export interface BackendLimits {
  max_files_per_job: number;
  max_upload_mb: number;
  max_combined_upload_mb: number;
  max_active_jobs_per_user: number;
  max_daily_jobs_per_user: number;
  max_image_width: number;
  max_image_height: number;
  max_image_pixels: number;
  max_processing_memory_mb: number;
  uvicorn_workers: number;
}

export interface CapabilitiesResponse {
  denoise_modes: {
    off: DenoiseModeInfo;
    classical_bilateral: DenoiseModeInfo;
    tiny_unet_n2n: DenoiseModeInfo;
  };
  supported_formats?: {
    scientific_fits: string[];
    photographic: string[];
  };
  unsupported_formats?: Record<string, string>;
  limits?: BackendLimits;
}

export interface HeaderSummary {
  valid: boolean;
  pipeline_kind?: PipelineKind;
  detected_format?: string;
  extension?: string;
  width: number;
  height: number;
  channels: number;
  ndim: number;
  bitpix: number;
  bit_depth?: number | null;
  color_space?: string;
  bayerpat: string | null;
  instrume: string | null;
  telescop: string | null;
  object_hdr: string | null;
  exptime_s: number | null;
  gain: number | null;
  offset: number | null;
  ccd_temp_c: number | null;
  focallen_mm: number | null;
  date_obs: string | null;
  ra_deg: number | null;
  dec_deg: number | null;
  imagetyp: string | null;
  exif_orientation?: number | null;
  orientation_corrected?: boolean;
  icc_profile_present?: boolean;
  icc_profile_name?: string | null;
  estimated_processing_ram_mb?: number;
}

export interface UploadResponse {
  upload_id: string;
  owner_token: string;
  display_filename: string;
  role: FrameRole;
  size_bytes: number;
  pipeline_kind?: PipelineKind;
  detected_format?: string;
  estimated_processing_ram_mb?: number | null;
  header_summary: HeaderSummary;
}

export interface ValidateResponse {
  upload_id: string | null;
  valid: boolean;
  summary: HeaderSummary;
}

export interface QuickMetrics {
  pixel_min: number;
  pixel_max: number;
  pixel_median: number;
  bg_noise_hf: number | null;
  star_count_est: number | null;
}

export interface MetadataResponse {
  upload_id: string;
  display_filename: string;
  role: FrameRole;
  size_bytes: number;
  pipeline_kind?: PipelineKind;
  detected_format?: string;
  header_summary: HeaderSummary;
  quick_metrics: QuickMetrics;
}

export interface CalibrateJobRequest {
  upload_id: string;
  bias_upload_id?: string | null;
  dark_upload_id?: string | null;
  flat_upload_id?: string | null;
  use_default_masters?: boolean;
  dark_mode?: DarkMode;
  repair_hot_pixels?: boolean;
  strict_calibration?: boolean;
}

export interface ProcessJobRequest {
  upload_id: string;
  bias_upload_id?: string | null;
  dark_upload_id?: string | null;
  flat_upload_id?: string | null;
  use_default_masters?: boolean;
  enable_calibration?: boolean;
  strict_calibration?: boolean;
  dark_mode?: DarkMode;
  repair_hot_pixels?: boolean;
  enable_background_correction?: boolean;
  background_method?: BackgroundMethod;
  background_target_pedestal?: number | null;
  enable_trail_detection?: boolean;
  enable_trail_removal?: boolean;
  trail_snr_thresh?: number;
  denoise_mode?: DenoiseMode;
}

export interface JobCreateResponse {
  job_id: string;
  job_token: string;
  kind: "calibrate" | "process";
  status: JobStatusValue;
  status_url: string;
}

export interface JobStatusResponse {
  job_id: string;
  kind: "calibrate" | "process";
  status: JobStatusValue;
  progress: number;
  stage: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  available_artifacts: string[];
  error: string | null;
}

export interface PreservationMetrics {
  star_count_before: number;
  star_count_after: number;
  matched_star_count: number;
  median_star_flux_ratio: number;
  faint_star_flux_ratio: number;
  fwhm_before_px: number;
  fwhm_after_px: number;
  bg_median_before: number;
  bg_median_after: number;
  bg_noise_mad_before: number;
  bg_noise_mad_after: number;
  bg_noise_hf_before: number;
  bg_noise_hf_after: number;
  gradient_ptp_before: number;
  gradient_ptp_after: number;
  gradient_snr_before: number;
  gradient_snr_after: number;
  extended_source_flux_ratio: number;
  reconstructed_pixel_count: number;
  reconstructed_pct: number;
  negative_pixel_count_before: number;
  negative_pixel_count_after: number;
}

export interface CalibrateMetrics {
  before_stars: number | null;
  after_stars: number | null;
  pedestal_subtracted: number | null;
  pedestal_source: string | null;
  hot_pixel_count: number | null;
}

export interface TrailRegion {
  index?: number;
  angle_deg?: number;
  length_px?: number;
  confidence?: number;
  bbox?: [number, number, number, number];
  pixel_count?: number;
  [key: string]: unknown;
}

export interface CompareResponse {
  job_id: string;
  kind: "calibrate" | "process";
  pipeline_kind?: PipelineKind;
  detected_format?: string;
  calibration_status: CalibrationStatusValue | string;
  denoising?: {
    mode: DenoiseMode | string;
    applied: boolean;
    [key: string]: unknown;
  };
  metrics: PreservationMetrics | CalibrateMetrics | Record<string, unknown>;
  reconstructed_regions?: TrailRegion[];
  reconstruction_notice?: string;
  scientific_limitations: string[];
  audit_report: Record<string, unknown>;
  previews: {
    before: string;
    after: string;
    trail_overlay?: string | null;
  };
}

export interface JobDeleteResponse {
  job_id: string;
  status: string;
}

export interface SessionImageRecord {
  upload_id: string;
  display_filename: string;
  role: FrameRole;
  size_bytes: number;
  pipeline_kind: PipelineKind;
  detected_format: string;
  header_summary: HeaderSummary;
  quick_metrics?: QuickMetrics;
  validation_state: "valid" | "revalidating" | "expired";
  uploaded_at: number;
}

export interface WorkspaceJobRecord {
  job_id: string;
  job_token: string;
  kind: "calibrate" | "process";
  input_filename: string;
  status: JobStatusValue;
  progress: number;
  stage: string;
  created_at: number;
  started_at: number | null;
  finished_at: number | null;
  available_artifacts: string[];
  error: string | null;
  denoise_mode: DenoiseMode;
  compare?: CompareResponse;
}
