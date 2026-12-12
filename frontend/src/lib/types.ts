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

export type ImageCategory =
  | "FITS_TELESCOPE"
  | "PROCESSED_TELESCOPE"
  | "MOBILE_ASTROPHOTOGRAPHY"
  | "MOON_PLANETARY"
  | "DEEP_SKY"
  | "UNSUPPORTED_NON_ASTRONOMICAL"
  | "UNKNOWN_REVIEW_REQUIRED";

export type SuggestedPipeline =
  | "scientific_fits_pipeline"
  | "photographic_enhancement_pipeline"
  | "user_confirmation_required"
  | "unsupported";

export interface ClassificationSnapshot {
  classification: ImageCategory;
  confidence: number;
  confidence_basis: string;
  evidence: string[];
  warnings: string[];
  requires_user_confirmation: boolean;
  suggested_pipeline: SuggestedPipeline | string;
  pipeline_rationale: string;
  classifier_version: string;
  visual_cues_used?: Record<string, unknown>;
}

export interface ClassificationEnvelope extends ClassificationSnapshot {
  upload_id?: string;
  overridden: boolean;
  original_classification: ClassificationSnapshot;
  user_override: {
    selected_classification: ImageCategory;
    override_reason?: string | null;
    overridden_at_utc?: string;
  } | null;
}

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

export interface HostedRestrictions {
  is_free_tier: boolean;
  fits_processing_enabled: boolean;
  fits_inspection_enabled: boolean;
  photographic_enhancement_enabled: boolean;
  ai_denoising_enabled: boolean;
  ephemeral_storage: boolean;
  cold_start_expected: boolean;
  cold_start_idle_minutes: number | null;
  max_active_jobs: number;
  memory_budget_mb: number;
  notice: string | null;
}

export interface CapabilitiesResponse {
  denoise_modes: {
    off: DenoiseModeInfo;
    classical_bilateral: DenoiseModeInfo;
    tiny_unet_n2n: DenoiseModeInfo;
  };
  deployment_profile?: "full" | "free";
  hosted_restrictions?: HostedRestrictions;
  supported_formats?: {
    scientific_fits: string[];
    photographic: string[];
  };
  unsupported_formats?: Record<string, string>;
  limits?: BackendLimits;
  classifier?: {
    version: string;
    categories: ImageCategory[];
  };
  quality_analyzer?: {
    version: string;
    paths: string[];
  };
  adaptive_engine?: {
    version: string;
    routes: string[];
  };
  photographic_engine?: {
    version: string;
    modes: EnhancementMode[];
    default_mode: EnhancementMode;
    formats: string[];
  };
}

export type EnhancementMode = "conservative" | "balanced" | "custom";

export interface PhotographicCustomParams {
  noise_reduction: boolean;
  noise_strength: number;
  background_correction: boolean;
  background_strength: number;
  exposure_adjustment: boolean;
  exposure_strength: number;
  color_balance: boolean;
  color_strength: number;
  contrast_enhancement: boolean;
  contrast_strength: number;
  sharpening: boolean;
  sharpen_strength: number;
}

export interface OperationAuditRecord {
  operation_id: string;
  label: string;
  reason: string;
  parameters?: Record<string, unknown>;
}

export type AdaptivePipelineRoute =
  | "scientific_fits"
  | "photographic"
  | "confirmation_required"
  | "rejected";

export interface RecommendedOperation {
  operation_id: string;
  label: string;
  explanation: string;
  evidence: string[];
  expected_benefit: string;
  risk_or_limitation: string;
  supported: boolean;
  requires_confirmation: boolean;
  recommended_enabled: boolean;
  suggested_params: Record<string, unknown>;
}

export interface AdaptiveDecision {
  decision_id: string;
  upload_id: string;
  engine_version: string;
  effective_category: string;
  auto_classification: string;
  classification_confidence: number;
  classification_overridden: boolean;
  detected_format: string;
  actual_pipeline_kind: PipelineKind;
  selected_pipeline: AdaptivePipelineRoute;
  pipeline_label: string;
  routing_rationale: string;
  format_precedence_applied: boolean;
  quality_available: boolean;
  quality_summary: string;
  heuristic_score: number | string | null;
  missing_metric_keys: string[];
  recommended_operations: RecommendedOperation[];
  suggested_process_config: Record<string, unknown>;
  supported_operations: string[];
  unsupported_operations: string[];
  operations_requiring_confirmation?: string[];
  warnings: string[];
  limitations: string[];
  requires_confirmation: boolean;
  confirmation_reasons: string[];
  confirmed_by_user: boolean;
  confirmed_pipeline: AdaptivePipelineRoute | null;
  confirmed_at_utc: string | null;
  confirmation_note: string | null;
  execution_allowed: boolean;
  created_at: string;
}

export type MetricSeverity = "good" | "needs_attention" | "poor" | "not_measurable";
export type ConfidenceLevel = "high" | "medium" | "low" | "unavailable";
export type AnalysisType = "scientific_fits" | "photographic";
export type RecommendationPriority = "high" | "medium" | "low" | "info";

export interface QualityMetric {
  key: string;
  name: string;
  applicable: boolean;
  value: number | string | null;
  numeric_value: number | null;
  unit: string;
  severity: MetricSeverity;
  thresholds: string;
  method: string;
  sample_count: number | null;
  confidence: ConfidenceLevel;
  interpretation: string;
}

export interface HeuristicScoreBreakdown {
  applicable: boolean;
  score_0_to_100: number | string;
  assessment_band: MetricSeverity;
  formula: string;
  weights: Record<string, number>;
  evaluated_metric_keys: string[];
  missing_metric_keys: string[];
  disclaimer: string;
}

export interface QualityRecommendation {
  id: string;
  priority: RecommendationPriority;
  title: string;
  rationale: string;
  suggested_action: string;
}

export interface QualityReport {
  analysis_id: string;
  upload_id: string;
  image_category: string;
  analysis_type: AnalysisType;
  overall_assessment: string;
  heuristic_score: HeuristicScoreBreakdown;
  metrics: QualityMetric[];
  warnings: string[];
  detected_issues: string[];
  recommendations: QualityRecommendation[];
  confidence: "high" | "medium" | "low";
  limitations: string[];
  analyzer_version: string;
  created_at: string;
  runtime_ms: number;
  memory_estimate_mb: number;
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
  classification?: ClassificationEnvelope | null;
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
  classification?: ClassificationEnvelope | null;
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
  enforce_adaptive_confirmation?: boolean;
  photographic_mode?: EnhancementMode;
  photographic_params?: PhotographicCustomParams | null;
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
  processing_mode?: EnhancementMode;
  applied_operations?: OperationAuditRecord[];
  skipped_operations?: OperationAuditRecord[];
  warnings?: string[];
  processing_duration_ms?: number;
  output_validation_status?: string;
  primary_artifact?: string;
  output_artifact_url?: string;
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
  classification?: ClassificationEnvelope;
  quality_report?: QualityReport | null;
  quality_loading?: boolean;
  quality_error?: string | null;
  adaptive_decision?: AdaptiveDecision | null;
  adaptive_loading?: boolean;
  adaptive_error?: string | null;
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
