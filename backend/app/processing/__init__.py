"""Scientific FITS, calibration, and classical restoration processing primitives for AstroClear AI."""

from app.processing.background import (
    BackgroundResult,
    build_star_and_nebula_mask,
    correct_background,
    fit_robust_background_2d,
    measure_plane_gradient,
)
from app.processing.bayer import (
    BAYER_OFFSETS,
    debayer_bilinear,
    merge_rggb_bayer,
    split_rggb_bayer,
    validate_bayer_pattern,
)
from app.processing.calibrator import (
    CalibrationAuditRecord,
    CalibrationEngine,
    CalibrationResult,
    prepare_master_flat,
)
from app.processing.compatibility import (
    CalibrationCompatibilityError,
    CompatibilityReport,
    check_calibration_compatibility,
    detect_bias_pedestal_in_dark,
)
from app.processing.fits_io import FitsValidationError, load_fits, save_fits, to_ccd_data
from app.processing.hot_pixels import HotPixelRepairResult, detect_and_repair_hot_pixels
from app.processing.metrics import PreservationMetrics, compute_preservation_metrics
from app.processing.pipeline import AstroClearPipeline, PipelineConfig, PipelineRunResult
from app.processing.stars import StarDetectionResult, detect_stars, estimate_background_noise
from app.processing.trails import (
    TrailCandidate,
    TrailDetectionResult,
    TrailRemovalResult,
    detect_and_mask_trails,
    inpaint_trail_mask,
)

__all__ = [
    "AstroClearPipeline",
    "BAYER_OFFSETS",
    "BackgroundResult",
    "CalibrationAuditRecord",
    "CalibrationCompatibilityError",
    "CalibrationEngine",
    "CalibrationResult",
    "CompatibilityReport",
    "FitsValidationError",
    "HotPixelRepairResult",
    "PipelineConfig",
    "PipelineRunResult",
    "PreservationMetrics",
    "StarDetectionResult",
    "TrailCandidate",
    "TrailDetectionResult",
    "TrailRemovalResult",
    "build_star_and_nebula_mask",
    "check_calibration_compatibility",
    "compute_preservation_metrics",
    "correct_background",
    "debayer_bilinear",
    "detect_and_mask_trails",
    "detect_and_repair_hot_pixels",
    "detect_bias_pedestal_in_dark",
    "detect_stars",
    "estimate_background_noise",
    "fit_robust_background_2d",
    "inpaint_trail_mask",
    "load_fits",
    "measure_plane_gradient",
    "merge_rggb_bayer",
    "prepare_master_flat",
    "save_fits",
    "split_rggb_bayer",
    "to_ccd_data",
    "validate_bayer_pattern",
]
