"""Scientific FITS and calibration processing primitives for AstroClear AI."""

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
from app.processing.stars import StarDetectionResult, detect_stars, estimate_background_noise

__all__ = [
    "BAYER_OFFSETS",
    "CalibrationAuditRecord",
    "CalibrationCompatibilityError",
    "CalibrationEngine",
    "CalibrationResult",
    "CompatibilityReport",
    "FitsValidationError",
    "HotPixelRepairResult",
    "StarDetectionResult",
    "check_calibration_compatibility",
    "debayer_bilinear",
    "detect_and_repair_hot_pixels",
    "detect_bias_pedestal_in_dark",
    "detect_stars",
    "estimate_background_noise",
    "load_fits",
    "merge_rggb_bayer",
    "prepare_master_flat",
    "save_fits",
    "split_rggb_bayer",
    "to_ccd_data",
    "validate_bayer_pattern",
]
