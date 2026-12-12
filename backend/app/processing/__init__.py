"""Scientific FITS, calibration, and classical restoration primitives (lazy-loaded)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BackgroundResult": ("app.processing.background", "BackgroundResult"),
    "build_star_and_nebula_mask": ("app.processing.background", "build_star_and_nebula_mask"),
    "correct_background": ("app.processing.background", "correct_background"),
    "fit_robust_background_2d": ("app.processing.background", "fit_robust_background_2d"),
    "measure_plane_gradient": ("app.processing.background", "measure_plane_gradient"),
    "BAYER_OFFSETS": ("app.processing.bayer", "BAYER_OFFSETS"),
    "debayer_bilinear": ("app.processing.bayer", "debayer_bilinear"),
    "merge_rggb_bayer": ("app.processing.bayer", "merge_rggb_bayer"),
    "split_rggb_bayer": ("app.processing.bayer", "split_rggb_bayer"),
    "validate_bayer_pattern": ("app.processing.bayer", "validate_bayer_pattern"),
    "CalibrationAuditRecord": ("app.processing.calibrator", "CalibrationAuditRecord"),
    "CalibrationEngine": ("app.processing.calibrator", "CalibrationEngine"),
    "CalibrationResult": ("app.processing.calibrator", "CalibrationResult"),
    "prepare_master_flat": ("app.processing.calibrator", "prepare_master_flat"),
    "CalibrationCompatibilityError": ("app.processing.compatibility", "CalibrationCompatibilityError"),
    "CompatibilityReport": ("app.processing.compatibility", "CompatibilityReport"),
    "check_calibration_compatibility": ("app.processing.compatibility", "check_calibration_compatibility"),
    "detect_bias_pedestal_in_dark": ("app.processing.compatibility", "detect_bias_pedestal_in_dark"),
    "FitsValidationError": ("app.processing.fits_io", "FitsValidationError"),
    "load_fits": ("app.processing.fits_io", "load_fits"),
    "save_fits": ("app.processing.fits_io", "save_fits"),
    "to_ccd_data": ("app.processing.fits_io", "to_ccd_data"),
    "HotPixelRepairResult": ("app.processing.hot_pixels", "HotPixelRepairResult"),
    "detect_and_repair_hot_pixels": ("app.processing.hot_pixels", "detect_and_repair_hot_pixels"),
    "PreservationMetrics": ("app.processing.metrics", "PreservationMetrics"),
    "compute_preservation_metrics": ("app.processing.metrics", "compute_preservation_metrics"),
    "AstroClearPipeline": ("app.processing.pipeline", "AstroClearPipeline"),
    "PipelineConfig": ("app.processing.pipeline", "PipelineConfig"),
    "PipelineRunResult": ("app.processing.pipeline", "PipelineRunResult"),
    "StarDetectionResult": ("app.processing.stars", "StarDetectionResult"),
    "detect_stars": ("app.processing.stars", "detect_stars"),
    "estimate_background_noise": ("app.processing.stars", "estimate_background_noise"),
    "TrailCandidate": ("app.processing.trails", "TrailCandidate"),
    "TrailDetectionResult": ("app.processing.trails", "TrailDetectionResult"),
    "TrailRemovalResult": ("app.processing.trails", "TrailRemovalResult"),
    "detect_and_mask_trails": ("app.processing.trails", "detect_and_mask_trails"),
    "inpaint_trail_mask": ("app.processing.trails", "inpaint_trail_mask"),
}

if TYPE_CHECKING:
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

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
