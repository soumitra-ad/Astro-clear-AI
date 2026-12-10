"""Configurable 7-stage scientific calibration and classical restoration pipeline."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits

from app.processing.background import BackgroundResult, correct_background
from app.processing.calibrator import CalibrationEngine, CalibrationResult
from app.processing.fits_io import load_fits, save_fits
from app.processing.metrics import PreservationMetrics, compute_preservation_metrics
from app.processing.trails import TrailDetectionResult, TrailRemovalResult, detect_and_mask_trails, inpaint_trail_mask


@dataclass
class PipelineConfig:
    """Independent toggles and parameters for each processing stage."""

    enable_calibration: bool = True
    strict_calibration: bool = False
    enable_background_correction: bool = True
    background_method: str = "poly2"
    background_target_pedestal: float | None = None
    clip_negative: bool = False
    enable_trail_detection: bool = True
    enable_trail_removal: bool = True
    trail_snr_thresh: float = 3.8
    trail_min_length_px: float = 240.0
    enable_quality_assessment: bool = True


@dataclass
class PipelineRunResult:
    """Complete outputs, intermediate scientific buffers, and provenance audit."""

    calibration_status: str  # FULLY_CALIBRATED | PARTIALLY_CALIBRATED | UNCALIBRATED
    calibrated_data: np.ndarray
    restored_data: np.ndarray
    header: fits.Header
    background_model: np.ndarray | None
    trail_mask: np.ndarray | None
    reconstructed_mask: np.ndarray | None
    calibration_result: CalibrationResult | None
    background_result: BackgroundResult | None
    trail_detection: TrailDetectionResult | None
    trail_removal: TrailRemovalResult | None
    preservation_metrics: PreservationMetrics | None
    audit_report: dict[str, Any] = field(default_factory=dict)
    output_paths: dict[str, str] = field(default_factory=dict)


def _classify_calibration_status(cal_res: CalibrationResult | None) -> str:
    if cal_res is None:
        return "UNCALIBRATED"
    steps = cal_res.audit.applied_steps
    has_pedestal = cal_res.audit.pedestal_source != "none"
    has_flat = any("flat_division" in s for s in steps)
    has_dark = cal_res.audit.dark_current_subtracted
    if has_dark and has_pedestal and has_flat:
        return "FULLY_CALIBRATED"
    if has_pedestal or has_flat or cal_res.audit.hot_pixel_count > 0:
        return "PARTIALLY_CALIBRATED"
    return "UNCALIBRATED"


class AstroClearPipeline:
    """Modular pipeline orchestrating validation, calibration, background, trails, metrics, and outputs."""

    def __init__(self, calibrator: CalibrationEngine | None = None) -> None:
        self.calibrator = calibrator

    def process_array(
        self,
        raw_data: np.ndarray,
        header: fits.Header,
        config: PipelineConfig | None = None,
        source_path: Path | None = None,
        output_dir: Path | None = None,
        stem: str = "frame",
    ) -> PipelineRunResult:
        t0 = time.time()
        cfg = config or PipelineConfig()
        bayerpat = str(header.get("BAYERPAT", "RGGB")).strip() or "RGGB"
        is_bayer = raw_data.ndim == 2 and bool(bayerpat)

        # Stage 2: Calibration (optional, non-mutating)
        cal_res: CalibrationResult | None = None
        if cfg.enable_calibration and self.calibrator is not None and raw_data.ndim == 2:
            cal_res = self.calibrator.calibrate_array(
                raw_data,
                header,
                strict_incompatible=cfg.strict_calibration,
                measure_stars=False,
            )
            calibrated = cal_res.calibrated_bayer.copy()
            work_hdr = cal_res.header.copy()
        else:
            calibrated = raw_data.astype(np.float32, copy=True)
            work_hdr = header.copy()

        cal_status = _classify_calibration_status(cal_res)
        work = calibrated.copy()
        work_hdr["CALSTAT"] = (cal_status, "AstroClear calibration completeness status")

        # Stage 3: Background estimation & correction
        bg_res: BackgroundResult | None = None
        bg_model: np.ndarray | None = None
        if cfg.enable_background_correction:
            bg_res = correct_background(
                work,
                is_bayer=is_bayer,
                bayerpat=bayerpat,
                method=cfg.background_method,
                target_pedestal=cfg.background_target_pedestal,
                clip_negative=cfg.clip_negative,
            )
            work = bg_res.corrected
            bg_model = bg_res.background_model
            work_hdr.add_history(f"AstroClear BG: {cfg.background_method} gradient correction")

        # Stage 4: Satellite & aircraft trail detection
        trail_det: TrailDetectionResult | None = None
        trail_mask: np.ndarray | None = None
        if cfg.enable_trail_detection:
            trail_det = detect_and_mask_trails(
                work,
                is_bayer=is_bayer,
                bayerpat=bayerpat,
                snr_thresh=cfg.trail_snr_thresh,
                min_length_px=cfg.trail_min_length_px,
            )
            trail_mask = trail_det.mask_full

        # Stage 5: Bayer-aware trail removal (inpainting strictly inside detected trail mask)
        trail_rem: TrailRemovalResult | None = None
        reconstructed_mask: np.ndarray | None = None
        if cfg.enable_trail_removal and trail_det is not None and trail_det.trail_detected:
            trail_rem = inpaint_trail_mask(
                work,
                trail_det.mask_full,
                is_bayer=is_bayer,
                bayerpat=bayerpat,
                candidates=trail_det.candidates,
            )
            work = trail_rem.restored_image
            reconstructed_mask = trail_rem.reconstructed_mask
            work_hdr["TRAILCNT"] = (trail_det.trail_count, "Detected satellite/aircraft trail count")
            work_hdr["RECONPX"] = (trail_rem.reconstructed_pixel_count, "Inpainted reconstructed pixel count")
            work_hdr.add_history(
                f"AstroClear Trail: masked={trail_det.trail_count} reconstructed_px={trail_rem.reconstructed_pixel_count}"
            )
        else:
            work_hdr["TRAILCNT"] = (trail_det.trail_count if trail_det else 0, "Detected trail count")
            work_hdr["RECONPX"] = (0, "Inpainted reconstructed pixel count")

        # Stage 6: Quantitative star, noise, gradient & extended-source preservation assessment
        pres_metrics: PreservationMetrics | None = None
        if cfg.enable_quality_assessment:
            pres_metrics = compute_preservation_metrics(
                before_img=calibrated,
                after_img=work,
                is_bayer=is_bayer,
                bayerpat=bayerpat,
                reconstructed_mask=reconstructed_mask,
                source_mask=bg_res.source_mask if bg_res is not None else None,
            )

        elapsed_s = round(time.time() - t0, 3)

        audit_report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed_s,
            "calibration_status": cal_status,
            "config": asdict(cfg),
            "calibration": cal_res.audit.to_dict() if cal_res is not None else None,
            "background": {
                "enabled": cfg.enable_background_correction,
                "method": bg_res.method if bg_res else None,
                "pre_gradient_ptp": bg_res.pre_gradient_ptp if bg_res else None,
                "post_gradient_ptp": bg_res.post_gradient_ptp if bg_res else None,
                "pre_gradient_snr": bg_res.pre_gradient_snr if bg_res else None,
                "post_gradient_snr": bg_res.post_gradient_snr if bg_res else None,
                "channel_medians_before": bg_res.channel_medians_before if bg_res else None,
                "channel_medians_after": bg_res.channel_medians_after if bg_res else None,
            },
            "trail_detection": {
                "enabled": cfg.enable_trail_detection,
                "trail_detected": trail_det.trail_detected if trail_det else False,
                "trail_count": trail_det.trail_count if trail_det else 0,
                "max_confidence": trail_det.max_confidence if trail_det else 0.0,
                "masked_pixel_count": trail_det.masked_pixel_count if trail_det else 0,
                "masked_pct": trail_det.masked_pct if trail_det else 0.0,
                "candidates": [c.to_dict() for c in trail_det.candidates] if trail_det else [],
            },
            "trail_removal": {
                "enabled": cfg.enable_trail_removal,
                "method": trail_rem.method if trail_rem else None,
                "reconstructed_pixel_count": trail_rem.reconstructed_pixel_count if trail_rem else 0,
                "reconstructed_pct": trail_rem.reconstructed_pct if trail_rem else 0.0,
                "per_channel_reconstructed_counts": trail_rem.per_channel_reconstructed_counts if trail_rem else {},
                "reconstructed_regions": trail_rem.reconstructed_regions if trail_rem else [],
                "reconstruction_notice": (
                    "Reconstructed pixels inside trail_mask are harmonically interpolated from local sky and are NOT original observations."
                    if trail_rem and trail_rem.reconstructed_pixel_count > 0
                    else "No pixels reconstructed."
                ),
            },
            "preservation_metrics": pres_metrics.to_dict() if pres_metrics is not None else None,
        }

        # Stage 7: Separate FITS & JSON outputs (never overwriting raw source)
        output_paths: dict[str, str] = {}
        if output_dir is not None:
            out_dir = Path(output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            cal_p = save_fits(out_dir / f"{stem}_calibrated.fits", calibrated, work_hdr, source_path=source_path)
            res_p = save_fits(out_dir / f"{stem}_restored.fits", work, work_hdr, source_path=source_path)
            output_paths["calibrated_fits"] = str(cal_p)
            output_paths["restored_fits"] = str(res_p)
            if bg_model is not None:
                bg_p = save_fits(out_dir / f"{stem}_background_model.fits", bg_model, work_hdr, source_path=source_path)
                output_paths["background_model_fits"] = str(bg_p)
            if trail_mask is not None and np.any(trail_mask):
                tm_p = save_fits(
                    out_dir / f"{stem}_trail_mask.fits",
                    trail_mask.astype(np.float32),
                    work_hdr,
                    source_path=source_path,
                )
                output_paths["trail_mask_fits"] = str(tm_p)
            audit_p = out_dir / f"{stem}_audit.json"
            audit_p.write_text(json.dumps(audit_report, indent=2), encoding="utf-8")
            output_paths["audit_json"] = str(audit_p)

        return PipelineRunResult(
            calibration_status=cal_status,
            calibrated_data=calibrated,
            restored_data=work,
            header=work_hdr,
            background_model=bg_model,
            trail_mask=trail_mask,
            reconstructed_mask=reconstructed_mask,
            calibration_result=cal_res,
            background_result=bg_res,
            trail_detection=trail_det,
            trail_removal=trail_rem,
            preservation_metrics=pres_metrics,
            audit_report=audit_report,
            output_paths=output_paths,
        )

    def process_file(
        self,
        fits_path: Path,
        config: PipelineConfig | None = None,
        output_dir: Path | None = None,
    ) -> PipelineRunResult:
        """Stage 1 (FITS validation) followed by Stages 2–7 without altering raw input."""
        fpath = Path(fits_path)
        data, hdr, _ = load_fits(fpath)
        return self.process_array(
            raw_data=data,
            header=hdr,
            config=config,
            source_path=fpath,
            output_dir=output_dir,
            stem=fpath.stem,
        )
