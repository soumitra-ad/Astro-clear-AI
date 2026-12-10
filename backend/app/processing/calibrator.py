"""Scientific CCD/CMOS calibration engine built on Astropy CCDData and ccdproc."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import astropy.units as u
import ccdproc
import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData

from app.processing.bayer import merge_rggb_bayer, split_rggb_bayer, validate_bayer_pattern
from app.processing.compatibility import (
    CalibrationCompatibilityError,
    CompatibilityReport,
    check_calibration_compatibility,
    detect_bias_pedestal_in_dark,
)
from app.processing.fits_io import FitsValidationError, load_fits, to_ccd_data
from app.processing.hot_pixels import HotPixelRepairResult, detect_and_repair_hot_pixels
from app.processing.stars import StarDetectionResult, detect_stars


@dataclass
class CalibrationAuditRecord:
    """Complete provenance and scientific limitation audit log for a calibrated frame."""

    timestamp_utc: str
    applied_steps: list[str]
    bias_pedestal_included_in_dark: bool
    pedestal_subtracted: float
    bias_subtracted_from_flat: bool
    hot_pixel_count: int
    hot_pixel_per_channel: dict[str, int]
    hot_pixel_sample_yx: list[tuple[int, int]]
    flat_channel_medians_before_norm: dict[str, float]
    scientific_limitations: list[str]
    compatibility: dict[str, Any]
    parameters: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CalibrationResult:
    """Calibrated linear Bayer output, updated FITS header, mask, and audit record."""

    calibrated_bayer: np.ndarray
    header: fits.Header
    hot_pixel_mask: np.ndarray
    audit: CalibrationAuditRecord
    raw_star_metrics: StarDetectionResult | None = None
    calibrated_star_metrics: StarDetectionResult | None = None
    dark_report: CompatibilityReport | None = None
    flat_report: CompatibilityReport | None = None
    bias_report: CompatibilityReport | None = None


def prepare_master_flat(
    master_flat: np.ndarray,
    master_bias: np.ndarray | None = None,
    bias_pedestal: float | None = None,
    bayerpat: str = "RGGB",
    min_gain: float = 0.25,
    max_gain: float = 4.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Subtract bias pedestal from Master_Flat and normalize each Bayer subplane to median 1.0."""
    pat = validate_bayer_pattern(bayerpat)
    flat_ccd = CCDData(master_flat.astype(np.float32, copy=True), unit=u.dimensionless_unscaled)

    bias_subtracted = False
    if master_bias is not None:
        if master_bias.shape != master_flat.shape:
            raise FitsValidationError(
                f"Master_Bias shape {master_bias.shape} does not match Master_Flat shape {master_flat.shape}"
            )
        bias_ccd = CCDData(master_bias.astype(np.float32, copy=False), unit=u.dimensionless_unscaled)
        flat_ccd = ccdproc.subtract_bias(flat_ccd, bias_ccd)
        bias_subtracted = True
    elif bias_pedestal is not None and bias_pedestal > 0.0:
        flat_ccd = CCDData(
            flat_ccd.data - np.float32(bias_pedestal),
            unit=u.dimensionless_unscaled,
        )
        bias_subtracted = True

    clipped = np.clip(flat_ccd.data.astype(np.float32, copy=False), 1e-4, None)
    planes = split_rggb_bayer(clipped, bayerpat=pat)
    channel_medians: dict[str, float] = {}
    norm_planes: dict[str, np.ndarray] = {}

    for ch, pl in planes.items():
        med = float(np.median(pl))
        if med <= 1e-5:
            raise FitsValidationError(
                f"Master_Flat Bayer channel {ch} has near-zero median ({med}) after bias subtraction."
            )
        channel_medians[ch] = round(med, 6)
        norm_planes[ch] = np.clip(pl / np.float32(med), min_gain, max_gain).astype(np.float32)

    flat_norm = merge_rggb_bayer(norm_planes, bayerpat=pat)
    stats = {
        "bias_subtracted": bias_subtracted,
        "channel_medians_before_norm": channel_medians,
        "flat_norm_min": round(float(np.min(flat_norm)), 4),
        "flat_norm_max": round(float(np.max(flat_norm)), 4),
    }
    return flat_norm, stats


class CalibrationEngine:
    """Scientific calibration engine using Astropy CCDData and ccdproc.

    Enforces:
    - Bias-pedestal awareness (never double-subtracts bias when Dark includes it).
    - Strict per-frame compatibility checking (hardware, exposure, temp, optics, hot-pixel overlap).
    - Bayer-domain hot-pixel repair prior to flat-field division.
    - Full audit logging and raw input protection.
    """

    def __init__(
        self,
        master_dark_path: Path | None = None,
        master_flat_path: Path | None = None,
        master_bias_path: Path | None = None,
        dark_mode: str = "auto",  # 'auto' | 'pedestal' | 'pixelwise' | 'off'
        repair_hot_pixels: bool = True,
        min_flat_gain: float = 0.25,
        temp_tol_c: float = 3.0,
    ) -> None:
        if dark_mode not in ("auto", "pedestal", "pixelwise", "off"):
            raise ValueError(f"Invalid dark_mode={dark_mode!r}")

        self.dark_mode = dark_mode
        self.repair_hot_pixels = repair_hot_pixels
        self.min_flat_gain = min_flat_gain
        self.temp_tol_c = temp_tol_c

        self.master_bias, self.bias_hdr = self._load_optional_master(master_bias_path, "MASTER_BIAS")
        self.master_dark, self.dark_hdr = self._load_optional_master(master_dark_path, "MASTER_DARK")
        self.master_flat, self.flat_hdr = self._load_optional_master(master_flat_path, "MASTER_FLAT")

        self.bias_in_dark_info: dict[str, Any] = (
            detect_bias_pedestal_in_dark(self.master_dark, self.master_bias)
            if self.master_dark is not None
            else {"bias_included_in_dark": False}
        )

        self._flat_norm_cache: np.ndarray | None = None
        self._flat_prep_stats: dict[str, Any] = {}
        if self.master_flat is not None and self.flat_hdr is not None:
            flat_bayer = str(self.flat_hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"
            bias_ped = float(np.median(self.master_bias)) if self.master_bias is not None else None
            self._flat_norm_cache, self._flat_prep_stats = prepare_master_flat(
                self.master_flat,
                master_bias=self.master_bias,
                bias_pedestal=bias_ped,
                bayerpat=flat_bayer,
                min_gain=self.min_flat_gain,
            )

    @staticmethod
    def _load_optional_master(
        path: Path | None, label: str
    ) -> tuple[np.ndarray | None, fits.Header | None]:
        if path is None:
            return None, None
        fpath = Path(path)
        if not fpath.is_file():
            raise FitsValidationError(f"{label} file not found: {fpath}")
        data, hdr, _ = load_fits(fpath)
        if data.ndim != 2:
            raise FitsValidationError(f"{label} must be a 2D master frame, got shape {data.shape}")
        return data, hdr

    def calibrate_array(
        self,
        light_data: np.ndarray,
        light_hdr: fits.Header,
        strict_incompatible: bool = True,
        measure_stars: bool = True,
    ) -> CalibrationResult:
        """Calibrate an already-loaded linear float32 2D Bayer light frame."""
        if light_data.ndim != 2:
            raise FitsValidationError(
                f"Expected 2D raw Bayer light frame, got shape {light_data.shape}"
            )
        if not np.all(np.isfinite(light_data)):
            raise FitsValidationError("Input light frame contains NaN or Inf values.")

        bayerpat = validate_bayer_pattern(str(light_hdr.get("BAYERPAT", "RGGB")))
        work_ccd = to_ccd_data(light_data.astype(np.float32, copy=True), light_hdr)
        applied: list[str] = []
        limitations: list[str] = []
        pedestal = 0.0

        raw_stars = detect_stars(light_data, bayerpat=bayerpat) if measure_stars else None

        bias_rep = (
            check_calibration_compatibility(light_hdr, self.bias_hdr, "BIAS", temp_tol_c=self.temp_tol_c)
            if self.bias_hdr is not None
            else None
        )
        dark_rep = (
            check_calibration_compatibility(
                light_hdr,
                self.dark_hdr,
                "DARK",
                light_data=work_ccd.data,
                cal_data=self.master_dark,
                temp_tol_c=self.temp_tol_c,
            )
            if self.dark_hdr is not None
            else None
        )
        flat_rep = (
            check_calibration_compatibility(light_hdr, self.flat_hdr, "FLAT", temp_tol_c=self.temp_tol_c)
            if self.flat_hdr is not None
            else None
        )

        # Collect warnings into audit limitations
        for rep in (bias_rep, dark_rep, flat_rep):
            if rep is not None:
                limitations.extend(rep.warnings)

        # 1. Dark / Bias subtraction (NEVER double-subtract bias)
        bias_included_in_dark = bool(self.bias_in_dark_info.get("bias_included_in_dark", False))

        if dark_rep is not None and self.dark_mode != "off":
            if not dark_rep.is_usable:
                msg = f"Incompatible Master_Dark: {'; '.join(dark_rep.errors)}"
                if strict_incompatible:
                    raise CalibrationCompatibilityError(msg)
                limitations.append(f"SKIPPED Master_Dark: {msg}")
            else:
                # If dark does NOT include bias, subtract compatible Master_Bias first via ccdproc
                if not bias_included_in_dark and bias_rep is not None:
                    if not bias_rep.is_usable:
                        msg = f"Incompatible Master_Bias: {'; '.join(bias_rep.errors)}"
                        if strict_incompatible:
                            raise CalibrationCompatibilityError(msg)
                        limitations.append(f"SKIPPED Master_Bias: {msg}")
                    else:
                        bias_ccd = to_ccd_data(self.master_bias, self.bias_hdr)
                        work_ccd = ccdproc.subtract_bias(work_ccd, bias_ccd)
                        work_ccd.data = np.clip(work_ccd.data, 0.0, None).astype(np.float32)
                        b_ped = float(np.median(self.master_bias))
                        pedestal += b_ped
                        applied.append(f"ccdproc_bias_subtraction (median={b_ped:.6f})")

                has_hotpix_mismatch = any("does NOT match light sensor unit" in w for w in dark_rep.warnings)
                has_temp_warn = any("CCD-TEMP mismatch" in w for w in dark_rep.warnings)
                use_pixelwise = self.dark_mode == "pixelwise" or (
                    self.dark_mode == "auto" and not has_hotpix_mismatch and not has_temp_warn
                )

                if use_pixelwise:
                    light_exp = float(light_hdr.get("EXPTIME", 1.0)) * u.s
                    dark_exp = float(self.dark_hdr.get("EXPTIME", 1.0)) * u.s
                    dark_ccd = to_ccd_data(self.master_dark, self.dark_hdr)
                    work_ccd = ccdproc.subtract_dark(
                        work_ccd,
                        dark_ccd,
                        data_exposure=light_exp,
                        dark_exposure=dark_exp,
                        scale=False,
                    )
                    work_ccd.data = np.clip(work_ccd.data, 0.0, None).astype(np.float32)
                    d_ped = float(np.median(self.master_dark))
                    pedestal += d_ped
                    tag = "bias-inclusive" if bias_included_in_dark else "bias-subtracted"
                    applied.append(f"ccdproc_pixelwise_dark_subtraction ({tag}, med={d_ped:.6f})")
                else:
                    # Pedestal-safe scalar dark subtraction prevents dark-hole artifacts
                    d_ped = float(np.median(self.master_dark))
                    work_ccd.data = np.clip(work_ccd.data - np.float32(d_ped), 0.0, None).astype(np.float32)
                    pedestal += d_ped
                    reason = "hotpix_mismatch" if has_hotpix_mismatch else "temp_or_pedestal_mode"
                    applied.append(f"pedestal_safe_dark_subtraction ({d_ped:.6f}, {reason})")
        elif bias_rep is not None:
            if not bias_rep.is_usable:
                msg = f"Incompatible Master_Bias: {'; '.join(bias_rep.errors)}"
                if strict_incompatible:
                    raise CalibrationCompatibilityError(msg)
                limitations.append(f"SKIPPED Master_Bias: {msg}")
            else:
                bias_ccd = to_ccd_data(self.master_bias, self.bias_hdr)
                work_ccd = ccdproc.subtract_bias(work_ccd, bias_ccd)
                work_ccd.data = np.clip(work_ccd.data, 0.0, None).astype(np.float32)
                b_ped = float(np.median(self.master_bias))
                pedestal += b_ped
                applied.append(f"ccdproc_bias_subtraction (median={b_ped:.6f})")

        # 2. Bayer-plane-aware hot pixel repair (before flat-field division)
        if self.repair_hot_pixels:
            hp_res: HotPixelRepairResult = detect_and_repair_hot_pixels(work_ccd.data, bayerpat=bayerpat)
            work_ccd.data = hp_res.repaired_image
            hot_mask = hp_res.mask
            hot_cnt = hp_res.repaired_count
            hot_per_ch = hp_res.per_channel_counts
            hot_coords = hp_res.sample_coordinates_yx
            applied.append(f"bayer_hot_pixel_repair (n={hot_cnt})")
        else:
            hot_mask = np.zeros_like(work_ccd.data, dtype=bool)
            hot_cnt = 0
            hot_per_ch = {}
            hot_coords = []

        # 3. Flat-field correction via ccdproc using bias-corrected, Bayer-normalized Master_Flat
        if flat_rep is not None:
            if not flat_rep.is_usable:
                msg = f"Incompatible Master_Flat: {'; '.join(flat_rep.errors)}"
                if strict_incompatible:
                    raise CalibrationCompatibilityError(msg)
                limitations.append(f"SKIPPED Master_Flat: {msg}")
            elif self._flat_norm_cache is not None:
                flat_ccd = to_ccd_data(self._flat_norm_cache, self.flat_hdr)
                work_ccd = ccdproc.flat_correct(
                    work_ccd,
                    flat_ccd,
                    norm_value=1.0,
                    min_value=self.min_flat_gain,
                )
                work_ccd.data = work_ccd.data.astype(np.float32, copy=False)
                applied.append("ccdproc_bayer_normalized_flat_division")

        out_data = work_ccd.data.astype(np.float32, copy=False)
        cal_stars = detect_stars(out_data, bayerpat=bayerpat) if measure_stars else None

        # Preserve original metadata and append FITS provenance history
        out_hdr = light_hdr.copy()
        out_hdr["CALSTAT"] = ("CALIBRATED", "AstroClear Level 3 scientific calibration")
        out_hdr["CALPED"] = (round(pedestal, 6), "Total bias/dark pedestal subtracted [0..1]")
        out_hdr["HOTPIXN"] = (hot_cnt, "Repaired Bayer hot/cold pixel count")
        for step in applied:
            out_hdr.add_history(f"AstroClear Cal: {step}")

        audit = CalibrationAuditRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            applied_steps=applied,
            bias_pedestal_included_in_dark=bias_included_in_dark,
            pedestal_subtracted=round(pedestal, 6),
            bias_subtracted_from_flat=bool(self._flat_prep_stats.get("bias_subtracted", False)),
            hot_pixel_count=hot_cnt,
            hot_pixel_per_channel=hot_per_ch,
            hot_pixel_sample_yx=hot_coords,
            flat_channel_medians_before_norm=self._flat_prep_stats.get("channel_medians_before_norm", {}),
            scientific_limitations=limitations,
            compatibility={
                "bias": asdict(bias_rep) if bias_rep else None,
                "dark": asdict(dark_rep) if dark_rep else None,
                "flat": asdict(flat_rep) if flat_rep else None,
            },
            parameters={
                "dark_mode": self.dark_mode,
                "repair_hot_pixels": self.repair_hot_pixels,
                "min_flat_gain": self.min_flat_gain,
                "temp_tol_c": self.temp_tol_c,
                "bayerpat": bayerpat,
            },
        )

        return CalibrationResult(
            calibrated_bayer=out_data,
            header=out_hdr,
            hot_pixel_mask=hot_mask,
            audit=audit,
            raw_star_metrics=raw_stars,
            calibrated_star_metrics=cal_stars,
            dark_report=dark_rep,
            flat_report=flat_rep,
            bias_report=bias_rep,
        )

    def calibrate_file(
        self,
        light_path: Path,
        strict_incompatible: bool = True,
        measure_stars: bool = True,
    ) -> CalibrationResult:
        """Load a FITS light file read-only and run calibration without touching disk input."""
        data, hdr, _ = load_fits(Path(light_path))
        return self.calibrate_array(
            data,
            hdr,
            strict_incompatible=strict_incompatible,
            measure_stars=measure_stars,
        )
