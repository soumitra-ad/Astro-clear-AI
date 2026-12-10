"""Scientific CCD/CMOS calibration engine built on Astropy CCDData and ccdproc."""

from __future__ import annotations

from dataclasses import asdict, dataclass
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
    pedestal_source: str  # pixelwise_dark | pixelwise_bias | bias_pedestal | matched_dark_pedestal | none
    dark_current_subtracted: bool
    bias_subtracted_from_flat: bool
    hot_pixel_count: int
    hot_pixel_per_channel: dict[str, int]
    hot_pixel_sample_yx: list[tuple[int, int]]
    negative_pixel_count: int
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

    Fallback hierarchy for Dark / Bias calibration:
    1. If Master_Dark is compatible and matches both temperature and sensor-unit
       hot pixels: subtract Master_Dark pixelwise via ccdproc.subtract_dark (and
       subtract Master_Bias first only if Master_Dark does not already include bias).
    2. If Master_Dark has a hot-pixel mismatch, thermal mismatch, or is incompatible:
       NEVER blindly subtract Master_Dark median as if it were bias.
       - If a validated Master_Bias is available, apply bias subtraction using
         Master_Bias (ccdproc.subtract_bias when same site/temp, or its robust
         scalar median when Master_Bias originates from a different temp/site) and
         record that dark-current subtraction was not applied.
       - If no Master_Bias is available AND Master_Dark matches sensor, gain,
         offset, exposure, AND temperature (only differing in hot-pixel map),
         subtract median(Master_Dark) as the matched-condition dark+bias pedestal.
       - If no Master_Bias is available AND Master_Dark also fails exposure or
         temperature compatibility, reject under strict_incompatible=True or skip
         both pedestal and flat division under strict_incompatible=False.
    3. Preserve signed linear float32 residuals (clip_negative=False by default) so
       cold pixels and zero-mean sky noise tails remain unbiased.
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
        clip_negative: bool = False,
    ) -> None:
        if dark_mode not in ("auto", "pedestal", "pixelwise", "off"):
            raise ValueError(f"Invalid dark_mode={dark_mode!r}")

        self.dark_mode = dark_mode
        self.repair_hot_pixels = repair_hot_pixels
        self.min_flat_gain = min_flat_gain
        self.temp_tol_c = temp_tol_c
        self.clip_negative = clip_negative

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

    def _apply_bias_fallback(
        self,
        work_ccd: CCDData,
        bias_rep: CompatibilityReport,
        strict_incompatible: bool,
        applied: list[str],
        limitations: list[str],
    ) -> tuple[CCDData, float, str]:
        """Apply validated Master_Bias (pixelwise or robust median when cross-site/temp)."""
        if not bias_rep.is_usable:
            msg = f"Incompatible Master_Bias: {'; '.join(bias_rep.errors)}"
            if strict_incompatible:
                raise CalibrationCompatibilityError(msg)
            limitations.append(f"SKIPPED Master_Bias: {msg}")
            return work_ccd, 0.0, "none"

        assert self.master_bias is not None and self.bias_hdr is not None
        bias_has_env_warn = any(
            bias_rep.checks.get(k) == "WARN" for k in ("CCD-TEMP", "SITE_DATE")
        )
        if bias_has_env_warn:
            b_ped = float(np.median(self.master_bias))
            work_ccd.data = (work_ccd.data - np.float32(b_ped)).astype(np.float32, copy=False)
            applied.append(f"validated_bias_pedestal_subtraction (median={b_ped:.6f})")
            return work_ccd, b_ped, "bias_pedestal"

        bias_ccd = to_ccd_data(self.master_bias, self.bias_hdr)
        work_ccd = ccdproc.subtract_bias(work_ccd, bias_ccd)
        work_ccd.data = work_ccd.data.astype(np.float32, copy=False)
        b_ped = float(np.median(self.master_bias))
        applied.append(f"ccdproc_bias_subtraction (median={b_ped:.6f})")
        return work_ccd, b_ped, "pixelwise_bias"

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
        pedestal_source = "none"
        dark_current_subtracted = False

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

        for rep in (bias_rep, dark_rep, flat_rep):
            if rep is not None:
                limitations.extend(rep.warnings)

        # 1. Dark / Bias subtraction (NEVER double-subtract bias; NEVER force mismatched dark median as bias)
        bias_included_in_dark = bool(self.bias_in_dark_info.get("bias_included_in_dark", False))

        if dark_rep is not None and self.dark_mode != "off":
            if not dark_rep.is_usable:
                msg = f"Incompatible Master_Dark: {'; '.join(dark_rep.errors)}"
                if strict_incompatible:
                    raise CalibrationCompatibilityError(msg)
                limitations.append(f"SKIPPED Master_Dark: {msg}")
                # Scientifically justified fallback: apply validated Master_Bias if available
                if bias_rep is not None:
                    work_ccd, b_ped, pedestal_source = self._apply_bias_fallback(
                        work_ccd, bias_rep, strict_incompatible=False, applied=applied, limitations=limitations
                    )
                    pedestal += b_ped
                    limitations.append(
                        "Dark current was NOT subtracted because Master_Dark failed compatibility; only Bias pedestal was removed."
                    )
            else:
                has_hotpix_mismatch = any("does NOT match light sensor unit" in w for w in dark_rep.warnings)
                has_temp_warn = any("CCD-TEMP mismatch" in w for w in dark_rep.warnings)
                use_pixelwise = self.dark_mode == "pixelwise" or (
                    self.dark_mode == "auto" and not has_hotpix_mismatch and not has_temp_warn
                )

                if use_pixelwise:
                    if not bias_included_in_dark and bias_rep is not None:
                        work_ccd, b_ped, _ = self._apply_bias_fallback(
                            work_ccd, bias_rep, strict_incompatible=strict_incompatible, applied=applied, limitations=limitations
                        )
                        pedestal += b_ped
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
                    work_ccd.data = work_ccd.data.astype(np.float32, copy=False)
                    d_ped = float(np.median(self.master_dark))
                    pedestal += d_ped
                    pedestal_source = "pixelwise_dark"
                    dark_current_subtracted = True
                    tag = "bias-inclusive" if bias_included_in_dark else "bias-subtracted"
                    applied.append(f"ccdproc_pixelwise_dark_subtraction ({tag}, med={d_ped:.6f})")
                elif bias_rep is not None and self.dark_mode == "auto":
                    # Master_Dark has hot-pixel or thermal mismatch -> do NOT subtract dark median as bias;
                    # use validated Master_Bias pedestal instead and document remaining dark current.
                    work_ccd, b_ped, pedestal_source = self._apply_bias_fallback(
                        work_ccd, bias_rep, strict_incompatible=strict_incompatible, applied=applied, limitations=limitations
                    )
                    pedestal += b_ped
                    limitations.append(
                        "Dark-current subtraction skipped due to Master_Dark sensor-unit/thermal mismatch; applied validated Master_Bias pedestal only."
                    )
                elif not has_temp_warn:
                    # No Master_Bias provided, but EXPTIME and CCD-TEMP match -> scalar matched dark+bias pedestal
                    if bias_included_in_dark:
                        d_ped = float(np.median(self.master_dark))
                        work_ccd.data = (work_ccd.data - np.float32(d_ped)).astype(np.float32, copy=False)
                        pedestal += d_ped
                        pedestal_source = "matched_dark_pedestal"
                        dark_current_subtracted = True
                        applied.append(f"matched_temp_dark_pedestal_subtraction ({d_ped:.6f}, hotpix_mismatch)")
                    else:
                        limitations.append(
                            "Master_Dark is bias-subtracted and no Master_Bias was provided; cannot safely remove bias pedestal."
                        )
                else:
                    # Temperature mismatch AND no Master_Bias: never use mismatched dark median as bias
                    msg = (
                        "Master_Dark has thermal mismatch and no Master_Bias is available; cannot safely estimate bias pedestal."
                    )
                    if strict_incompatible:
                        raise CalibrationCompatibilityError(msg)
                    limitations.append(f"SKIPPED Master_Dark: {msg}")
        elif bias_rep is not None:
            work_ccd, b_ped, pedestal_source = self._apply_bias_fallback(
                work_ccd, bias_rep, strict_incompatible=strict_incompatible, applied=applied, limitations=limitations
            )
            pedestal += b_ped
            if self.master_dark is None:
                limitations.append("No Master_Dark provided; Bias-only pedestal subtraction applied.")

        if self.clip_negative:
            work_ccd.data = np.clip(work_ccd.data, 0.0, None).astype(np.float32, copy=False)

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
            elif pedestal_source == "none" and (self.master_bias is not None or self.master_dark is not None):
                limitations.append(
                    "SKIPPED Master_Flat: cannot apply flat-field division without first removing bias/dark pedestal."
                )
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
        neg_count = int(np.count_nonzero(out_data < 0.0))
        cal_stars = detect_stars(out_data, bayerpat=bayerpat) if measure_stars else None

        # Preserve original metadata and append FITS provenance history
        out_hdr = light_hdr.copy()
        out_hdr["CALSTAT"] = ("CALIBRATED", "AstroClear Level 3 scientific calibration")
        out_hdr["CALPED"] = (round(pedestal, 6), f"Pedestal subtracted [{pedestal_source}]")
        out_hdr["HOTPIXN"] = (hot_cnt, "Repaired Bayer hot/cold pixel count")
        for step in applied:
            out_hdr.add_history(f"AstroClear Cal: {step}")

        audit = CalibrationAuditRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            applied_steps=applied,
            bias_pedestal_included_in_dark=bias_included_in_dark,
            pedestal_subtracted=round(pedestal, 6),
            pedestal_source=pedestal_source,
            dark_current_subtracted=dark_current_subtracted,
            bias_subtracted_from_flat=bool(self._flat_prep_stats.get("bias_subtracted", False)),
            hot_pixel_count=hot_cnt,
            hot_pixel_per_channel=hot_per_ch,
            hot_pixel_sample_yx=hot_coords,
            negative_pixel_count=neg_count,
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
                "clip_negative": self.clip_negative,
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
