"""Scientific calibration compatibility and bias-pedestal verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from astropy.io import fits
from scipy import ndimage


class CalibrationCompatibilityError(RuntimeError):
    """Raised when a calibration master fails mandatory scientific compatibility checks."""


@dataclass
class CompatibilityReport:
    """Structured compatibility assessment between a light frame and a master frame."""

    cal_kind: str
    status: str  # COMPATIBLE | COMPATIBLE_WITH_WARNINGS | INCOMPATIBLE
    is_usable: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, str] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


def _norm_str(val: Any) -> str:
    return str(val).strip() if val is not None else ""


def detect_bias_pedestal_in_dark(
    master_dark: np.ndarray,
    master_bias: np.ndarray | None = None,
) -> dict[str, Any]:
    """Detect whether Master_Dark already retains the bias pedestal.

    In uncalibrated dark stacks (such as Siril stacks of raw darks), the dark
    median (~0.04258) closely matches the bias median (~0.04251). Subtracting
    Master_Bias on top of Master_Dark would double-subtract the pedestal.
    """
    dark_med = float(np.median(master_dark))
    if master_bias is None:
        # Heuristic: non-zero pedestal above 0.005 in a dark frame indicates uncalibrated dark
        includes_bias = dark_med > 0.005
        return {
            "dark_median": round(dark_med, 6),
            "bias_median": None,
            "bias_included_in_dark": includes_bias,
            "reason": "No Master_Bias provided; dark median > 0.005 indicates embedded bias pedestal"
            if includes_bias
            else "No Master_Bias provided; dark median near zero",
        }

    bias_med = float(np.median(master_bias))
    delta = abs(dark_med - bias_med)
    # If dark median is at least 85% of bias median (or within 0.005), it includes the bias offset
    includes_bias = (bias_med > 0.005) and (dark_med >= 0.85 * bias_med)
    return {
        "dark_median": round(dark_med, 6),
        "bias_median": round(bias_med, 6),
        "median_difference": round(delta, 6),
        "bias_included_in_dark": includes_bias,
        "reason": (
            f"Master_Dark median ({dark_med:.6f}) matches/exceeds Master_Bias pedestal ({bias_med:.6f})"
            if includes_bias
            else f"Master_Dark median ({dark_med:.6f}) is already bias-subtracted relative to Master_Bias ({bias_med:.6f})"
        ),
    }


def check_calibration_compatibility(
    light_hdr: fits.Header,
    cal_hdr: fits.Header,
    cal_kind: str,
    light_data: np.ndarray | None = None,
    cal_data: np.ndarray | None = None,
    temp_tol_c: float = 3.0,
    exp_rel_tol: float = 0.05,
) -> CompatibilityReport:
    """Check dimensions, binning, Bayer, sensor/gain/offset, exposure, temperature, optics,
    site/date provenance, and empirical hot-pixel overlap."""
    kind = cal_kind.upper().strip()
    if kind not in ("BIAS", "DARK", "FLAT"):
        raise ValueError(f"Unsupported calibration kind {cal_kind!r}; expected BIAS, DARK, or FLAT.")

    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, str] = {}
    details: dict[str, Any] = {}

    # 1. Geometry, binning, Bayer pattern
    for key in ("NAXIS1", "NAXIS2", "XBINNING", "YBINNING"):
        lv = light_hdr.get(key)
        cv = cal_hdr.get(key)
        if lv is None or cv is None or int(lv) != int(cv):
            errors.append(f"{key} mismatch: light={lv} vs {kind}={cv}")
            checks[key] = "FAIL"
        else:
            checks[key] = "PASS"

    lbay = _norm_str(light_hdr.get("BAYERPAT")).upper()
    cbay = _norm_str(cal_hdr.get("BAYERPAT")).upper()
    if not lbay or lbay != cbay:
        errors.append(f"BAYERPAT mismatch: light={lbay!r} vs {kind}={cbay!r}")
        checks["BAYERPAT"] = "FAIL"
    else:
        checks["BAYERPAT"] = "PASS"

    # 2. Sensor, Gain, Offset
    l_inst = _norm_str(light_hdr.get("INSTRUME"))
    c_inst = _norm_str(cal_hdr.get("INSTRUME"))
    if not l_inst or not c_inst or l_inst != c_inst:
        errors.append(f"INSTRUME mismatch: light={l_inst!r} vs {kind}={c_inst!r}")
        checks["INSTRUME"] = "FAIL"
    else:
        checks["INSTRUME"] = "PASS"

    for key in ("GAIN", "OFFSET"):
        lv = light_hdr.get(key)
        cv = cal_hdr.get(key)
        if lv is None or cv is None or float(lv) != float(cv):
            errors.append(f"{key} mismatch: light={lv} vs {kind}={cv}")
            checks[key] = "FAIL"
        else:
            checks[key] = "PASS"

    # 3. Exposure check (strict for DARK)
    l_exp = light_hdr.get("EXPTIME")
    c_exp = cal_hdr.get("EXPTIME")
    if kind == "DARK":
        if l_exp is None or c_exp is None:
            errors.append(f"Missing EXPTIME for DARK check: light={l_exp}, dark={c_exp}")
            checks["EXPTIME"] = "FAIL"
        else:
            rel = abs(float(l_exp) - float(c_exp)) / max(abs(float(l_exp)), 1e-6)
            if rel > exp_rel_tol:
                errors.append(f"EXPTIME mismatch for DARK: light={l_exp}s vs dark={c_exp}s")
                checks["EXPTIME"] = "FAIL"
            else:
                checks["EXPTIME"] = "PASS"
    else:
        checks["EXPTIME"] = f"INFO({c_exp}s)"

    # 4. Temperature check
    l_temp = light_hdr.get("CCD-TEMP")
    c_temp = cal_hdr.get("CCD-TEMP")
    if l_temp is not None and c_temp is not None:
        dt = abs(float(l_temp) - float(c_temp))
        details["temp_delta_c"] = round(dt, 2)
        if kind == "DARK" and dt > temp_tol_c:
            warnings.append(
                f"CCD-TEMP mismatch for DARK: light={float(l_temp):.1f}C vs dark={float(c_temp):.1f}C (|dT|={dt:.1f}C > {temp_tol_c}C)"
            )
            checks["CCD-TEMP"] = "WARN"
        elif kind == "BIAS" and dt > 10.0:
            warnings.append(
                f"CCD-TEMP difference for BIAS: light={float(l_temp):.1f}C vs bias={float(c_temp):.1f}C"
            )
            checks["CCD-TEMP"] = "WARN"
        else:
            checks["CCD-TEMP"] = "PASS"

    # 5. Optics and site provenance checks
    l_fl = light_hdr.get("FOCALLEN")
    c_fl = cal_hdr.get("FOCALLEN")
    l_lat = light_hdr.get("SITELAT")
    c_lat = cal_hdr.get("SITELAT")
    if kind == "FLAT":
        if l_fl is None or c_fl is None or abs(float(l_fl) - float(c_fl)) > 5.0:
            errors.append(f"FOCALLEN mismatch for FLAT: light={l_fl} vs flat={c_fl}")
            checks["FOCALLEN"] = "FAIL"
        else:
            checks["FOCALLEN"] = "PASS"

        if l_lat is not None and c_lat is not None and abs(float(l_lat) - float(c_lat)) > 0.5:
            errors.append(f"Site latitude mismatch for FLAT: light={l_lat} vs flat={c_lat}")
            checks["SITE"] = "FAIL"
        else:
            checks["SITE"] = "PASS"

        l_foc = light_hdr.get("FOCPOS")
        c_foc = cal_hdr.get("FOCPOS")
        if l_foc is not None and c_foc is not None and abs(float(l_foc) - float(c_foc)) > 100:
            warnings.append(f"Focuser position differs for FLAT: light={l_foc} vs flat={c_foc}")
            checks["FOCPOS"] = "WARN"
    else:
        if l_lat is not None and c_lat is not None and abs(float(l_lat) - float(c_lat)) > 0.5:
            warnings.append(
                f"{kind} acquired at different observatory/date (light lat={float(l_lat):.2f} vs {kind} lat={float(c_lat):.2f}; dates {_norm_str(light_hdr.get('DATE-OBS'))[:10]} vs {_norm_str(cal_hdr.get('DATE-OBS'))[:10]})"
            )
            checks["SITE_DATE"] = "WARN"

    # 6. Empirical sensor-unit hot-pixel overlap check for DARK
    # Compare against local 5x5 median (step-2 same-Bayer footprint) so bright extended
    # nebulae (e.g., Lagoon) or gradients do not produce false hot-pixel overlap.
    if kind == "DARK" and light_data is not None and cal_data is not None and not errors:
        d_med = float(np.median(cal_data))
        dark_hot = cal_data > (d_med + 0.01)
        n_dark_hot = int(np.sum(dark_hot))
        if n_dark_hot > 0:
            # Same-Bayer 3x3 ring median via 5x5 strided footprint (avoids R/G/B mixing)
            bayer_ring = np.zeros((5, 5), dtype=bool)
            bayer_ring[0::2, 0::2] = True
            bayer_ring[2, 2] = False
            local_nb = ndimage.median_filter(light_data, footprint=bayer_ring, mode="mirror")
            elevated = int(np.sum((light_data[dark_hot] - local_nb[dark_hot]) > 0.01))
            frac = elevated / float(n_dark_hot)
            details["dark_hot_pixels"] = n_dark_hot
            details["dark_hot_overlap"] = elevated
            details["dark_hot_overlap_frac"] = round(frac, 4)
            checks["HOTPIX_OVERLAP"] = f"{elevated}/{n_dark_hot} ({frac * 100:.1f}%)"
            if frac < 0.05:
                warnings.append(
                    f"Master_Dark hot-pixel map does NOT match light sensor unit ({elevated}/{n_dark_hot} overlap); pixel-wise dark subtraction would create dark holes—use pedestal-safe subtraction + adaptive hot-pixel repair."
                )

    if errors:
        status = "INCOMPATIBLE"
        is_usable = False
    elif warnings:
        status = "COMPATIBLE_WITH_WARNINGS"
        is_usable = True
    else:
        status = "COMPATIBLE"
        is_usable = True

    return CompatibilityReport(
        cal_kind=kind,
        status=status,
        is_usable=is_usable,
        errors=errors,
        warnings=warnings,
        checks=checks,
        details=details,
    )
