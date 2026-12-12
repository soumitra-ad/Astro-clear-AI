"""Deterministic, explainable rule-based classifier for uploaded astronomical images."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.classification.features import extract_lightweight_visual_cues
from app.classification.models import (
    CLASSIFIER_VERSION,
    CONFIDENCE_BASIS,
    ClassificationResult,
    ImageCategory,
    recommend_pipeline,
)

MOBILE_DEVICE_RE = re.compile(
    r"(?:iphone|ipad|apple|samsung|sm-[a-z0-9]+|pixel|google|xiaomi|redmi|poco|oneplus|huawei|oppo|vivo|realme|nothing|motorola|xperia)",
    re.IGNORECASE,
)

ASTRO_SOFTWARE_RE = re.compile(
    r"(?:pixinsight|siril|deepskystacker|dss|astropixelprocessor|astropixel|n\.i\.n\.a|nina|sharpcap|asiair|maxim\s?dl|sgpro|sequence\s?generator|astropy|fitswork)",
    re.IGNORECASE,
)

PLANETARY_SOFTWARE_RE = re.compile(
    r"(?:firecapture|autostakkert|registax|winjupos|pipp)",
    re.IGNORECASE,
)

PLANETARY_TARGET_RE = re.compile(
    r"(?:\bmoon\b|\blunar\b|\bjupiter\b|\bsaturn\b|\bmars\b|\bvenus\b|\bmercury\b|\buranus\b|\bneptune\b|\bsun\b|\bsolar\b|\bplanetary\b)",
    re.IGNORECASE,
)

DEEP_SKY_TARGET_RE = re.compile(
    r"(?:\bm\d{1,3}\b|\bngc\s?\d+|\bic\s?\d+|\bsh2[-_]?\d+|\blbn\s?\d+|\bldn\s?\d+|\bnebula\b|\bgalaxy\b|\bcluster\b|\bandromeda\b|\borion\b|\btriangulum\b|\btraingulum\b|\bhelix\b|\blagoon\b|\btrifid\b|\bpacman\b|\bwizard\b|\bcocoon\b|\biris\b|\bsunflower\b|\bdumbbell\b|\beagle\b|\bcrescent\b|\bcresent\b|\bpleiades\b|\bwhirlpool\b|\bpinwheel\b)",
    re.IGNORECASE,
)

DEDICATED_ASTRO_CAM_RE = re.compile(
    r"(?:zwo|\basi\d|\bqhy|atik|moravian|sbig|fli|touptek|player\s?one|altair|svbony|canon\s?eos\s?ra)",
    re.IGNORECASE,
)


def _clamp_conf(score: float) -> float:
    """Keep rule-based confidence conservatively bounded inside [0.15, 0.94]."""
    return round(min(0.94, max(0.15, score)), 3)


def classify_uploaded_image(
    header_summary: dict[str, Any],
    *,
    file_path: Path | None = None,
    visual_cues: dict[str, Any] | None = None,
) -> ClassificationResult:
    """Classify an uploaded image deterministically from ingestion metadata and lightweight cues."""
    summary = header_summary or {}
    evidence: list[str] = []
    warnings: list[str] = []

    if not summary.get("valid", True):
        category = ImageCategory.UNSUPPORTED_NON_ASTRONOMICAL
        pipe, rationale = recommend_pipeline(category, summary)
        return ClassificationResult(
            classification=category,
            confidence=0.92,
            evidence=["Preflight structural validation did not pass."],
            warnings=["Image failed validation checks."],
            requires_user_confirmation=False,
            suggested_pipeline=pipe,
            classifier_version=CLASSIFIER_VERSION,
            confidence_basis=CONFIDENCE_BASIS,
            pipeline_rationale=rationale,
            visual_cues_used={},
        )

    cues = visual_cues
    if cues is None and file_path is not None and file_path.is_file():
        cues = extract_lightweight_visual_cues(file_path, summary)
    cues = cues or {"thumbnail_analyzed": False}

    pipeline_kind = summary.get("pipeline_kind")
    detected_format = str(summary.get("detected_format") or "").upper()
    width = int(summary.get("width") or 0)
    height = int(summary.get("height") or 0)
    bit_depth = summary.get("bit_depth")

    instrume = str(summary.get("instrume") or "")
    telescop = str(summary.get("telescop") or "")
    object_hdr = str(summary.get("object_hdr") or "")
    imagetyp = str(summary.get("imagetyp") or "")
    bayerpat = summary.get("bayerpat")
    exptime_s = summary.get("exptime_s")
    gain = summary.get("gain")
    ccd_temp_c = summary.get("ccd_temp_c")
    focallen_mm = summary.get("focallen_mm")
    ra_deg = summary.get("ra_deg")
    dec_deg = summary.get("dec_deg")

    camera_make = str(summary.get("camera_make") or "")
    camera_model = str(summary.get("camera_model") or "")
    software = str(summary.get("software") or "")
    device_str = f"{camera_make} {camera_model} {instrume}".strip()

    thumb_ok = bool(cues.get("thumbnail_analyzed"))
    bg_median = float(cues.get("bg_median", 0.0))
    dark_border = float(cues.get("dark_border_fraction", 0.0))
    disk_frac = float(cues.get("bright_disk_area_frac", 0.0))
    disk_circ = float(cues.get("bright_disk_circularity", 0.0))
    disk_count = int(cues.get("bright_disk_count", 0))
    star_points = int(cues.get("compact_point_count", 0))
    diffuse_frac = float(cues.get("diffuse_core_fraction", 0.0))

    # ------------------------------------------------------------------
    # Branch A: Verified Scientific FITS Container
    # ------------------------------------------------------------------
    if pipeline_kind == "scientific_fits":
        evidence.append(f"Verified FITS binary signature ({width}x{height}, BITPIX={summary.get('bitpix')}).")

        astro_fields: list[str] = []
        if bayerpat:
            astro_fields.append(f"BAYERPAT={bayerpat}")
        if telescop:
            astro_fields.append(f"TELESCOP={telescop}")
        if instrume:
            astro_fields.append(f"INSTRUME={instrume}")
        if exptime_s is not None:
            astro_fields.append(f"EXPTIME={exptime_s}s")
        if gain is not None:
            astro_fields.append(f"GAIN={gain}")
        if ccd_temp_c is not None:
            astro_fields.append(f"CCD-TEMP={ccd_temp_c}C")
        if ra_deg is not None and dec_deg is not None:
            astro_fields.append("RA/DEC WCS coordinates")
        if imagetyp:
            astro_fields.append(f"IMAGETYP={imagetyp}")
        if object_hdr:
            astro_fields.append(f"OBJECT={object_hdr}")

        if astro_fields:
            evidence.append(f"Detected FITS telemetry: {', '.join(astro_fields[:6])}.")
        else:
            warnings.append("FITS file lacks telescope/sensor metadata headers (INSTRUME, TELESCOP, EXPTIME, OBJECT).")

        is_cal_master = bool(re.search(r"\b(?:bias|dark|flat)\b", imagetyp, re.IGNORECASE))
        if is_cal_master:
            category = ImageCategory.FITS_TELESCOPE
            pipe, rationale = recommend_pipeline(category, summary)
            evidence.append(f"IMAGETYP='{imagetyp}' indicates scientific telescope calibration frame.")
            return ClassificationResult(
                classification=category,
                confidence=_clamp_conf(0.92),
                evidence=evidence,
                warnings=warnings,
                requires_user_confirmation=False,
                suggested_pipeline=pipe,
                pipeline_rationale=rationale,
                visual_cues_used=cues,
            )

        if PLANETARY_TARGET_RE.search(f"{object_hdr} {imagetyp}".replace("_", " ")):
            category = ImageCategory.MOON_PLANETARY
            pipe, rationale = recommend_pipeline(category, summary)
            evidence.append(f"FITS target header ('{object_hdr or imagetyp}') matches lunar/planetary target.")
            warnings.append("FITS planetary/lunar capture routes initially to photographic enhancement until Level 15.")
            return ClassificationResult(
                classification=category,
                confidence=_clamp_conf(0.86 if len(astro_fields) >= 2 else 0.74),
                evidence=evidence,
                warnings=warnings,
                requires_user_confirmation=False,
                suggested_pipeline=pipe,
                pipeline_rationale=rationale,
                visual_cues_used=cues,
            )

        if DEEP_SKY_TARGET_RE.search(object_hdr.replace("_", " ")):
            category = ImageCategory.DEEP_SKY
            pipe, rationale = recommend_pipeline(category, summary)
            evidence.append(f"FITS OBJECT header ('{object_hdr}') matches deep-sky catalog target.")
            if thumb_ok and star_points >= 5:
                evidence.append(f"Thumbnail shows {star_points} compact star-like peaks within dark framing.")
            return ClassificationResult(
                classification=category,
                confidence=_clamp_conf(0.91 if len(astro_fields) >= 3 else 0.80),
                evidence=evidence,
                warnings=warnings,
                requires_user_confirmation=False,
                suggested_pipeline=pipe,
                pipeline_rationale=rationale,
                visual_cues_used=cues,
            )

        if len(astro_fields) >= 2:
            if thumb_ok and dark_border >= 0.70 and 0.015 <= disk_frac <= 0.60 and disk_circ >= 0.60 and star_points <= 8:
                category = ImageCategory.MOON_PLANETARY
                pipe, rationale = recommend_pipeline(category, summary)
                evidence.append("Thumbnail reveals a dominant bright resolved circular disk inside a dark sky border.")
                return ClassificationResult(
                    classification=category,
                    confidence=_clamp_conf(0.76),
                    evidence=evidence,
                    warnings=warnings,
                    requires_user_confirmation=True,
                    suggested_pipeline=pipe,
                    pipeline_rationale=rationale,
                    visual_cues_used=cues,
                )
            category = ImageCategory.FITS_TELESCOPE
            pipe, rationale = recommend_pipeline(category, summary)
            return ClassificationResult(
                classification=category,
                confidence=_clamp_conf(0.89 if len(astro_fields) >= 4 else 0.80),
                evidence=evidence,
                warnings=warnings,
                requires_user_confirmation=False,
                suggested_pipeline=pipe,
                pipeline_rationale=rationale,
                visual_cues_used=cues,
            )

        # Bare FITS container with minimal/empty metadata -> validate visual plausibility conservatively
        if thumb_ok and (bg_median > 0.45 and dark_border < 0.35):
            category = ImageCategory.UNKNOWN_REVIEW_REQUIRED
            pipe, rationale = recommend_pipeline(category, summary)
            warnings.append("FITS container has minimal telescope metadata and bright non-night-sky thumbnail statistics.")
            evidence.append("FITS file format alone is not sufficient without confirming astronomical provenance.")
            return ClassificationResult(
                classification=category,
                confidence=_clamp_conf(0.42),
                evidence=evidence,
                warnings=warnings,
                requires_user_confirmation=True,
                suggested_pipeline=pipe,
                pipeline_rationale=rationale,
                visual_cues_used=cues,
            )

        category = ImageCategory.FITS_TELESCOPE
        pipe, rationale = recommend_pipeline(category, summary)
        evidence.append("FITS container with plausible dynamic range, but partial telescope metadata.")
        return ClassificationResult(
            classification=category,
            confidence=_clamp_conf(0.66),
            evidence=evidence,
            warnings=warnings,
            requires_user_confirmation=True,
            suggested_pipeline=pipe,
            pipeline_rationale=rationale,
            visual_cues_used=cues,
        )

    # ------------------------------------------------------------------
    # Branch B: Photographic Formats (TIFF, JPEG, PNG)
    # ------------------------------------------------------------------
    evidence.append(
        f"Photographic {detected_format} container ({width}x{height}, {bit_depth or 8}-bit, {summary.get('color_space', 'rgb')})."
    )
    if device_str:
        evidence.append(f"EXIF device metadata: {device_str}.")
    if software:
        evidence.append(f"EXIF software tag: {software}.")
    if exptime_s is not None or gain is not None or focallen_mm is not None:
        parts = []
        if exptime_s is not None:
            parts.append(f"exposure={exptime_s}s")
        if gain is not None:
            parts.append(f"ISO={int(gain) if gain == int(gain) else gain}")
        if focallen_mm is not None:
            parts.append(f"focal_length={focallen_mm}mm")
        evidence.append(f"Capture EXIF parameters: {', '.join(parts)}.")

    is_mobile_exif = bool(MOBILE_DEVICE_RE.search(device_str)) or (
        focallen_mm is not None and focallen_mm <= 12.0 and bool(device_str) and not DEDICATED_ASTRO_CAM_RE.search(device_str)
    )
    is_planetary_sw = bool(PLANETARY_SOFTWARE_RE.search(software))
    is_astro_sw = bool(ASTRO_SOFTWARE_RE.search(software))
    is_dedicated_cam = bool(DEDICATED_ASTRO_CAM_RE.search(device_str))

    has_dark_sky = bool(thumb_ok and dark_border >= 0.55 and bg_median <= 0.30)
    looks_daytime_or_bright = bool(thumb_ok and (bg_median > 0.35 or dark_border < 0.45))

    # 1. Explicit bright/daytime/indoor rejection BEFORE astronomical claims
    if looks_daytime_or_bright and not is_astro_sw and not is_planetary_sw and not is_dedicated_cam:
        category = ImageCategory.UNSUPPORTED_NON_ASTRONOMICAL
        pipe, rationale = recommend_pipeline(category, summary)
        evidence.append(
            f"Thumbnail shows bright or non-night framing (bg_median={bg_median:.2f}, dark_border={dark_border:.2f}) without astro software metadata."
        )
        warnings.append("Daylight, indoor, or non-dark-sky photographs are classified as non-astronomical.")
        return ClassificationResult(
            classification=category,
            confidence=_clamp_conf(0.84),
            evidence=evidence,
            warnings=warnings,
            requires_user_confirmation=False,
            suggested_pipeline=pipe,
            pipeline_rationale=rationale,
            visual_cues_used=cues,
        )

    # 2. Planetary / Moon check (software or isolated bright circular disk in dark frame)
    has_resolved_disk = bool(
        thumb_ok
        and dark_border >= 0.72
        and 0.012 <= disk_frac <= 0.65
        and disk_circ >= 0.55
        and disk_count <= 2
        and star_points <= 12
    )
    if (is_planetary_sw and not looks_daytime_or_bright) or has_resolved_disk:
        category = ImageCategory.MOON_PLANETARY
        pipe, rationale = recommend_pipeline(category, summary)
        if is_planetary_sw:
            evidence.append(f"Planetary processing software detected ({software}).")
        if has_resolved_disk:
            evidence.append(
                f"Detected isolated resolved bright circular disk ({disk_frac * 100:.1f}% frame area, circularity={disk_circ:.2f}) within dark sky."
            )
        conf = 0.86 if (is_planetary_sw and has_resolved_disk) else 0.78
        return ClassificationResult(
            classification=category,
            confidence=_clamp_conf(conf),
            evidence=evidence,
            warnings=warnings,
            requires_user_confirmation=not (is_planetary_sw and has_resolved_disk),
            suggested_pipeline=pipe,
            pipeline_rationale=rationale,
            visual_cues_used=cues,
        )

    # 3. Mobile astrophotography (requires mobile EXIF + dark sky framing!)
    if is_mobile_exif and has_dark_sky:
        category = ImageCategory.MOBILE_ASTROPHOTOGRAPHY
        pipe, rationale = recommend_pipeline(category, summary)
        evidence.append(
            f"Dark-sky framing verified (dark_border={dark_border:.2f}, stars~{star_points}) matching mobile camera EXIF."
        )
        if detected_format == "JPEG" and (bit_depth or 8) == 8:
            warnings.append("8-bit JPEG compression limits dynamic range recovery compared to 16-bit stacks.")
        conf = 0.84 if (star_points >= 4 or (exptime_s is not None and exptime_s >= 1.0)) else 0.74
        return ClassificationResult(
            classification=category,
            confidence=_clamp_conf(conf),
            evidence=evidence,
            warnings=warnings,
            requires_user_confirmation=(conf < 0.78),
            suggested_pipeline=pipe,
            pipeline_rationale=rationale,
            visual_cues_used=cues,
        )

    # 4. Processed Telescope / Deep Sky (astro software, long focal length/astro camera, or 16-bit TIFF star+nebula)
    long_optic = focallen_mm is not None and focallen_mm >= 135.0
    strong_deep_sky_visual = bool(has_dark_sky and star_points >= 6 and diffuse_frac >= 0.025)

    if is_astro_sw or is_dedicated_cam or long_optic or (detected_format == "TIFF" and (bit_depth or 8) >= 16 and has_dark_sky and star_points >= 5):
        if strong_deep_sky_visual:
            category = ImageCategory.DEEP_SKY
            evidence.append(
                f"Dark sky with starfield ({star_points} compact peaks) and extended nebula/galaxy core ({diffuse_frac * 100:.1f}% frame area)."
            )
            conf = 0.85 if (is_astro_sw or is_dedicated_cam or long_optic) else 0.73
        else:
            category = ImageCategory.PROCESSED_TELESCOPE
            evidence.append("Astronomical software/optics or 16-bit dark-sky astrophotography structure detected.")
            conf = 0.84 if (is_astro_sw or is_dedicated_cam) else 0.72

        pipe, rationale = recommend_pipeline(category, summary)
        if not is_astro_sw and not is_dedicated_cam:
            warnings.append("Classification inferred without explicit astro stacking software EXIF; confirm category.")
        return ClassificationResult(
            classification=category,
            confidence=_clamp_conf(conf),
            evidence=evidence,
            warnings=warnings,
            requires_user_confirmation=(conf < 0.78),
            suggested_pipeline=pipe,
            pipeline_rationale=rationale,
            visual_cues_used=cues,
        )

    # 5. Ambiguous / Stripped-metadata photographic captures -> NEVER assume JPEG == mobile astro
    if thumb_ok and bg_median <= 0.12 and star_points == 0 and disk_count == 0:
        warnings.append("Image is mostly uniform dark pixels with no detectable stars, disk, or astronomical EXIF metadata.")
    else:
        warnings.append(
            "Photographic image lacks clear device/telescope provenance; dark regions or bright points alone are insufficient for automatic commitment."
        )

    category = ImageCategory.UNKNOWN_REVIEW_REQUIRED
    pipe, rationale = recommend_pipeline(category, summary)
    return ClassificationResult(
        classification=category,
        confidence=_clamp_conf(0.45 if has_dark_sky else 0.35),
        evidence=evidence,
        warnings=warnings,
        requires_user_confirmation=True,
        suggested_pipeline=pipe,
        pipeline_rationale=rationale,
        visual_cues_used=cues,
    )
