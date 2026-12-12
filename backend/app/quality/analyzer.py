"""Orchestrator dispatching Scientific FITS vs Photographic quality analysis cleanly."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from app.quality.models import ANALYZER_VERSION, AnalysisType, QualityReport
from app.quality.photographic import analyze_photographic_image
from app.quality.scientific import analyze_scientific_fits
from app.quality.scoring import build_recommendations, compute_heuristic_score


def _resolve_analysis_type(header_summary: dict[str, Any], image_category: str) -> AnalysisType:
    """Strictly separate linear scientific FITS photometry from tone-mapped photographic formats."""
    pipeline_kind = str(header_summary.get("pipeline_kind") or "").lower()
    fmt = str(header_summary.get("detected_format") or "").upper()
    if pipeline_kind == "fits" or fmt == "FITS":
        return "scientific_fits"
    # Even if user overrides a JPEG/PNG/TIFF category to DEEP_SKY, photographic data cannot enter FITS ADU math.
    return "photographic"


def analyze_image_quality(
    path: Path,
    *,
    upload_id: str,
    header_summary: dict[str, Any],
    image_category: str,
    analysis_id: str | None = None,
) -> QualityReport:
    """Run explainable non-destructive quality analysis and return structured QualityReport."""
    t0 = time.perf_counter()
    aid = analysis_id or uuid.uuid4().hex[:16]
    analysis_type = _resolve_analysis_type(header_summary, image_category)

    extra_limitations: list[str] = []
    if image_category == "FITS_TELESCOPE" and analysis_type == "photographic":
        extra_limitations.append(
            "Selected category is FITS_TELESCOPE, but underlying file format is photographic; executed Photographic Path."
        )

    if analysis_type == "scientific_fits":
        metrics, warnings, limitations, confidence = analyze_scientific_fits(path, header_summary)
    else:
        metrics, warnings, limitations, confidence = analyze_photographic_image(
            path, header_summary, image_category
        )

    limitations = extra_limitations + limitations

    heuristic = compute_heuristic_score(analysis_type, metrics)
    recommendations, detected_issues = build_recommendations(
        analysis_type=analysis_type,
        image_category=image_category,
        metrics=metrics,
        warnings=warnings,
        header_summary=header_summary,
    )

    if image_category == "UNSUPPORTED_NON_ASTRONOMICAL":
        overall = (
            "Frame appears non-astronomical or unsuitable for standard astronomical restoration; review classification before processing."
        )
    elif heuristic.applicable and isinstance(heuristic.score_0_to_100, (int, float)):
        band_label = {
            "good": "Good baseline quality",
            "needs_attention": "Moderate quality with addressable artifacts",
            "poor": "Degraded frame quality requiring attention",
        }.get(heuristic.assessment_band, "Evaluated quality")
        issue_note = (
            f" Key findings: {'; '.join(detected_issues[:2])}."
            if detected_issues
            else " No major threshold breaches observed across measurable indicators."
        )
        overall = (
            f"{band_label} (internal heuristic score {heuristic.score_0_to_100}/100 via "
            f"{'Scientific FITS' if analysis_type == 'scientific_fits' else 'Photographic'} analyzer).{issue_note}"
        )
    else:
        overall = (
            "Insufficient measurable astronomical indicators to compute a composite heuristic score; "
            "inspect individual applicable metrics and limitations below."
        )

    est_bytes = header_summary.get("estimated_processing_ram_bytes")
    if isinstance(est_bytes, (int, float)) and est_bytes > 0:
        mem_est_mb = round(float(est_bytes) / (1024.0 * 1024.0), 2)
    else:
        w = int(header_summary.get("width") or 0)
        h = int(header_summary.get("height") or 0)
        mem_est_mb = round((max(w, 1) * max(h, 1) * 4 * 4) / (1024.0 * 1024.0), 2)

    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return QualityReport(
        analysis_id=aid,
        upload_id=upload_id,
        image_category=image_category,
        analysis_type=analysis_type,
        overall_assessment=overall,
        heuristic_score=heuristic,
        metrics=metrics,
        warnings=warnings,
        detected_issues=detected_issues,
        recommendations=recommendations,
        confidence=confidence,  # type: ignore[arg-type]
        limitations=limitations,
        analyzer_version=ANALYZER_VERSION,
        runtime_ms=runtime_ms,
        memory_estimate_mb=mem_est_mb,
    )
