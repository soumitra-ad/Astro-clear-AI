"""Level 10 repeated stage-by-stage performance and memory benchmark."""

from __future__ import annotations

import resource
import statistics
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.processing import CalibrationEngine, load_fits
from app.processing.background import correct_background
from app.processing.trails import detect_and_mask_trails, inpaint_trail_mask
from app.services.denoiser_service import DenoiserService


@dataclass
class StageBenchmarkResult:
    frame_name: str
    width: int
    height: int
    file_size_mb: float
    repeats: int
    load_fits_median_s: float
    calibrate_median_s: float
    background_poly2_median_s: float
    trail_detect_median_s: float
    trail_inpaint_median_s: float
    denoise_classical_median_s: float
    denoise_tiny_unet_median_s: float
    total_off_median_s: float
    total_classical_median_s: float
    total_tiny_unet_median_s: float
    peak_python_heap_mb: float
    process_max_rss_mb: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def benchmark_pipeline_stages(
    fits_path: Path,
    engine: CalibrationEngine,
    denoiser: DenoiserService,
    repeats: int = 3,
) -> StageBenchmarkResult:
    """Measure median per-stage runtimes and peak memory across `repeats` runs."""
    file_size_mb = fits_path.stat().st_size / (1024 * 1024)
    timings: dict[str, list[float]] = {
        "load_fits": [],
        "calibrate": [],
        "background": [],
        "trail_detect": [],
        "trail_inpaint": [],
        "denoise_classical": [],
        "denoise_tiny_unet": [],
    }

    tracemalloc.start()
    width = 0
    height = 0
    for _ in range(repeats):
        t0 = time.perf_counter()
        raw, hdr, _ = load_fits(fits_path)
        timings["load_fits"].append(time.perf_counter() - t0)
        height, width = int(raw.shape[0]), int(raw.shape[1])
        bayerpat = str(hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"

        t0 = time.perf_counter()
        cal = engine.calibrate_array(raw, hdr, strict_incompatible=False, measure_stars=False)
        timings["calibrate"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        bg = correct_background(cal.calibrated_bayer, bayerpat=bayerpat, method="poly2")
        timings["background"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        det = detect_and_mask_trails(bg.corrected, bayerpat=bayerpat)
        timings["trail_detect"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        inp = inpaint_trail_mask(bg.corrected, det.mask_full, is_bayer=True, bayerpat=bayerpat)
        timings["trail_inpaint"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        denoiser.apply(inp.restored_image, mode="classical_bilateral", bayerpat=bayerpat)
        timings["denoise_classical"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        denoiser.apply(inp.restored_image, mode="tiny_unet_n2n", bayerpat=bayerpat)
        timings["denoise_tiny_unet"].append(time.perf_counter() - t0)

    _, peak_heap_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # On macOS Darwin ru_maxrss is in bytes
    max_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)

    med = {k: round(float(statistics.median(v)), 4) for k, v in timings.items()}
    base_total = (
        med["load_fits"]
        + med["calibrate"]
        + med["background"]
        + med["trail_detect"]
        + med["trail_inpaint"]
    )
    return StageBenchmarkResult(
        frame_name=fits_path.name,
        width=width,
        height=height,
        file_size_mb=round(file_size_mb, 2),
        repeats=repeats,
        load_fits_median_s=med["load_fits"],
        calibrate_median_s=med["calibrate"],
        background_poly2_median_s=med["background"],
        trail_detect_median_s=med["trail_detect"],
        trail_inpaint_median_s=med["trail_inpaint"],
        denoise_classical_median_s=med["denoise_classical"],
        denoise_tiny_unet_median_s=med["denoise_tiny_unet"],
        total_off_median_s=round(base_total, 4),
        total_classical_median_s=round(base_total + med["denoise_classical"], 4),
        total_tiny_unet_median_s=round(base_total + med["denoise_tiny_unet"], 4),
        peak_python_heap_mb=round(peak_heap_bytes / (1024 * 1024), 2),
        process_max_rss_mb=round(max_rss_mb, 2),
    )
