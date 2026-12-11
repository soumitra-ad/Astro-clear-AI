"""Universal image ingestion package separating scientific FITS from photographic formats."""

from app.ingestion.models import NormalizedImage, PipelineKind, PreflightResult, SupportedImageFormat
from app.ingestion.photographic import load_photographic_image
from app.ingestion.preflight import (
    ALLOWED_UPLOAD_EXTENSIONS,
    FITS_EXTENSIONS,
    PHOTO_EXTENSIONS,
    classify_extension,
    estimate_processing_memory_bytes,
    preflight_validate_image,
    verify_magic_bytes,
)
from app.ingestion.service import (
    PhotographicRunResult,
    ingest_image,
    run_photographic_restoration,
    save_photographic_output,
)

__all__ = [
    "ALLOWED_UPLOAD_EXTENSIONS",
    "FITS_EXTENSIONS",
    "NormalizedImage",
    "PHOTO_EXTENSIONS",
    "PhotographicRunResult",
    "PipelineKind",
    "PreflightResult",
    "SupportedImageFormat",
    "classify_extension",
    "estimate_processing_memory_bytes",
    "ingest_image",
    "load_photographic_image",
    "preflight_validate_image",
    "run_photographic_restoration",
    "save_photographic_output",
    "verify_magic_bytes",
]
