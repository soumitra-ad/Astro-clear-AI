"""Async calibration, restoration processing, status, compare, and download routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse

from app.api.deps import get_job_manager, get_settings
from app.api.schemas import CalibrateRequest, JobStatusResponse, JobSubmittedResponse, ProcessRequest
from app.adaptive import ADAPTIVE_ENGINE_VERSION
from app.classification import CLASSIFIER_VERSION, ImageCategory
from app.config import Settings
from app.ingestion.preflight import UNSUPPORTED_FORMAT_HINTS
from app.photographic import PHOTO_ENGINE_VERSION
from app.quality import ANALYZER_VERSION
from app.security import extract_bearer_or_header_token, validate_resource_id
from app.services.denoiser_service import CheckpointUnavailableError
from app.services.job_manager import JobLimitError, JobManager, UserQuotaError

router = APIRouter(prefix="/api/v1", tags=["processing"])


@router.get("/capabilities")
def get_capabilities(
    jm: JobManager = Depends(get_job_manager),
    settings: Settings = Depends(get_settings),
) -> dict[str, Any]:
    """Report denoising mode readiness, verified formats, and free-tier upload/resource limits."""
    caps = dict(jm.denoiser.get_capabilities())
    caps["supported_formats"] = {
        "scientific_fits": [".fits", ".fit", ".fts"],
        "photographic": [".tiff", ".tif", ".jpg", ".jpeg", ".png"],
    }
    caps["unsupported_formats"] = {
        "heic_heif": UNSUPPORTED_FORMAT_HINTS[".heic"],
        "dng": UNSUPPORTED_FORMAT_HINTS[".dng"],
    }
    caps["limits"] = {
        "max_files_per_job": settings.max_files_per_job,
        "max_upload_mb": settings.max_upload_mb,
        "max_combined_upload_mb": settings.max_combined_upload_mb,
        "max_active_jobs_per_user": settings.max_active_jobs_per_user,
        "max_daily_jobs_per_user": settings.max_daily_jobs_per_user,
        "max_image_width": settings.max_image_width,
        "max_image_height": settings.max_image_height,
        "max_image_pixels": settings.max_image_pixels,
        "max_processing_memory_mb": settings.max_processing_memory_mb,
        "uvicorn_workers": settings.uvicorn_workers,
    }
    caps["classifier"] = {
        "version": CLASSIFIER_VERSION,
        "categories": [cat.value for cat in ImageCategory],
    }
    caps["quality_analyzer"] = {
        "version": ANALYZER_VERSION,
        "paths": ["scientific_fits", "photographic"],
    }
    caps["adaptive_engine"] = {
        "version": ADAPTIVE_ENGINE_VERSION,
        "routes": ["scientific_fits", "photographic", "confirmation_required", "rejected"],
    }
    caps["photographic_engine"] = {
        "version": PHOTO_ENGINE_VERSION,
        "modes": ["conservative", "balanced", "custom"],
        "default_mode": "conservative",
        "formats": [".jpg", ".jpeg", ".png", ".tiff", ".tif"],
    }
    caps["deployment_profile"] = settings.deployment_profile
    caps["hosted_restrictions"] = {
        "is_free_tier": settings.is_free_profile,
        "fits_processing_enabled": settings.fits_processing_enabled,
        "fits_inspection_enabled": True,
        "photographic_enhancement_enabled": True,
        "ai_denoising_enabled": settings.ai_denoising_enabled,
        "ephemeral_storage": settings.is_free_profile,
        "cold_start_expected": settings.is_free_profile,
        "cold_start_idle_minutes": 15 if settings.is_free_profile else None,
        "max_active_jobs": settings.max_active_jobs_per_user,
        "memory_budget_mb": settings.max_processing_memory_mb,
        "notice": (
            "Hosted Free Tier (512 MB RAM, ephemeral storage): Photographic enhancement up to "
            f"{settings.max_image_width}x{settings.max_image_height} ({settings.max_upload_mb} MB) and "
            "lightweight FITS header/quality inspection are enabled. Full FITS calibration and PyTorch "
            "Tiny U-Net require local full mode (ASTROCLEAR_DEPLOYMENT_PROFILE=full)."
            if settings.is_free_profile
            else None
        ),
    }
    return caps


@router.post("/calibrate", response_model=JobSubmittedResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_calibration_job(
    request: Request,
    body: CalibrateRequest,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> JobSubmittedResponse:
    """Submit an asynchronous Level 3 scientific calibration job (FITS only)."""
    uid = validate_resource_id(body.upload_id, "upload_id")
    for extra in (body.bias_upload_id, body.dark_upload_id, body.flat_upload_id):
        if extra is not None:
            validate_resource_id(extra, "calibration_upload_id")

    client_ip = request.client.host if request.client else None
    try:
        job, job_token = await jm.submit_job("calibrate", uid, token, body.model_dump(), client_id=client_ip)
    except UserQuotaError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except JobLimitError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return JobSubmittedResponse(
        job_id=job.job_id,
        job_token=job_token,
        kind="calibrate",
        status=job.status,
        status_url=f"/api/v1/status/{job.job_id}",
    )


@router.post("/process", response_model=JobSubmittedResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_process_job(
    request: Request,
    body: ProcessRequest,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> JobSubmittedResponse:
    """Submit an asynchronous scientific FITS or photographic restoration job."""
    uid = validate_resource_id(body.upload_id, "upload_id")
    for extra in (body.secondary_upload_id, body.bias_upload_id, body.dark_upload_id, body.flat_upload_id):
        if extra is not None:
            validate_resource_id(extra, "calibration_upload_id")

    client_ip = request.client.host if request.client else None
    try:
        job, job_token = await jm.submit_job("process", uid, token, body.model_dump(), client_id=client_ip)
    except UserQuotaError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from exc
    except JobLimitError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except CheckpointUnavailableError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return JobSubmittedResponse(
        job_id=job.job_id,
        job_token=job_token,
        kind="process",
        status=job.status,
        status_url=f"/api/v1/status/{job.job_id}",
    )


@router.get("/status/{job_id}", response_model=JobStatusResponse)
def get_job_status(
    job_id: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> JobStatusResponse:
    """Poll asynchronous job status, progress percentage, and current stage."""
    jid = validate_resource_id(job_id, "job_id")
    try:
        job = jm.get_job(jid, token)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    return JobStatusResponse(
        job_id=job.job_id,
        kind=job.kind,
        status=job.status,
        progress=job.progress,
        stage=job.stage,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
        available_artifacts=sorted(job.artifacts.keys()),
        error=job.error,
    )


@router.get("/compare/{job_id}")
def compare_job_results(
    job_id: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    """Return quantitative before/after preservation metrics, reconstructed regions, and preview URLs."""
    jid = validate_resource_id(job_id, "job_id")
    try:
        job = jm.get_job(jid, token)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    if job.status != "completed" or job.compare_payload is None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Comparison unavailable while job status is {job.status!r}.",
        )
    return job.compare_payload


@router.get("/download/{job_id}/{artifact_name}")
def download_job_artifact(
    job_id: str,
    artifact_name: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> FileResponse:
    """Securely download an allowlisted output artifact owned by the caller."""
    jid = validate_resource_id(job_id, "job_id")
    try:
        path, media_type = jm.get_artifact_path(jid, artifact_name, token)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return FileResponse(
        path=path,
        media_type=media_type,
        filename=f"{jid[:8]}_{artifact_name}",
        headers={"Content-Disposition": f'attachment; filename="{jid[:8]}_{artifact_name}"'},
    )


@router.delete("/jobs/{job_id}")
async def cancel_or_delete_job(
    job_id: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> dict[str, Any]:
    """Cancel a running/queued job and purge its temporary files."""
    jid = validate_resource_id(job_id, "job_id")
    try:
        return await jm.cancel_job(jid, token)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
