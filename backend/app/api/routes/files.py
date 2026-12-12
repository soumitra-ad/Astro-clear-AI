"""Upload, multi-format validation, batch ingestion, and metadata extraction routes."""

from __future__ import annotations

import shutil
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.adaptive import AdaptiveRoutingConflictError
from app.api.deps import get_job_manager, get_settings
from app.api.schemas import (
    AdaptiveConfirmRequest,
    AdaptiveDecision,
    BatchUploadResponse,
    ClassificationOverrideRequest,
    ClassificationResponse,
    MetadataResponse,
    QualityReport,
    UploadResponse,
    ValidationResponse,
)
from app.config import Settings
from app.ingestion.preflight import classify_extension
from app.security import (
    ensure_within_base,
    extract_bearer_or_header_token,
    sanitize_error_text,
    stream_validated_upload,
    validate_resource_id,
    validate_uploaded_image,
)
from app.services.job_manager import JobManager, UploadRole

router = APIRouter(prefix="/api/v1", tags=["files"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_image(
    file: UploadFile = File(...),
    role: UploadRole = Form(default="light"),
    existing_token: str | None = Depends(extract_bearer_or_header_token),
    settings: Settings = Depends(get_settings),
    jm: JobManager = Depends(get_job_manager),
) -> UploadResponse:
    """Stream and preflight-validate a FITS or supported photographic file into isolated storage."""
    ext, _, _ = classify_extension(file.filename or "")
    upload_id = uuid.uuid4().hex
    dest_path = ensure_within_base(jm.uploads_dir / upload_id / f"input{ext}", jm.uploads_dir)
    try:
        info = await stream_validated_upload(
            upload_file=file,
            dest_path=dest_path,
            base_dir=jm.uploads_dir,
            max_bytes=settings.max_upload_bytes,
        )
        summary = validate_uploaded_image(
            dest_path,
            display_filename=info["display_filename"],
            max_width=settings.max_image_width,
            max_height=settings.max_image_height,
            max_pixels=settings.max_image_pixels,
            max_processing_memory_mb=settings.max_processing_memory_mb,
        )
    except HTTPException:
        shutil.rmtree(dest_path.parent, ignore_errors=True)
        raise

    rec, token = jm.register_upload(
        upload_id=upload_id,
        display_filename=info["display_filename"],
        role=role,
        file_path=dest_path,
        size_bytes=info["size_bytes"],
        validation_summary=summary,
        existing_token=existing_token,
    )
    return UploadResponse(
        upload_id=rec.upload_id,
        owner_token=token,
        display_filename=rec.display_filename,
        role=rec.role,
        size_bytes=rec.size_bytes,
        pipeline_kind=summary.get("pipeline_kind", "scientific_fits"),
        detected_format=summary.get("detected_format", "FITS"),
        estimated_processing_ram_mb=summary.get("estimated_processing_ram_mb"),
        header_summary=summary,
        classification=jm.classify_upload(rec.upload_id, token),
    )


@router.post("/upload/batch", response_model=BatchUploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_image_batch(
    files: list[UploadFile] = File(...),
    roles: list[UploadRole] | None = Form(default=None),
    existing_token: str | None = Depends(extract_bearer_or_header_token),
    settings: Settings = Depends(get_settings),
    jm: JobManager = Depends(get_job_manager),
) -> BatchUploadResponse:
    """Upload up to `max_files_per_job` (default 2) images enforcing combined byte & RAM caps."""
    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one image file is required.",
        )
    if len(files) > settings.max_files_per_job:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=(
                f"Received {len(files)} files; maximum {settings.max_files_per_job} image "
                "files per processing job are allowed."
            ),
        )

    created_dirs = []
    staged: list[tuple[str, str, UploadRole, object, int, dict]] = []
    combined_bytes = 0
    try:
        for idx, upload_file in enumerate(files):
            ext, _, _ = classify_extension(upload_file.filename or "")
            role: UploadRole = (
                roles[idx]
                if roles and idx < len(roles)
                else ("light" if idx == 0 else "dark")
            )
            remaining_budget = settings.max_combined_upload_bytes - combined_bytes
            if remaining_budget <= 0:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Combined upload size exceeds maximum allowed {settings.max_combined_upload_mb} MB per job.",
                )
            upload_id = uuid.uuid4().hex
            dest_path = ensure_within_base(jm.uploads_dir / upload_id / f"input{ext}", jm.uploads_dir)
            created_dirs.append(dest_path.parent)
            try:
                info = await stream_validated_upload(
                    upload_file=upload_file,
                    dest_path=dest_path,
                    base_dir=jm.uploads_dir,
                    max_bytes=min(settings.max_upload_bytes, remaining_budget),
                )
            except HTTPException as exc:
                if (
                    exc.status_code == status.HTTP_413_CONTENT_TOO_LARGE
                    and remaining_budget < settings.max_upload_bytes
                ):
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=(
                            f"Combined upload size exceeds maximum allowed "
                            f"{settings.max_combined_upload_mb} MB per job."
                        ),
                    ) from exc
                raise
            combined_bytes += info["size_bytes"]
            if combined_bytes > settings.max_combined_upload_bytes:
                raise HTTPException(
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    detail=f"Combined upload size exceeds maximum allowed {settings.max_combined_upload_mb} MB per job.",
                )
            summary = validate_uploaded_image(
                dest_path,
                display_filename=info["display_filename"],
                max_width=settings.max_image_width,
                max_height=settings.max_image_height,
                max_pixels=settings.max_image_pixels,
                max_processing_memory_mb=settings.max_processing_memory_mb,
            )
            staged.append((upload_id, info["display_filename"], role, dest_path, info["size_bytes"], summary))
    except HTTPException:
        for d in created_dirs:
            shutil.rmtree(d, ignore_errors=True)
        raise

    token = existing_token
    responses: list[UploadResponse] = []
    for upload_id, display_name, role, dest_path, size_bytes, summary in staged:
        rec, token = jm.register_upload(
            upload_id=upload_id,
            display_filename=display_name,
            role=role,
            file_path=dest_path,
            size_bytes=size_bytes,
            validation_summary=summary,
            existing_token=token,
        )
        responses.append(
            UploadResponse(
                upload_id=rec.upload_id,
                owner_token=token,
                display_filename=rec.display_filename,
                role=rec.role,
                size_bytes=rec.size_bytes,
                pipeline_kind=summary.get("pipeline_kind", "scientific_fits"),
                detected_format=summary.get("detected_format", "FITS"),
                estimated_processing_ram_mb=summary.get("estimated_processing_ram_mb"),
                header_summary=summary,
                classification=jm.classify_upload(rec.upload_id, token),
            )
        )

    assert token is not None
    return BatchUploadResponse(
        owner_token=token,
        files=responses,
        combined_size_bytes=combined_bytes,
    )


@router.post("/validate", response_model=ValidationResponse)
async def validate_direct_image(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    jm: JobManager = Depends(get_job_manager),
) -> ValidationResponse:
    """Validate an uploaded image transiently without retaining it."""
    ext, _, _ = classify_extension(file.filename or "")
    tmp_id = f"val_{uuid.uuid4().hex}"
    dest_path = ensure_within_base(jm.uploads_dir / tmp_id / f"probe{ext}", jm.uploads_dir)
    try:
        info = await stream_validated_upload(
            upload_file=file,
            dest_path=dest_path,
            base_dir=jm.uploads_dir,
            max_bytes=settings.max_upload_bytes,
        )
        summary = validate_uploaded_image(
            dest_path,
            display_filename=info["display_filename"],
            max_width=settings.max_image_width,
            max_height=settings.max_image_height,
            max_pixels=settings.max_image_pixels,
            max_processing_memory_mb=settings.max_processing_memory_mb,
        )
        return ValidationResponse(upload_id=None, valid=True, summary=summary)
    finally:
        if dest_path.parent.exists():
            shutil.rmtree(dest_path.parent, ignore_errors=True)


@router.post("/validate/{upload_id}", response_model=ValidationResponse)
def validate_stored_image(
    upload_id: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    settings: Settings = Depends(get_settings),
    jm: JobManager = Depends(get_job_manager),
) -> ValidationResponse:
    """Re-verify an already uploaded image owned by the caller."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        rec = jm.get_upload(uid, token)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    summary = validate_uploaded_image(
        rec.file_path,
        display_filename=rec.display_filename,
        max_width=settings.max_image_width,
        max_height=settings.max_image_height,
        max_pixels=settings.max_image_pixels,
        max_processing_memory_mb=settings.max_processing_memory_mb,
    )
    return ValidationResponse(upload_id=uid, valid=True, summary=summary)


@router.get("/metadata/{upload_id}", response_model=MetadataResponse)
def get_image_metadata(
    upload_id: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> MetadataResponse:
    """Extract sanitized FITS/EXIF metadata and quick image quality summary."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        payload = jm.get_metadata(uid, token)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return MetadataResponse(**payload)


@router.get("/classify/{upload_id}", response_model=ClassificationResponse)
@router.post("/classify/{upload_id}", response_model=ClassificationResponse)
def classify_stored_image(
    upload_id: str,
    refresh: bool = False,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> ClassificationResponse:
    """Return automatic Level 13 classification, evidence, and Level 15 pipeline suggestion."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        envelope = jm.classify_upload(uid, token, refresh=refresh)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ClassificationResponse(upload_id=uid, **envelope)


@router.put("/classify/{upload_id}/override", response_model=ClassificationResponse)
def override_stored_image_classification(
    upload_id: str,
    body: ClassificationOverrideRequest,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> ClassificationResponse:
    """Allow manual category override while preserving original automatic classification."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        envelope = jm.override_upload_classification(
            uid,
            token,
            category=body.classification,
            reason=body.reason,
        )
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return ClassificationResponse(upload_id=uid, **envelope)


@router.get("/quality/{upload_id}", response_model=QualityReport)
@router.post("/quality/{upload_id}", response_model=QualityReport)
async def analyze_stored_image_quality(
    upload_id: str,
    refresh: bool = False,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> QualityReport:
    """Run or fetch non-destructive Level 14 pre-enhancement quality report for an owned upload."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        payload = await jm.analyze_upload_quality(uid, token, refresh=refresh)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=sanitize_error_text(str(exc)),
        ) from exc
    return QualityReport(**payload)


@router.get("/adaptive/{upload_id}", response_model=AdaptiveDecision)
@router.post("/adaptive/{upload_id}", response_model=AdaptiveDecision)
async def preview_adaptive_decision(
    upload_id: str,
    refresh: bool = False,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> AdaptiveDecision:
    """Return non-executing Level 15 adaptive routing decision and quality-backed recommendations."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        payload = await jm.get_adaptive_decision(uid, token, refresh=refresh)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=sanitize_error_text(str(exc)),
        ) from exc
    return AdaptiveDecision(**payload)


@router.post("/adaptive/{upload_id}/confirm", response_model=AdaptiveDecision)
async def confirm_adaptive_decision_route(
    upload_id: str,
    body: AdaptiveConfirmRequest,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> AdaptiveDecision:
    """Record explicit user confirmation on a guarded adaptive routing plan without executing jobs."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        payload = await jm.confirm_adaptive_decision(uid, token, body)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AdaptiveRoutingConflictError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=sanitize_error_text(str(exc)),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=sanitize_error_text(str(exc)),
        ) from exc
    return AdaptiveDecision(**payload)
