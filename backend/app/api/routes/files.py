"""Upload, FITS validation, and metadata extraction routes."""

from __future__ import annotations

import shutil
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from app.api.deps import get_job_manager, get_settings
from app.api.schemas import MetadataResponse, UploadResponse, ValidationResponse
from app.config import Settings
from app.security import (
    ensure_within_base,
    extract_bearer_or_header_token,
    stream_validated_upload,
    validate_fits_structure,
    validate_resource_id,
)
from app.services.job_manager import JobManager, UploadRole

router = APIRouter(prefix="/api/v1", tags=["files"])


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_fits(
    file: UploadFile = File(...),
    role: UploadRole = Form(default="light"),
    existing_token: str | None = Depends(extract_bearer_or_header_token),
    settings: Settings = Depends(get_settings),
    jm: JobManager = Depends(get_job_manager),
) -> UploadResponse:
    """Stream and validate a FITS/FIT upload into isolated temporary storage."""
    upload_id = uuid.uuid4().hex
    dest_path = ensure_within_base(jm.uploads_dir / upload_id / "input.fits", jm.uploads_dir)
    try:
        info = await stream_validated_upload(
            upload_file=file,
            dest_path=dest_path,
            base_dir=jm.uploads_dir,
            max_bytes=settings.max_upload_bytes,
        )
        summary = validate_fits_structure(
            dest_path,
            max_width=settings.max_image_width,
            max_height=settings.max_image_height,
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
        header_summary=summary,
    )


@router.post("/validate", response_model=ValidationResponse)
async def validate_direct_fits(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    jm: JobManager = Depends(get_job_manager),
) -> ValidationResponse:
    """Validate an uploaded FITS file transiently without retaining it."""
    tmp_id = f"val_{uuid.uuid4().hex}"
    dest_path = ensure_within_base(jm.uploads_dir / tmp_id / "probe.fits", jm.uploads_dir)
    try:
        await stream_validated_upload(
            upload_file=file,
            dest_path=dest_path,
            base_dir=jm.uploads_dir,
            max_bytes=settings.max_upload_bytes,
        )
        summary = validate_fits_structure(
            dest_path,
            max_width=settings.max_image_width,
            max_height=settings.max_image_height,
        )
        return ValidationResponse(upload_id=None, valid=True, summary=summary)
    finally:
        if dest_path.parent.exists():
            for p in dest_path.parent.iterdir():
                p.unlink(missing_ok=True)
            dest_path.parent.rmdir()


@router.post("/validate/{upload_id}", response_model=ValidationResponse)
def validate_stored_fits(
    upload_id: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    settings: Settings = Depends(get_settings),
    jm: JobManager = Depends(get_job_manager),
) -> ValidationResponse:
    """Re-verify an already uploaded FITS file owned by the caller."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        rec = jm.get_upload(uid, token)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    summary = validate_fits_structure(
        rec.file_path,
        max_width=settings.max_image_width,
        max_height=settings.max_image_height,
    )
    return ValidationResponse(upload_id=uid, valid=True, summary=summary)


@router.get("/metadata/{upload_id}", response_model=MetadataResponse)
def get_fits_metadata(
    upload_id: str,
    token: str | None = Depends(extract_bearer_or_header_token),
    jm: JobManager = Depends(get_job_manager),
) -> MetadataResponse:
    """Extract sanitized FITS header and quick image quality summary."""
    uid = validate_resource_id(upload_id, "upload_id")
    try:
        payload = jm.get_metadata(uid, token)
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return MetadataResponse(**payload)
