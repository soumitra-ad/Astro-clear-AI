"""Typed Pydantic schemas for AstroClear AI FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from app.services.denoiser_service import DenoiseMode
from app.services.job_manager import UploadRole


class UploadResponse(BaseModel):
    upload_id: str
    owner_token: str
    display_filename: str
    role: UploadRole
    size_bytes: int
    pipeline_kind: Literal["scientific_fits", "photographic"] = "scientific_fits"
    detected_format: str = "FITS"
    estimated_processing_ram_mb: float | None = None
    header_summary: dict[str, Any]


class BatchUploadResponse(BaseModel):
    owner_token: str
    files: list[UploadResponse]
    combined_size_bytes: int


class ValidationResponse(BaseModel):
    upload_id: str | None = None
    valid: bool
    summary: dict[str, Any]


class MetadataResponse(BaseModel):
    upload_id: str
    display_filename: str
    role: UploadRole
    size_bytes: int
    pipeline_kind: Literal["scientific_fits", "photographic"] = "scientific_fits"
    detected_format: str = "FITS"
    header_summary: dict[str, Any]
    quick_metrics: dict[str, Any]


class CalibrateRequest(BaseModel):
    upload_id: str = Field(..., min_length=32, max_length=32)
    bias_upload_id: str | None = Field(default=None, min_length=32, max_length=32)
    dark_upload_id: str | None = Field(default=None, min_length=32, max_length=32)
    flat_upload_id: str | None = Field(default=None, min_length=32, max_length=32)
    use_default_masters: bool = False
    dark_mode: Literal["auto", "pedestal", "pixelwise", "off"] = "auto"
    repair_hot_pixels: bool = True
    strict_calibration: bool = False


class ProcessRequest(BaseModel):
    upload_id: str = Field(..., min_length=32, max_length=32)
    secondary_upload_id: str | None = Field(default=None, min_length=32, max_length=32)
    bias_upload_id: str | None = Field(default=None, min_length=32, max_length=32)
    dark_upload_id: str | None = Field(default=None, min_length=32, max_length=32)
    flat_upload_id: str | None = Field(default=None, min_length=32, max_length=32)
    use_default_masters: bool = False
    enable_calibration: bool = True
    strict_calibration: bool = False
    dark_mode: Literal["auto", "pedestal", "pixelwise", "off"] = "auto"
    repair_hot_pixels: bool = True
    enable_background_correction: bool = True
    background_method: Literal["poly2", "poly3", "rbf"] = "poly2"
    background_target_pedestal: float | None = Field(default=None, ge=0.0, le=0.5)
    enable_trail_detection: bool = True
    enable_trail_removal: bool = True
    trail_snr_thresh: float = Field(default=3.8, ge=2.0, le=10.0)
    denoise_mode: DenoiseMode = "off"


class JobSubmittedResponse(BaseModel):
    job_id: str
    job_token: str
    kind: Literal["calibrate", "process"]
    status: str
    status_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    kind: Literal["calibrate", "process"]
    status: str
    progress: int
    stage: str
    created_at: float
    started_at: float | None = None
    finished_at: float | None = None
    available_artifacts: list[str]
    error: str | None = None
