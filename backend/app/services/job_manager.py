"""Isolated async job execution, ownership tracking, and TTL cleanup."""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import shutil
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.adaptive import (
    AdaptiveConfirmRequest,
    AdaptiveDecision,
    AdaptiveRoutingConflictError,
    apply_adaptive_confirmation,
    evaluate_adaptive_decision,
)
from app.classification import (
    ImageCategory,
    UserClassificationOverride,
    build_classification_envelope,
    classify_uploaded_image,
)
from app.config import Settings
from app.ingestion import (
    ingest_image,
    run_photographic_restoration,
    save_photographic_output,
)
from app.photographic import (
    PHOTO_ENGINE_VERSION,
    EnhancementMode,
    PhotographicCustomParams,
    enhance_photographic_image,
    save_and_validate_photographic_artifact,
)
from app.processing.metrics import compute_preservation_metrics
from app.processing.stars import detect_stars
from app.quality import analyze_image_quality

# Lazily loaded only for scientific FITS jobs so the free hosted profile skips ccdproc.
CalibrationEngine: Any = None
from app.security import (
    ensure_within_base,
    generate_owner_token,
    sanitize_error_text,
    validate_uploaded_image,
    verify_ownership,
)
from app.services.denoiser_service import CheckpointUnavailableError, DenoiseMode, DenoiserService
from app.services.preview import (
    render_photographic_png,
    render_photographic_trail_overlay_png,
    render_stretched_png,
    render_trail_overlay_png,
)

logger = logging.getLogger("astroclear.jobs")


class JobLimitError(RuntimeError):
    """Raised when upload count, combined bytes, or format compatibility rules are violated."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


class UserQuotaError(RuntimeError):
    """Raised when per-user concurrent or daily UTC job quotas are exceeded."""


UploadRole = Literal["light", "bias", "dark", "flat"]
JobKind = Literal["calibrate", "process"]
JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]

ALLOWLISTED_ARTIFACTS = {
    "restored.fits": "application/fits",
    "restored.png": "image/png",
    "restored.tiff": "image/tiff",
    "restored.jpg": "image/jpeg",
    "calibrated.fits": "application/fits",
    "background_model.fits": "application/fits",
    "trail_mask.fits": "application/fits",
    "audit.json": "application/json",
    "before_preview.png": "image/png",
    "after_preview.png": "image/png",
    "trail_overlay.png": "image/png",
}


@dataclass
class UploadRecord:
    upload_id: str
    owner_digest: str
    display_filename: str
    role: UploadRole
    file_path: Path
    size_bytes: int
    created_at: float
    pipeline_kind: Literal["scientific_fits", "photographic"] = "scientific_fits"
    detected_format: str = "FITS"
    validation_summary: dict[str, Any] | None = None
    auto_classification: dict[str, Any] | None = None
    user_override: dict[str, Any] | None = None
    quality_report: dict[str, Any] | None = None
    adaptive_decision: dict[str, Any] | None = None


@dataclass
class JobRecord:
    job_id: str
    kind: JobKind
    owner_digest: str
    upload_id: str
    session_digest: str = ""
    client_id: str | None = None
    status: JobStatus = "queued"
    progress: int = 0
    stage: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    work_dir: Path = field(default_factory=Path)
    output_dir: Path = field(default_factory=Path)
    artifacts: dict[str, str] = field(default_factory=dict)
    compare_payload: dict[str, Any] | None = None
    error: str | None = None
    cancelled_event: threading.Event = field(default_factory=threading.Event)
    worker_started: bool = False
    worker_done: threading.Event = field(default_factory=threading.Event)
    async_task: asyncio.Task[Any] | None = None


class JobManager:
    """Manages isolated uploads, concurrent bounded async jobs, and TTL cleanup."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_dir = Path(settings.temp_dir).resolve()
        self.uploads_dir = self.base_dir / "uploads"
        self.jobs_dir = self.base_dir / "jobs"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._uploads: dict[str, UploadRecord] = {}
        self._jobs: dict[str, JobRecord] = {}
        self._daily_job_counts: dict[tuple[str, str], int] = {}
        self._quality_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._adaptive_tasks: dict[str, asyncio.Task[dict[str, Any]]] = {}
        self._semaphore: asyncio.Semaphore | None = None
        self.denoiser = DenoiserService(
            settings.checkpoint_path,
            expected_sha256=settings.checkpoint_sha256 or None,
            allow_ml=settings.ai_denoising_enabled,
        )

    def _get_semaphore(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(max(1, self.settings.max_concurrent_jobs))
        return self._semaphore

    def register_upload(
        self,
        upload_id: str,
        display_filename: str,
        role: UploadRole,
        file_path: Path,
        size_bytes: int,
        validation_summary: dict[str, Any],
        existing_token: str | None = None,
    ) -> tuple[UploadRecord, str]:
        self.cleanup_expired()
        if existing_token and len(existing_token) >= 16:
            from app.security import hash_token

            token = existing_token
            digest = hash_token(token)
        else:
            token, digest = generate_owner_token()
        safe_file = ensure_within_base(file_path, self.uploads_dir)
        cls_res = classify_uploaded_image(validation_summary, file_path=safe_file)
        rec = UploadRecord(
            upload_id=upload_id,
            owner_digest=digest,
            display_filename=display_filename,
            role=role,
            file_path=safe_file,
            size_bytes=size_bytes,
            created_at=time.time(),
            pipeline_kind=validation_summary.get("pipeline_kind", "scientific_fits"),
            detected_format=validation_summary.get("detected_format", "FITS"),
            validation_summary=validation_summary,
            auto_classification=cls_res.to_dict(),
        )
        with self._lock:
            self._uploads[upload_id] = rec
        return rec, token

    def classify_upload(
        self,
        upload_id: str,
        token: str | None,
        *,
        refresh: bool = False,
    ) -> dict[str, Any]:
        rec = self.get_upload(upload_id, token)
        if refresh or rec.auto_classification is None:
            summary = rec.validation_summary or validate_uploaded_image(
                rec.file_path,
                display_filename=rec.display_filename,
                max_width=self.settings.max_image_width,
                max_height=self.settings.max_image_height,
                max_pixels=self.settings.max_image_pixels,
                max_processing_memory_mb=self.settings.max_processing_memory_mb,
            )
            cls_res = classify_uploaded_image(summary, file_path=rec.file_path)
            with self._lock:
                rec.validation_summary = summary
                rec.auto_classification = cls_res.to_dict()
        return build_classification_envelope(
            rec.auto_classification,
            rec.user_override,
            rec.validation_summary,
        )

    def override_upload_classification(
        self,
        upload_id: str,
        token: str | None,
        category: ImageCategory,
        reason: str | None = None,
    ) -> dict[str, Any]:
        rec = self.get_upload(upload_id, token)
        if rec.auto_classification is None:
            self.classify_upload(upload_id, token, refresh=True)
        cleaned_reason = sanitize_error_text(reason.strip())[:240] if reason and reason.strip() else None
        override = UserClassificationOverride(
            selected_classification=category,
            override_reason=cleaned_reason,
        ).to_dict()
        with self._lock:
            rec.user_override = override
            # Invalidate cached quality & adaptive reports so category changes propagate cleanly
            rec.quality_report = None
            rec.adaptive_decision = None
        assert rec.auto_classification is not None
        return build_classification_envelope(
            rec.auto_classification,
            rec.user_override,
            rec.validation_summary,
        )

    async def analyze_upload_quality(
        self,
        upload_id: str,
        token: str | None,
        *,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Run or return cached non-destructive Level 14 quality report with single-flight dedup."""
        rec = self.get_upload(upload_id, token)

        with self._lock:
            if not refresh and rec.quality_report is not None:
                return rec.quality_report
            existing_task = self._quality_tasks.get(upload_id)

        if existing_task is not None and not existing_task.done():
            return await existing_task

        envelope = self.classify_upload(upload_id, token)
        effective_category = str(envelope.get("classification") or "UNKNOWN_REVIEW_REQUIRED")
        summary = dict(rec.validation_summary or {})
        if not summary:
            summary = validate_uploaded_image(
                rec.file_path,
                display_filename=rec.display_filename,
                max_width=self.settings.max_image_width,
                max_height=self.settings.max_image_height,
                max_pixels=self.settings.max_image_pixels,
                max_processing_memory_mb=self.settings.max_processing_memory_mb,
            )

        async def _run_quality() -> dict[str, Any]:
            async with self._get_semaphore():
                report = await asyncio.to_thread(
                    analyze_image_quality,
                    rec.file_path,
                    upload_id=upload_id,
                    header_summary=summary,
                    image_category=effective_category,
                )
                payload = report.model_dump()
                with self._lock:
                    if upload_id in self._uploads:
                        self._uploads[upload_id].quality_report = payload
                        self._uploads[upload_id].adaptive_decision = None
                return payload

        with self._lock:
            again_task = self._quality_tasks.get(upload_id)
            if again_task is not None and not again_task.done():
                task = again_task
            else:
                task = asyncio.create_task(_run_quality())
                self._quality_tasks[upload_id] = task

        try:
            return await task
        finally:
            with self._lock:
                if self._quality_tasks.get(upload_id) is task and task.done():
                    self._quality_tasks.pop(upload_id, None)

    async def get_adaptive_decision(
        self,
        upload_id: str,
        token: str | None,
        *,
        refresh: bool = False,
    ) -> dict[str, Any]:
        """Evaluate non-executing Level 15 adaptive pipeline routing & recommendations."""
        rec = self.get_upload(upload_id, token)

        with self._lock:
            if not refresh and rec.adaptive_decision is not None:
                return rec.adaptive_decision
            existing_task = self._adaptive_tasks.get(upload_id)

        if existing_task is not None and not existing_task.done():
            return await existing_task

        async def _compute() -> dict[str, Any]:
            cls_env = self.classify_upload(upload_id, token)
            summary = dict(rec.validation_summary or {})
            if not summary:
                summary = validate_uploaded_image(
                    rec.file_path,
                    display_filename=rec.display_filename,
                    max_width=self.settings.max_image_width,
                    max_height=self.settings.max_image_height,
                    max_pixels=self.settings.max_image_pixels,
                    max_processing_memory_mb=self.settings.max_processing_memory_mb,
                )

            q_rep = rec.quality_report
            if q_rep is None or refresh:
                try:
                    q_rep = await self.analyze_upload_quality(upload_id, token, refresh=False)
                except ValueError:
                    q_rep = None

            tiny_ok, _, _ = self.denoiser.check_checkpoint()
            decision = evaluate_adaptive_decision(
                upload_id=upload_id,
                header_summary=summary,
                classification_envelope=cls_env,
                quality_report=q_rep,
                tiny_unet_available=bool(tiny_ok),
            )
            payload = decision.model_dump()
            with self._lock:
                if upload_id in self._uploads:
                    self._uploads[upload_id].adaptive_decision = payload
            return payload

        with self._lock:
            again = self._adaptive_tasks.get(upload_id)
            if again is not None and not again.done():
                task = again
            else:
                task = asyncio.create_task(_compute())
                self._adaptive_tasks[upload_id] = task

        try:
            return await task
        finally:
            with self._lock:
                if self._adaptive_tasks.get(upload_id) is task and task.done():
                    self._adaptive_tasks.pop(upload_id, None)

    async def confirm_adaptive_decision(
        self,
        upload_id: str,
        token: str | None,
        req: AdaptiveConfirmRequest,
    ) -> dict[str, Any]:
        """Record explicit user confirmation on an AdaptiveDecision enforcing format safety."""
        current_dict = await self.get_adaptive_decision(upload_id, token, refresh=False)
        current = AdaptiveDecision(**current_dict)
        updated = apply_adaptive_confirmation(current, req)
        payload = updated.model_dump()
        with self._lock:
            if upload_id in self._uploads:
                self._uploads[upload_id].adaptive_decision = payload
        return payload

    def get_upload(self, upload_id: str, token: str | None) -> UploadRecord:
        self.cleanup_expired()
        with self._lock:
            rec = self._uploads.get(upload_id)
        if rec is None:
            raise LookupError("Upload not found or expired.")
        verify_ownership(token, rec.owner_digest)
        return rec

    def get_metadata(self, upload_id: str, token: str | None) -> dict[str, Any]:
        rec = self.get_upload(upload_id, token)
        summary = validate_uploaded_image(
            rec.file_path,
            display_filename=rec.display_filename,
            max_width=self.settings.max_image_width,
            max_height=self.settings.max_image_height,
            max_pixels=self.settings.max_image_pixels,
            max_processing_memory_mb=self.settings.max_processing_memory_mb,
        )
        norm = ingest_image(
            rec.file_path,
            display_filename=rec.display_filename,
            max_width=self.settings.max_image_width,
            max_height=self.settings.max_image_height,
            max_pixels=self.settings.max_image_pixels,
            max_processing_memory_mb=self.settings.max_processing_memory_mb,
        )
        data = norm.data
        if norm.pipeline_kind == "scientific_fits":
            bayerpat = summary.get("bayerpat") or "RGGB"
            quick_stars = detect_stars(data, bayerpat=bayerpat) if data.ndim == 2 else None
            sample_slice = data[::2, ::2] if data.ndim == 2 else data[:, ::2, ::2]
        else:
            if data.ndim == 2:
                lum = data
                rgb_view = np.stack([lum, lum, lum], axis=-1)
            else:
                rgb_view = data[..., :3]
                lum = (0.2126 * rgb_view[..., 0] + 0.7152 * rgb_view[..., 1] + 0.0722 * rgb_view[..., 2]).astype(np.float32)
            quick_stars = detect_stars(rgb_view)
            sample_slice = lum[::2, ::2]
        return {
            "upload_id": rec.upload_id,
            "display_filename": rec.display_filename,
            "role": rec.role,
            "size_bytes": rec.size_bytes,
            "pipeline_kind": norm.pipeline_kind,
            "detected_format": norm.detected_format,
            "header_summary": summary,
            "classification": self.classify_upload(upload_id, token),
            "quick_metrics": {
                "pixel_min": round(float(np.min(data)), 6),
                "pixel_max": round(float(np.max(data)), 6),
                "pixel_median": round(float(np.median(sample_slice)), 6),
                "bg_noise_hf": quick_stars.bg_noise_hf if quick_stars else None,
                "star_count_est": quick_stars.star_count if quick_stars else None,
            },
        }

    def _resolve_masters(
        self,
        token: str | None,
        bias_upload_id: str | None,
        dark_upload_id: str | None,
        flat_upload_id: str | None,
        use_default_masters: bool,
    ) -> tuple[Path | None, Path | None, Path | None]:
        bias_p = self.get_upload(bias_upload_id, token).file_path if bias_upload_id else None
        dark_p = self.get_upload(dark_upload_id, token).file_path if dark_upload_id else None
        flat_p = self.get_upload(flat_upload_id, token).file_path if flat_upload_id else None

        if use_default_masters and self.settings.dataset_root:
            cal_dir = Path(self.settings.dataset_root) / "Calibration_frames"
            if cal_dir.is_dir():
                if bias_p is None and (cal_dir / "Master_Bias.fit").is_file():
                    bias_p = cal_dir / "Master_Bias.fit"
                if dark_p is None and (cal_dir / "Master_Dark.fit").is_file():
                    dark_p = cal_dir / "Master_Dark.fit"
                if flat_p is None and (cal_dir / "Master_Flat.fit").is_file():
                    flat_p = cal_dir / "Master_Flat.fit"
        return bias_p, dark_p, flat_p

    async def submit_job(
        self,
        kind: JobKind,
        upload_id: str,
        token: str | None,
        params: dict[str, Any],
        client_id: str | None = None,
    ) -> tuple[JobRecord, str]:
        self.cleanup_expired()
        upload_rec = self.get_upload(upload_id, token)

        # Collect distinct referenced uploads to enforce per-job count & combined byte limits
        ref_ids: list[str] = [upload_rec.upload_id]
        for key in ("secondary_upload_id", "bias_upload_id", "dark_upload_id", "flat_upload_id"):
            val = params.get(key)
            if val and val not in ref_ids:
                ref_ids.append(val)

        ref_recs = [upload_rec] + [self.get_upload(uid, token) for uid in ref_ids[1:]]
        if kind == "process" and len(ref_recs) > self.settings.max_files_per_job:
            raise JobLimitError(
                f"Attached {len(ref_recs)} files; maximum {self.settings.max_files_per_job} image "
                "files per processing job are allowed.",
                status_code=422,
            )

        combined_bytes = sum(r.size_bytes for r in ref_recs)
        if combined_bytes > self.settings.max_combined_upload_bytes:
            raise JobLimitError(
                f"Combined upload size ({combined_bytes / (1024 * 1024):.2f} MB) exceeds maximum "
                f"allowed {self.settings.max_combined_upload_mb} MB per job.",
                status_code=413,
            )

        has_cal_masters = any(
            params.get(k) is not None for k in ("bias_upload_id", "dark_upload_id", "flat_upload_id")
        ) or bool(params.get("use_default_masters", False))

        # Level 15 safety guard: never run pipelines on unsupported/non-astronomical uploads
        effective_cat = (
            (upload_rec.user_override or {}).get("selected_classification")
            or (upload_rec.auto_classification or {}).get("classification")
        )
        if effective_cat == "UNSUPPORTED_NON_ASTRONOMICAL":
            raise JobLimitError(
                "Uploaded frame is classified as unsupported or non-astronomical and cannot be processed. "
                "Override the classification first only if this is genuine astronomical data.",
                status_code=422,
            )

        if kind == "process" and bool(params.get("enforce_adaptive_confirmation", False)):
            if upload_rec.adaptive_decision is None:
                await self.get_adaptive_decision(upload_id, token, refresh=False)
            dec = upload_rec.adaptive_decision or {}
            if dec.get("selected_pipeline") == "rejected":
                raise JobLimitError(
                    "Adaptive routing rejected this upload; processing is blocked.",
                    status_code=422,
                )
            if not dec.get("execution_allowed", False):
                reasons = "; ".join(dec.get("confirmation_reasons") or ["Explicit confirmation required."])
                raise JobLimitError(
                    f"Adaptive confirmation required before execution: {reasons}",
                    status_code=409,
                )

        denoise_mode: DenoiseMode = params.get("denoise_mode", "off")
        if self.settings.is_free_profile:
            if kind == "calibrate" or has_cal_masters:
                raise JobLimitError(
                    "Scientific FITS calibration is disabled on the hosted free tier (512 MB RAM limit). "
                    "Only FITS header validation, metadata/quality inspection, and bounded photographic "
                    "enhancement (<= 1024x1024) are active here. Run locally with "
                    "ASTROCLEAR_DEPLOYMENT_PROFILE=full for FITS calibration.",
                    status_code=422,
                )
            if upload_rec.pipeline_kind == "scientific_fits":
                raise JobLimitError(
                    "Full scientific FITS processing is disabled on the hosted free tier (512 MB RAM limit). "
                    "FITS validation, metadata, classification, and quality inspection remain available, "
                    "or run locally with ASTROCLEAR_DEPLOYMENT_PROFILE=full for scientific processing.",
                    status_code=422,
                )
            if denoise_mode == "tiny_unet_n2n":
                raise JobLimitError(
                    "Tiny U-Net PyTorch denoising is disabled on the hosted free tier (512 MB RAM limit).",
                    status_code=422,
                )

        if upload_rec.pipeline_kind == "photographic":
            if kind == "calibrate" or has_cal_masters:
                raise JobLimitError(
                    "FITS calibration (bias/dark/flat) cannot be applied to photographic JPEG/PNG/TIFF images.",
                    status_code=422,
                )
            if denoise_mode == "tiny_unet_n2n":
                raise JobLimitError(
                    "Tiny U-Net AI denoising applies strictly to linear RGGB Bayer FITS mosaics, "
                    "not pre-debayered photographic captures.",
                    status_code=422,
                )
        else:
            for r in ref_recs[1:]:
                if r.pipeline_kind != "scientific_fits" and (
                    r.upload_id in (params.get("bias_upload_id"), params.get("dark_upload_id"), params.get("flat_upload_id"))
                ):
                    raise JobLimitError(
                        "Calibration masters (Bias/Dark/Flat) must be scientific FITS files, not JPEG/PNG/TIFF.",
                        status_code=422,
                    )

        # Fail fast if tiny_unet_n2n requested when checkpoint is missing/incompatible
        if kind == "process" and denoise_mode == "tiny_unet_n2n":
            ok, reason, _ = self.denoiser.check_checkpoint()
            if not ok:
                raise CheckpointUnavailableError(reason)

        bias_p, dark_p, flat_p = self._resolve_masters(
            token=token,
            bias_upload_id=params.get("bias_upload_id"),
            dark_upload_id=params.get("dark_upload_id"),
            flat_upload_id=params.get("flat_upload_id"),
            use_default_masters=bool(params.get("use_default_masters", False)),
        )

        # Enforce free-tier concurrent active job limit (1) and daily UTC accepted job quota (5)
        utc_day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        norm_client = (client_id or "").strip() or None
        user_keys = [f"tok:{upload_rec.owner_digest}"]
        if norm_client and norm_client != "testclient":
            user_keys.append(f"ip:{norm_client}")

        with self._lock:
            active_for_user = sum(
                1
                for j in self._jobs.values()
                if j.status in ("queued", "running")
                and (
                    j.session_digest == upload_rec.owner_digest
                    or (norm_client and norm_client != "testclient" and j.client_id == norm_client)
                )
            )
            if active_for_user >= self.settings.max_active_jobs_per_user:
                raise UserQuotaError(
                    f"Active job limit reached ({self.settings.max_active_jobs_per_user} active job per user). "
                    "Wait for the active job to finish or cancel it first."
                )
            for uk in user_keys:
                used = self._daily_job_counts.get((utc_day, uk), 0)
                if used >= self.settings.max_daily_jobs_per_user:
                    raise UserQuotaError(
                        f"Daily quota reached ({self.settings.max_daily_jobs_per_user} accepted jobs per UTC day). "
                        "Try again after 00:00 UTC."
                    )
            for uk in user_keys:
                self._daily_job_counts[(utc_day, uk)] = self._daily_job_counts.get((utc_day, uk), 0) + 1

        job_id = uuid.uuid4().hex
        job_token, job_digest = generate_owner_token()
        job_root = ensure_within_base(self.jobs_dir / job_id, self.jobs_dir)
        work_dir = ensure_within_base(job_root / "work", job_root)
        output_dir = ensure_within_base(job_root / "outputs", job_root)
        work_dir.mkdir(parents=True, exist_ok=True)
        output_dir.mkdir(parents=True, exist_ok=True)

        job = JobRecord(
            job_id=job_id,
            kind=kind,
            owner_digest=job_digest,
            upload_id=upload_rec.upload_id,
            session_digest=upload_rec.owner_digest,
            client_id=norm_client,
            work_dir=work_dir,
            output_dir=output_dir,
        )
        with self._lock:
            self._jobs[job_id] = job

        job.async_task = asyncio.create_task(
            self._run_job_async(
                job,
                upload_rec.file_path,
                bias_p,
                dark_p,
                flat_p,
                {
                    **params,
                    "_display_filename": upload_rec.display_filename,
                    "_effective_category": effective_cat or "UNKNOWN_REVIEW_REQUIRED",
                    "_quality_report": upload_rec.quality_report,
                    "_adaptive_decision": upload_rec.adaptive_decision,
                },
            )
        )
        return job, job_token

    async def _run_job_async(
        self,
        job: JobRecord,
        light_path: Path,
        bias_path: Path | None,
        dark_path: Path | None,
        flat_path: Path | None,
        params: dict[str, Any],
    ) -> None:
        sem = self._get_semaphore()
        async with sem:
            if job.cancelled_event.is_set():
                return
            job.status = "running"
            job.started_at = time.time()
            job.progress = 10
            job.stage = "loading_fits"
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(
                        self._execute_job_sync,
                        job,
                        light_path,
                        bias_path,
                        dark_path,
                        flat_path,
                        params,
                    ),
                    timeout=self.settings.job_timeout_seconds,
                )
                if job.cancelled_event.is_set():
                    job.status = "cancelled"
                    job.stage = "cancelled"
                else:
                    job.status = "completed"
                    job.progress = 100
                    job.stage = "completed"
            except asyncio.TimeoutError:
                job.status = "failed"
                job.stage = "timeout"
                job.error = f"Processing exceeded timeout of {self.settings.job_timeout_seconds}s."
                logger.warning("job_timeout job_id=%s", job.job_id)
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.stage = "cancelled"
                job.error = "Job was cancelled."
            except Exception as exc:
                job.status = "failed"
                job.stage = "failed"
                job.error = sanitize_error_text(str(exc))
                logger.warning("job_failed job_id=%s error=%s", job.job_id, exc)
            finally:
                job.finished_at = time.time()
                # Always purge transient work_dir; purge entire job_root if cancelled or failed
                if job.cancelled_event.is_set() or job.status in ("cancelled", "failed"):
                    shutil.rmtree(self.jobs_dir / job.job_id, ignore_errors=True)
                elif job.work_dir.exists():
                    shutil.rmtree(job.work_dir, ignore_errors=True)
                if self.settings.is_free_profile:
                    gc.collect()

    def _execute_job_sync(
        self,
        job: JobRecord,
        light_path: Path,
        bias_path: Path | None,
        dark_path: Path | None,
        flat_path: Path | None,
        params: dict[str, Any],
    ) -> None:
        job.worker_started = True
        try:
            self._execute_job_sync_impl(job, light_path, bias_path, dark_path, flat_path, params)
        finally:
            job.worker_done.set()

    def _execute_job_sync_impl(
        self,
        job: JobRecord,
        light_path: Path,
        bias_path: Path | None,
        dark_path: Path | None,
        flat_path: Path | None,
        params: dict[str, Any],
    ) -> None:
        def _check_cancel() -> None:
            if job.cancelled_event.is_set():
                raise RuntimeError("Job cancelled by user.")

        _check_cancel()
        display_name = str(params.get("_display_filename") or light_path.name)
        norm_img = ingest_image(
            light_path,
            display_filename=display_name,
            max_width=self.settings.max_image_width,
            max_height=self.settings.max_image_height,
            max_pixels=self.settings.max_image_pixels,
            max_processing_memory_mb=self.settings.max_processing_memory_mb,
        )

        # Pipeline B: Photographic images (JPEG, PNG, TIFF) — never enter FITS CalibrationEngine
        if norm_img.pipeline_kind == "photographic":
            job.progress = 30
            job.stage = "photographic_enhancement"
            photo_mode: EnhancementMode = params.get("photographic_mode", "conservative")
            raw_custom = params.get("photographic_params")
            custom_obj = (
                PhotographicCustomParams(**raw_custom)
                if isinstance(raw_custom, dict)
                else raw_custom
            )
            eff_cat = str(params.get("_effective_category") or "UNKNOWN_REVIEW_REQUIRED")
            q_rep = params.get("_quality_report")
            ad_dec = params.get("_adaptive_decision")

            enh_res = enhance_photographic_image(
                norm_img,
                source_path=light_path,
                mode=photo_mode,
                custom_params=custom_obj,
                image_category=eff_cat,
                quality_report=q_rep,
                adaptive_decision=ad_dec,
                enable_trail_detection=bool(params.get("enable_trail_detection", False)),
                enable_trail_removal=bool(params.get("enable_trail_removal", False)),
                trail_snr_thresh=float(params.get("trail_snr_thresh", 3.8)),
                cancel_check=_check_cancel,
            )
            _check_cancel()
            job.progress = 75
            job.stage = "saving_outputs"

            artifacts: dict[str, str] = {}
            before_png = job.output_dir / "before_preview.png"
            after_png = job.output_dir / "after_preview.png"
            render_photographic_png(norm_img.data, before_png)
            render_photographic_png(enh_res.enhanced_data, after_png)
            artifacts["before_preview.png"] = str(before_png)
            artifacts["after_preview.png"] = str(after_png)

            if enh_res.trail_mask is not None and np.any(enh_res.trail_mask):
                overlay_png = job.output_dir / "trail_overlay.png"
                render_photographic_trail_overlay_png(norm_img.data, enh_res.trail_mask, overlay_png)
                artifacts["trail_overlay.png"] = str(overlay_png)

            out_png = save_and_validate_photographic_artifact(
                enh_res.enhanced_data,
                job.output_dir / "restored.png",
                alpha_channel=enh_res.alpha_channel,
                bit_depth=norm_img.bit_depth,
            )
            artifacts["restored.png"] = str(out_png)
            primary_artifact = "restored.png"

            if (norm_img.bit_depth or 8) >= 16 or norm_img.detected_format == "TIFF":
                out_tiff = save_and_validate_photographic_artifact(
                    enh_res.enhanced_data,
                    job.output_dir / "restored.tiff",
                    alpha_channel=enh_res.alpha_channel,
                    bit_depth=max(norm_img.bit_depth or 8, 16),
                )
                artifacts["restored.tiff"] = str(out_tiff)
                primary_artifact = "restored.tiff"
            elif norm_img.detected_format == "JPEG":
                out_jpg = save_and_validate_photographic_artifact(
                    enh_res.enhanced_data,
                    job.output_dir / "restored.jpg",
                    alpha_channel=None,
                    bit_depth=8,
                )
                artifacts["restored.jpg"] = str(out_jpg)
                primary_artifact = "restored.jpg"

            # Compute numeric preservation summary cleanly using existing metrics utility
            metrics = compute_preservation_metrics(
                before_img=norm_img.data,
                after_img=enh_res.enhanced_data,
                is_bayer=False,
                reconstructed_mask=enh_res.trail_mask,
            )

            recon_regions = list(enh_res.reconstructed_regions)
            recon_pct = float(enh_res.reconstructed_pct)
            recon_count = int(enh_res.reconstructed_pixel_count)
            notice = (
                f"Harmonic inpainting filled {recon_count} pixels ({recon_pct}%) strictly inside the trail mask; unmasked pixels remain unaltered."
                if recon_count > 0
                else "No trail pixel interpolation performed."
            )
            limitations = [
                "Photographic pipeline (Pipeline B): FITS bias/dark/flat calibration never applies to JPEG, PNG, or TIFF images.",
                "Conservative photographic enhancements adjust tone/smoothness within existing bit depth and do not synthesize missing optical detail.",
            ] + list(enh_res.warnings)

            applied_dicts = [op.to_dict() for op in enh_res.applied_operations]
            skipped_dicts = [op.to_dict() for op in enh_res.skipped_operations]
            denoise_applied = any(op["operation_id"] == "noise_reduction" for op in applied_dicts)
            denoise_info = {
                "mode": enh_res.mode if denoise_applied else "off",
                "applied": denoise_applied,
                "engine_version": PHOTO_ENGINE_VERSION,
            }

            audit = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "job_id": job.job_id,
                "pipeline_kind": "photographic",
                "engine_version": PHOTO_ENGINE_VERSION,
                "processing_mode": enh_res.mode,
                "processing_duration_ms": enh_res.duration_ms,
                "output_validation_status": "VALIDATED" if enh_res.output_validation_passed else "FAILED",
                "alpha_preserved": enh_res.alpha_channel is not None,
                "ingestion": norm_img.to_descriptor(),
                "applied_operations": applied_dicts,
                "skipped_operations": skipped_dicts,
                "warnings": enh_res.warnings,
                "denoising": denoise_info,
                "trail_removal": {
                    "trail_detected": bool(enh_res.trail_mask is not None and np.any(enh_res.trail_mask)),
                    "reconstructed_pixel_count": recon_count,
                    "reconstructed_pct": recon_pct,
                    "reconstructed_regions": recon_regions,
                    "reconstruction_notice": notice,
                },
                "preservation_metrics": metrics.to_dict(),
            }
            audit_path = job.output_dir / "audit.json"
            audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
            artifacts["audit.json"] = str(audit_path)

            # Release source & enhanced arrays promptly after artifacts are written cleanly
            del norm_img, enh_res

            job.artifacts = artifacts
            job.compare_payload = {
                "job_id": job.job_id,
                "kind": "process",
                "pipeline_kind": "photographic",
                "detected_format": audit["ingestion"]["detected_format"],
                "calibration_status": "NOT_APPLICABLE",
                "processing_mode": audit["processing_mode"],
                "applied_operations": applied_dicts,
                "skipped_operations": skipped_dicts,
                "warnings": audit["warnings"],
                "processing_duration_ms": audit["processing_duration_ms"],
                "output_validation_status": audit["output_validation_status"],
                "primary_artifact": primary_artifact,
                "output_artifact_url": f"/api/v1/download/{job.job_id}/{primary_artifact}",
                "denoising": denoise_info,
                "metrics": metrics.to_dict(),
                "reconstructed_regions": recon_regions,
                "reconstruction_notice": notice,
                "scientific_limitations": limitations,
                "audit_report": audit,
                "previews": {
                    "before": f"/api/v1/download/{job.job_id}/before_preview.png",
                    "after": f"/api/v1/download/{job.job_id}/after_preview.png",
                    "trail_overlay": f"/api/v1/download/{job.job_id}/trail_overlay.png"
                    if "trail_overlay.png" in artifacts
                    else None,
                },
            }
            return

        # Pipeline A: Scientific linear FITS pipeline (strictly preserved)
        global CalibrationEngine
        if CalibrationEngine is None:
            from app.processing.calibrator import CalibrationEngine as _CalibrationEngine

            CalibrationEngine = _CalibrationEngine
        from app.processing.fits_io import save_fits
        from app.processing.pipeline import AstroClearPipeline, PipelineConfig

        raw_data = norm_img.data
        raw_hdr = norm_img.fits_header
        bayerpat = str(raw_hdr.get("BAYERPAT", "RGGB")).strip() or "RGGB"
        is_bayer = raw_data.ndim == 2

        cal_engine: CalibrationEngine | None = None
        if any(p is not None for p in (bias_path, dark_path, flat_path)):
            job.progress = 20
            job.stage = "initializing_calibration"
            cal_engine = CalibrationEngine(
                master_dark_path=dark_path,
                master_flat_path=flat_path,
                master_bias_path=bias_path,
                dark_mode=str(params.get("dark_mode", "auto")),
                repair_hot_pixels=bool(params.get("repair_hot_pixels", True)),
            )

        _check_cancel()
        if job.kind == "calibrate":
            if cal_engine is None:
                raise ValueError("At least one calibration master (bias, dark, or flat) is required for /calibrate.")
            job.progress = 55
            job.stage = "calibrating"
            cal_res = cal_engine.calibrate_array(
                raw_data,
                raw_hdr,
                strict_incompatible=bool(params.get("strict_calibration", False)),
                measure_stars=True,
            )
            _check_cancel()
            job.progress = 85
            job.stage = "saving_outputs"
            out_fits = save_fits(
                job.output_dir / "calibrated.fits",
                cal_res.calibrated_bayer,
                cal_res.header,
                source_path=light_path,
            )
            render_stretched_png(raw_data, job.output_dir / "before_preview.png", bayerpat=bayerpat)
            render_stretched_png(
                cal_res.calibrated_bayer,
                job.output_dir / "after_preview.png",
                bayerpat=bayerpat,
            )
            audit = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "job_id": job.job_id,
                "kind": "calibrate",
                "calibration": cal_res.audit.to_dict(),
                "before_stars": cal_res.raw_star_metrics.star_count if cal_res.raw_star_metrics else None,
                "after_stars": cal_res.calibrated_star_metrics.star_count if cal_res.calibrated_star_metrics else None,
            }
            (job.output_dir / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
            job.artifacts = {
                "calibrated.fits": str(out_fits),
                "audit.json": str(job.output_dir / "audit.json"),
                "before_preview.png": str(job.output_dir / "before_preview.png"),
                "after_preview.png": str(job.output_dir / "after_preview.png"),
            }
            job.compare_payload = {
                "job_id": job.job_id,
                "kind": "calibrate",
                "calibration_status": "FULLY_CALIBRATED" if cal_res.audit.dark_current_subtracted else "PARTIALLY_CALIBRATED",
                "metrics": {
                    "before_stars": cal_res.raw_star_metrics.star_count if cal_res.raw_star_metrics else None,
                    "after_stars": cal_res.calibrated_star_metrics.star_count if cal_res.calibrated_star_metrics else None,
                    "pedestal_subtracted": cal_res.audit.pedestal_subtracted,
                    "pedestal_source": cal_res.audit.pedestal_source,
                    "hot_pixel_count": cal_res.audit.hot_pixel_count,
                },
                "scientific_limitations": cal_res.audit.scientific_limitations,
                "audit_report": audit,
                "previews": {
                    "before": f"/api/v1/download/{job.job_id}/before_preview.png",
                    "after": f"/api/v1/download/{job.job_id}/after_preview.png",
                },
            }
            return

        # Full /process pipeline
        job.progress = 35
        job.stage = "calibration_and_restoration"
        pipe = AstroClearPipeline(calibrator=cal_engine)
        cfg = PipelineConfig(
            enable_calibration=bool(params.get("enable_calibration", True)) and cal_engine is not None,
            strict_calibration=bool(params.get("strict_calibration", False)),
            enable_background_correction=bool(params.get("enable_background_correction", True)),
            background_method=str(params.get("background_method", "poly2")),
            background_target_pedestal=params.get("background_target_pedestal"),
            enable_trail_detection=bool(params.get("enable_trail_detection", True)),
            enable_trail_removal=bool(params.get("enable_trail_removal", True)),
            trail_snr_thresh=float(params.get("trail_snr_thresh", 3.8)),
            enable_quality_assessment=False,
        )
        run_res = pipe.process_array(raw_data=raw_data, header=raw_hdr, config=cfg, source_path=light_path)
        _check_cancel()

        # Optional Level 5 Denoising stage (never silently substituted)
        denoise_mode: DenoiseMode = params.get("denoise_mode", "off")
        final_data = run_res.restored_data
        denoise_info: dict[str, Any] = {"mode": "off", "applied": False}
        if denoise_mode != "off":
            job.progress = 65
            job.stage = f"denoising_{denoise_mode}"
            final_data, denoise_info = self.denoiser.apply(final_data, mode=denoise_mode, bayerpat=bayerpat)
            run_res.header["DENOISE"] = (denoise_mode, "AstroClear optional denoising mode")
            run_res.header.add_history(f"AstroClear Denoise: {denoise_mode}")
        _check_cancel()

        job.progress = 80
        job.stage = "metrics_and_previews"
        metrics = compute_preservation_metrics(
            before_img=run_res.calibrated_data,
            after_img=final_data,
            is_bayer=is_bayer,
            bayerpat=bayerpat,
            reconstructed_mask=run_res.reconstructed_mask,
            source_mask=run_res.background_result.source_mask if run_res.background_result else None,
        )

        # Render visual comparison PNGs without altering linear FITS
        bounds = render_stretched_png(
            run_res.calibrated_data,
            job.output_dir / "before_preview.png",
            bayerpat=bayerpat,
        )
        render_stretched_png(
            final_data,
            job.output_dir / "after_preview.png",
            bayerpat=bayerpat,
        )
        artifacts: dict[str, str] = {
            "before_preview.png": str(job.output_dir / "before_preview.png"),
            "after_preview.png": str(job.output_dir / "after_preview.png"),
        }

        if run_res.trail_mask is not None and np.any(run_res.trail_mask):
            render_trail_overlay_png(
                run_res.calibrated_data,
                run_res.trail_mask,
                job.output_dir / "trail_overlay.png",
                bayerpat=bayerpat,
                bounds=bounds,
            )
            artifacts["trail_overlay.png"] = str(job.output_dir / "trail_overlay.png")
            tm_path = save_fits(
                job.output_dir / "trail_mask.fits",
                run_res.trail_mask.astype(np.float32),
                run_res.header,
                source_path=light_path,
            )
            artifacts["trail_mask.fits"] = str(tm_path)

        job.progress = 92
        job.stage = "saving_outputs"
        cal_path = save_fits(job.output_dir / "calibrated.fits", run_res.calibrated_data, run_res.header, source_path=light_path)
        res_path = save_fits(job.output_dir / "restored.fits", final_data, run_res.header, source_path=light_path)
        artifacts["calibrated.fits"] = str(cal_path)
        artifacts["restored.fits"] = str(res_path)

        if run_res.background_model is not None:
            bg_path = save_fits(
                job.output_dir / "background_model.fits",
                run_res.background_model,
                run_res.header,
                source_path=light_path,
            )
            artifacts["background_model.fits"] = str(bg_path)

        audit = dict(run_res.audit_report)
        audit["denoising"] = denoise_info
        audit["preservation_metrics"] = metrics.to_dict()
        audit["job_id"] = job.job_id

        audit_path = job.output_dir / "audit.json"
        audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
        artifacts["audit.json"] = str(audit_path)

        limitations = []
        if run_res.calibration_result is not None:
            limitations.extend(run_res.calibration_result.audit.scientific_limitations)
        elif not cfg.enable_calibration or cal_engine is None:
            limitations.append("Frame processed without master calibration frames (UNCALIBRATED).")
        if denoise_mode != "off":
            limitations.append(
                f"Denoising ({denoise_mode}) smooths stochastic noise; faint sub-threshold planetary/nebula structures may experience minor attenuation."
            )

        job.artifacts = artifacts
        job.compare_payload = {
            "job_id": job.job_id,
            "kind": "process",
            "calibration_status": run_res.calibration_status,
            "denoising": denoise_info,
            "metrics": metrics.to_dict(),
            "reconstructed_regions": audit["trail_removal"]["reconstructed_regions"],
            "reconstruction_notice": audit["trail_removal"]["reconstruction_notice"],
            "scientific_limitations": limitations,
            "audit_report": audit,
            "previews": {
                "before": f"/api/v1/download/{job.job_id}/before_preview.png",
                "after": f"/api/v1/download/{job.job_id}/after_preview.png",
                "trail_overlay": f"/api/v1/download/{job.job_id}/trail_overlay.png"
                if "trail_overlay.png" in artifacts
                else None,
            },
        }
        # Clean shutdown happens in _execute_job_sync finally block

    def get_job(self, job_id: str, token: str | None) -> JobRecord:
        self.cleanup_expired()
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None:
            raise LookupError("Job not found or expired.")
        verify_ownership(token, job.owner_digest)
        return job

    def get_artifact_path(self, job_id: str, artifact_name: str, token: str | None) -> tuple[Path, str]:
        if artifact_name not in ALLOWLISTED_ARTIFACTS:
            raise ValueError(f"Requested artifact {artifact_name!r} is not allowlisted.")
        job = self.get_job(job_id, token)
        if job.status != "completed":
            raise RuntimeError(f"Job is in state {job.status!r}; artifacts are unavailable.")
        raw_path = job.artifacts.get(artifact_name)
        if not raw_path:
            raise FileNotFoundError(f"Artifact {artifact_name!r} was not generated for this job.")
        safe_path = ensure_within_base(Path(raw_path), job.output_dir)
        if not safe_path.is_file():
            raise FileNotFoundError(f"Artifact file missing on disk: {artifact_name}")
        return safe_path, ALLOWLISTED_ARTIFACTS[artifact_name]

    async def cancel_job(self, job_id: str, token: str | None) -> dict[str, Any]:
        job = self.get_job(job_id, token)
        job.cancelled_event.set()
        if job.async_task and not job.async_task.done():
            job.async_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(job.async_task), timeout=5.0)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        if job.worker_started and not job.worker_done.is_set():
            await asyncio.to_thread(job.worker_done.wait, 5.0)
        if job.status in ("queued", "running"):
            job.status = "cancelled"
            job.stage = "cancelled"
            job.finished_at = time.time()
        # Clean temporary files cleanly after background worker stops
        job_root = self.jobs_dir / job.job_id
        if job_root.exists():
            shutil.rmtree(job_root, ignore_errors=True)
        return {"job_id": job.job_id, "status": job.status}

    def cleanup_expired(self, ttl_seconds: int | None = None) -> int:
        ttl = self.settings.job_ttl_seconds if ttl_seconds is None else ttl_seconds
        cutoff = time.time() - max(0, ttl)
        removed = 0
        with self._lock:
            expired_uploads = [uid for uid, rec in self._uploads.items() if rec.created_at < cutoff]
            for uid in expired_uploads:
                rec = self._uploads.pop(uid)
                q_task = self._quality_tasks.pop(uid, None)
                if q_task is not None and not q_task.done():
                    q_task.cancel()
                a_task = self._adaptive_tasks.pop(uid, None)
                if a_task is not None and not a_task.done():
                    a_task.cancel()
                shutil.rmtree(self.uploads_dir / rec.upload_id, ignore_errors=True)
                removed += 1

            expired_jobs = [
                jid
                for jid, j in self._jobs.items()
                if (j.finished_at or j.created_at) < cutoff and j.status not in ("queued", "running")
            ]
            for jid in expired_jobs:
                j = self._jobs.pop(jid)
                shutil.rmtree(self.jobs_dir / j.job_id, ignore_errors=True)
                removed += 1
        return removed
