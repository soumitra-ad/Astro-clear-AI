"""FastAPI dependencies for accessing isolated JobManager and Settings."""

from __future__ import annotations

from fastapi import Request

from app.config import Settings
from app.services.job_manager import JobManager


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager
