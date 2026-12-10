"""Modular FastAPI route exports."""

from app.api.routes.files import router as files_router
from app.api.routes.jobs import router as jobs_router

__all__ = ["files_router", "jobs_router"]
