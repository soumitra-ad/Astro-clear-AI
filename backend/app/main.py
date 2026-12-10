"""FastAPI application factory for AstroClear AI backend."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import files_router, jobs_router
from app.config import Settings, settings as default_settings
from app.security import RateLimitMiddleware, SecurityHeadersMiddleware
from app.services.job_manager import JobManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("astroclear.api")


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    cfg = custom_settings or default_settings

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.job_manager.cleanup_expired()
        logger.info("AstroClear AI backend started env=%s", cfg.env)
        yield
        app.state.job_manager.cleanup_expired()
        logger.info("AstroClear AI backend stopped")

    app = FastAPI(
        title=cfg.app_name,
        version="0.2.0",
        description="Scientific astrophotography FITS calibration, restoration, and optional AI denoising API.",
        docs_url="/docs" if cfg.env == "development" else None,
        redoc_url=None,
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.job_manager = JobManager(cfg)

    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RateLimitMiddleware, max_per_minute=cfg.rate_limit_per_minute)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-AstroClear-Token"],
    )

    @app.exception_handler(Exception)
    async def safe_unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal processing error."},
        )

    @app.get("/health", tags=["system"])
    def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "service": cfg.app_name,
            "version": "0.2.0",
        }

    app.include_router(files_router)
    app.include_router(jobs_router)
    return app


app = create_app()
