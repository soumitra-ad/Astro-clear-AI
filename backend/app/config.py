"""Application settings for AstroClear AI backend."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed runtime settings with safe defaults."""

    model_config = SettingsConfigDict(
        env_prefix="ASTROCLEAR_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "development"
    app_name: str = "AstroClear AI"
    host: str = "127.0.0.1"
    port: int = 8000

    # Storage & isolation (kept strictly outside public directories)
    temp_dir: Path = Path("./tmp_jobs")
    dataset_root: Path | None = None
    checkpoint_path: Path = Path("./checkpoints/tiny_unet_bayer_n2n.pt")
    checkpoint_sha256: str = ""

    # Resource & upload limits (free-tier safeguards)
    max_upload_mb: int = 64
    max_combined_upload_mb: int = 64
    max_files_per_job: int = 2
    max_active_jobs_per_user: int = 1
    max_daily_jobs_per_user: int = 5
    max_image_width: int = 6144
    max_image_height: int = 6144
    max_image_pixels: int = 38_000_000
    max_processing_memory_mb: int = 1536
    max_concurrent_jobs: int = 2
    job_timeout_seconds: int = 120
    job_ttl_seconds: int = 3600
    uvicorn_workers: int = 1

    # API security
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    rate_limit_per_minute: int = 60

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @property
    def max_combined_upload_bytes(self) -> int:
        return self.max_combined_upload_mb * 1024 * 1024

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
