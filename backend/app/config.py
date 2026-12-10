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

    max_upload_mb: int = 64
    max_image_width: int = 6144
    max_image_height: int = 6144
    job_timeout_seconds: int = 120
    job_ttl_seconds: int = 3600
    temp_dir: Path = Path("./tmp_jobs")

    cors_origins: str = "http://localhost:3000"
    rate_limit_per_minute: int = 60

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
