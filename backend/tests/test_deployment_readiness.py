"""Deployment-readiness checks for SHA-256 checkpoint integrity and defaults."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parent.parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.api.schemas import ProcessRequest  # noqa: E402
from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402
from app.services.denoiser_service import DenoiserService  # noqa: E402
from scripts.verify_checkpoint import sha256_file, verify_checkpoint  # noqa: E402


def test_denoise_default_remains_off_across_schema_and_config() -> None:
    req = ProcessRequest(upload_id="a" * 32)
    assert req.denoise_mode == "off"
    assert req.enable_background_correction is True
    assert req.enable_trail_removal is True

    cfg = Settings(
        _env_file=None,
        temp_dir=BACKEND_ROOT / "tmp_jobs",
    )
    assert cfg.max_upload_mb == 64
    assert cfg.checkpoint_sha256 == ""


def test_checkpoint_sha256_verification_accepts_valid_and_rejects_mismatch(tmp_path: Path) -> None:
    local_ckpt = BACKEND_ROOT / "checkpoints" / "tiny_unet_bayer_n2n.pt"
    if local_ckpt.is_file():
        digest = sha256_file(local_ckpt)
        report = verify_checkpoint(local_ckpt, expected_sha256=digest)
        assert report["status"] == "verified"
        assert report["splits_train_only"] is True

        bad_service = DenoiserService(local_ckpt, expected_sha256="0" * 64)
        ok, reason, _ = bad_service.check_checkpoint()
        assert ok is False
        assert "SHA-256" in reason
        return

    # Synthetic unavailable-checkpoint fallback check when local binary is absent
    missing_ckpt = tmp_path / "missing.pt"
    service = DenoiserService(missing_ckpt, expected_sha256="0" * 64)
    ok, reason, _ = service.check_checkpoint()
    assert ok is False
    assert "not found" in reason.lower()


def test_health_and_capabilities_headers_under_production_mode(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        env="production",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "nonexistent.pt",
        cors_origins="https://astroclear-ai.vercel.app",
    )
    app = create_app(cfg)
    assert app.docs_url is None

    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"
        assert res.headers.get("X-Content-Type-Options") == "nosniff"
        assert res.headers.get("X-Frame-Options") == "DENY"

        caps = client.get("/api/v1/capabilities")
        assert caps.status_code == 200
        payload = caps.json()
        assert payload["denoise_modes"]["off"]["available"] is True
        assert payload["denoise_modes"]["tiny_unet_n2n"]["available"] is False

        preflight = client.options(
            "/api/v1/upload",
            headers={
                "Origin": "https://astroclear-ai.vercel.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-AstroClear-Token",
            },
        )
        assert preflight.status_code == 200
        assert (
            preflight.headers.get("access-control-allow-origin")
            == "https://astroclear-ai.vercel.app"
        )
        assert (
            json.dumps(cfg.cors_origin_list)
            == '["https://astroclear-ai.vercel.app"]'
        )
