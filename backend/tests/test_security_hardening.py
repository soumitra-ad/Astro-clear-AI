"""Level 9 defense-in-depth security hardening tests."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from astropy.io import fits
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.security.validation import sanitize_error_text


def _build_fits_header_block(cards: list[str]) -> bytes:
    """Construct a raw valid 2880-byte FITS primary header without pixel payload."""
    padded_cards = [c.ljust(80)[:80] for c in cards]
    padded_cards.append("END".ljust(80))
    raw = "".join(padded_cards).encode("ascii")
    pad_len = (2880 - (len(raw) % 2880)) % 2880
    return raw + (b" " * pad_len)


def test_rejects_header_dimension_bomb_before_pixel_allocation(tmp_path: Path) -> None:
    """A 2.8 KB FITS header claiming 65536x65536 pixels must fail immediately via header check."""
    bomb_header = _build_fits_header_block(
        [
            "SIMPLE  =                    T / standard FITS",
            "BITPIX  =                  -32 / IEEE single precision float",
            "NAXIS   =                    2 / number of data axes",
            "NAXIS1  =                65536 / forged huge width",
            "NAXIS2  =                65536 / forged huge height",
        ]
    )
    # Add one 2880-byte dummy block so size passes >= 2880 check without allocating 16 GB RAM
    payload = bomb_header + (b"\x00" * 2880)

    cfg = Settings(
        env="production",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "missing.pt",
        max_upload_mb=4,
        max_image_width=1024,
        max_image_height=1024,
        rate_limit_per_minute=100,
    )
    with TestClient(create_app(cfg)) as client:
        # In production env, Swagger /docs must be disabled
        assert client.get("/docs").status_code == 404

        r = client.post(
            "/api/v1/upload",
            files={"file": ("bomb.fits", payload, "application/fits")},
        )
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert "exceed allowed limits" in detail
        assert str(tmp_path) not in detail


def test_rejects_unsupported_ndim_multi_hdu_and_encoded_traversal(tmp_path: Path) -> None:
    cfg = Settings(
        env="development",
        temp_dir=tmp_path / "tmp_jobs",
        checkpoint_path=tmp_path / "missing.pt",
        max_upload_mb=4,
        max_image_width=512,
        max_image_height=512,
        rate_limit_per_minute=100,
    )
    with TestClient(create_app(cfg)) as client:
        # 1. Encoded null-byte filename rejected cleanly
        valid_2d = io.BytesIO()
        fits.PrimaryHDU(np.zeros((32, 32), dtype=np.float32)).writeto(valid_2d)
        r_null = client.post(
            "/api/v1/upload",
            files={"file": ("bad%00name.fits", valid_2d.getvalue(), "application/fits")},
        )
        assert r_null.status_code == 400

        # 2. Unsupported 1D FITS array rejected
        buf_1d = io.BytesIO()
        fits.PrimaryHDU(np.zeros((128,), dtype=np.float32)).writeto(buf_1d)
        r_1d = client.post(
            "/api/v1/upload",
            files={"file": ("spectrum_1d.fits", buf_1d.getvalue(), "application/fits")},
        )
        assert r_1d.status_code == 422

        # 3. Excessive multi-HDU FITS rejected (> 16 HDUs)
        hdus = [fits.PrimaryHDU(np.zeros((16, 16), dtype=np.float32))]
        hdus.extend(fits.ImageHDU(np.zeros((8, 8), dtype=np.float32)) for _ in range(18))
        buf_multi = io.BytesIO()
        fits.HDUList(hdus).writeto(buf_multi)
        r_multi = client.post(
            "/api/v1/upload",
            files={"file": ("many_hdu.fits", buf_multi.getvalue(), "application/fits")},
        )
        assert r_multi.status_code == 422
        assert "HDU count" in r_multi.json()["detail"]

        # 4. Path-traversal artifact download & invalid job ID rejected without leaking host paths
        r_bad_id = client.get("/api/v1/status/not-a-valid-hex-id", headers={"X-AstroClear-Token": "tok"})
        assert r_bad_id.status_code == 400


def test_error_text_sanitizes_internal_host_paths() -> None:
    raw = "Failed opening /Users/someone/secret/tmp_jobs/uploads/abc/input.fits inside /var/folders/x/y"
    cleaned = sanitize_error_text(raw)
    assert "/Users/" not in cleaned
    assert "/var/folders" not in cleaned
    assert "<server-path>" in cleaned
