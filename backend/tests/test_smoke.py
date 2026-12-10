"""Level 1 baseline smoke tests for independent AstroClearAI backend execution."""

import sys

from fastapi.testclient import TestClient

from app.main import app


def test_python_version_is_3_12() -> None:
    assert sys.version_info[:2] == (3, 12)


def test_scientific_and_ml_dependencies_importable() -> None:
    import astropy  # noqa: F401
    import ccdproc  # noqa: F401
    import cv2  # noqa: F401
    import fastapi  # noqa: F401
    import numpy  # noqa: F401
    import PIL  # noqa: F401
    import scipy  # noqa: F401
    import skimage  # noqa: F401
    import torch  # noqa: F401


def test_health_endpoint() -> None:
    client = TestClient(app)
    resp = client.get("/health")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["status"] == "ok"
    assert payload["service"] == "AstroClear AI"
