"""Astropy FITS loading, validation, CCDData wrapping, and safe output writing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData


class FitsValidationError(ValueError):
    """Raised when a FITS file is missing, unreadable, malformed, or unsupported."""


def load_fits(path: Path) -> tuple[np.ndarray, fits.Header, dict[str, Any]]:
    """Load and validate a FITS/FIT image into linear float32 [0, 1] scale.

    16-bit integer sensors (e.g., uint16 or int16 + BZERO=32768) are divided by
    65536.0 so values align with Siril's [0, 1] float32 calibration masters.
    8-bit integer images are divided by 256.0; floating-point FITS are kept as
    float32 without rescaling.
    """
    fpath = Path(path)
    if not fpath.is_file():
        raise FitsValidationError(f"FITS file not found: {fpath}")

    try:
        with fits.open(fpath, memmap=False) as hdul:
            if len(hdul) == 0 or hdul[0].data is None:
                raise FitsValidationError(f"Primary HDU contains no image data: {fpath}")
            raw = hdul[0].data
            header = hdul[0].header.copy()
    except FitsValidationError:
        raise
    except Exception as exc:
        raise FitsValidationError(f"Failed to parse FITS file {fpath.name}: {exc}") from exc

    if raw.ndim not in (2, 3):
        raise FitsValidationError(
            f"Unsupported FITS dimensionality ndim={raw.ndim} (expected 2D mosaic or 3D cube) in {fpath.name}"
        )

    raw_dtype = str(raw.dtype)
    bitpix = int(header.get("BITPIX", 0))
    naxis = int(header.get("NAXIS", raw.ndim))
    data = raw.astype(np.float32)

    if np.issubdtype(raw.dtype, np.integer) and bitpix == 16:
        scale_factor = 65536.0
        data = data / scale_factor
    elif np.issubdtype(raw.dtype, np.integer) and bitpix == 8:
        scale_factor = 256.0
        data = data / scale_factor
    else:
        scale_factor = 1.0

    if not np.all(np.isfinite(data)):
        non_finite = int(np.count_nonzero(~np.isfinite(data)))
        raise FitsValidationError(
            f"FITS pixel array contains {non_finite} non-finite (NaN/Inf) values: {fpath.name}"
        )

    info: dict[str, Any] = {
        "source_path": str(fpath),
        "raw_dtype": raw_dtype,
        "bitpix": bitpix,
        "naxis": naxis,
        "shape": tuple(int(dim) for dim in data.shape),
        "scale_factor": scale_factor,
    }
    return data, header, info


def to_ccd_data(data: np.ndarray, header: fits.Header) -> CCDData:
    """Wrap a validated linear float32 array and header into an Astropy CCDData object."""
    return CCDData(
        np.asarray(data, dtype=np.float32),
        meta=header.copy(),
        unit=u.dimensionless_unscaled,
    )


def save_fits(
    path: Path,
    data: np.ndarray,
    header: fits.Header | None = None,
    history_notes: list[str] | None = None,
    source_path: Path | None = None,
    overwrite: bool = True,
) -> Path:
    """Write linear float32 FITS output while preserving metadata and protecting raw inputs."""
    out_path = Path(path)
    if source_path is not None and out_path.resolve() == Path(source_path).resolve():
        raise PermissionError(
            f"Refusing to overwrite original raw FITS file: {source_path}"
        )

    if not np.all(np.isfinite(data)):
        raise FitsValidationError("Cannot write FITS output containing NaN or Inf values.")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    hdr = header.copy() if header is not None else fits.Header()
    # Remove integer scaling keywords so PrimaryHDU writes clean BITPIX=-32 float32
    for key in ("BZERO", "BSCALE", "BITPIX"):
        if key in hdr:
            del hdr[key]

    if history_notes:
        for note in history_notes:
            hdr.add_history(str(note)[:70])

    hdu = fits.PrimaryHDU(data=np.asarray(data, dtype=np.float32), header=hdr)
    hdu.writeto(out_path, overwrite=overwrite)
    return out_path
