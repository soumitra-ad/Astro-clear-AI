"""Shared contracts for Level 12 universal image ingestion and Level 13/15 classification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np

PipelineKind = Literal["scientific_fits", "photographic"]
SupportedImageFormat = Literal["FITS", "TIFF", "JPEG", "PNG"]


@dataclass(frozen=True)
class PreflightResult:
    """Header-first format, geometry, safety, and RAM budget inspection outcome."""

    valid: bool
    pipeline_kind: PipelineKind
    detected_format: SupportedImageFormat
    extension: str
    width: int
    height: int
    channels: int
    bit_depth: int | None
    color_space: str
    estimated_processing_ram_bytes: int
    estimated_processing_ram_mb: float
    header_summary: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class NormalizedImage:
    """Standardized image envelope separating scientific FITS data from photographic images.

    Preserves exact contract fields expected by future Level 13 (Automatic Image Classification)
    and Level 15 (Adaptive Processing Engine) modules.
    """

    pipeline_kind: PipelineKind
    detected_format: SupportedImageFormat
    extension: str
    width: int
    height: int
    channels: int
    bit_depth: int | None
    color_space: str
    exif_orientation: int | None
    orientation_corrected: bool
    icc_profile_present: bool
    icc_profile_name: str | None
    metadata: dict[str, Any]
    estimated_processing_ram_bytes: int
    linear_preserved: bool
    data: np.ndarray
    fits_header: Any | None = None

    def to_descriptor(self) -> dict[str, Any]:
        """Serialize ingestion metadata safely without image array payload."""
        return {
            "pipeline_kind": self.pipeline_kind,
            "detected_format": self.detected_format,
            "extension": self.extension,
            "width": self.width,
            "height": self.height,
            "channels": self.channels,
            "bit_depth": self.bit_depth,
            "color_space": self.color_space,
            "exif_orientation": self.exif_orientation,
            "orientation_corrected": self.orientation_corrected,
            "icc_profile_present": self.icc_profile_present,
            "icc_profile_name": self.icc_profile_name,
            "estimated_processing_ram_mb": round(
                self.estimated_processing_ram_bytes / (1024 * 1024), 2
            ),
            "linear_preserved": self.linear_preserved,
            "metadata": self.metadata,
        }
