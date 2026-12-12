"""Structured contracts for Level 16 Photographic Image Enhancement Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

PHOTO_ENGINE_VERSION = "photographic-engine-v1.0.0"

EnhancementMode = Literal["conservative", "balanced", "custom"]


class PhotographicCustomParams(BaseModel):
    """User-adjustable controls for custom mode (defaults match conservative preservation)."""

    noise_reduction: bool = True
    noise_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    background_correction: bool = True
    background_strength: float = Field(default=0.45, ge=0.0, le=1.0)
    exposure_adjustment: bool = True
    exposure_strength: float = Field(default=0.30, ge=0.0, le=1.0)
    color_balance: bool = True
    color_strength: float = Field(default=0.30, ge=0.0, le=1.0)
    contrast_enhancement: bool = True
    contrast_strength: float = Field(default=0.25, ge=0.0, le=1.0)
    sharpening: bool = False
    sharpen_strength: float = Field(default=0.18, ge=0.0, le=1.0)


@dataclass(frozen=True)
class AppliedOperationRecord:
    operation_id: str
    label: str
    reason: str
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "label": self.label,
            "reason": self.reason,
            "parameters": self.parameters,
        }


@dataclass(frozen=True)
class SkippedOperationRecord:
    operation_id: str
    label: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation_id": self.operation_id,
            "label": self.label,
            "reason": self.reason,
        }


@dataclass
class PhotographicEnhancementResult:
    """Outputs, audit logs, and validation status for Level 16 enhancement."""

    enhanced_data: np.ndarray
    alpha_channel: np.ndarray | None
    mode: EnhancementMode
    applied_operations: list[AppliedOperationRecord] = field(default_factory=list)
    skipped_operations: list[SkippedOperationRecord] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    trail_mask: np.ndarray | None = None
    background_model: np.ndarray | None = None
    reconstructed_regions: list[dict[str, Any]] = field(default_factory=list)
    reconstructed_pixel_count: int = 0
    reconstructed_pct: float = 0.0
    duration_ms: float = 0.0
    output_validation_passed: bool = True
