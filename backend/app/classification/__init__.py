"""Level 13 deterministic automatic image classification and Level 15 routing advice."""

from app.classification.classifier import classify_uploaded_image
from app.classification.features import extract_lightweight_visual_cues
from app.classification.models import (
    CLASSIFIER_VERSION,
    CONFIDENCE_BASIS,
    ClassificationResult,
    ImageCategory,
    SuggestedPipeline,
    UserClassificationOverride,
    build_classification_envelope,
    recommend_pipeline,
)

__all__ = [
    "CLASSIFIER_VERSION",
    "CONFIDENCE_BASIS",
    "ClassificationResult",
    "ImageCategory",
    "SuggestedPipeline",
    "UserClassificationOverride",
    "build_classification_envelope",
    "classify_uploaded_image",
    "extract_lightweight_visual_cues",
    "recommend_pipeline",
]
