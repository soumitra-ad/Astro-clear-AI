"""Defense-in-depth security primitives for AstroClear AI backend."""

from app.security.auth import (
    extract_bearer_or_header_token,
    generate_owner_token,
    hash_token,
    validate_resource_id,
    verify_ownership,
)
from app.security.middleware import RateLimitMiddleware, SecurityHeadersMiddleware
from app.security.validation import (
    ALLOWED_FITS_EXTENSIONS,
    ALLOWED_UPLOAD_EXTENSIONS,
    ensure_within_base,
    sanitize_display_filename,
    sanitize_error_text,
    stream_validated_upload,
    validate_fits_extension,
    validate_fits_structure,
    validate_upload_extension,
    validate_uploaded_image,
)

__all__ = [
    "ALLOWED_FITS_EXTENSIONS",
    "ALLOWED_UPLOAD_EXTENSIONS",
    "RateLimitMiddleware",
    "SecurityHeadersMiddleware",
    "ensure_within_base",
    "extract_bearer_or_header_token",
    "generate_owner_token",
    "hash_token",
    "sanitize_display_filename",
    "sanitize_error_text",
    "stream_validated_upload",
    "validate_fits_extension",
    "validate_fits_structure",
    "validate_resource_id",
    "validate_upload_extension",
    "validate_uploaded_image",
    "verify_ownership",
]
