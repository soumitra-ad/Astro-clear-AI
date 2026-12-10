"""Token-based ownership isolation and constant-time verification."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets

from fastapi import Header, HTTPException, status

SAFE_ID_RE = re.compile(r"^[a-f0-9]{32}$")


def validate_resource_id(resource_id: str, label: str = "id") -> str:
    """Strictly validate hex UUID4 resource identifiers to prevent path traversal."""
    if not SAFE_ID_RE.match(resource_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid {label} format.",
        )
    return resource_id


def generate_owner_token() -> tuple[str, str]:
    """Return `(plaintext_token, sha256_hex_digest)` without logging plaintext."""
    token = secrets.token_urlsafe(32)
    digest = hash_token(token)
    return token, digest


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def extract_bearer_or_header_token(
    x_astroclear_token: str | None = Header(default=None, alias="X-AstroClear-Token"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> str | None:
    if x_astroclear_token:
        return x_astroclear_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def verify_ownership(provided_token: str | None, expected_digest: str) -> None:
    """Enforce constant-time ownership verification; raises 401/403 on mismatch."""
    if not provided_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing ownership token (X-AstroClear-Token).",
        )
    provided_digest = hash_token(provided_token)
    if not hmac.compare_digest(provided_digest, expected_digest):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied for this resource.",
        )
