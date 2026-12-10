"""Security headers middleware and sliding-window per-client rate limiter."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Apply defensive HTTP security headers across all responses."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("Cache-Control", "no-store")
        # Allow OpenAPI /docs static assets in development only; strict 'none' elsewhere
        if not request.url.path.startswith("/docs") and not request.url.path.startswith("/openapi.json"):
            response.headers.setdefault("Content-Security-Policy", "default-src 'none'")
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Thread-safe in-memory per-IP sliding-window rate limiter."""

    def __init__(self, app, max_per_minute: int = 60) -> None:
        super().__init__(app)
        self.max_per_minute = max(1, max_per_minute)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Never rate-limit basic health check probes
        if request.url.path in ("/health", "/api/v1/capabilities"):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        cutoff = now - 60.0

        with self._lock:
            q = self._hits[client_ip]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_per_minute:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please retry shortly."},
                    headers={"Retry-After": "60"},
                )
            q.append(now)

        return await call_next(request)
