# AstroClear AI — FastAPI Scientific Processing Backend Container
# Single-worker ASGI server is mandatory for the in-memory JobManager and RateLimitMiddleware.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    ASTROCLEAR_ENV=production \
    ASTROCLEAR_HOST=0.0.0.0 \
    ASTROCLEAR_PORT=8000 \
    ASTROCLEAR_TEMP_DIR=/app/tmp_jobs \
    ASTROCLEAR_CHECKPOINT_PATH=/app/checkpoints/tiny_unet_bayer_n2n.pt

WORKDIR /app

# Install minimal shared libs required by headless OpenCV / scientific wheels + uv binary
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /uvx /usr/local/bin/

# Install locked Python dependencies cleanly without dev tools
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Copy backend source and verification scripts (checkpoints/ and raw datasets excluded via .dockerignore)
COPY app ./app
COPY scripts ./scripts

# Run under an unprivileged non-root account with private working storage
RUN groupadd --system astroclear \
    && useradd --system --gid astroclear --create-home astroclear \
    && mkdir -p /app/tmp_jobs/uploads /app/tmp_jobs/jobs /app/checkpoints \
    && chown -R astroclear:astroclear /app

USER astroclear

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD /app/.venv/bin/python -c "import os, urllib.request; port = os.environ.get('PORT', os.environ.get('ASTROCLEAR_PORT', '8000')); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=3)"

# Single worker (--workers 1) preserves in-memory job ownership and rate-limit state
CMD ["/bin/sh", "-c", "exec /app/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers"]
