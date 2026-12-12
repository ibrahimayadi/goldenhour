# Reproduces the GoldenHour ML pipeline in a clean Linux environment.
#   docker build -t goldenhour .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" goldenhour
# Base images are pinned by digest; Dependabot (docker ecosystem) proposes updates.
FROM ghcr.io/astral-sh/uv:0.13.15@sha256:9e1afff0fa28872489c48436636abdb8b81f1a7cb4ad2052e73cb28b834f0027 AS uv

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

COPY --from=uv /uv /uvx /bin/

# DVC_SITE_CACHE_DIR keeps DVC's state cache inside the project, not in world-writable
# /var/tmp (SECURITY.md, accepted advisory PYSEC-2026-2447).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1 \
    DVC_SITE_CACHE_DIR=/app/.dvc/tmp/site-cache

WORKDIR /app

# Install third-party dependencies first, so that source changes do not invalidate this layer.
COPY pyproject.toml uv.lock .python-version ./
COPY ml/pyproject.toml ml/pyproject.toml
RUN uv sync --all-packages --no-install-workspace

COPY . .
# .git is excluded from the build context, so DVC must run without an SCM.
RUN uv sync --all-packages \
    && uv run dvc config --local core.no_scm true \
    && useradd --create-home goldenhour \
    && chown -R goldenhour /app
USER goldenhour

CMD ["uv", "run", "--no-sync", "dvc", "repro"]
