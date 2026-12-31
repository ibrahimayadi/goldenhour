# Reproduces the GoldenHour ML pipeline in a clean Linux environment.
#   docker build -t goldenhour .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" goldenhour
# Base images are pinned by digest; Dependabot (docker ecosystem) proposes updates.
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

# The Python release is .python-version's (policy test; CONTRIBUTING.md, "Updating Python").
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2

# LightGBM loads libgomp.so.1, the OpenMP library, from the system, and the slim image has none
# (issue #194). The version is not pinned: Debian's mirrors drop a build once it is replaced, so a
# pinned one would stop the image from building at its next update. Installing it also updates GCC's
# other runtime libraries in the base image (libstdc++6, libgcc-s1) to the same build.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /uvx /bin/

# DVC_SITE_CACHE_DIR keeps DVC's state cache inside the project, not in world-writable
# /var/tmp (SECURITY.md, "DVC's cache folder").
# UV_PYTHON_DOWNLOADS=never makes the build fail if the base image's Python is not the pinned
# release, instead of downloading a second Python.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1 \
    UV_PYTHON_DOWNLOADS=never \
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
