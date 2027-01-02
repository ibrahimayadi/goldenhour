# Runs GoldenHour's API, on Vercel or on any computer with Docker (ADR-0035). Only this folder is
# sent to the build, so nothing of the pipeline, its data or its reports can be in the image.
#   docker build --tag goldenhour-api api
#   docker run --rm --publish 127.0.0.1:8080:8080 goldenhour-api
# Images are pinned by digest; Dependabot (docker ecosystem) proposes updates.
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

# The Python release is .python-version's (policy test).
FROM python:3.12.16-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
# LightGBM loads libgomp.so.1, the OpenMP library, from the system. Not pinned, for the reason given
# in the pipeline's Dockerfile.
RUN apt-get update \
    && apt-get install --yes --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /srv/api

FROM base AS packages
COPY --from=uv /uv /bin/
# Compiled here, because the account that runs the API cannot write: the service starts sooner.
ENV UV_COMPILE_BYTECODE=1 \
    UV_FROZEN=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
COPY pyproject.toml uv.lock .python-version ./
RUN uv sync --no-dev

FROM base
COPY --from=packages /srv/api/.venv .venv
COPY src src
COPY model model
# On Vercel, the project's setting PORT must be the same number (ADR-0035).
ENV PATH=/srv/api/.venv/bin:$PATH \
    PYTHONPATH=/srv/api/src \
    PYTHONUNBUFFERED=1 \
    UVICORN_HOST=0.0.0.0 \
    UVICORN_PORT=8080
RUN python -m compileall -q src
USER nobody
# Checks the model's files, loads LightGBM and the model: an image that cannot do so is not built.
RUN python -c "import goldenhour_api.main"
EXPOSE 8080
CMD ["uvicorn", "goldenhour_api.main:app"]
