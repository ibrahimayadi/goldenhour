# Reproduces the GoldenHour ML pipeline in a clean Linux environment.
#   docker build -t goldenhour .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" goldenhour
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1

RUN pip install --no-cache-dir uv \
    && apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install dependencies first so that code changes do not invalidate this layer.
COPY pyproject.toml uv.lock .python-version ./
COPY ml/pyproject.toml ml/pyproject.toml
COPY ml/src ml/src
RUN uv sync --all-packages --no-install-project

COPY . .
RUN uv sync --all-packages

RUN useradd --create-home goldenhour && chown -R goldenhour /app
USER goldenhour

CMD ["uv", "run", "dvc", "repro"]
