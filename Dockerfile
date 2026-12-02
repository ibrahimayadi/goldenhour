# Reproduces the GoldenHour ML pipeline in a clean Linux environment.
#   docker build -t goldenhour .
#   docker run --rm -v "$PWD/data:/app/data" -v "$PWD/reports:/app/reports" goldenhour
# Base images are pinned by digest; Dependabot (docker ecosystem) proposes updates.
FROM ghcr.io/astral-sh/uv:0.13.12@sha256:9a080616fc96583cc7014041433121eec66b0e00d255a25b4d9ba81397716fbb AS uv

FROM python:3.15-slim-bookworm@sha256:498829c717b1e59fc42f0e7865eafe4e04ca0f70a3769d4ae70ba218df54507c

COPY --from=uv /uv /uvx /bin/

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UV_FROZEN=1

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
