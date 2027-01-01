# CI only: the API's tests, run inside the image that the host runs (ADR-0035).
#   docker build --tag goldenhour-api:ci api
#   docker build --file api/tests/Dockerfile --build-context tests=api/tests \
#     --build-context answers=reports/metrics api
# They run as a step of a build. CI starts no container, since the policy tests let it start the
# pipeline's image only, and only for commands that download nothing (ADR-0030).
FROM ghcr.io/astral-sh/uv:0.13.13@sha256:b22461f453ec935bce4a4c3f81f6a0b108868936a28d19ba268187a561bb27af AS uv

FROM goldenhour-api:ci
COPY --from=tests . tests
COPY --from=answers lightgbm_export.json /srv/reports/metrics/
# The image as it is: started by its own command, asked from outside.
RUN python tests/check_image.py
USER root
COPY --from=uv /uv /bin/
COPY pyproject.toml uv.lock .python-version ./
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never
RUN uv sync --locked
USER nobody
RUN python -m pytest -p no:cacheprovider
