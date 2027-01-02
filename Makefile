# GoldenHour developer commands. Run `make help` for a list.
# Targets for later milestones fail loudly instead of pretending to work.

.DEFAULT_GOAL := help
SHELL := /bin/bash

.PHONY: help setup lint test repro export registry track api web e2e

# The API is a uv project of its own (ADR-0033). Its environment stays out of api/, whose every Python
# file is read by the tests that look for model calls.
UV_API := UV_PROJECT_ENVIRONMENT=$(CURDIR)/.venv-api uv --directory api

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-8s %s\n", $$1, $$2}'

setup: ## Install everything (uv sync, pnpm install, pre-commit hooks)
	uv sync --all-packages
	$(UV_API) sync
	uv run pre-commit install
	pnpm --dir web install --frozen-lockfile

lint: ## ruff, mypy --strict, eslint, prettier --check, tsc
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy
	$(UV_API) run mypy
	pnpm --dir web lint
	pnpm --dir web format:check
	pnpm --dir web types

test: ## pytest and vitest with coverage (fail under 85%)
	uv run pytest --cov --cov-report=term-missing --cov-report=xml
	$(UV_API) run pytest --cov --cov-report=term-missing
	pnpm --dir web test

# DVC's state cache stays inside the project (SECURITY.md, "DVC's cache folder").
export DVC_SITE_CACHE_DIR := $(CURDIR)/.dvc/tmp/site-cache

repro: ## Run the DVC pipeline (data -> features -> train -> evaluate -> maps -> export)
	uv run dvc repro

export: ## Copy the exported model into api/model/, checksums verified (ADR-0032; run repro first)
	uv run python -m goldenhour.export

registry: ## Register merged model versions in models/registry.json (ADR-0020; needs main fetched)
	uv run python -m goldenhour.models.registry

track: ## Log the registered model versions to the local MLflow store, mlruns/ (ADR-0020)
	uv run python -m goldenhour.tracking

api: ## Run the FastAPI app locally (http://127.0.0.1:8000/v1/docs)
	$(UV_API) run uvicorn --app-dir src goldenhour_api.main:app --reload

web: ## Run the Next.js app locally (http://localhost:3000; run `make api` beside it)
	pnpm --dir web dev

e2e: ## Playwright + axe on a local build of the website, with the API (`playwright install chromium` first)
	pnpm --dir web e2e
