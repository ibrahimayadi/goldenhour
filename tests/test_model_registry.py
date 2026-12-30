"""The committed model registry matches its sources (spec §4, ADR-0020).

Every entry of ``models/registry.json`` must be what the files at its source give: the squash
commit on ``main`` whose ``dvc.lock`` first records the model's hash, with its pull request. Each
model in ``ml/configs/registry.yaml`` must have one current entry, with the config's status, that
trails the model's newest version by at most one. The test metrics must be those that
``reports/test_run/metrics.json`` holds for the files that the test run scored: if the two ever
differ, this fails until the owner decides (ADR-0020, amendment of 2026-12-30). This needs
``main``'s history: CI's jobs that run it check out with ``fetch-depth: 0``.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from goldenhour.models import registry

REPO = Path(__file__).resolve().parents[1]
CI_WORKFLOW = REPO / ".github" / "workflows" / "ci.yml"


def test_the_committed_registry_matches_its_sources() -> None:
    committed = json.loads((REPO / "models" / "registry.json").read_text(encoding="utf-8"))
    problems = registry.check(
        committed,
        registry.load_config(),
        repo=REPO,
        lock_text=(REPO / "dvc.lock").read_text(encoding="utf-8"),
    )
    assert problems == []


def test_the_jobs_that_check_the_registry_fetch_mains_history() -> None:
    jobs = yaml.safe_load(CI_WORKFLOW.read_text(encoding="utf-8"))["jobs"]
    for name in ("policy", "python"):
        checkout = jobs[name]["steps"][0]
        assert checkout["uses"].startswith("actions/checkout@")
        assert checkout["with"]["fetch-depth"] == 0, name
