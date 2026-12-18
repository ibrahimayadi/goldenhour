"""Log the registered model versions to a local MLflow store (spec §4, ADR-0020).

Each version in ``models/registry.json`` not yet logged becomes one MLflow run in the experiment
``goldenhour``, in a SQLite store at ``mlruns/mlflow.db`` with its artifacts under ``mlruns/``;
both are gitignored and never committed. A run holds:

* the version's params, flattened to dotted names;
* its validation metrics, flattened the same way;
* tags: its name, status, stage, hashes, source commit and pull request;
* artifacts: the model file, after its md5 is checked against the registry, and its records as
  they are at its source commit.

A version already logged is not logged again; only its ``status`` tag follows the registry. A
superseded version whose file the workspace no longer holds is logged without it. Every record is
read before a run starts; a run that still fails is marked FAILED, and the next call logs the
version again.

MLflow's usage telemetry is switched off before MLflow is imported. The experiment's artifact
location is the store's absolute path: if the checkout moves, delete ``mlruns/`` and log again.

The committed records stay the source of truth: this command reads them and the model files, and
is not part of ``dvc repro`` or CI, so MLflow cannot change a pipeline result.

Run as ``python -m goldenhour.tracking``, after ``dvc repro`` or ``dvc checkout``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

# MLflow 3 sends usage telemetry to its servers unless this is set when it is imported. Tracking
# stays local (ADR-0020), so it is set before the import, whatever the environment says. The
# second switch silences a message MLflow logs on import.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

from mlflow import MlflowClient
from mlflow.entities import Metric, Param

from goldenhour.models.registry import DEFAULT_REGISTRY_PATH, SUPERSEDED, reader_at
from goldenhour.params import DEFAULT_PARAMS_PATH

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_STORE = REPO_ROOT / "mlruns"
EXPERIMENT = "goldenhour"
EXTRA_RECORDS: dict[str, tuple[str, ...]] = {
    "lightgbm": ("reports/metrics/lightgbm_tuning.json",),
}
"""Records a model's run also holds besides its own: LightGBM's search and its 100 trials."""
_NAME = re.compile(r"[A-Za-z0-9_]+")
_MD5 = re.compile(r"[0-9a-f]{32}")


class TrackingError(RuntimeError):
    """A registered version cannot be logged as the registry describes it."""


def tracking_uri(store: Path) -> str:
    """The SQLite tracking URI of a store directory."""
    return f"sqlite:///{(store / 'mlflow.db').resolve().as_posix()}"


def flatten(value: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """A nested mapping's leaves, keyed by their dotted paths.

    Args:
        value: The mapping.
        prefix: The path of ``value`` itself.

    Returns:
        Each leaf, keyed by its path.
    """
    leaves: dict[str, Any] = {}
    for key, item in value.items():
        name = f"{prefix}{key}"
        if isinstance(item, Mapping):
            leaves.update(flatten(item, f"{name}."))
        else:
            leaves[name] = item
    return leaves


def file_md5(path: Path) -> str:
    """A file's md5, as DVC records it for a single file."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _experiment(client: MlflowClient, store: Path) -> str:
    found = client.get_experiment_by_name(EXPERIMENT)
    if found is not None:
        return str(found.experiment_id)
    artifacts = (store / "artifacts").resolve().as_uri()
    return str(client.create_experiment(EXPERIMENT, artifact_location=artifacts))


def _tags(item: Mapping[str, Any]) -> dict[str, str]:
    return {
        "name": item["name"],
        "status": item["status"],
        "stage": item["stage"],
        "model_path": item["model"]["path"],
        "model_md5": item["model"]["md5"],
        "data_md5": item["data"]["md5"],
        "source_commit": item["source"]["commit"],
        "pull_request": str(item["source"]["pull_request"]),
    }


def _model_file(repo: Path, item: Mapping[str, Any]) -> Path | None:
    path: Path = repo / str(item["model"]["path"])
    if path.is_file() and file_md5(path) == item["model"]["md5"]:
        return path
    if item["status"] == SUPERSEDED:
        return None
    raise TrackingError(
        f"{item['model']['path']} is not the registered version {item['model']['md5']}: "
        "run dvc checkout or dvc repro first"
    )


def log_version(
    client: MlflowClient, experiment_id: str, item: Mapping[str, Any], *, repo: Path
) -> str:
    """Log one registered version as a new run.

    Args:
        client: The MLflow client.
        experiment_id: The experiment.
        item: The version's registry entry.
        repo: The repository.

    Returns:
        The run's id.

    Raises:
        TrackingError: If the workspace holds another version of a current model's file.
    """
    model = _model_file(repo, item)
    read = reader_at(repo, item["source"]["commit"])
    paths = (item["metrics"]["record"], *EXTRA_RECORDS.get(item["name"], ()))
    records = {PurePosixPath(path).name: read(path) for path in paths}
    tags = {**_tags(item), "model_file": "logged" if model else "absent"}
    run = client.create_run(
        experiment_id, run_name=f"{item['name']} {item['model']['md5'][:8]}", tags=tags
    )
    run_id = str(run.info.run_id)
    now = int(time.time() * 1000)
    metrics = [
        Metric(key, float(value), now, 0)
        for key, value in flatten(item["metrics"]["validation"]).items()
        if isinstance(value, int | float) and not isinstance(value, bool)
    ]
    params = [Param(key, str(value)) for key, value in flatten(item["params"]).items()]
    try:
        client.log_batch(run_id, metrics=metrics, params=params)
        if model is not None:
            client.log_artifact(run_id, str(model), "model")
        with tempfile.TemporaryDirectory() as directory:
            for name, text in records.items():
                copy = Path(directory) / name
                # As git holds it, with LF line endings on every system.
                copy.write_text(text, encoding="utf-8", newline="")
                client.log_artifact(run_id, str(copy), "records")
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id)
    return run_id


def log_registry(registry: Mapping[str, Any], *, repo: Path, store: Path) -> list[str]:
    """Log every registered version not yet logged, and update the others' status.

    Args:
        registry: The registry.
        repo: The repository.
        store: The store directory.

    Returns:
        The new runs' ids.

    Raises:
        TrackingError: If an entry's name or hash is not one the registry could hold.
    """
    store.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri(store))
    experiment_id = _experiment(client, store)
    logged = []
    for item in registry["models"]:
        name, md5 = item["name"], item["model"]["md5"]
        if not (_NAME.fullmatch(name) and _MD5.fullmatch(md5)):
            raise TrackingError(f"not a registered version: {name!r} {md5!r}")
        query = (
            f"tags.name = '{name}' AND tags.model_md5 = '{md5}' AND attributes.status = 'FINISHED'"
        )
        existing = client.search_runs([experiment_id], filter_string=query)
        if existing:
            for run in existing:
                client.set_tag(run.info.run_id, "status", item["status"])
            continue
        logged.append(log_version(client, experiment_id, item, repo=repo))
        logger.info("logged %s %s", item["name"], item["model"]["md5"])
    return logged


def main(argv: Sequence[str] | None = None) -> int:
    """Log the registry to the local store.

    Args:
        argv: The command-line arguments; ``None`` reads the process's.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    registry = json.loads(DEFAULT_REGISTRY_PATH.read_text(encoding="utf-8"))
    log_registry(registry, repo=REPO_ROOT, store=args.store)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
