"""The model registry, ``models/registry.json`` (spec §4, ADR-0020).

One entry per model version: its model and data hashes, its source, its params, its metrics and
its promotion status. A version's **source** is the squash commit on ``main`` whose ``dvc.lock``
first records the model's hash, with that pull request's number: ``main`` takes squash merges
only and cannot be rewritten, so that commit holds exactly the code, configs, parameters and
lock that produced the model, while the branch's own commits never reach ``main``.

Everything in an entry is read from the files at its source commit, so the model's record and
parameters are those of the run that produced it. Only the status comes from
``ml/configs/registry.yaml``. A version is therefore registered after its pull request is merged:
the command refuses a model that ``main`` does not hold yet. A version the current ``dvc.lock`` no
longer holds stays in the registry as superseded.

Run as ``python -m goldenhour.models.registry``, with ``main`` fetched.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict

from goldenhour.params import DEFAULT_PARAMS_PATH

logger = logging.getLogger(__name__)

REPO_ROOT = DEFAULT_PARAMS_PATH.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "ml" / "configs" / "registry.yaml"
DEFAULT_REGISTRY_PATH = REPO_ROOT / "models" / "registry.json"
MAIN = "origin/main"
LOCK = "dvc.lock"
FEATURES = "data/features/collisions.parquet"
PARAMS = "params.yaml"
LIGHTGBM_CONFIG = "ml/configs/lightgbm.yaml"
SUPERSEDED = "superseded"
_PULL_REQUEST = re.compile(r"\(#(\d+)\)$")

type Status = Literal["candidate", "frozen", "evaluated"]
type Reader = Callable[[str], str]
"""Reads a repository file, by its path with forward slashes, at one commit."""


class RegistryError(RuntimeError):
    """A model version cannot be registered, or the registry does not match its sources."""


class Registered(BaseModel):
    """One registered model: the stage that writes it, its record and its current status."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: str
    path: str
    record: str
    status: Status


class RegistryConfig(BaseModel):
    """``ml/configs/registry.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    models: dict[str, Registered]


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> RegistryConfig:
    """Read and validate the registry's config.

    Args:
        path: The YAML file.

    Returns:
        The validated config.
    """
    with path.open(encoding="utf-8") as handle:
        return RegistryConfig.model_validate(yaml.safe_load(handle))


def _git(repo: Path, *args: str) -> str:
    # A fixed git command, on the repository's own history.
    command = ["git", "-C", str(repo), *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout  # noqa: S603


def reader_at(repo: Path, commit: str) -> Reader:
    """A reader of the repository's files at ``commit``.

    Args:
        repo: The repository.
        commit: The commit to read.

    Returns:
        A function from a file's path to its text at that commit.
    """
    return lambda path: _git(repo, "show", f"{commit}:{path}")


def _stage(lock_text: str, stage: str) -> Mapping[str, Any]:
    stages: Mapping[str, Any] = yaml.safe_load(lock_text)["stages"]
    if stage not in stages:
        raise RegistryError(f"dvc.lock has no stage {stage}")
    body: Mapping[str, Any] = stages[stage]
    return body


def _md5(entries: Sequence[Mapping[str, Any]], path: str, stage: str) -> str:
    for entry in entries:
        if entry["path"] == path:
            return str(entry["md5"])
    raise RegistryError(f"{stage} does not record {path} in dvc.lock")


def hashes(lock_text: str, registered: Registered) -> tuple[str, str]:
    """The model's md5 among its stage's outputs, and the feature table's among its inputs.

    Args:
        lock_text: A ``dvc.lock``.
        registered: The model.

    Returns:
        The model's md5 and the feature table's md5.

    Raises:
        RegistryError: If the lock lacks the stage, the model or the feature table.
    """
    stage = _stage(lock_text, registered.stage)
    model = _md5(stage.get("outs", []), registered.path, registered.stage)
    return model, _md5(stage.get("deps", []), FEATURES, registered.stage)


class Version(NamedTuple):
    """A model version, at the first commit whose lock records it."""

    md5: str
    commit: str
    subject: str


def versions(repo: Path, registered: Registered, *, ref: str = MAIN) -> list[Version]:
    """The model's versions on ``ref``'s first-parent history, oldest first.

    Args:
        repo: The repository.
        registered: The model.
        ref: The branch that holds merged models.

    Returns:
        Each version the history's ``dvc.lock`` records, at the first commit that records it.
    """
    log = _git(repo, "log", "--first-parent", "--reverse", "--format=%H%x1f%s", ref, "--", LOCK)
    found: dict[str, Version] = {}
    for line in log.splitlines():
        commit, subject = line.split("\x1f", 1)
        try:
            model_md5 = hashes(reader_at(repo, commit)(LOCK), registered)[0]
        except RegistryError:
            continue
        found.setdefault(model_md5, Version(model_md5, commit, subject))
    return list(found.values())


def source(
    repo: Path, registered: Registered, model_md5: str, *, ref: str = MAIN
) -> dict[str, Any]:
    """The first commit on ``ref``'s first-parent history whose lock records the version.

    Args:
        repo: The repository.
        registered: The model.
        model_md5: The version's hash.
        ref: The branch that holds merged models.

    Returns:
        The commit and its pull request's number.

    Raises:
        RegistryError: If ``ref`` does not hold the version, or its commit is not a pull
            request's squash commit.
    """
    for version in versions(repo, registered, ref=ref):
        if version.md5 != model_md5:
            continue
        number = _PULL_REQUEST.search(version.subject)
        if number is None:
            raise RegistryError(
                f"{version.commit} is not a pull request's squash commit: {version.subject}"
            )
        return {"commit": version.commit, "pull_request": int(number.group(1))}
    raise RegistryError(
        f"{ref} does not hold {registered.path} {model_md5} yet: "
        "register a model version after its pull request is merged"
    )


def _lightgbm(read: Reader, record: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fixed = yaml.safe_load(read(LIGHTGBM_CONFIG))["fixed"]
    params = {
        "fixed": fixed,
        "hyperparameters": record["params"],
        "seed": record["seed"],
        "rounds": record["rounds"],
        "class_weighting": record["chosen"],
    }
    metrics = {"pr_auc": record["pr_auc"][record["chosen"]], "calibrated": False}
    return params, metrics


def _baselines(read: Reader, record: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    params = yaml.safe_load(read(PARAMS))["baselines"]
    metrics = {
        name: {"pr_auc": model["metrics"]["pr_auc"]} for name, model in record["models"].items()
    }
    return params, metrics


_DESCRIBE: dict[str, Callable[[Reader, Mapping[str, Any]], tuple[dict[str, Any], dict[str, Any]]]]
_DESCRIBE = {"lightgbm": _lightgbm, "baselines": _baselines}
"""Each registered model's params and validation metrics, from its record."""


def entry(
    name: str, registered: Registered, read: Reader, found: Mapping[str, Any]
) -> dict[str, Any]:
    """One version's entry, read from the files at its source commit.

    Args:
        name: The model's name in the config.
        registered: The model.
        read: A reader of the files at the source commit.
        found: The source commit and its pull request.

    Returns:
        The entry, with its status from the config.

    Raises:
        RegistryError: If the model has no description of its params and metrics.
    """
    if name not in _DESCRIBE:
        raise RegistryError(f"no description of {name}'s params and metrics")
    model_md5, data_md5 = hashes(read(LOCK), registered)
    params, validation = _DESCRIBE[name](read, json.loads(read(registered.record)))
    return {
        "name": name,
        "status": registered.status,
        "stage": registered.stage,
        "model": {"path": registered.path, "md5": model_md5},
        "data": {"path": FEATURES, "md5": data_md5},
        "source": dict(found),
        "params": params,
        # The test year's metrics stay null until the single test evaluation, after STOP 1.
        "metrics": {"record": registered.record, "validation": validation, "test": None},
    }


def build(
    config: RegistryConfig,
    *,
    repo: Path,
    lock_text: str,
    previous: Sequence[Mapping[str, Any]] = (),
    ref: str = MAIN,
) -> list[dict[str, Any]]:
    """The registry's entries: earlier versions, superseded, then each model's current version.

    Args:
        config: The registered models and their statuses.
        repo: The repository.
        lock_text: The current ``dvc.lock``.
        previous: The registry's entries so far.
        ref: The branch that holds merged models.

    Returns:
        The entries.

    Raises:
        RegistryError: If a current version is not on ``ref`` yet, or cannot be described.
    """
    current = []
    for name, registered in config.models.items():
        model_md5 = hashes(lock_text, registered)[0]
        found = source(repo, registered, model_md5, ref=ref)
        current.append(entry(name, registered, reader_at(repo, found["commit"]), found))
    kept = {(item["name"], item["model"]["md5"]) for item in current}
    older = [
        {**item, "status": SUPERSEDED}
        for item in previous
        if (item["name"], item["model"]["md5"]) not in kept
    ]
    return [*older, *current]


def check(
    registry: Mapping[str, Any],
    config: RegistryConfig,
    *,
    repo: Path,
    lock_text: str,
    ref: str = MAIN,
) -> list[str]:
    """What is wrong with a registry, if anything.

    Every entry must be what its source commit's files give, and every model in the config must
    have exactly one current entry, with the config's status, that trails the model's newest
    version by at most one: a version is registered after it is merged, so the newest one may be
    on ``ref`` and not registered yet, or only in ``lock_text``.

    Args:
        registry: The registry.
        config: The registered models and their statuses.
        repo: The repository.
        lock_text: The current ``dvc.lock``.
        ref: The branch that holds merged models.

    Returns:
        One line per problem; none if the registry is right.
    """
    problems = []
    entries = registry["models"]
    for item in entries:
        label = f"{item['name']} {item['model']['md5']}"
        if item["name"] not in config.models:
            problems.append(f"{label}: not a model in the registry's config")
            continue
        registered = Registered(
            stage=item["stage"],
            path=item["model"]["path"],
            record=item["metrics"]["record"],
            status=config.models[item["name"]].status,
        )
        try:
            found = source(repo, registered, item["model"]["md5"], ref=ref)
        except RegistryError as error:
            problems.append(f"{label}: {error}")
            continue
        expected = entry(item["name"], registered, reader_at(repo, found["commit"]), found)
        if {**expected, "status": item["status"]} != item:
            problems.append(f"{label}: differs from what its source {found['commit']} gives")
    for name, registered in config.models.items():
        current = [item for item in entries if item["name"] == name]
        current = [item for item in current if item["status"] != SUPERSEDED]
        if len(current) != 1:
            problems.append(f"{name}: {len(current)} current entries, not one")
            continue
        (item,) = current
        if item["status"] != registered.status:
            problems.append(f"{name}: status {item['status']}, the config says {registered.status}")
        if (item["stage"], item["model"]["path"], item["metrics"]["record"]) != (
            registered.stage,
            registered.path,
            registered.record,
        ):
            problems.append(f"{name}: its stage, path or record differs from the config's")
        newest = [version.md5 for version in versions(repo, registered, ref=ref)]
        working = hashes(lock_text, registered)[0]
        if working not in newest:
            newest.append(working)
        if item["model"]["md5"] not in newest[-2:]:
            problems.append(
                f"{name}: the registry trails the newest version by more than one: "
                "run python -m goldenhour.models.registry"
            )
    return problems


def run(
    *,
    repo: Path = REPO_ROOT,
    config_path: Path = DEFAULT_CONFIG_PATH,
    registry_path: Path = DEFAULT_REGISTRY_PATH,
    ref: str = MAIN,
) -> dict[str, Any]:
    """Rebuild the registry from the current ``dvc.lock`` and ``ref``'s history, and write it.

    Args:
        repo: The repository.
        config_path: The registry's config.
        registry_path: The registry.
        ref: The branch that holds merged models.

    Returns:
        The registry.
    """
    previous: list[Mapping[str, Any]] = []
    if registry_path.exists():
        previous = json.loads(registry_path.read_text(encoding="utf-8"))["models"]
    lock_text = (repo / LOCK).read_text(encoding="utf-8")
    entries = build(
        load_config(config_path), repo=repo, lock_text=lock_text, previous=previous, ref=ref
    )
    payload: dict[str, Any] = {
        "description": (
            "The model registry (spec section 4, ADR-0020): one entry per model version, read "
            "from the files at its source, the squash commit on main whose dvc.lock first "
            "records the model's hash."
        ),
        "models": entries,
    }
    registry_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))
    for item in entries:
        logger.info("%s %s: %s", item["name"], item["model"]["md5"], item["status"])
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """Write the registry.

    Args:
        argv: The command-line arguments; ``None`` reads the process's.

    Returns:
        The exit status.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ref", default=MAIN, help="the branch that holds merged models")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    run(ref=args.ref)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
