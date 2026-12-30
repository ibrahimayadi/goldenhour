"""The model registry, ``models/registry.json`` (spec §4, ADR-0020).

One entry per model version: its model and data hashes, its source, its params, its metrics and
its promotion status. A version's **source** is the squash commit on ``main`` whose ``dvc.lock``
first records the model's hash, with that pull request's number: ``main`` takes squash merges
only and cannot be rewritten, so that commit holds exactly the code, configs, parameters and
lock that produced the model, while the branch's own commits never reach ``main``.

Everything in an entry but its status and its test metrics is read from the files at its source
commit, so the model's record and parameters are those of the run that produced it. The status comes
from ``ml/configs/registry.yaml``, and it applies to the current version: a promotion goes in the
pull request that registers the version. A version is registered after its pull request is merged:
the command refuses a model that ``main`` does not hold yet. A version the current ``dvc.lock`` no
longer holds stays in the registry as superseded. An entry on ``main`` is never removed or
changed, but for its status and its test metrics, which are filled once. A version that a revert
makes current again keeps its first source.

The test metrics are copied from the record that the single test evaluation published (ADR-0028),
which the config names, and only for the model files it scored: those whose hash is in the
``dvc.lock`` that the run was approved with. The status ``evaluated`` says that the test run scored
the version. A version that it never scored keeps null, whatever its name. If the record ever gives
other metrics than an entry holds, the check says so.

Run as ``python -m goldenhour.models.registry``, with ``main`` fetched.
"""

from __future__ import annotations

import argparse
import hashlib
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
BORDERLINE = "data/features/borderline.parquet"
BORDERLINE_STAGE = "borderline_lightgbm"
REPORTING_SYSTEMS = "data/reference/reporting_systems.csv"
REGIME_STAGE = "regime_variants_lightgbm"
SENSITIVITY = "sensitivity"
WITH_BORDERLINE = "borderline"
WITHOUT_REGIME = "without_regime"
FLAG_SWITCH_MONTHS = "flag_switch_months"
PARAMS = "params.yaml"
LIGHTGBM_CONFIG = "ml/configs/lightgbm.yaml"
REFIT_RECORD = "reports/metrics/lightgbm.json"
PRIMARY = "lightgbm"
SUPERSEDED = "superseded"
EVALUATED = "evaluated"
_PULL_REQUEST = re.compile(r"\(#(\d+)\)$")
_COMMIT = re.compile(r"[0-9a-f]{40}")
REGISTRY = "models/registry.json"

type Status = Literal["candidate", "frozen", "evaluated"]
type Reader = Callable[[str], str]
"""Reads a repository file, by its path with forward slashes, at one commit."""
type Describe = Callable[[Reader, Mapping[str, Any]], tuple[dict[str, Any], dict[str, Any]]]
"""Gives a model's params and validation metrics, from the files at its source and its record."""
type Tested = Callable[[Mapping[str, Any]], dict[str, Any]]
"""Gives a model's test metrics, from the published record's part on the test year."""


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
    test_record: str | None = None
    """The published record of the single test evaluation; ``None`` before there is one."""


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
    result = subprocess.run(  # noqa: S603
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    )
    return result.stdout


def reader_at(repo: Path, commit: str) -> Reader:
    """A reader of the repository's files at ``commit``.

    Args:
        repo: The repository.
        commit: The commit to read, as a full SHA-1.

    Returns:
        A function from a file's path to its text at that commit.

    Raises:
        RegistryError: If ``commit`` is not a full SHA-1, so a registry's value never reaches
            git as an option.
    """
    if not _COMMIT.fullmatch(commit):
        raise RegistryError(f"not a commit: {commit!r}")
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


def model_md5(lock_text: str, registered: Registered) -> str:
    """The model's md5 among its stage's outputs.

    Args:
        lock_text: A ``dvc.lock``.
        registered: The model.

    Returns:
        The model's md5.

    Raises:
        RegistryError: If the lock lacks the stage or the model.
    """
    return _md5(
        _stage(lock_text, registered.stage).get("outs", []), registered.path, registered.stage
    )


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
    deps = _stage(lock_text, registered.stage).get("deps", [])
    return model_md5(lock_text, registered), _md5(deps, FEATURES, registered.stage)


class Version(NamedTuple):
    """A model version, at the first commit whose lock records it."""

    md5: str
    commit: str
    subject: str


def _walk(repo: Path, registered: Registered, ref: str) -> tuple[list[Version], list[str]]:
    log = _git(repo, "log", "--first-parent", "--reverse", "--format=%H%x1f%s", ref, "--", LOCK)
    found: dict[str, Version] = {}
    changes: list[str] = []
    current = None
    for line in log.splitlines():
        commit, subject = line.split("\x1f", 1)
        try:
            recorded = model_md5(reader_at(repo, commit)(LOCK), registered)
        except RegistryError:
            current = None
            continue
        if recorded != current:
            found[recorded] = found.pop(recorded, Version(recorded, commit, subject))
            changes.append(recorded)
            current = recorded
    return list(found.values()), changes


def versions(repo: Path, registered: Registered, *, ref: str = MAIN) -> list[Version]:
    """The model's versions on ``ref``'s first-parent history, in the order they became current.

    A version that becomes current again, after a revert for instance, moves to the end and
    keeps its first commit: that commit produced the same bytes first.

    Args:
        repo: The repository.
        registered: The model.
        ref: The branch that holds merged models.

    Returns:
        Each version, the current one last, at the first commit whose lock records it.
    """
    return _walk(repo, registered, ref)[0]


def _latest_last(md5s: Sequence[str]) -> list[str]:
    ordered: dict[str, None] = {}
    for md5 in md5s:
        ordered.pop(md5, None)
        ordered[md5] = None
    return list(ordered)


def _source(found: Sequence[Version], registered: Registered, md5: str, ref: str) -> dict[str, Any]:
    for version in found:
        if version.md5 != md5:
            continue
        number = _PULL_REQUEST.search(version.subject)
        if number is None:
            raise RegistryError(
                f"{version.commit} is not a pull request's squash commit: {version.subject}"
            )
        return {"commit": version.commit, "pull_request": int(number.group(1))}
    raise RegistryError(
        f"{ref} does not hold {registered.path} {md5} yet: register a model version after its "
        f"pull request is merged, with {ref} fetched"
    )


def source(repo: Path, registered: Registered, md5: str, *, ref: str = MAIN) -> dict[str, Any]:
    """The first commit on ``ref``'s first-parent history whose lock records the version.

    Args:
        repo: The repository.
        registered: The model.
        md5: The version's hash.
        ref: The branch that holds merged models.

    Returns:
        The commit and its pull request's number.

    Raises:
        RegistryError: If ``ref`` does not hold the version, or its commit is not a pull
            request's squash commit.
    """
    return _source(versions(repo, registered, ref=ref), registered, md5, ref)


def _lightgbm(read: Reader, record: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    fixed = yaml.safe_load(read(LIGHTGBM_CONFIG))["fixed"]
    params = {
        "fixed": fixed,
        "hyperparameters": record["params"],
        "seed": record["seed"],
        "rounds": record["rounds"],
        "class_weighting": record["chosen"],
    }
    # The better of the two refits on this same year (ADR-0019): an optimistic estimate.
    metrics = {
        "pr_auc": record["pr_auc"][record["chosen"]],
        "calibrated": False,
        "chosen_on_this_year": True,
    }
    return params, metrics


def _hyperparameters(read: Reader, refit: Mapping[str, Any]) -> dict[str, Any]:
    """The refit's hyperparameters, from its record at the source.

    A frozen model's stage fits the refit's trial, after checking that trial is the search's best
    (ADR-0021, ADR-0023). Its own record names the trial but not the hyperparameters.
    """
    fitted = json.loads(read(REFIT_RECORD))
    if (fitted["trial"], fitted["rounds"], fitted["chosen"]) != (
        refit["trial"],
        refit["rounds"],
        refit["weighting"],
    ):
        raise RegistryError(
            f"{REFIT_RECORD} at the source is not the frozen model's trial, rounds and weighting"
        )
    hyperparameters: dict[str, Any] = fitted["params"]
    return hyperparameters


def _lightgbm_frozen(
    read: Reader, record: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    refit = record["refit"]
    by_seed = {item["seed"]: item for item in record["by_seed"]}
    seeds = record["seeds"]
    params = {
        "fixed": yaml.safe_load(read(LIGHTGBM_CONFIG))["fixed"],
        "hyperparameters": _hyperparameters(read, refit),
        "rounds": refit["rounds"],
        "class_weighting": refit["weighting"],
        "seeds": seeds,
        "primary_seed": record["primary"]["seed"],
        "calibrators": {str(seed): by_seed[seed]["calibration"]["method"] for seed in seeds},
        # The test run scores every seed at its own frozen thresholds (protocol §10).
        "thresholds": {str(seed): by_seed[seed]["thresholds"] for seed in seeds},
        "priority_levels": record["priority_levels"],
    }
    # The first seed is the candidate's fit, and on the validation year the suite ranks by the
    # uncalibrated score (ADR-0014), so its PR-AUC is the candidate's; the weighting was chosen
    # on that same year (ADR-0019): an optimistic estimate, as the candidate's entry says.
    metrics = {
        "pr_auc": record["primary"]["metrics"]["pr_auc"],
        "pr_auc_across_seeds": record["across_seeds"]["metrics"]["pr_auc"],
        "calibrated": False,
        "chosen_on_this_year": True,
    }
    return params, metrics


def _lightgbm_borderline_frozen(
    read: Reader, record: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    configuration = record["configuration"]
    model = record["borderline"]
    deps = _stage(read(LOCK), BORDERLINE_STAGE).get("deps", [])
    params = {
        # Frozen for the test run, but never the primary model, whatever it scores: its extra
        # features are not reliably known on the call (ADR-0007, ADR-0023).
        "role": SENSITIVITY,
        "fixed": yaml.safe_load(read(LIGHTGBM_CONFIG))["fixed"],
        "hyperparameters": _hyperparameters(read, configuration),
        "seed": configuration["seed"],
        "rounds": configuration["rounds"],
        "class_weighting": configuration["weighting"],
        "include_borderline": True,
        "borderline_features": record["features"]["added"],
        # The stage reads two tables. The entry's data hash is the feature table's, as for every
        # model; this is the other one's (ADR-0022).
        "borderline_table": {"path": BORDERLINE, "md5": _md5(deps, BORDERLINE, BORDERLINE_STAGE)},
        "calibrator": model["calibration"]["method"],
        "thresholds": model["thresholds"],
        "priority_levels": record["priority_levels"],
    }
    # From the uncalibrated score (ADR-0014). The weighting it shares with the primary model was
    # chosen on this same year (ADR-0019), as the primary's entries say.
    metrics = {
        "pr_auc": model["metrics"]["pr_auc"],
        "calibrated": False,
        "chosen_on_this_year": True,
    }
    return params, metrics


def _regime_variant(variant: str) -> Describe:
    """The description of one of issue #61's sensitivity models, by its name in their record.

    S3 leaves the reporting regime out, and S4a builds it from the flag-derived switch months of
    four forces (protocol §3, ADR-0025). One stage writes both models and one record.
    """

    def describe(read: Reader, record: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        configuration = record["configuration"]
        model = record["variants"][variant]
        # What the model changes: each has one difference from the primary model.
        change: dict[str, Any] = {"dropped_groups": model["dropped_groups"]}
        if variant == FLAG_SWITCH_MONTHS:
            deps = _stage(read(LOCK), REGIME_STAGE).get("deps", [])
            change = {
                # Never adoption dates: the months from which a force's records carry the flag.
                "flag_switch_months": {
                    force: months["flag_switch_month"]
                    for force, months in record["flag_switch_months"].items()
                },
                # Every other force's dates, from which the stage builds the feature again.
                "reporting_systems": {
                    "path": REPORTING_SYSTEMS,
                    "md5": _md5(deps, REPORTING_SYSTEMS, REGIME_STAGE),
                },
            }
        params = {
            # Frozen for the test run, but never the primary model, whatever it scores (§3).
            "role": SENSITIVITY,
            "fixed": yaml.safe_load(read(LIGHTGBM_CONFIG))["fixed"],
            "hyperparameters": _hyperparameters(read, configuration),
            "seed": configuration["seed"],
            "rounds": configuration["rounds"],
            "class_weighting": configuration["weighting"],
            **change,
            "calibrator": model["calibration"]["method"],
            "thresholds": model["thresholds"],
            "priority_levels": record["priority_levels"],
        }
        # As for the model with the borderline tier: from the uncalibrated score, with a weighting
        # chosen on this same year.
        metrics = {
            "pr_auc": model["metrics"]["pr_auc"],
            "calibrated": False,
            "chosen_on_this_year": True,
        }
        return params, metrics

    return describe


def _baselines(read: Reader, record: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    params = yaml.safe_load(read(PARAMS))["baselines"]
    metrics = {
        name: {"pr_auc": model["metrics"]["pr_auc"]} for name, model in record["models"].items()
    }
    return params, metrics


_DESCRIBE: dict[str, Describe] = {
    "lightgbm": _lightgbm,
    "lightgbm_frozen": _lightgbm_frozen,
    "lightgbm_borderline_frozen": _lightgbm_borderline_frozen,
    "lightgbm_no_regime_frozen": _regime_variant(WITHOUT_REGIME),
    "lightgbm_flag_months_frozen": _regime_variant(FLAG_SWITCH_MONTHS),
    "baselines": _baselines,
}
"""Each registered model's params and validation metrics, from its record."""


# Each baseline, and whether its calibrated risk ranks the collisions of the test year (ADR-0014).
# The heuristic's score is not a probability and has no calibrated risk.
_TESTED_BASELINES = {"prior_rate": True, "heuristic": False, "logistic_regression": True}


def _tested_baselines(year: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: {"pr_auc": year["models"][name]["metrics"]["pr_auc"], "calibrated": calibrated}
        for name, calibrated in _TESTED_BASELINES.items()
    }


# On the test year LightGBM's calibrated risk ranks the collisions too, and nothing was chosen on
# it. Its validation metrics differ on both points, so each of its entries says so.
_ON_THE_TEST_YEAR = {"calibrated": True, "chosen_on_this_year": False}


def _tested_frozen(year: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "pr_auc": year["models"][PRIMARY]["metrics"]["pr_auc"],
        "pr_auc_across_seeds": year["across_seeds"]["pr_auc"],
        **_ON_THE_TEST_YEAR,
    }


def _tested_variant(variant: str) -> Tested:
    def tested(year: Mapping[str, Any]) -> dict[str, Any]:
        return {"pr_auc": year["variants"][variant]["metrics"]["pr_auc"], **_ON_THE_TEST_YEAR}

    return tested


_TESTED: dict[str, Tested] = {
    "lightgbm_frozen": _tested_frozen,
    "lightgbm_borderline_frozen": _tested_variant(WITH_BORDERLINE),
    "lightgbm_no_regime_frozen": _tested_variant(WITHOUT_REGIME),
    "lightgbm_flag_months_frozen": _tested_variant(FLAG_SWITCH_MONTHS),
    "baselines": _tested_baselines,
}
"""Each model that the test run scores, with where the published record holds its metrics."""


class Evaluation(NamedTuple):
    """The single test evaluation, as published."""

    record: str
    run: str
    commit: str
    year: int
    models: Mapping[str, str]
    """The md5 of each file that the run was approved with and the pipeline wrote, by its path."""
    results: Mapping[str, Any]
    """The record's part on the test year."""


def evaluation(repo: Path, path: str | None) -> Evaluation | None:
    """The published test evaluation, if there is one.

    The record names the files that the run was approved with by their SHA-256, and the registry
    names models by their md5. The ``dvc.lock`` at the run's commit holds the md5s, and it is one of
    the approved files itself, so its own SHA-256 ties the two together. The run checked each model
    file against both hashes before it scored it.

    Args:
        repo: The repository.
        path: The published record's path, from the config.

    Returns:
        The evaluation, or ``None`` if the config names no record.

    Raises:
        RegistryError: If the ``dvc.lock`` at the run's commit is not the approved one.
    """
    if path is None:
        return None
    record = json.loads((repo / path).read_text(encoding="utf-8"))
    run = record["run"]
    lock_text = reader_at(repo, run["commit"])(LOCK)
    approved = run["approved_files"]
    if hashlib.sha256(lock_text.encode("utf-8")).hexdigest() != approved[LOCK]:
        raise RegistryError(
            f"{LOCK} at {run['commit']} is not the one that {run['id']} was approved with"
        )
    stages = yaml.safe_load(lock_text)["stages"].values()
    outs = [out for stage in stages for out in stage.get("outs", [])]
    [(year, results)] = [
        (year, part) for year, part in record["years"].items() if part["role"] == "test"
    ]
    return Evaluation(
        record=path,
        run=run["id"],
        commit=run["commit"],
        year=int(year),
        models={out["path"]: out["md5"] for out in outs if out["path"] in approved},
        results=results,
    )


def scored(found: Evaluation | None, name: str, path: str, md5: str) -> dict[str, Any] | None:
    """A version's test metrics, copied from the published record.

    Args:
        found: The published evaluation, if any.
        name: The model's name in the config.
        path: The model file's path.
        md5: The version's hash.

    Returns:
        The metrics, with the record, the run and the year; ``None`` if the run did not score this
        very file.

    Raises:
        RegistryError: If the run scored the file and the registry does not know where the record
            holds its metrics.
    """
    if found is None or found.models.get(path) != md5:
        return None
    if name not in _TESTED:
        raise RegistryError(f"no description of {name}'s test metrics")
    return {
        "record": found.record,
        "run": found.run,
        "commit": found.commit,
        "year": found.year,
        "results": _TESTED[name](found.results),
    }


def entry(
    name: str,
    registered: Registered,
    read: Reader,
    found: Mapping[str, Any],
    tested: Evaluation | None = None,
) -> dict[str, Any]:
    """One version's entry, read from the files at its source commit.

    Args:
        name: The model's name in the config.
        registered: The model.
        read: A reader of the files at the source commit.
        found: The source commit and its pull request.
        tested: The published test evaluation, if any.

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
        "metrics": {
            "record": registered.record,
            "validation": validation,
            "test": scored(tested, name, registered.path, model_md5),
        },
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
    tested = evaluation(repo, config.test_record)
    current = []
    for name, registered in config.models.items():
        found = source(repo, registered, model_md5(lock_text, registered), ref=ref)
        current.append(entry(name, registered, reader_at(repo, found["commit"]), found, tested))
    kept = {(item["name"], item["model"]["md5"]) for item in current}
    older = [
        {**item, "status": SUPERSEDED}
        for item in previous
        if (item["name"], item["model"]["md5"]) not in kept
    ]
    return [*older, *current]


def registry_at(repo: Path, ref: str) -> list[dict[str, Any]]:
    """The registry's entries at ``ref``.

    Args:
        repo: The repository.
        ref: The branch.

    Returns:
        The entries; none if ``ref`` has no registry yet.
    """
    if not _git(repo, "ls-tree", "--name-only", ref, "--", REGISTRY).strip():
        return []
    entries: list[dict[str, Any]] = json.loads(_git(repo, "show", f"{ref}:{REGISTRY}"))["models"]
    return entries


def _facts(item: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in item.items() if key != "status"}


def _kept(item: Mapping[str, Any], test: Mapping[str, Any] | None) -> dict[str, Any]:
    """What an entry on the branch must be from now on, but for its status.

    Itself, once it has test metrics. Until then, itself with ``test``: those that the published
    record gives for this very version, if the run scored it.
    """
    facts = _facts(item)
    if facts["metrics"]["test"] is not None:
        return facts
    return {**facts, "metrics": {**facts["metrics"], "test": test}}


def check(
    registry: Mapping[str, Any],
    config: RegistryConfig,
    *,
    repo: Path,
    lock_text: str,
    ref: str = MAIN,
) -> list[str]:
    """What is wrong with a registry, if anything.

    * Every entry of ``ref``'s registry is still there, unchanged but for its status and for test
      metrics it did not have: an entry is checked against its source when it first reaches ``ref``.
      After that only its status may change, and its test metrics go once from null to exactly what
      the published record gives for this version. The record must go on giving them.
    * Every other entry is what the files at its source give.
    * Each model in the config has entries for ``ref``'s versions in order, from its first
      registered version to its current one, with no gap. The current entry comes last, with
      the config's status and paths; the others are superseded. It is ``evaluated`` if, and only
      if, it has test metrics.
    * The current entry trails the model's newest version by at most one: a version is
      registered after it is merged, so the newest may be on ``ref`` and not registered yet, or
      only in ``lock_text``.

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
    tested = evaluation(repo, config.test_record)
    held = {(item["name"], item["model"]["md5"]): _facts(item) for item in entries}
    known = []
    for item in registry_at(repo, ref):
        label = f"{item['name']} {item['model']['md5']}"
        test = scored(tested, item["name"], item["model"]["path"], item["model"]["md5"])
        kept = _kept(item, test)
        if held.get((item["name"], item["model"]["md5"])) != kept:
            filled = item["metrics"]["test"] is not None
            may_change = "its status" if filled else "its status and the published test metrics"
            problems.append(
                f"{label}: {ref}'s registry holds it, so it stays, unchanged but for {may_change}"
            )
        if kept["metrics"]["test"] != test:
            problems.append(
                f"{label}: the published record does not give the test metrics that {ref}'s "
                "registry holds"
            )
        known.append(kept)
    histories: dict[tuple[str, str], tuple[list[Version], list[str]]] = {}

    def history(registered: Registered) -> tuple[list[Version], list[str]]:
        key = (registered.stage, registered.path)
        if key not in histories:
            histories[key] = _walk(repo, registered, ref)
        return histories[key]

    for item in entries:
        label = f"{item['name']} {item['model']['md5']}"
        if item["name"] not in config.models:
            problems.append(f"{label}: not a model in the registry's config")
            continue
        if _facts(item) in known:
            continue
        registered = Registered(
            stage=item["stage"],
            path=item["model"]["path"],
            record=item["metrics"]["record"],
            status=config.models[item["name"]].status,
        )
        try:
            found = _source(history(registered)[0], registered, item["model"]["md5"], ref)
            read = reader_at(repo, found["commit"])
            expected = entry(item["name"], registered, read, found, tested)
        except RegistryError as error:
            problems.append(f"{label}: {error}")
            continue
        if {**expected, "status": item["status"]} != item:
            problems.append(f"{label}: differs from what its source {found['commit']} gives")
    for name, registered in config.models.items():
        walked, changes = history(registered)
        problems.extend(_check_model(name, registered, entries, walked, changes, lock_text))
    return problems


def _check_model(
    name: str,
    registered: Registered,
    entries: Sequence[Mapping[str, Any]],
    found: Sequence[Version],
    changes: Sequence[str],
    lock_text: str,
) -> list[str]:
    mine = [item for item in entries if item["name"] == name]
    if not mine:
        return [f"{name}: no entry"]
    *older, item = mine
    if item["status"] == SUPERSEDED or any(old["status"] != SUPERSEDED for old in older):
        return [f"{name}: its last entry must be its only current one, the others superseded"]
    problems = []
    if item["status"] != registered.status:
        problems.append(f"{name}: status {item['status']}, the config says {registered.status}")
    if (item["status"] == EVALUATED) != (item["metrics"]["test"] is not None):
        problems.append(f"{name}: {EVALUATED} is for the versions that the test run scored, only")
    if (item["stage"], item["model"]["path"], item["metrics"]["record"]) != (
        registered.stage,
        registered.path,
        registered.record,
    ):
        problems.append(f"{name}: its stage, path or record differs from the config's")
    # The entries are the versions that were current on ref, in order, from the first time the
    # oldest listed one was current to the last time the current one became current.
    listed = [old["model"]["md5"] for old in mine]
    if all(md5 in changes for md5 in listed):
        start = changes.index(listed[0])
        end = len(changes) - 1 - list(reversed(changes)).index(listed[-1])
        if listed != _latest_last(changes[start : end + 1]):
            problems.append(
                f"{name}: its entries are not its merged versions in order, from the first "
                "registered one to the current one"
            )
    working = model_md5(lock_text, registered)
    newest = _latest_last([*(version.md5 for version in found), working])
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
            "records the model's hash. The test metrics are copied from the published record of "
            "the single test evaluation, for the files that it scored."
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
