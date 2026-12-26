"""Step 5 of the run: compute the metrics twice, check them, then publish (ADR-0028, choice 3).

CI cannot repeat the evaluation, so this step takes its place. Nothing is published unless:

1. the code that computes is ``main``'s last commit, byte for byte, with the locked packages;
2. two computations, each in a new process, give the same bytes;
3. an independent implementation agrees with every number it covers (:mod:`.check`);
4. an earlier computation by the same commit, if there is one, gave the same result;
5. the texts hold nothing that looks like a collision's identifier;
6. the log's two copies are the same.

The scoring is over by then, so a failure here loses nothing but time: the owner runs ``measure``
again. A file that another program holds is tried again for a while, to read it as well as to write.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

from goldenhour.params import Params, load_params
from goldenhour.test_run import check, launch, measure, report
from goldenhour.test_run.approval import (
    METRICS,
    PUBLIC_LOG,
    STORE,
    TABLE,
    check_environment,
    check_main,
    check_working_copy,
    git,
)
from goldenhour.test_run.run_log import Event, RunLog
from goldenhour.test_run.store import read, save, until_written

LOGGER = logging.getLogger(__name__)

COMPUTE = "compute"
"""The command that makes one computation."""
COMPUTED = f"{STORE}/computed.json"
"""Where it leaves its result for :func:`in_a_new_process`."""
ONE_THREAD = {"OPENBLAS_NUM_THREADS": "1"}
"""The last digit of a calibration intercept depends on how many threads numpy's sums use, so on the
computer. The bootstrap has its own processes, so one thread each is also as fast."""
KEPT = f"{STORE}/metrics"
"""Every result ever computed, by its hash. It is private, like the rest of the folder."""
ATTEMPTS = 24
"""How often a file that cannot be read or written is tried: for two minutes."""
IDENTIFIER = re.compile(r"(?<![\w.])(19|20)[0-9]{2}[0-9A-Z]{9}\b")
"""How DfT's collision identifiers look: the year, then nine letters or digits. The decimals of a
number can look the same, but they follow a point."""


class PublishError(RuntimeError):
    """The results may not be published. The saved predictions are untouched."""


def _patiently[T](act: Callable[[], T], what: str, sleep: Callable[[float], None]) -> T:
    """Do what a program that holds a file may stop, for as long as :data:`ATTEMPTS` allows."""
    return until_written(act, what, sleep, attempts=ATTEMPTS)


def compute(repo: Path, *, sleep: Callable[[float], None] = time.sleep) -> bytes:
    """The metrics file, once the code that computes it is shown to be ``main``'s.

    Args:
        repo: The repository.
        sleep: Waits before a file that is held is tried again.

    Raises:
        NotApprovedError: If the code, a package or Python is another one.
        MeasureError: If there is nothing to measure.
        StoreError: If a saved file is another one.
    """
    commit, saved, params = _patiently(partial(_checked, repo), "a file of the repository", sleep)
    workers = os.cpu_count() or 1
    return measure.as_bytes(measure.compute(saved, params, commit=commit, workers=workers))


def _checked(repo: Path) -> tuple[str, measure.Saved, Params]:
    """The commit that computes, and all that it reads from a file."""
    commit = check_main(repo)
    check_working_copy(repo, measuring=True)
    saved = measure.load(repo)
    check_environment(repo, saved.approval)
    # A correction may come later, but only on top of the run's own commit.
    git(repo, "merge-base", "--is-ancestor", saved.steps[-1].commit, commit)
    return commit, saved, load_params()


def compute_and_leave(repo: Path, *, sleep: Callable[[float], None] = time.sleep) -> None:
    """One computation: write the metrics where the process that started this one reads them."""
    write = partial(save, repo / COMPUTED, compute(repo, sleep=sleep))
    _patiently(write, COMPUTED, sleep)


def in_a_new_process(repo: Path, *, sleep: Callable[[float], None] = time.sleep) -> bytes:
    """Have the metrics computed by a new process, which shares nothing with this one or another.

    Args:
        repo: The repository.
        sleep: Waits before a file that is held is tried again.

    Raises:
        PublishError: If it fails.
    """
    path = repo / COMPUTED
    _patiently(partial(path.unlink, missing_ok=True), COMPUTED, sleep)
    if launch.start([COMPUTE], ONE_THREAD) != 0 or not path.is_file():
        raise PublishError("the metrics could not be computed, so nothing is published")
    return _patiently(path.read_bytes, COMPUTED, sleep)


def publish(
    repo: Path,
    *,
    computed: Callable[[Path], bytes] = in_a_new_process,
    sleep: Callable[[float], None] = time.sleep,
) -> str:
    """Compute and check the metrics, record them and write them where they are published.

    Args:
        repo: The repository.
        computed: Makes one computation.
        sleep: Waits before a file that is held is tried again.

    Returns:
        The SHA-256 of the metrics file.

    Raises:
        PublishError: If the two computations differ, or the texts may not be published.
        CheckError: If the independent implementation disagrees.
        RunLogError: If the log's copies differ, or the log cannot be trusted.
        OSError: If a file still cannot be read or written after the last try.
    """
    LOGGER.info("Computing every metric from the saved predictions, for the first time")
    content = computed(repo)
    LOGGER.info("Computing every metric for the second time")
    if computed(repo) != content:
        raise PublishError("the two computations differ, so nothing is published")
    payload = json.loads(content)
    saved = _patiently(partial(measure.load, repo), "a file of the run", sleep)
    params = _patiently(load_params, "params.yaml", sleep)
    epsilon = params.evaluation.calibration.probability_epsilon
    LOGGER.info("Computing the estimates again with an independent implementation")
    compared = check.check(payload, saved, epsilon=epsilon)
    LOGGER.info("An independent implementation agrees with %d numbers", compared)

    log, commit = RunLog.of(repo), payload["run"]["measured_at"]
    digest = hashlib.sha256(content).hexdigest()
    for entry in _patiently(log.entries, "the log", sleep):
        if (entry.event, entry.commit) == (Event.MEASURED, commit) and entry.details != {
            "metrics": digest
        }:
            raise PublishError("this commit gave other results before, so nothing is published")
    table = report.table_of(payload).encode()
    if IDENTIFIER.search((content + table).decode()):
        raise PublishError("the results hold what looks like a collision's identifier")

    _patiently(partial(save, repo / KEPT / f"{digest}.json", content), "the private copy", sleep)
    measured = partial(
        log.add, Event.MEASURED, run_id=payload["run"]["id"], commit=commit, metrics=digest
    )
    _patiently(measured, "the log", sleep)
    # The log first: results without it, or beside another one, could not be traced to the run.
    _patiently(log.complete, PUBLIC_LOG, sleep)
    texts = {METRICS: content, TABLE: table}
    for name, text in texts.items():
        _patiently(partial(save, repo / name, text), name, sleep)
    # What is there now, after the last write.
    _patiently(log.complete, PUBLIC_LOG, sleep)
    for name, text in texts.items():
        _patiently(partial(read, repo / name, hashlib.sha256(text).hexdigest()), name, sleep)
    LOGGER.info(
        "Published %s, %s and %s; the metrics have SHA-256 %s", METRICS, TABLE, PUBLIC_LOG, digest
    )
    return digest
