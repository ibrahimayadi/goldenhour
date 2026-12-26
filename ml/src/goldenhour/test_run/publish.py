"""Step 5 of the run: compute the metrics twice, check them, then publish (ADR-0028, choice 3).

CI cannot repeat the evaluation, so this step takes its place. Nothing is published unless:

1. the code that computes is ``main``'s last commit, byte for byte, with the locked packages;
2. two computations, each in a new process, give the same bytes;
3. an independent implementation agrees with every number it covers (:mod:`.check`);
4. an earlier computation by the same commit, if there is one, gave the same result;
5. the texts hold nothing that looks like a collision's identifier;
6. the log's two copies are the same.

The scoring is over by then, so a failure here loses nothing: the owner runs ``measure`` again. A
file that another program holds is tried again for a while.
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

from goldenhour.params import load_params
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
"""How often a file that cannot be written is tried: for two minutes."""
IDENTIFIER = re.compile(r"(?<![\w.])(19|20)[0-9]{2}[0-9A-Z]{9}\b")
"""How DfT's collision identifiers look: the year, then nine letters or digits. The decimals of a
number can look the same, but they follow a point."""


class PublishError(RuntimeError):
    """The results may not be published. The saved predictions are untouched."""


def compute(repo: Path) -> bytes:
    """The metrics file, once the code that computes it is shown to be ``main``'s.

    Raises:
        NotApprovedError: If the code, a package or Python is another one.
        MeasureError: If there is nothing to measure.
        StoreError: If a saved file is another one.
    """
    commit = check_main(repo)
    check_working_copy(repo, measuring=True)
    saved = measure.load(repo)
    check_environment(repo, saved.approval)
    # A correction may come later, but only on top of the run's own commit.
    git(repo, "merge-base", "--is-ancestor", saved.steps[-1].commit, commit)
    workers = os.cpu_count() or 1
    return measure.as_bytes(measure.compute(saved, load_params(), commit=commit, workers=workers))


def compute_and_leave(repo: Path) -> None:
    """One computation: write the metrics where the process that started this one reads them."""
    save(repo / COMPUTED, compute(repo))


def in_a_new_process(repo: Path) -> bytes:
    """Have the metrics computed by a new process, which shares nothing with this one or another.

    Raises:
        PublishError: If it fails.
    """
    path = repo / COMPUTED
    path.unlink(missing_ok=True)
    if launch.start([COMPUTE], ONE_THREAD) != 0 or not path.is_file():
        raise PublishError("the metrics could not be computed, so nothing is published")
    return path.read_bytes()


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
        sleep: Waits before a write is tried again.

    Returns:
        The SHA-256 of the metrics file.

    Raises:
        PublishError: If the two computations differ, or the texts may not be published.
        CheckError: If the independent implementation disagrees.
        RunLogError: If the log's copies differ, or the log cannot be trusted.
        OSError: If a file still cannot be written after the last try.
    """
    LOGGER.info("Computing every metric from the saved predictions, for the first time")
    content = computed(repo)
    LOGGER.info("Computing every metric for the second time")
    if computed(repo) != content:
        raise PublishError("the two computations differ, so nothing is published")
    payload, saved = json.loads(content), measure.load(repo)
    epsilon = load_params().evaluation.calibration.probability_epsilon
    compared = check.check(payload, saved, epsilon=epsilon)
    LOGGER.info("An independent implementation agrees with %d numbers", compared)

    log, commit = RunLog.of(repo), payload["run"]["measured_at"]
    digest = hashlib.sha256(content).hexdigest()
    for entry in log.entries():
        if (entry.event, entry.commit) == (Event.MEASURED, commit) and entry.details != {
            "metrics": digest
        }:
            raise PublishError("this commit gave other results before, so nothing is published")
    table = report.table_of(payload).encode()
    if IDENTIFIER.search((content + table).decode()):
        raise PublishError("the results hold what looks like a collision's identifier")

    def written[T](write: Callable[[], T], name: str) -> T:
        return until_written(write, name, sleep, attempts=ATTEMPTS)

    written(partial(save, repo / KEPT / f"{digest}.json", content), "the private copy")
    measured = partial(
        log.add, Event.MEASURED, run_id=payload["run"]["id"], commit=commit, metrics=digest
    )
    written(measured, "the log")
    # The log first: results without it, or beside another one, could not be traced to the run.
    written(log.complete, PUBLIC_LOG)
    for name, text in ((METRICS, content), (TABLE, table)):
        written(partial(save, repo / name, text), name)
    log.complete()
    read(repo / METRICS, digest)
    read(repo / TABLE, hashlib.sha256(table).hexdigest())
    LOGGER.info(
        "Published %s, %s and %s; the metrics have SHA-256 %s", METRICS, TABLE, PUBLIC_LOG, digest
    )
    return digest
