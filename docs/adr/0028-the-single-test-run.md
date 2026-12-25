---
status: accepted
date: 2026-12-25
decision-makers: project owner (the plan for issue #21 and its eight choices, approved as recommended on 2026-12-25); Claude Code (proposed in issue #21; the details under "Set in issue #21" below)
---

# How the single evaluation on 2024 is approved, run once and recorded

## Context and Problem Statement

Protocol §10 fixes what the test run scores, and that it happens once, by one command, after STOP 1
and only with the owner's explicit approval. Issue #21 adds that the command refuses to run unless
every frozen file matches the list approved at STOP 1. They leave open:

* what "once" means when a run is interrupted;
* who starts the run, and how the command knows that it is approved;
* whether the run is a DVC stage, which CI would repeat;
* what is checked on real data before STOP 1;
* what happens to the predictions of 2024;
* which of S4b's results get an interval;
* when STOP 1 takes place;
* whether the key secondary analysis covers 2025 as well.

## Decision Drivers

* 2024 stays out of reach until STOP 1 is approved, and nobody can start the run by accident.
* A model never sees 2024 twice, whatever goes wrong.
* No safeguard that exists today is weakened (ADR-0005, protocol §10).
* Nothing that identifies a collision of 2024 is published.
* The result can be checked by others, although it is not computed again.

## Considered Options

1. **What uses up the run:** (a) **the start of scoring**; (b) the first request to DfT.
2. **Who starts it:** (a) **the owner, at a terminal, by typing a confirmation**; (b) Claude Code, once
   the approval is merged.
3. **Where it runs:** (a) **outside DVC and CI**; (b) as a DVC stage.
4. **Real data before STOP 1:** (a) **one rehearsal on 2023, compared with the saved predictions**; (b)
   synthetic data only.
5. **The predictions of 2024:** (a) **private, with only their hash published**; (b) published.
6. **S4b's intervals:** (a) **for the five metrics of ADR-0025, point estimates for the rest**; (b) for
   every metric; (c) none.
7. **STOP 1's date:** (a) **after the Pillow upgrade (#154) and part 2 of issue #20**; (b) as soon as the
   command is ready.
8. **The key secondary analysis:** (a) **on 2024 and 2025**; (b) on 2024 only.

## Decision Outcome

Chosen: (a) for each, approved by the owner on 2026-12-25.

1. **The run is used up when scoring starts.** Until then no model has seen a row of 2024, so an
   approved run that was interrupted, by a dropped connection for example, may continue. From then on
   nothing is scored again. If scoring itself is cut short, the command refuses to go on and the owner
   decides. Metrics may be computed again, from the saved predictions only (protocol §10).
2. **The owner starts it.** The command needs a terminal and a typed sentence that contains the run's
   identifier. It refuses to run in CI. Claude Code does not type the sentence.
3. **Outside DVC and CI.** A stage would run again on every pull request and every release build, so
   2024 would be scored many times. The cost is that CI cannot reproduce the result. In exchange, the
   metrics are computed a second time from the saved predictions, in a new process, and must be
   identical; a separate script checks them; and the committed tables come from the committed metrics.
4. **One rehearsal on 2023.** The frozen models score 2023 again through the run's own code, and every
   score must equal the saved one. It produces no new number. It goes beyond the "synthetic data only"
   of issue #21, so it runs only after its pull request is merged and the owner says so. S4b is left
   out of it (protocol §3).
5. **The predictions stay private,** on the owner's computer, with a private backup that the owner
   makes. Their SHA-256 is published, so that a later copy can be checked.
6. **S4b's intervals** follow the rule of S3 and S4a (ADR-0025, choice 5).
7. **STOP 1 comes after #154 and part 2 of issue #20.** The spec puts every analysis on the validation
   year before STOP 1, and #154 changes `uv.lock`, which the approval covers. The risk is that DfT
   publishes a new release first: the 2024 rows of the training data's release could then no longer be
   downloaded, and the owner would decide how to go on (protocol §10).
8. **Both years.** Protocol §10 says "for each year"; issue #21 names 2024 only. 2025 stays a
   robustness check.

### Set in issue #21

Claude Code set these details on 2026-12-25, before any code that can fetch 2024 exists.

**The approval** is `docs/milestones/M3-stop1-approval.yaml`. It is added after STOP 1, by a pull request
that changes nothing else. It holds the run's identifier, the owner's words and their date, the commit
approved, the SHA-256 of every file listed in `goldenhour.test_run.approval`, and the versions of the
libraries that produce the numbers.

**Before any request to DfT, the command refuses unless:**

* it is not in CI, and a person is at a terminal;
* the approval is in the last commit of `main`, as GitHub had it at the last fetch;
* the approval's own file is the only difference between that commit and the approved one, and
  nothing in the working copy is changed or added;
* every listed file has its approved hash, and none is missing from the list;
* the installed versions are the approved ones, and the code that runs is this repository's;
* no earlier run is recorded, no result exists, and none was ever committed;
* the owner types the sentence.

Only then does it record the start and hand out a pass. Every function that can reach 2024 asks for that
pass.

**The run's log** has two copies: one with the results, and one inside git's own directory, which
`git clean` does not empty and which every worktree of the clone shares. Each step is added to both
before it begins, and no line is ever changed. If the copies differ, or one is missing, the command
refuses to go on.

**What this cannot do.** DfT's data is public, so no code makes 2024 unobtainable. A second clone on
another computer does not know of a run whose results are not pushed yet. A program could type the
sentence. These safeguards stop accidents and unapproved project code, not a person who sets out to go
round them.

### Consequences

* Good, because a single changed byte in a model, a threshold, a setting or the code stops the run
  before 2024 is requested.
* Good, because the existing refusals stay as they are. New tests also check that no other module names
  the test year or reaches the functions that could fetch it.
* Bad, because anything merged to `main` between STOP 1 and the run makes the approval invalid, and the
  owner has to approve again.
* Bad, because CI cannot reproduce the test result.

### Confirmation

* `ml/tests/test_run_seal.py` and `ml/tests/test_run_log.py`: each refusal above, on an invented
  repository, before any network request.
* `ml/tests/test_run_scans.py`: the package's own source, `dvc.yaml`, the workflows and the Makefile.

## Pros and Cons of the Options

### 1 (b), the first request to DfT

* Good, because it is the strictest reading.
* Bad, because a dropped connection in an hour's download would end the evaluation, with nothing
  learned about any model.

### 2 (b), started by Claude Code

* Good, because it saves the owner a step.
* Bad, because the last action before an evaluation that cannot be repeated would not be the owner's.

### 3 (b), a DVC stage

* Good, because CI would reproduce the result.
* Bad, because it breaks "exactly once", and the raw rows of 2024 would be in CI's cache.

### 4 (b), synthetic data only

* Good, because it is what issue #21 says.
* Bad, because a difference between the run's code and the pipeline's would show only during the run.

### 5 (b), published predictions

* Good, because anyone could recompute the metrics.
* Bad, because it publishes a risk and an outcome for each real collision. Whether to do so for 2023 is
  still open with the owner.

### 6 (b), an interval for every metric; 6 (c), none

* (b) is bad, because twelve shifts on two sets of collisions make many bootstrap runs, for a
  descriptive result.
* (c) is bad, because a change could not be told from noise.

### 7 (b), as soon as the command is ready

* Good, because DfT has less time to publish a new release.
* Bad, because the spec's order is not kept, and #154 would change the approved environment.

### 8 (b), 2024 only

* Good, because it is what issue #21 names.
* Bad, because the protocol asks for each year.

## More Information

* Issue #21; protocol §3, §4, §7, §8 and §10.
* ADR-0005 (the seal), ADR-0021 (the frozen files), ADR-0025 (S3, S4a and S4b).
