---
status: proposed
date: 2026-12-28
decision-makers: project owner (ruled on 2026-12-28 what counts as access to 2024, and approved building this proposal locally); Claude Code (proposed)
---

# No rerun downloads DfT's files before STOP 2

## Context and Problem Statement

DfT publishes the sealed 2024 in the same files as the other years. The project used to download these
files and drop the 2024 rows in memory, and the owner had accepted that: for the collision files on
2026-12-02 (ADR-0005), and for the national totals of RAS0101 at the M1 STOP (item E).

On 2026-12-28 the owner ruled that streaming and discarding 2024 records also counts as access, the
national totals included, and is not authorised. Three stages of the pipeline download:

* **`reference`** reads RAS0101, whose table has a row for 2024. It ran on every full CI run, because
  a fresh runner has none of DVC's cached outputs. Locally, the change planned in #154 would have
  made it stale.
* **`download`** streams the complete collision files. It ran on CI whenever the Actions cache held no
  raw data. Locally, it runs if `data/raw` is missing, if its code or the splits change, or with
  `dvc repro --force`.
* **`reporting_systems`** reads a guide from gov.uk and keeps one table, the police forces' adoption
  dates. It ran on every full CI run. Nobody has checked whether the page quotes figures for 2024,
  because checking means reading it.

How can the pipeline still be rerun, on CI and locally, without any of these downloads?

## Decision Drivers

* The owner's definition of access to 2024.
* No committed result may change, and no stage that computes one may have to rerun.
* The checks before the test run keep their code and their meaning (ADR-0028).
* A run that lacks an input stops and says so.
* The change is small, and easy to undo after STOP 2.

## Considered Options

1. Freeze the three stages in DVC, and keep the two small outputs in git.
2. Remove the `reference` and `reporting_systems` stages, and make their outputs plain files.
3. Skip the downloads on CI only.
4. Accept the downloads as an exception, as before.

## Decision Outcome

Chosen option: "1", until STOP 2.

* **The three stages are frozen** (`frozen: true` in `dvc.yaml`). `dvc repro` never runs a frozen
  stage, whatever changed and even with `--force`. If an output is missing, it stops with "missing
  data".
* **Git holds the outputs of `reference` and `reporting_systems`** (`cache: false`): DfT's national
  totals for 2019 to 2023 and 2025 (293 bytes), and the adoption dates (1,063 bytes). They are
  published summaries, not collision records, so the rule against committing raw data still covers
  everything it is meant for. `.gitignore` does not change: the two files are the only ones tracked
  under `data/reference/`.
* **CI stops if the Actions cache holds no raw data.** It used to download them. The error names the
  reason.
* **No other automation starts a download.** A test reads every workflow, action and script, the
  Makefile, the Dockerfile, the dev container and the pre-commit hooks.

`dvc.lock` does not change: the two files are the ones it already records. So no other stage becomes
stale, and no result is recomputed.

**What this does not cover:**

* a download command typed by hand, which needs the owner's approval;
* a rerun of an old commit, or of an old run on GitHub: both use the old code;
* the test run itself, which has its own fetch and its own approval (ADR-0028).

**After STOP 2** the reason is gone. The `download` stage is then unfrozen, and CI's download restored,
so that a fresh clone can rebuild everything with `make repro`, as the spec's §10 asks. The two small
files can stay in git.

### Consequences

* Good, because no rerun can reach 2024 through DfT's files, on CI or locally.
* Good, because CI no longer depends on two gov.uk pages being up.
* Good, because the checks before the test run need no change: they compare both files with
  `dvc.lock`, whether or not git tracks them.
* Bad, because until STOP 2 a fresh clone cannot rebuild the pipeline without a download by hand.
* Bad, because GitHub deletes a cache after 7 days without use. The weekly run keeps it. If the raw
  data are lost all the same, CI stays stopped until the owner approves one download or another
  source, such as the DVC remote of #67.
* Bad, because DVC no longer reports that a frozen stage's code changed. The policy tests still do:
  `dvc.lock` must record the hash of every file the stages depend on. After such a change,
  `dvc commit --force <stage>` updates the record without running the stage. This is the one use of
  `dvc commit` that CONTRIBUTING.md allows, and the pull request says why the output cannot differ.
* Bad, because switching to a commit from before this change removes the two files from the working
  copy. `dvc checkout` restores them there.

### Confirmation

`tests/test_repository_policies.py` checks that:

* the stages that can open an address are exactly the three, all three are frozen, and no other is;
* no automation runs their modules (except `--verify-only` and `--help`) or unfreezes a stage;
* git tracks the two files and the manifest under `data/`, and nothing else; the two have their
  recorded SHA-256; and the totals are of the unsealed years only;
* CI's step without saved raw data stops the job.

## Pros and Cons of the Options

### 1. Freeze the stages

* Good, because it holds for every form of `dvc repro`, on every machine.
* Good, because the lock file, the code of the stages and the test run's checks stay as they are.
* Bad, because of the consequences above.

### 2. Remove two stages

* Good, because nothing is left to freeze.
* Bad, because `dvc.lock` would no longer record the two outputs, and the test run accepts a file only
  if `dvc.lock` or git vouches for it: its code would have to change just before STOP 1.
* Bad, because the raw-data download would remain.

### 3. CI only

* Good, because it changes less.
* Bad, because the next local rerun would still download the table with 2024's totals.

### 4. An exception

* Good, because it needs no work.
* Bad, because it is what the owner ruled out.

## More Information

* ADR-0005 and ADR-0015 (amended on 2026-12-28), ADR-0010, ADR-0028, ADR-0029.
* DVC's behaviour was measured with the locked version (3.67.1) in an empty project and in a fresh
  clone with the network blocked, on 2026-12-28.
