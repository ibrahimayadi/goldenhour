---
status: accepted
date: 2026-12-28
decision-makers: project owner (ruled on 2026-12-28 what counts as access to 2024, approved building this proposal locally, then the merge; allowed the raw data's download again at STOP 2, 2026-12-30); Claude Code (proposed in issue #176)
---

# No rerun downloads DfT's files before STOP 2

## Context and Problem Statement

DfT publishes the sealed 2024 in the same files as the other years. The project used to download these
files and drop the 2024 rows in memory, and the owner had accepted that: for the collision files on
2026-12-02 (ADR-0005), and for the national totals of RAS0101 at the M1 STOP (item E). The M3 GO of
2026-12-12 then said that nothing downloads 2024 before STOP 1, but the stages were not changed to match.

On 2026-12-28 the owner ruled that streaming and discarding 2024 records also counts as access, the
national totals included, and is not authorised. Three stages of the pipeline download:

* **`reference`** reads RAS0101, whose table has a row for 2024. It ran on every full CI run, because
  a fresh runner has none of DVC's cached outputs. Locally, the rename then planned in #154
  (`evidence_switch_months`, separated from that issue on 2026-12-28) would have made it stale.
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
  Makefile, the Dockerfile, the dev container, the pre-commit hooks and the notebook.
* **The pipeline's job checks this first.** The two tests that guard it run at the start of the job,
  beside those on `dvc.lock`. The job does not wait for `ci.yml`, so a test there would report a
  download only after it had happened.

`dvc.lock` does not change: the two files are the ones it already records. So no other stage becomes
stale, and no result is recomputed.

**What this does not cover:**

* a download command typed by hand, which needs the owner's approval;
* a rerun of an old commit or of an old run on GitHub, or the approval of a run that has been waiting
  since before the merge: they use the old code;
* the test run itself, which has its own fetch and its own approval (ADR-0028).

**After STOP 2** the reason is gone. The `download` stage is then unfrozen, and CI's download restored,
so that a fresh clone can rebuild everything with `make repro`, as the spec's §10 asks. The two small
files can stay in git.

### Consequences

* Good, because no rerun of a commit that has this change can reach 2024 through DfT's files, on CI or
  locally.
* Good, because CI no longer depends on two gov.uk pages being up.
* Good, because the checks before the test run need no change: they compare both files with
  `dvc.lock`, whether or not git tracks them.
* Bad, because until STOP 2 a fresh clone cannot rebuild the pipeline without a download by hand.
* Bad, because GitHub's documentation says that it removes a cache not used for over 7 days. Each run
  that restores the raw data renews them, but the weekly run alone leaves no margin: it can be late
  (ADR-0029). If they are lost, CI stays stopped until the owner approves one download or another
  source, such as the DVC remote of #67. (The rule is not applied to the day: on 2026-12-28, caches
  last used on 2026-12-11 were still there.)
* Bad, because DVC no longer reports that a frozen stage's code changed. The policy tests still do:
  `dvc.lock` must record the hash of every file the stages depend on. After such a change,
  `dvc commit --force <stage>` updates the record without running the stage. This is the one use of
  `dvc commit` that CONTRIBUTING.md allows, and the pull request says why the output cannot differ.
* Bad, because DVC records a frozen stage's outputs as they are on disk, even if someone changed them.
  Other checks stand against that: the raw data must match the manifest, and a test pins the two
  files' SHA-256.
* Bad, because switching to a commit from before this change removes the two files from the working
  copy. A return to a newer commit brings them back.
* `docs/EVALUATION_PROTOCOL.md` (§2) still says that 2024's rows pass through the download stream and
  are discarded. That is how the data were obtained, and this record does not change the protocol.

### Confirmation

`tests/test_repository_policies.py` checks that:

* the stages that can open an address are exactly the three, all three are frozen, and no other is;
* no automation runs their modules (except `--verify-only` and `--help`), names one of the three gov.uk
  hosts that they download from, or unfreezes a stage;
* git tracks the two files and the manifest under `data/`, and nothing else; the two have their
  recorded SHA-256; and the totals are of the unsealed years only;
* CI's step without saved raw data stops the job.

These tests catch mistakes, not intent: code written to get round them could.

### Amendment (2026-12-30, issue #21): the raw data can be downloaded again

At STOP 2 the owner allowed "future pipeline downloads, including releases containing 2024, provided the
sealed-test protections and existing approval controls remain intact". This does what "After STOP 2" above
planned.

**What changes:**

* `download` is no longer frozen. `dvc repro` runs it if `data/raw` is missing, or if its code, its
  configuration or the splits change, and `dvc repro --force` always does. A fresh clone can then rebuild
  everything.
* When the Actions cache holds no raw data for the committed manifest, CI downloads them, with the same
  command as before #177. The run's report says so.
* Each such download streams 2024's rows and drops them. By the owner's definition that is access to
  2024. It is now allowed for this stage.

**What stays:**

* `reference` and `reporting_systems` stay frozen, and git holds their two files. No rerun reads the
  table with 2024's national totals.
* The download stage itself does not change. It writes no row of a sealed year, checks the release
  against its pinned hashes, and stops on a new release or a badly formed record (ADR-0005). In CI, the
  committed manifest is then checked against the files kept.
* 2024 is still sealed in `params.yaml`. The checks that refuse it in the data and in the models are
  untouched, and so are the test run's own fetch, approval and record (ADR-0028). 2024 stays evaluated
  once.
* Running the command of any of the three stages by hand still needs the owner's approval, and so does
  accepting a new release. The owner's words are about the pipeline's downloads, so they are not read as
  covering more.
* No other automation may download. The policy tests now accept one step only, in the composite action,
  with its exact command and condition. The pipeline's job still runs them before it restores or downloads
  anything.

**What is new.** The freeze made any rerun of the pipeline harmless. Without it, a second `dvc repro`
somewhere else in the automation could download too. So the tests also refuse a second rerun, `make repro`
and a container started with the image's default command included, and any setting of the `download` stage
that is not there today, such as `always_changed`. Like the others, they catch mistakes, not intent.

The advice against rerunning old commits, old runs on GitHub or runs that wait since before #177 stays:
their code would also read the table with 2024's national totals.

The restored CI step has not run in this form: no run has lacked the saved data since #177. Before #177
the same command last downloaded them on CI on 2026-12-10.

## Pros and Cons of the Options

### 1. Freeze the stages

* Good, because it holds for every form of `dvc repro`, on every machine.
* Good, because the lock file, the code of the stages and the test run's checks stay as they are.
* Bad, because of the consequences above.

### 2. Remove two stages

* Good, because nothing is left to freeze.
* Bad, because `dvc.lock` would no longer record the national totals as an output, and the rehearsal of
  the test run takes them only from there (`test_run/rehearse.py`): its code would have to change just
  before STOP 1.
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
  clone with the network blocked, on 2026-12-28. In the clone, `build` gave the committed outputs byte
  for byte. On 2026-12-30 the part on a frozen stage was measured again with DVC 3.68.0 (issue #68), in an
  empty project: its command never ran, neither after a changed dependency nor with `--force`, and a missing
  output stopped DVC.
* GitHub Docs, "Disabling and enabling a workflow" and "Dependency caching reference", read on
  2026-12-28.
