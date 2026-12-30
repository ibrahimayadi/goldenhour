---
status: accepted
date: 2026-12-28
decision-makers: project owner (approved the two changes and their conditions, then the merge, on 2026-12-28); Claude Code (proposed in issue #172)
---

# When CI may stop or skip the full pipeline

## Context and Problem Statement

The pipeline's job takes 72 to 106 minutes on CI, most of it bootstrap resampling. From 12 to 27
December 2026, its 121 finished runs of more than three minutes took 71.1 hours on GitHub's machines.
More than half of that gave no new evidence:

* **Runs on a stale lock.** On 21 runs for Dependabot's `uv.lock` updates, `dvc.lock` still recorded
  the old `uv.lock`. A policy test finds that in seconds, and the pull request cannot be merged, but
  the pipeline carried on. 18 of these runs (16.7 hours) failed or were cancelled. The other three
  passed after 5 to 7 minutes each: with the new packages, they still reproduced the committed
  outputs. (Corrected after the merge: the first version said that such runs could not pass, and left
  these three out.)
* **Repeats on `main`.** All 34 runs on `main` (23.1 hours) reran files identical to those that had
  just passed on the pull request.

When may CI stop such a run, or not start it, without losing any evidence?

## Decision Drivers

* Every commit of `main` that changes a pipeline file is backed by a full run on exactly its files.
* Nothing is skipped on a resemblance. Doubt runs the pipeline.
* No rule on tolerance, seeds, resamples, leakage, privacy or the sealed year changes.
* STOP 1 and every release keep a full run of their own.
* Anyone can read the repository's caches and artifacts, so those of this workflow never hold a
  collision's prediction. (A release does publish predictions for 2023, under ADR-0016. Whether the
  first release will is the owner's open decision, and this record changes nothing there.)

## Considered Options

For a push to `main`:

1. Rerun the pipeline every time, as before.
2. Skip the run if the merged commit is the very commit that was tested (equal SHAs).
3. Skip the run if the commits and the checks prove that it would repeat the pull request's.
4. Keep the pipeline's outputs in a cache and rerun only what changed.

For a stale lock:

* (a) A step at the start of the pipeline's job.
* (b) A job of its own, which the pipeline's job waits for.

## Decision Outcome

Chosen options: "3" and "(a)", with a full run every week.

**A stale lock stops the job at once.** The shared action first runs `uv sync --locked`, which
refuses a `uv.lock` that does not match the project files. It then runs the two policy tests that
compare `dvc.lock` with `dvc.yaml`, `params.yaml` and the files in git. Only then does it restore the
raw data. It is a step and not a job because GitHub counts a skipped check as passed: with option
(b), "Reproduce the pipeline" would look green on the very pull requests it should stop.

**A push to `main` skips the run only with a whole proof.** Pull requests are squash-merged, and a
squash always makes a new commit. Equal SHAs, option 2, would therefore never occur, and nothing
would ever be skipped. `.github/scripts/repeat_run.py` checks three commits against each other instead:

| Commit | Where its SHA comes from |
|---|---|
| M, merged on `main` | the push event; git gives its parent P and its tree |
| H, the pull request's head | GitHub's record of the pull request whose merge commit is M |
| T, tested | the pull request's pipeline checked it out: GitHub's own merge of H into `main`. The run writes T's SHA as a notice on its check, in its last step, reached only if every step before it passed |

**T and M are never the same commit.** T is the temporary merge commit that GitHub makes to test a pull
request. M is the squash commit that lands on `main`. A commit's SHA also covers its parents, author,
dates and message, so the two SHAs always differ, and the script never compares them. It compares their
trees and their parents. A tree's SHA covers the name, the mode and the content of every file, so equal
trees mean the same files. In #169, T is `1adf3e3`, M is `0c5ff5d`, and the tree of both is `cd6b69e`.

The run is a repeat only if all of this holds:

1. M has one parent, and changes neither the workflow, nor the shared action, nor the script. The
   workflow does not do the same on a push as on a pull request, so a change to it gets its run.
2. The Actions cache holds the raw data in `main`'s scope. Only a run on `main` can put them where
   every pull request finds them (ADR-0015).
3. Exactly one pull request is linked to M. It is merged into `main`, comes from this repository, and
   its merge commit is M.
4. On H, `CI OK` and `pip-audit`, the checks that `main`'s ruleset requires, completed with success.
   Skipped does not count.
5. On H, every run of `ml-pipeline.yml` for the pull request completed with success, and in the newest
   one "Reproduce the pipeline" did too. GitHub gives a run whose job was skipped a success, so the
   job itself is checked.
6. That job names exactly one commit, T. T's parents are exactly P and H, and T's tree is M's tree.

The script then writes M's SHA to the job's outputs, and the pipeline's job is skipped only if that
SHA is the pushed commit's. That last comparison is of M with M: it ties the answer to this push, and
proves nothing about the tests. The proof is the six rules above. A missing, late or unexpected reply
proves nothing, so the pipeline runs. So does a crash: the condition needs both a success and the right
SHA.

**A full run every week.** Each Monday the whole pipeline runs on `main`, whatever changed. It shows
what a skipped run could have shown: a change in GitHub's machines or in what the job downloads. The
weekly and the manual runs never look for a repeat. Every run on `main` now has a concurrency group of
its own. In a shared group, GitHub cancels a waiting run when another arrives, so a push could have
cancelled the weekly run.

**Before STOP 1**, a manual run on `main` reruns everything on the exact commit to be approved
(`gh workflow run ml-pipeline.yml --ref main`), and the report for STOP 1 names that run and its
commit. This is a step of the procedure, noted in ADR-0028; the test run's command does not check it,
and its own checks do not change. **Before a release's assets are published**,
`release-assets.yml` rebuilds the tag and judges it, as ADR-0016 says. It never looks for a repeat.

The script stays out of the `goldenhour` package. It asks GitHub, and the scans that protect the
sealed year let the package reach the network in one place only, the download (ADR-0028).

### Consequences

* Good, because every commit of `main` that changes a pipeline file still has a full, passed run on
  exactly its files. The others have none, as before (#98).
* Good, because the evidence is written down: the skipped run's summary names the five hashes, the
  pull request and its run.
* Good, because it saves time. On the same days, 29 of the 34 runs on `main` (21.0 of 23.1 hours)
  could have been skipped, counting by the files they changed: the other five changed how the
  pipeline runs. Each stale update would have stopped within about a minute.
* Bad, because `main` no longer gets a second run of the same files on another machine at each merge.
  The weekly run is the only repeat, so a result that depends on the machine could stay unseen for a
  week.
* Bad, because the runs on pull requests are as slow as before. Only stale ones end early.
* Bad, because a stale pull request no longer shows what the update would change on Linux. Its author
  has to rerun the pipeline locally first, as CONTRIBUTING.md already asks.
* Bad, because the weekly run depends on GitHub: it can be late or dropped under load, and GitHub
  turns schedules off in a public repository after 60 days without activity.
* Bad, because the proof trusts GitHub's records and SHA-1, git's hash, as every merge here does.
* Bad, because the proof has no age limit. A passed run counts for as long as neither the head nor
  `main` has moved, however old it is. The weekly run is what notices a change that comes with time.
* Bad, because the script repeats the names of the required checks. A check added to the ruleset later
  must be added to the script too. Until then only the ruleset asks for it, before the merge.

Not solved here: `release-assets.yml` has a limit of 60 minutes, and the 12 latest full runs took at
least 72. As it stands, GitHub would stop a release build before its end, and nothing would be
published. Raising the limit is the owner's decision (STATUS).

### Confirmation

* `tests/test_repeat_run.py` starts from #169's real commits and breaks each link of the proof in
  turn. Every line and branch is covered, except the one function that calls GitHub.
* `tests/test_repository_policies.py` pins the wiring, evaluates the job's condition for every state
  of the jobs before it, and checks that each kind of stale lock is noticed.
* 47 deliberate breaks, one at a time (21 in the script's checks, 26 in its constants, the workflows,
  the action, `.gitignore` and the tests), each made a test fail.
* On copies of the repository, the action's own commands stopped at a stale `dvc.lock` (the lock file
  of a real Dependabot pull request) and at a stale `uv.lock`, before the raw data.
* On the 14 latest merges, read from GitHub, the script skipped none, because the runs made before
  this change name no commit. With the tested commit taken from each run's log, it proved 10. It
  refused the other four: three whose pipeline job had been skipped, and one that changes the
  workflow.
* The pipeline of this change's own pull request, #173, named the commit that it tested: T is
  `af7896b`, whose parents are `0c5ff5d` (P) and `706300b` (H). The merged commit M is `0a8deb3`, and
  the tree of both is `ea9d5ee`. On `main`, the script asked for a full run because of rule 1, and that
  run passed. Run by hand on the same records with rule 1's list of files set aside, it found a repeat.
* After the merge, the pipeline ran on five of Dependabot's pull requests with a stale `dvc.lock`. On
  each, its job failed 12 to 14 seconds after its start, before the raw data, and its log says that the
  lock is stale and how to update it.
* Not yet observed: a skip on `main`, which can come only with a later merge that changes a pipeline
  file; the weekly run, first due on 2027-01-04; and the job's own token reading GitHub's records. If
  it could not read them, the pipeline would run.
  *Added on 2026-12-29:* the merge of #179 gave the first skip (run 52488081101), decided with the job's
  own token. T is `90f4351`, whose parents are `db5e0b6` (P) and `1edf37d` (H). M is `a5bd376`, and the
  tree of both is `ae2ff47`. Only the weekly run is still to be observed.

### Amendment (2026-12-28): no run downloads the raw data

Until STOP 2, a run that finds no raw data in the cache stops instead of downloading them, on `main`
too (ADR-0030). Condition 2 still keeps such a run from being skipped, so the missing data are
noticed, but it no longer repairs the cache. The step that refuses a stale `dvc.lock` also refuses a
revision in which ADR-0030's tests find a download. *Added on 2026-12-30:* since STOP 2, such a run
downloads the raw data again, and on `main` it saves them (ADR-0030, amended).

## Pros and Cons of the Options

### 1. Rerun every time

* Good, because it needs no proof, and repeats each result on another machine.
* Bad, because 23.1 of 71.1 hours confirmed what had just been shown, and each merge was followed by
  a wait of up to 106 minutes.

### 2. Equal SHAs only

* Good, because it is the simplest rule.
* Bad, because it would never skip: a squash merge makes a new commit. A merge queue, which tests the
  commit that lands on `main`, would need another ruleset, and the pipeline would run in the queue as
  well as on the pull request.

### 3. A proof from the commits and the checks

* Good, because equal trees mean equal files, byte for byte, and equal parents mean that the run was
  made against the same `main`.
* Bad, because it is code to maintain, and it reads seven kinds of record from GitHub's API.

### 4. Cached outputs

* Good, because it could skip most stages on pull requests too.
* Bad, because the outputs include one prediction per collision, and anyone who opens a pull request
  can read the caches.
* Bad, because restoring an output is not reproducing it.

### (a) A step of the job

* Good, because the check that must fail does fail.
* Bad, because the environment is installed first, a few seconds.

### (b) A job of its own

* Good, because it can start alongside the change detection.
* Bad, because a skipped "Reproduce the pipeline" counts as passed.
