---
status: accepted
date: 2026-12-10
decision-makers: project owner (accepted at the M2 STOP, 2026-12-10); Claude Code (proposed, #14)
---

# Release assets: a dispatched workflow that publishes one reproduced build

## Context and Problem Statement

Spec §2 publishes the processed files and the models as GitHub Release assets, and spec §7, as
first written, had `release.yml` build and attach them (issue #14). ADR-0003 (accepted)
concluded that the assets "must therefore be built in `release.yml` itself … not in a separate
workflow". Its reason was that a release created with `GITHUB_TOKEN` triggers no other workflow.

That reason does not rule out a separate workflow. `workflow_dispatch` is the documented
exception, and ADR-0003 itself relies on it to run CI on the release PR. Two questions follow:
where are the assets built, and what exactly does a release publish?

## Decision Drivers

* A release must publish only what the tag reproduces (ADR-0015), and never a 2024 record
  (ADR-0005).
* The path a real release takes must be testable before the first real release.
* Least privilege: the job that can write to releases runs no repository code.
* The assets must be internally consistent, and their provenance stated honestly.

## Considered Options

1. Jobs in `release.yml`, conditioned on release-please's `release_created` output (ADR-0003's
   consequence, spec §7 as first written).
2. A reusable workflow, called from `release.yml`.
3. A separate workflow, `release-assets.yml`, dispatched by `release.yml` with the new tag.

## Decision Outcome

Chosen option: 3, because its build path can be dry-run before any release exists: the same
workflow, under the same trigger (`gh workflow run release-assets.yml --ref <tag> -f tag=<tag>
-f dry-run=true`). A dry run does not test everything a release runs: it is dispatched by hand
rather than by `release.yml`'s job, and it skips the upload. Option 1 can only run when
release-please creates a release, although its build steps would mostly be the composite action
that `ml-pipeline.yml` already runs on every pipeline pull request. Option 2's `workflow_call`
path, and its inherited permissions, would first run at v0.2.0; the called workflow could also
accept `workflow_dispatch` for dry runs. The same command as above, without `dry-run`, also
attaches the assets by hand when an automatic build fails.

**The build.** A read-only job checks out the tag. It prepares the data and reruns the pipeline
with the composite action that `ml-pipeline.yml` uses. It then stops unless
`goldenhour.reproduction` judges the committed outputs reproduced (ADR-0015).

**What is published.** Everything comes from that one build:

* the models: `baselines.pkl`, `lightgbm.pkl` from #15 (ADR-0019), `lightgbm_frozen.pkl`
  from #16 (ADR-0021), `lightgbm_borderline_frozen.pkl` from #17 (ADR-0023), and
  `lightgbm_no_regime_frozen.pkl` and `lightgbm_flag_months_frozen.pkl` from #61 (ADR-0025);
* the processed, feature and prediction Parquet files;
* the metrics, the results table and the data-quality reports;
* the data manifest;
* the build's own `dvc.lock`, which records the hash of every DVC output it produced;
* `SOURCE_COMMIT`;
* `SHA256SUMS`, which lists every asset.

The metrics and tables are the build's versions, so they were computed from the published model
and predictions. They agree with the tag's committed files within ADR-0015's tolerance, and the
committed files stay in git. The binaries are vouched for indirectly: the outputs computed from
them reproduce the committed ones. A policy test makes every DVC-cached output of `dvc.yaml`
(its `outs`, `metrics` and `plots`) either published or excluded with a reason. That way a new
model cannot be left out silently, and a new output, such as test-year predictions, needs an
explicit decision before it ships. The exclusions are DfT's raw files and the two DfT reference
tables, which their stages rebuild, and since #20 the spatial layer's risk per collision, whose
publication is the owner's decision (ADR-0027).

**The upload.** A separate job with `contents: write` and `actions: read` runs no repository
code. It downloads the build's artifact, checks it against `SHA256SUMS`, and checks that the
tag still points at `SOURCE_COMMIT`. Only then does it attach the assets. `release.yml`
dispatches the workflow for every release. v0.1.0, which the owner had decided would ship
without assets (M1 STOP, item G), was never cut: the first release is v0.2.0 (the owner's
decision, 2026-12-10, #100).

### Consequences

* Good, because the build path can be dry-run on any ref before v0.2.0, and a failed build can
  be re-dispatched by hand.
* Good, because the 60-minute build stays out of `release.yml`'s run and concurrency group.
* Bad, because this departs from ADR-0003's consequence and from spec §7's original wording:
  `release.yml` dispatches the build rather than running it. The owner accepted the departure at
  the M2 STOP (2026-12-10, option (a) of the M2 report, §4): spec §7's workflow table now has
  `release.yml` dispatch `release-assets.yml`, and ADR-0003's consequence is marked superseded
  on this point.
* Bad, because `SHA256SUMS` only detects corruption between the two jobs, since the build wrote
  both. It is not a signature. The release checklist therefore also runs
  `goldenhour.release_assets` on the downloaded assets (#99). It checks the set of files, the
  reports, the lock's structure and the sealed years against the tag's commit; the binaries
  only against the build's own lock, since their bytes differ between platforms.
* Bad, because the release's `dvc.lock` is the build's, not the tag's. On Linux, the Parquet and
  model bytes differ from the owner's Windows build (ADR-0015).
* Bad, because a dispatched build that fails after a release shows only in the Actions tab. The
  release checklist in STATUS includes checking it.
* Neutral: tags are mutable (no tag ruleset), so the upload checks the tag's commit. If immutable
  releases are ever switched on, attaching assets after publication would fail. release-please
  would then have to create draft releases. Both settings are the owner's.
* Neutral: the build's gate uses ADR-0015's definition of "reproduced", which the owner accepted
  at the same STOP (2026-12-10). A change to ADR-0015 changes the gate with it.

### Confirmation

* `tests/test_repository_policies.py` checks all of the following (#14's pull request describes
  the weakened copies of the workflows that each fail a test):
  * the order of the data checks and the reproduction check, which cannot be softened;
  * the shell of each step whose failure must stop the release;
  * the exact collection of the assets, and the published outputs against `dvc.yaml`;
  * the upload job's permissions and its checks;
  * the dry-run default;
  * the exact dispatch condition.
* A dry run on main after the merge tests the build path. The upload path and `release.yml`'s
  dispatching job first run at v0.2.0, and STATUS's release checklist then checks the assets
  with `goldenhour.release_assets` (#99), which passed on the dry run's download.
