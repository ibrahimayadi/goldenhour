# M2 (Baselines): completion report

_Date: 2026-12-10 · Milestone: M2 · Status: **complete; STOP, awaiting the owner's review and
"go" for M3**. Decided on 2026-12-10: ADR-0016 accepted, option (a) (§4, item 3); ADRs
0011–0015 and the ADR-0007 note accepted, with ADR-0011's questions (a) and (b) as recommended
(item 2); protocol 1.3 (item 4)._

M2 builds the evaluation framework and runs the protocol's three baselines on the validation
year, 2023. No model has been fitted on the test year, evaluated on it or shown any of its rows.

**Where the numbers come from.** §2 reports the results. Its notes and six tables are copied
unchanged from
[`reports/tables/baselines_validation.md`](../../reports/tables/baselines_validation.md). The
pipeline generates that table from `reports/metrics/baselines.json` (stage
`validate_baselines`), and stage `plot_baselines` draws the figures.
`tests/test_milestone_reports.py` fails if a quoted section differs from the generated table,
or if a rate quoted in §5 differs from `reports/metrics/eda.json`. The prose between them is not
tested. The CI evidence in §3 comes from GitHub's checks and the logs of the pipeline runs.

**The sealed test year** is unchanged since M1 (STATUS, "Test-set evaluation log").
- The validation stage reads 2019–2023 only, with a year filter.
- The new CI workflows get the raw data as the local download stage does: DfT's complete files
  are streamed, and only the unsealed years are written.
- The shards are then checked against the committed manifest, which rejects any file it does
  not list. No 2024 row reaches a runner's disk, the Actions cache or a release asset.

## 1. Deliverables against the specification (§9, M2)

| Spec deliverable | Status | Where |
|---|---|---|
| Evaluation framework: metrics | Done | #75: `goldenhour.evaluation.metrics`, each metric of protocol §6 unit-tested against hand-worked values |
| Evaluation framework: bootstrap | Done | #75, #79: percentile and paired bootstrap (§7). Every model and metric uses the same 2,000 resamples. |
| Evaluation framework: calibration | Done | #76: isotonic or Platt, chosen by cross-fitted log loss on 2023 (§5, ADR-0013) |
| Evaluation framework: plots | Done | #82: stage `plot_baselines`, the protocol's four figures |
| Three baselines on validation | Done | #78: prior rate, rule heuristic and logistic regression (ADR-0012). #81: stage `validate_baselines`, metrics, the results table and the frozen baselines. |
| Metrics-diff bot | Done | #86: `ml-pipeline.yml` and `goldenhour.reproduction` (ADR-0015), see §3 |
| Prerequisites | Done | #73: the feature table and the gate. #74: the reporting regime and harmonised police forces (ADR-0011). |
| Release artifacts (issue #14) | Done; first real run at v0.2.0 | #90: `release-assets.yml` (ADR-0016). The dry run on main passed and its artifact checks out (§3). |
| EDA wording (issue #80) | Done | #88: no 2024 collision, vehicle or casualty record was ever stored, rather than "never downloaded" |
| Release v0.2.0 | Waiting for you | Needs your authorisation (§4) |

## 2. Results on the validation year (2023)

82,468 collisions, of which 22,964 KSI (27.8%). Each estimate comes with its 95% percentile bootstrap interval (2,000 resamples of the year's collisions, seed 0), except in the table before calibration, which has point estimates only, and in the score distribution, which counts collisions. ADR-0014 says which predictions each metric uses.

The intervals resample collisions only. They hold the fitted models and the calibrators fixed, and ignore clustering by police force and over time, so they are likely too narrow (protocol §7).

PR-AUC is the expected average precision under random tie-breaking (ADR-0014). For a score with many ties, such as the heuristic's four values, it differs from scikit-learn's `average_precision_score`, which takes each tied group's precision at its end. The prior rate ties every collision, so its ROC-AUC and its recall at each budget are the no-skill values in every resample: hence their zero-width intervals.

### Ranking (each model's uncalibrated score)

| Model | PR-AUC | ROC-AUC |
|---|---|---|
| Prior rate | 0.279 (0.276 to 0.282) | 0.500 (0.500 to 0.500) |
| Rule heuristic | 0.362 (0.357 to 0.368) | 0.600 (0.596 to 0.604) |
| Logistic regression | 0.441 (0.435 to 0.447) | 0.670 (0.666 to 0.674) |

### Alerts at matched budgets (each model flags its top share of the year)

| Model | Recall at 10% | Recall at 20% | Recall at 30% | Precision at 10% | Precision at 20% | Precision at 30% |
|---|---|---|---|---|---|---|
| Prior rate | 0.100 (0.100 to 0.100) | 0.200 (0.200 to 0.200) | 0.300 (0.300 to 0.300) | 0.278 (0.276 to 0.281) | 0.278 (0.276 to 0.281) | 0.278 (0.276 to 0.281) |
| Rule heuristic | 0.153 (0.149 to 0.156) | 0.271 (0.268 to 0.274) | 0.389 (0.386 to 0.393) | 0.425 (0.415 to 0.435) | 0.377 (0.371 to 0.383) | 0.361 (0.356 to 0.366) |
| Logistic regression | 0.193 (0.189 to 0.196) | 0.340 (0.335 to 0.344) | 0.464 (0.458 to 0.469) | 0.537 (0.526 to 0.548) | 0.473 (0.465 to 0.480) | 0.431 (0.424 to 0.437) |

### Probability and calibration (cross-fitted calibrated predictions)

| Model | Brier score | Log loss | Calibration intercept | Calibration slope | ECE |
|---|---|---|---|---|---|
| Prior rate | 0.201 (0.200 to 0.202) | 0.591 (0.589 to 0.594) | 0.000 (-0.014 to 0.015) | undefined (constant model) | undefined (constant model) |
| Rule heuristic | n/a (not a probability) | n/a (not a probability) | n/a (not a probability) | n/a (not a probability) | n/a (not a probability) |
| Logistic regression | 0.186 (0.184 to 0.187) | 0.554 (0.551 to 0.557) | 0.000 (-0.016 to 0.015) | 1.000 (0.974 to 1.024) | 0.004 (0.003 to 0.007) |

Calibration method: Prior rate, constant (the year's KSI rate); Logistic regression, Platt scaling. Platt scaling fits an intercept and a slope on logit(p), so a Platt-calibrated model's cross-fitted intercept and slope are close to 0 and 1 by construction, and the prior's cross-fitted predictions are leave-fold-out KSI rates, so its intercept is close to 0 by construction too; the rows before calibration show how far the training years' fit was off. ECE is a mean of absolute gaps, so sampling noise only adds to it: the estimate and its interval are biased upward, and the interval can exclude 0 even for a perfectly calibrated model.

### Before calibration (diagnostic, the training years' fit applied unchanged)

| Model | Brier score | Log loss | Calibration intercept | Calibration slope | ECE |
|---|---|---|---|---|---|
| Prior rate | 0.202 | 0.595 | 0.188 | undefined (constant model) | undefined (constant model) |
| Rule heuristic | n/a (not a probability) | n/a (not a probability) | n/a (not a probability) | n/a (not a probability) | n/a (not a probability) |
| Logistic regression | 0.186 | 0.556 | 0.145 | 0.885 | 0.026 |

### Rule heuristic: score distribution

| Score | Collisions | Share | KSI | KSI rate |
|---|---|---|---|---|
| 0 | 39,679 | 48.1% | 8,077 | 20.4% |
| 1 | 36,393 | 44.1% | 11,994 | 33.0% |
| 2 | 5,999 | 7.3% | 2,647 | 44.1% |
| 3 | 397 | 0.5% | 246 | 62.0% |

### Descriptive comparison (paired bootstrap; not the protocol's primary comparison)

| Difference | Metric | Estimate |
|---|---|---|
| Logistic regression minus heuristic | Recall at 20% | 0.069 (0.064 to 0.073) |
| Logistic regression minus heuristic | PR-AUC | 0.079 (0.074 to 0.083) |

The logistic regression's solver converged in 71 iterations (limit 1000).

### How to read the results

- **Ranking:** on every ranking metric, the logistic regression ranks above the rule heuristic,
  and the heuristic above the prior rate. The prior's ranking is pure chance: it gives every
  collision the same score. That is why its ROC-AUC and recalls are the no-skill values, with
  zero-width intervals.
- **Comparisons:** the logistic regression minus the heuristic is descriptive. The protocol's
  single primary comparison is M3's calibrated LightGBM against the heuristic, in recall at the
  20% budget, on the test year (2024).
- **PR-AUC and ties:** PR-AUC is the expected average precision when tied scores are ordered at
  random (ADR-0014; the note above). It matters for tied scores: much for the heuristic, whose
  four values tie almost every collision, and slightly for the prior. scikit-learn's convention
  would give the heuristic a lower PR-AUC and the logistic regression a wider lead.
  ADR-0014's History records that the first full run on 2023, whose numbers the author saw but
  did not publish, used scikit-learn's convention. The
  definition was changed after that run, in review, before any 2023 metric was reported. The
  change favours the baseline, and it does not touch the primary comparison: recall at a
  budget, whose tie rule protocol §6 fixed in advance.
- **What the lead measures:** recorded KSI reflects police reporting practice as well as injury
  severity (protocol §3, your condition). The logistic regression sees `police_force` and
  `reporting_regime`, so part of its lead over the heuristic may come from how forces record
  severity, not from better identification of actual injury severity.
- **Calibration:** both probabilistic baselines are calibrated on 2023 and evaluated by
  cross-fitting (ADR-0013). For the logistic regression, Platt scaling was chosen. The note
  under the table explains why the cross-fitted intercept and slope are close to 0 and 1 by
  construction. The "Before calibration" table shows how far the training years' fit was off
  (§5).
- **Intervals:** they resample collisions only, so they are likely too narrow (protocol §7, and
  the note in the generated table).

### The four figures (`reports/figures/`, stage `plot_baselines`)

1. Expected precision against recall, ties in random order:

   ![Precision against recall](../../reports/figures/baselines_1_precision_recall.png)
2. The logistic regression's calibration curve, before calibration and after it (cross-fitted):

   ![Calibration](../../reports/figures/baselines_2_calibration.png)
3. Recall at each alert budget, with the protocol's three budgets and their intervals:

   ![Recall at budget](../../reports/figures/baselines_3_recall_at_budget.png)
4. Net benefit against the threshold probability:

   ![Decision curve](../../reports/figures/baselines_4_decision_curve.png)

### The generated artifacts

| Artifact | Stage | Where |
|---|---|---|
| Metrics with their intervals | `validate_baselines` | `reports/metrics/baselines.json` (git, DVC metrics) |
| Curves behind the figures | `validate_baselines` | `reports/metrics/baselines_curves.json` (git) |
| The results table quoted above | `validate_baselines` | `reports/tables/baselines_validation.md` (git) |
| Every 2023 prediction of the three baselines | `validate_baselines` | `data/predictions/baselines_validation.parquet` (DVC; a release asset from v0.2.0) |
| The frozen baselines | `validate_baselines` | `models/baselines.pkl` (DVC; a release asset from v0.2.0) |
| The four figures | `plot_baselines` | `reports/figures/baselines_*.png` (git) |

## 3. Reproducibility and CI evidence

**The metrics-diff bot (#86, ADR-0015).** Every pull request that touches the pipeline runs
`ml-pipeline.yml`: `ml/`, `params.yaml`, `dvc.yaml`, `dvc.lock`, the manifest, `reports/` and
the lock files all count. The workflow works in four steps:

1. It restores the raw shards from the Actions cache, or downloads them on a miss, and checks
   them against the committed manifest.
2. It reruns `dvc repro` on GitHub's Linux runner.
3. It comments the committed metrics of the base against the head.
4. `goldenhour.reproduction` judges whether the rerun reproduced the committed outputs. The job
   fails if it did not.

**What "reproduced" means.** The committed outputs are made on Windows, and identical bytes are
the wrong test across platforms. Run
[48402649361](https://github.com/ibrahimayadi/goldenhour/actions/runs/48402649361), an early run
on #86, failed the first draft's byte-for-byte check. Its uploaded outputs, compared afterwards
with the committed files, show:

| Output | Linux rerun against the committed (Windows) file |
|---|---|
| results table, `eda.json`, `contracts.json`, `features.json` | identical bytes |
| `baselines.json`, `baselines_curves.json` | 36 floats differ, by at most 1.9e-13; every integer equal, the solver's 71 iterations included |
| nine figures | identical pixels; only the PNG compression differs |
| EDA notebook | identical cells and outputs; images as above; kernel Python 3.12.3 against 3.12.7 |

So two floats count as equal when `math.isclose` accepts them with a relative and an absolute
tolerance of 1e-9: over three orders of magnitude above that noise, and six below the tables'
third decimal. Integers, text, tables and pixels must be identical. The gap varies between
runs: 1.9e-13 in #86's final run, 2.9e-13 in #88's. ADR-0015 forbids widening the tolerance to
absorb a larger difference.

**Every stage after `download` reran on CI in each run so far.** The runner's DVC cache is
empty, so every stage with a DVC-cached output reruns. The other two reran for a reason nothing
guarantees (§4, item 5):
- the EDA stage, because the processed Parquet file differs in bytes between Linux and Windows
  (the feature table does not: the dry run's copy has the committed md5);
- the figure stage, because the validation stage's predictions and metrics differ in their last
  bits.

If those bytes ever matched, DVC would skip those stages on CI.

**CI evidence.**
- **All checks green:** every M2 pull request (#73–#79, #81, #82, #86, #88, #90) merged with
  all its checks green. The required "CI OK" covers lint, types, tests with coverage,
  pre-commit, the policy tests and the Docker build. CodeQL, Gitleaks and pip-audit ran too.
  The only checks skipped were the coverage badge, which runs on main only, and path-filtered
  jobs whose paths a pull request did not touch.
- **The pipeline's runs** (`ml-pipeline.yml`, GitHub's `ubuntu-24.04` runner): every run so
  far. Every stage after `download` reran in each completed run.

  | Run | Commit | Raw data | Result |
  |---|---|---|---|
  | [48398837489](https://github.com/ibrahimayadi/goldenhour/actions/runs/48398837489) | #86, first draft | downloaded, saved as #86's cache | failed the byte-for-byte check |
  | [48402649361](https://github.com/ibrahimayadi/goldenhour/actions/runs/48402649361) | #86, second draft | cache of #86 | failed the byte-for-byte check: the measurements above, the evidence for ADR-0015 |
  | [48404360024](https://github.com/ibrahimayadi/goldenhour/actions/runs/48404360024), [48564547020](https://github.com/ibrahimayadi/goldenhour/actions/runs/48564547020), [48567442027](https://github.com/ibrahimayadi/goldenhour/actions/runs/48567442027) | #86 | cache of #86 | reproduced |
  | [48568840427](https://github.com/ibrahimayadi/goldenhour/actions/runs/48568840427) | main at `2c72274` (#86 merged) | downloaded, saved as main's cache | reproduced |
  | [48569435019](https://github.com/ibrahimayadi/goldenhour/actions/runs/48569435019) | #88 | downloaded (main's cache was not saved yet) | reproduced; largest float gap 2.9e-13; no metric differs from the base |
  | [48572440577](https://github.com/ibrahimayadi/goldenhour/actions/runs/48572440577) | main at `1163105` (#88 merged) | main's cache | reproduced |
  | [48574369610](https://github.com/ibrahimayadi/goldenhour/actions/runs/48574369610) | #90, through the shared composite action | main's cache | reproduced; largest float gap 1.9e-13; no metric differs from the base |
  | [48580032927](https://github.com/ibrahimayadi/goldenhour/actions/runs/48580032927) | #90, a later commit | main's cache | cancelled by the next push, during `validate_baselines` |
  | [48581338804](https://github.com/ibrahimayadi/goldenhour/actions/runs/48581338804) | #90, final commit | main's cache | reproduced; largest float gap 1.9e-13; no metric differs from the base |
  | [48583465908](https://github.com/ibrahimayadi/goldenhour/actions/runs/48583465908) | main at `a6ef252` (#90 merged) | main's cache | reproduced |
  | [48569499200](https://github.com/ibrahimayadi/goldenhour/actions/runs/48569499200) | a Dependabot update of the Python dev tools (not merged) | downloaded | reproduced |

  Two more runs, on release-please's pull request (48568912236, 48572509378), are waiting for
  a maintainer's approval and never ran (item G).

**The release-assets dry run (#90, ADR-0016).** Run
[48583494665](https://github.com/ibrahimayadi/goldenhour/actions/runs/48583494665) was
dispatched on main at `a6ef252` (#90 merged). It was dispatched by hand, on the branch rather
than a tag, with the dry-run flag:
`gh workflow run release-assets.yml --ref main -f tag=main -f dry-run=true`. A release
dispatches the same workflow from `release.yml`, with `--ref <tag> -f tag=<tag>`.
- **The build job passed in 8 min 52 s.** It restored the raw data from main's cache, checked it
  against the manifest, and reran every stage after `download`. Its reproduction check reported
  "Reproduced" (largest float gap 2.9e-13; every figure the same pixels).
- **The upload job was skipped,** as a dry run requires, so nothing was attached anywhere.
- **The artifact** (14 files; the workflow artifact `release-assets`, kept until 2026-12-17)
  was downloaded and checked against `a6ef252` by two scripts kept outside the repository; the
  scripts and their full output are posted on this report's pull request,
  [#92](https://github.com/ibrahimayadi/goldenhour/pull/92). Every check passed:
  1. `SHA256SUMS` lists the 13 other files, and every hash matches.
  2. `SOURCE_COMMIT` is `a6ef252c3de328c67ab4a3102fe26922ff32e4e9`.
  3. Each of the artifact's 11 DVC outputs, the model, the three Parquet files and the reports
     included, has the md5 that the build's own `dvc.lock` records for it.
  4. The build's `dvc.lock` against the committed one: every stage has the same command,
     parameters and code hashes. The hashes that differ are the processed Parquet file, the
     validation stage's outputs (model, predictions, metrics) and the files computed from them,
     as ADR-0015 describes. The feature table's md5 is the committed one.
  5. The artifact's seven report files, the data manifest included, reproduce the committed ones
     under ADR-0015's rules: the results table byte for byte, the data-quality reports,
     `eda.json` and the manifest exactly, the two metrics files within 2.9e-13.
  6. The 32 numeric point estimates under each model's `metrics` in the artifact's
     `baselines.json` were recomputed from the artifact's predictions file with the
     repository's own metric code: ranking metrics from each model's score, probability metrics
     from its calibrated predictions (ADR-0014). The largest gap was 3.8e-17. The intervals,
     the "before calibration" diagnostics and the comparisons were not recomputed.
  7. Years: the predictions file holds 82,468 collisions, all of 2023. The feature and
     processed tables hold 2019–2023 and 2025 only. No Parquet asset holds a 2024 row.
- **Not tested by the dry run:** the upload job, and `release.yml`'s job that dispatches the
  workflow (its condition, its token and a tag ref). Both first run at v0.2.0, and STATUS's
  release checklist then checks the attached assets.

## 4. Decisions for you

1. **The M2 STOP:** your "go" for M3 (tuning, calibration, 5 seeds and the spec's §4 analyses, all
   on validation).
2. **ADRs proposed in M2, for review** (STATUS, "Next", items 5–7 at the STOP). **Decided by you
   on 2026-12-10: all accepted as recommended.** ADR-0011's questions: (a) the collisions that
   forces record under a system DfT lists as "Other" are a descriptive subgroup of the test and
   drift years; (b) accepted, with the RQ4 write-up saying so. Issue #93 records the decisions;
   issue #94 (M3) adds ADR-0011's two unrecorded checks to the data-quality report.
   - ADR-0011, the feature table, with questions (a) and (b) from #74's review;
   - ADR-0012, the baselines;
   - ADR-0013, calibration;
   - ADR-0014, reporting on 2023;
   - ADR-0015, what a rerun on CI must reproduce, and where CI gets the raw data;
   - the note on calibrators in ADR-0007.
3. **ADR-0016, release assets.** It departed from an accepted ADR and from the spec's wording.
   **Decided by you on 2026-12-10: option (a), accepted.** ADR-0016 is accepted, spec §7's
   workflow table is amended, and ADR-0003's consequence is marked superseded on this point. The
   text below is how the decision was put to you.
   - **The texts it departs from.** ADR-0003 (accepted), Consequences: "Release artifacts (#14)
     must therefore be built in `release.yml` itself, keyed on the `release_created` output, not
     in a separate workflow." Spec §7, the workflow table: `release.yml`, on a push to main,
     "release-please; on release, build and attach model + metrics artifacts".
   - **What #90 does instead.** `release.yml` builds nothing. When release-please reports
     `release_created` for a tag other than v0.1.0, a new job with only `actions: write` runs
     `gh workflow run release-assets.yml --ref <tag> -f tag=<tag>`. That workflow builds the tag
     with a read-only token, stops unless the build reproduced the committed outputs
     (ADR-0015), and hands the assets to a second job, the only one with `contents: write`, which
     runs no repository code, checks the checksums and the tag's commit, and attaches them.
   - **Why ADR-0003 said otherwise, and why that reason does not rule this out.** ADR-0003's
     reason is that a release made with `GITHUB_TOKEN` triggers no other workflow. That is true
     of the `release` event, but `workflow_dispatch` is GitHub's documented exception, and
     ADR-0003 already relies on it to run CI on the release pull request.
   - **What the dispatch buys.** The build path a release takes can be run before any release
     exists: the dry run in §3 ran the same workflow under the same trigger, by hand and on a
     branch. `release.yml`'s dispatching job and the upload job still first run at v0.2.0. A
     failed build can be re-dispatched by hand without a new release. The build, up to an hour,
     stays out of `release.yml`'s run and its concurrency group.
   - **What it costs.** A failed asset build shows in its own run, not in `release.yml`'s: STATUS
     now has a release checklist that checks it after each release. There is one more workflow to
     keep in step, and the spec's wording no longer matches the repository.
   - **The alternatives.**
     - (1) Build in `release.yml` itself, as the spec reads. Its jobs can run only when
       release-please creates a release, so v0.2.0 would be their first test. Most of the build
       is the composite action that `ml-pipeline.yml` already runs on every pipeline pull
       request, so the untested part would be the release-only steps.
     - (2) A reusable workflow called from `release.yml`: closer to the spec's wording, and a
       failure would show in `release.yml`'s own run. Its `workflow_call` path and inherited
       permissions would first run at v0.2.0, but the same file could also accept
       `workflow_dispatch` for dry runs. Its jobs could keep the read-only build and the
       separate upload job.
   - **Your options.**
     - (a) Accept ADR-0016. I then amend spec §7's row to say `release.yml` dispatches
       `release-assets.yml`, which builds and attaches, and mark ADR-0003's consequence
       superseded.
     - (b) Reject it. Before v0.2.0 I move the build into `release.yml`, as alternative 1 or 2,
       keeping the reproduction check, the split permissions and the checksums.

     I lean to (a), because it is built, tested and dry-run. Alternative 2 is the closest
     rival: it keeps ADR-0003 and the spec as written and shows a failure in `release.yml`'s run,
     at the cost of reworking #90 and dry-running it again.
4. **Protocol 1.3?** **Decided by you on 2026-12-10: yes** (protocol 1.3, #93: the PR-AUC
   tie note in §6, and the "Other"-system limitation and subgroup in §3, §8 and §10).
   Protocol §6 stated the tie rule only for the budget metrics. Should a note
   point PR-AUC's ties to ADR-0014, or is the ADR enough? You should know how that rule came
   about. ADR-0014's History records that the first full run on 2023 used scikit-learn's
   convention. The author saw its numbers, and the convention was changed after that run, in
   review, before any 2023 metric was reported. The change raises the heuristic's PR-AUC and
   narrows the logistic regression's lead. It does not touch the primary comparison, recall at
   20%, whose tie rule the protocol fixed in advance.
5. **`uv.lock` as a dependency** of the EDA and figure stages (STATUS item 8 at the STOP).
   **Decided by you on 2026-12-10: make it a dependency of both stages, so that a package update
   makes stale outputs out of date locally and on CI; a forced rerun on CI only was not
   accepted** (#97, PR #101). §3 changes the evidence:
   - On CI, every stage with a DVC-cached output reruns on every pipeline run. A package update
     in `uv.lock` triggers the workflow, so a changed number would fail the reproduction check.
   - The EDA and figure stages have rerun so far only because their inputs differ in bytes
     between platforms (§3): nothing guarantees it.
   - Locally, DVC still reports a stage up to date after a package update.

   Options: make `uv.lock` a dependency of those two stages (every package update reruns them,
   locally too), or force them to rerun on CI. I would choose the second, in the workflow only:
   `dvc repro --force --single-item eda plot_baselines` after the normal `dvc repro`. Without
   `--single-item`, `--force` also forces every upstream stage, the 4.3 GB download included
   (checked with `dvc repro --dry`).
6. **Make "Reproduce the pipeline" a required check?** That is a ruleset change, which is yours
   to make. Until then, a red run does not block a merge. **Decided by you on 2026-12-10: yes, once
   verified.** The workflow is to run on every pull request and skip only its job when no
   pipeline file changed: a workflow skipped by a path filter would leave a required check
   pending (#98, PR #102).
7. **Releases:** **Decided by you on 2026-12-10: option (b), release v0.2.0 with its assets;
   v0.1.0 is never cut, which supersedes item G** (#100, PR #105). Before the release, the
   artifact check becomes a tested tool (#99, PR #104). How the question was put:
   - v0.1.0 (#66): each step still needs your authorisation.
   - If v0.1.0 is released after #90's merge, its tag contains the asset workflow, which
     `release.yml` deliberately skips for v0.1.0 (your item G).
   - Then v0.2.0. release-please creating it dispatches `release-assets.yml`, whose upload path
     has not run yet, because no release exists.
   - Before v0.2.0: should the dry run's artifact check (§3) become a committed tool that the
     release checklist runs on the attached assets? The checklist's `sha256sum --check` detects
     only corruption in transit (ADR-0016).
8. **Still open from M1:** decided by you on 2026-12-10, except detail 3, accepted on 2026-12-12.
   - B, the ADR-0008 counts: **final**, with the rule unchanged (#96);
   - the nine protocol 1.2 details: **all confirmed**, 1, 2 and 4–9 on 2026-12-10 and detail 3,
     after a revised explanation, on 2026-12-12 (#96);
   - H, the DagsHub credentials (#67): **DagsHub accepted as the backup**. Public visibility
     is preferred, provided the data licence and its attribution requirement permit it. The
     token is never in git, project files or chat. It does not block M3.
9. **Dependabot alert #1 (#68), reassessed on 2026-12-10.** No fix exists:
   - `diskcache` 5.6.3 (2023-08-31) is still the latest release;
   - the advisory lists no patched version and is unchanged since 2026-02-12;
   - `dvc-data` still pulls the package in.

   Your decision (item I) keeps the alert open. #68 has moved to M3, with this reassessment
   recorded on it.

## 5. Limitations

- **The KSI rate drifts upward, and the 2023 calibration assumes it stops.**
  - Recorded KSI in the population rose every year, from 22.4% in 2019 to 27.8% in 2023
    (`reports/metrics/eda.json`, `population_rates_per_year`).
  - By DfT's force-and-date lookup, the injury-based regime's share of the population rose from
    62.0% to 72.2%. Recorded KSI also rose within each regime: from 23.0% to 29.2% under
    injury-based reporting, and from 21.3% to 24.3% under severity-based reporting
    (`rates_by_regime`; protocol §4 lists the mechanisms).
  - The training years' fit therefore under-predicts 2023. The "Before calibration" table gives
    calibration intercepts of 0.188 for the prior and 0.145 for the logistic regression. They
    are on the log-odds scale, where a positive intercept means the predictions are too low.
    The prior's 0.188 is the log-odds gap between the pooled 2019–2022 rate, 24.2%, and 27.8%.
    The logistic regression keeps 0.145 although it has the `reporting_regime` feature. That is
    consistent with the rise within each regime, though shifts in other features may also
    contribute. Its slope before calibration, 0.885, says its predictions were also somewhat
    too extreme for 2023.
  - Recalibrating on 2023 corrects 2023 only. The cross-fitted 2023 metrics, the decision curve
    included, describe a model recalibrated on the year it is scored on. A deployed model would
    carry the previous year's calibration.
  - If the rate keeps rising, the calibrator fitted on 2023 would under-predict 2024 and 2025.
    The protocol reports calibration in the large on the test year and forbids recalibrating on
    it (protocol §4). The ranking metrics and the matched budgets do not depend on calibration.
  - The label stays KSI as recorded (ADR-0006). Protocol §3 examines the reporting regime's
    part: S1 reports the metrics per regime, S2–S4 are the sensitivity analyses, and the key
    secondary analysis repeats the primary comparison in injury-based periods only.
- **Interval width:** the bootstrap holds the fitted models and calibrators fixed, and ignores
  clustering by police force and over time.
- **CI data:** CI depends on DfT's files whenever the Actions cache is cold. The cache expires
  after 7 days without use. If DfT revises its files in that gap, the download stops on the
  pinned hashes, and the workflows fail until you review the new release. A DVC remote (H)
  would remove this.
- **Python patch version:** CI runs 3.12.3 and the committed outputs were made with 3.12.7.
  Only the notebook's kernel version shows it so far. Issue #87 (M3) pins one patch release
  everywhere.
- **Release assets:** their first real run is the v0.2.0 release. The dry run (§3) checked the
  build path and its artifact only; the upload job has not run. The binary assets are vouched
  for indirectly, through the reports computed from them (ADR-0016).
