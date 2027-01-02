# Project status

_Last updated: 2027-01-02 (#17 complete (#137 to #140; ADR-0023); #18 complete (#149 to #153;
ADR-0024); #61 complete (#155 to #157; ADR-0025); #19 complete (#158 and #159; ADR-0026); #20 complete
(#160 and #179; ADR-0027); #21 complete (ADR-0028): the test run's command merged (#161 to #163, #165), its
features and scoring rehearsed twice on 2023, the second time with the calibrated risks' cut-offs: nothing
that was compared differs from the pipeline; STOP 1 approved on 2026-12-29, and the first test run stopped
the same day at a data contract, before any model saw 2024 (ADR-0031); the single evaluation on 2024
finished on 2026-12-30, in a second approved run: the model beats the rule heuristic by the protocol's rule
(README and the test-set log); STOP 2 approved the same day, so these are M3's final results; everything M3
had to deliver is merged except its release, which is paused, and it was closed the same day on the
owner's decision ([evidence](milestones/M3-closing.md));
CI stops at once on a stale lock and skips a proven repeat on `main` (#172, #173; ADR-0029), first seen on
2026-12-29; the pipeline may download its raw data again, while DfT's two small tables stay frozen
(ADR-0030, amended); two advisories accepted (#142), Pillow kept at 13.0.0 and its upgrade out of M3 (#154);
release preparation paused by the owner; M4's plan approved on 2026-12-31, its hosting tried, its first
step, the model's export, and its second, the API's base, merged on 2027-01-01 (#22 and #23; ADR-0032 and
ADR-0033); its third, the triage route, merged the same day (#23, #24; ADR-0034); its last, the private
preview, merged on 2027-01-02 (#25, with #201; ADR-0035); M4 closed the same day on the owner's decision
([evidence](milestones/M4-closing.md)); M5's plan approved the same day, and its first step, the website's
base, in review (#26; ADR-0036)))_

## Current milestone: M5 (Website)

The owner approved M5's plan on 2027-01-02, with its eight choices and ten conditions ("Decided for M5" below). Only step 1
may be built: each later step needs the owner's go.

M4 (API) was closed on 2027-01-02. It gave the frozen model an API, which runs online as a private preview only.
[`docs/milestones/M4-closing.md`](milestones/M4-closing.md) gives the evidence and what the owner decided.

M3 (Model & analysis) was closed on 2026-12-30.
The owner gave the M3 GO on 2026-12-12, with the five choices of the readiness assessment and
six boundaries ("Decided at the M3 GO" below). M3 delivers (spec §9) the tuning, the
calibration, five seeds and every analysis of spec §4 on the validation year, then stops before
the test set (STOP 1). The single test evaluation runs only with the owner's separate approval
at STOP 1, and its results are presented at STOP 2. Both STOPs are approval gates. The evaluation ran on
2026-12-30 ("Test-set evaluation log" below), and the owner approved STOP 2 the same day ("Decided at
STOP 2" below). The three pull requests left after it were merged the same day ("Next" below).
[`docs/milestones/M3-closing.md`](milestones/M3-closing.md) gives the evidence for every box of #21 and #68,
and what the owner decided. Both issues and the milestone are closed.

M2 is complete: [`docs/milestones/M2-report.md`](milestones/M2-report.md) gives the baselines'
results on the validation year (2023), the CI and reproducibility evidence and the owner's
decisions (§4). The owner gave the go for M2 on 2026-12-08; the M2 milestone was closed on
2026-12-12.

M1 is complete, and the owner decided items A–J on 2026-12-07. The items still open with the
owner are listed under "Next" below; [`docs/milestones/M1-report.md`](milestones/M1-report.md)
gives the evidence and the decision record (§4).

M0 is closed: [`docs/milestones/M0-report.md`](milestones/M0-report.md), with an addendum on the
owner's post-review decisions.

### Done

- M0 (Bootstrap): repository, CI, security workflows, board, labels, milestones and backlog
  (#1, #2, #39, #41–#44).
- Owner's post-M0 repository decisions (#45, [ADR-0004](adr/0004-repository-settings-after-m0-review.md)):
  - up-to-date branches required;
  - SHA pinning enforced for all actions;
  - "Allow auto-merge" kept on;
  - public board with built-in automation;
  - topics;
  - M0 milestone closed;
  - coverage badge computed by CI;
  - uv pinned in CI.
- CI on `main` at `6f3113b`: the first run was cancelled by a timeout during GitHub's Actions
  outage; the re-run passed.
- M1, merged:
  - #47: decoding from DfT's data guide, with every known guide defect listed (ADR-0009);
  - #48: the call-time feature allowlist and its gate (ADR-0007);
  - #51: download with SHA-256 manifest and pinned upstream hashes; 2019–2023 and 2025 kept,
    2024 never stored (ADR-0005);
  - #52: data contracts, one row per collision, labels, the population (ADR-0008, amended by
    the owner on 2026-12-03) and exact reconciliation with DfT's RAS0101;
  - #55: the EDA, with each collision's reporting regime from DfT's published adoption dates
    (ADR-0010) checked month by month, and the `DATA_CARD.md` draft;
  - #54: `EVALUATION_PROTOCOL.md` and the label ADR-0006, before any model code;
  - #57: the first release is v0.1.0, not v1.0.0 (superseded: v0.1.0 is never cut, #100).
- After the owner's review: #63 reconciles ADR-0008's counts, with their denominator and the
  allowlist used in the build's report. It also made `dvc.lock` current: it had been stale since
  #54 changed `params.py` without a re-run. A policy test now checks the lock against
  `dvc.yaml`, `params.yaml` and every git-tracked file it records.
- #64 records the owner's M1 STOP decisions: ADR-0007, ADR-0009 and ADR-0010 accepted; protocol
  version 1.2 specifies S2 and S4, with the details the decisions did not fix pending the
  owner's confirmation; v0.1.0 without assets in the data card.
- #65 (item E): the `reference` stage checks RAS0101 in memory and stores only the unsealed
  years' rows (`data/reference/ras0101_unsealed.csv`); the build refuses any other year. 2025
  is kept, because the drift year's reconciliation is a data contract. The old `ras0101.ods`,
  which held 2024's national totals, is deleted with its copy in the local DVC cache: that one
  cache object, not `dvc gc`, which would also delete other cached versions. A third copy, in a
  scratch directory outside the repository, was deleted on 2026-12-08 with the owner's approval
  (CLAUDE.md rule 5). Sweeps of the C: and D: drives by size and MD5 then found no other copy;
  folders they could not read (such as `System Volume Information`) were not searched.
- #49: the feature table, one row per population collision with every allowed feature, each
  read only from its allowlisted sources (DVC stage `features`; ADR-0011), and
  `goldenhour.models.gate`, the only place a model is fitted or asked for predictions.
  Borderline features follow in M3 (#72).
- #53: `reporting_regime`, from DfT's adoption dates used as published (decision J), in the new
  allowlist group `reporting`, which RQ4 keeps when it drops `location`; and `police_force` with
  the former Scottish codes (91–98, 2019) mapped to Police Scotland. Its yearly injury-based
  counts equal the EDA's (ADR-0011, extended).
- #11, first part: `goldenhour.evaluation`, the protocol's §6 metrics (each unit-tested against
  hand-worked values) and §7's bootstrap and paired bootstrap. The figures and the DVC metrics
  output follow with the baselines (#12), which produce the first predictions.
- #12, calibration: `goldenhour.evaluation.calibration` chooses isotonic or Platt by
  cross-fitted log loss on 2023 (protocol §5), keeps the chosen method's out-of-fold
  predictions for reporting, and refits it on all of 2023. What the protocol leaves open is in
  ADR-0013. A calibrator takes only a `gate.Risk`, which only the gate makes, from a model
  whose columns it has checked (a note in ADR-0007).
- #12, baselines: `goldenhour.models.baselines`, the protocol's prior rate, rule heuristic and
  logistic regression, with what the protocol leaves open in ADR-0012. The gate now turns a
  solver's convergence warning into an error.
- #79 (#12, metric suite): `goldenhour.evaluation.suite` computes every §6 metric of one model
  with its §7 interval. Every model and metric uses the same 2,000 resamples, and the tasks run
  in parallel processes. ADR-0014 records the reporting
  choices the protocol leaves open. In review, PR-AUC became the expected average precision
  under random tie-breaking, the protocol's tie rule for the budget metrics. A first full run
  on 2023, made before that change with scikit-learn's convention, was not published.
- #12, the validation stage: DVC stage `validate_baselines` fits the prior and the logistic
  regression on 2019–2022, scores the heuristic, calibrates on 2023 and writes the metrics
  (`reports/metrics/baselines.json`, DVC metrics), the results table generated from them
  ([`reports/tables/baselines_validation.md`](../reports/tables/baselines_validation.md)), the
  curves for the figures, every 2023 prediction and the frozen baselines (DVC outputs). It
  reads 2019–2023 only, with a year filter. #80 makes every statement of the seal in the code,
  the notebook, `dvc.yaml` and ADR-0014 say what ADR-0005 guarantees: no 2024 collision,
  vehicle or casualty record was ever stored.
- #11, the figures: DVC stage `plot_baselines` draws the protocol's four figures from the
  validation stage's outputs, and refits nothing: precision against recall, with ties ordered
  by expected value as PR-AUC is (ADR-0014); the logistic regression's calibration curve,
  before and after calibration; recall at matched budgets, with the protocol's three budgets;
  and the decision curve (`reports/figures/baselines_*.png`). The budgets' intervals are
  narrower than the dots, so the legend states the widest, from the metrics file. The stage
  refuses inputs that disagree on the year or the number of collisions. #18 and #21 will
  reuse the module for LightGBM and the test year.
- #86 (#13), the metrics-diff bot: `ml-pipeline.yml` reruns `dvc repro` on every pull request
  that touches the pipeline, with the raw data restored from the Actions cache or downloaded,
  and checked against the committed manifest either way. It comments the committed metrics of
  the base against the head, and `goldenhour.reproduction` fails the job unless the rerun
  reproduced the committed outputs: floats within 1e-9, everything else exact, figures by
  pixels (ADR-0015). Its first run on another pull request, #88, reproduced every
  output; the largest float gap was 2.9e-13.
- #90 (#14), release assets: `release-assets.yml`, dispatched by `release.yml` for every release
  (v0.1.0 is never cut, #100), rebuilds the tag on GitHub's runner, stops unless it reproduced the
  committed outputs, and attaches the model, the processed, feature and prediction Parquet files,
  the metrics, the results table, the data-quality reports, the build's `dvc.lock`, `SOURCE_COMMIT`
  and `SHA256SUMS` (ADR-0016, accepted). The upload job holds the only write token and runs no
  repository code. A dry run on main at `a6ef252` (run
  [48583494665](https://github.com/ibrahimayadi/goldenhour/actions/runs/48583494665)) judged the
  build reproduced and skipped the upload. Its downloaded artifact passed every check: the
  checksums, `SOURCE_COMMIT`, each output against the build's `dvc.lock`, the reports against the
  committed ones, the metrics recomputed from the predictions, and no 2024 row (M2 report, §3). The
  upload job first runs at v0.2.0.
- Issue #87 (M3): CI, the image and the dev container each had their own Python patch release, and
  only the notebook's kernel version showed it. The owner chose 3.12.7 for all of them on
  2026-12-27; merged the same day in #169 (under "Next", 3).
- Issue #172 (M3), complete (#173): phase 1 of a CI audit, approved by the owner on 2026-12-28
  (ADR-0029, accepted). Phases 2 and 3 of the audit are not approved and not started.
  "Reproduce the pipeline" stops at once on a stale lock file. A push to `main` skips the rerun only
  if the commits and the checks prove that it would repeat its pull request's passed run. The whole
  pipeline also runs every Monday. No stage, tolerance, seed or resample count changes. STOP 1 needs a
  manual full run on the commit to be approved, named in its report.
  - Merged on 2026-12-28 as `0a8deb3` (#173), with the owner's approval; `main`'s tree is the head's.
    The full CI (run 52280986859), Security (run 52280986714) and the ML pipeline (run 52280986748;
    77 min) had passed at `706300b`. After the merge, all five workflows passed on `main`: CI (run
    52309448942), Security (run 52309448974), Scorecard (run 52309448946), Release (run 52309450256)
    and the ML pipeline (run 52309448972; the job took 85 min of 120).
  - Seen on GitHub: five Dependabot pull requests with a stale lock (#122, #143, #144, #171, #174)
    stopped 12 to 14 seconds after the job's start, before the raw data.
  - The first skip on `main` came with the merge of #179 (2026-12-29, run 52488081101). With the
    workflow's own token, the job read GitHub's records and decided in 19 seconds not to repeat run
    52426619000, whose pipeline job took 77 min. Checked by hand: the merged commit, `a5bd376`, and the
    commit that this run tested, `90f4351`, have the same tree (`ae2ff47`), and the tested commit's
    parents are `db5e0b6`, `main` before the merge, and `1edf37d`, the pull request's head. The raw data
    were looked up in GitHub's cache, not restored.
  - Not yet seen: the weekly run, first due on 2027-01-04 at 04:41 UTC.
- Issue #176 (M3), complete (#177): until STOP 2, no rerun of the pipeline downloads DfT's files, which
  hold 2024 beside the other years (ADR-0030, accepted; the owner's ruling is in the test-set log). The
  three stages that download are frozen, git holds the two small files that two of them wrote, and CI
  stops if it has no saved raw data. No result changes.
  - Merged on 2026-12-28 as `db5e0b6` (#177), with the owner's approval; `main`'s tree is the head's.
    CI (run 52369291353), Security (run 52369291330) and the ML pipeline (run 52369291337; the job took
    94 min of 120) had passed at `2c94dc9`. Every committed output was reproduced by ADR-0015's rules
    (the two searches were not rerun), and none of the three stages ran.
  - The pull request's first run failed at `85a8365`, on a mistake in a new test, before any data was
    restored. `2c94dc9` corrected the test.
  - The ML pipeline workflow was off from the day's ruling until the merge, except for the starts of
    those two runs. It has been on again since 2026-12-28, 21:38 UTC.
  - Not seen on GitHub: CI's stop without saved raw data, because the saved copy was there.
  - After the merge, all five workflows passed on `main`: CI (run 52391088863), Security (run
    52391088903), Scorecard (run 52391088828), Release (run 52391088779) and the ML pipeline (run
    52391088945; the job took 105 min of 120, a small margin). It took the raw data from GitHub's saved
    copy, checked it against the manifest and ran none of the three stages. Its log names no DfT
    address and holds no collision identifier.
  - The test-set log's correction was merged on 2026-12-29 as `4ce858a` (#178, documentation only), with
    the owner's approval. All five workflows passed on `main`.
- Merges authorised by the owner on 2026-12-08 (item G): #70 and #71 are merged (`2b650f2`,
  `593a2b7`). #69 (item B's reconciliation) was merged earlier, on 2026-12-07, on a
  narrower reading of item G's condition, that it covered the release only.
- #110 (#109), `orjson` replaced by `meteorjson` (ADR-0017, accepted): merged on 2026-12-12 as
  `59d7078`, with the owner's authorisation. The owner had made `pip-audit` a required check on
  2026-12-11. Both required checks passed at the head, `067cef7`, and `pip-audit` passed again
  on 2026-12-12 before the merge, as ADR-0017 asks of an audit from an earlier day. The lock
  has no `orjson`; it has `meteorjson` 3.13.0 and `meteorjson-orjson` 0.1.0. On `main` at
  `59d7078`, every workflow passed: CI (run 48965123675), Security with `pip-audit` (run
  48965123624), the ML pipeline's reproduction (run 48965123580), Release, Scorecard and the
  dependency graph's submission.
- After #110's merge, on the owner's decision of 2026-12-12 (#113):
  - ADR-0017 accepted;
  - issue #107 and PR #108 closed as superseded; #108's branch is kept;
  - #66's steps 1, 5 and 7 include `pip-audit`;
  - #83, #84, #101, #102, #104, #105 and #106 updated from `main`; of these, only #106 has merged
    (below). #83 and #84 carry our own commits, which Dependabot will not rebase and a recreate
    would drop, so `main` was merged into them by hand. #89 carried only a merge from `main`, so
    Dependabot was asked to recreate it; it did not act (no reaction, no update job), so, with the
    owner's go, `main` was merged into #89 by hand too. Its merged `uv.lock` passes
    `uv lock --check` and has no `orjson`. As before, Dependabot will not rebase #89 on its own,
    since it carries our commits. #101 also records the rerun of its two stages for the new
    `uv.lock`, by its own procedure: only `dvc.lock` changed, so every figure, `eda.json` and the
    notebook came out byte-identical. #106's STATUS conflicts with `main`, after #112 and again
    after #114, were resolved by keeping its own "Next" items and folding `main`'s into them.
- #106 (#96), the owner's decisions after the M2 STOP and protocol 1.4 (detail 3 accepted):
  merged on 2026-12-12 as `6b3809f`, with the owner's authorisation, at its reviewed head
  `5bb62d9`, where both required checks passed. The squash commit's message is the PR
  description, without the superseded individual commit messages. On `main` at `6b3809f`,
  every workflow that ran passed: CI (run 48976205292), Security with `pip-audit` (run
  48976205300), Release and Scorecard. The ML pipeline did not run: no file in its path filter
  changed.
- The seven pull requests the owner authorised on 2026-12-12, in the owner's order. Each was
  updated from `main`, reviewed afresh, and squash-merged at its verified head with both
  required checks green:

  | PR | What | Merged as | Closes |
  |---|---|---|---|
  | #83 | setup-uv 10.4.2 everywhere | `974b311` | |
  | #84 | uv 0.13.13 everywhere | `9cff9eb` | |
  | #89 | hypothesis, pandas-stubs, types-openpyxl and types-pyyaml | `738568d` | |
  | #101 | `uv.lock` a dependency of the EDA and figure stages | `a4ee729` | #97 |
  | #102 | "Reproduce the pipeline" on every pull request, failing safe | `c02b861` | #98 |
  | #104 | the release-asset verifier | `0caf46b` | #99 |
  | #105 | the first release is v0.2.0, with assets | `9520044` | #100 |

  - #101 reran its two stages after #89 changed `uv.lock`: only `dvc.lock` changed.
  - #102's review found that its test did not pin how the change detection feeds the job. It
    was fixed in the pull request with the owner's approval. The step-level gap, which predates
    #102, is #120.
  - #104's review hardened the verifier: a subdirectory, a link, or sealed years that are not a
    non-empty list of years now fail. It still passes the dry run's download.
  - On `main` at `9520044`, every workflow passed, both required checks included.
  - Left untouched, by the owner's decision: Dependabot #117, #118 and #119, and release PR #50.
- Issue #61 updated for protocol 1.4, with the owner's agreement: S4a's requirements, and the
  rename of `evidence_switch_months` to `flag_switch_months` in S4a's pull request (moved to issue
  #154 on 2026-12-24, and separated from it on 2026-12-28).
- #15 (LightGBM) is complete and closed (2026-12-18), in three pull requests, each authorised by
  the owner:

  | PR | What | Squash commit | ADR |
  |---|---|---|---|
  | #121 | the search on the inner split | `b1a5484` | ADR-0018 |
  | #125 | the refit and the class-weighting choice on 2023 | `3441c07` | ADR-0019 |
  | #126 | the model registry and local MLflow logging | `f8fbb8a` | ADR-0020 |

  - #126 merged at its head `e4106aa`, where both required checks passed; the squash commit's
    tree is the same. The reviewer's pass was on `05508c5`. Its findings were fixed in
    `9717b8e`, `a5eb93d` and `51508ca`, which no second pass reviewed.
  - On `main` at `f8fbb8a`, every workflow passed: CI (run 50347757878), Security with
    `pip-audit` (run 50347757904), Release, Scorecard, and the ML pipeline (run 50347757853).
    The pipeline reran every stage but two: `download`, whose raw files came from the Actions
    cache and matched `data/manifest.json`, and the search, which DVC skipped as option C
    provides (ADR-0015). It reproduced every committed output, by ADR-0015's rules.
- #16 (calibration, thresholds and five seeds) is complete and closed (2026-12-19), in three
  pull requests, each authorised by the owner (ADR-0021, accepted):

  | PR | What | Squash commit |
  |---|---|---|
  | #129 | LightGBM's five seeds, calibrated and thresholded on 2023 | `42cbc14` |
  | #132 | the baselines' thresholds, frozen from 2023 | `5627071` |
  | #133 | the frozen model, registered as `lightgbm_frozen` with status `frozen` | `d2c2cc8` |

  - #133 merged at its head `81511c8`, where every workflow passed, on 2026-12-19 (12:57
    CET); the squash commit's tree is the same. The reviewer's pass was on `72c7185`. Its
    fixes, in `744758d`, were checked by the same reviewer, whose one wording nit was fixed in
    `81511c8`.
  - On `main` at `d2c2cc8`, every workflow passed: CI (run 50484485196), Security with
    `pip-audit` (run 50484485305), Release (run 50484485262), Scorecard (run 50484485253), and
    the ML pipeline (run 50484485201; the job took 10 min 3 s), which reproduced every
    committed output, by ADR-0015's rules. It reran every stage but two: `download`, whose raw
    files came from the Actions cache, and the search, which DVC skipped as option C provides.
- #135 (issue #134) recorded #16's completion here: merged on 2026-12-20 as `0764e2e`, with the
  owner's authorisation, at its reviewed head `d6cdf47`, where every workflow passed.
- #72 (the borderline features) is complete and closed (2026-12-20). #136 merged as `c480e84`
  on 2026-12-20 (02:13 CET), by auto-merge on the owner's "Merge when green", at its head
  `af2288a`, where both required checks passed; the squash commit's tree is the same. ADR-0022
  is accepted.
  - The reviewer subagent's pass on `5bc724b` requested five fixes before the run, made in
    `7afb6a5`; the same reviewer's check of them found one more bug, fixed in `3fb2a94`. The
    stage's single run on the real data (2026-12-20, 01:46 CET, 133 s locally) is `da75b75`.
  - Auto-merge waits only for the required checks, and "Reproduce the pipeline" is not one, so
    #136 merged before its last rerun ended. That rerun (run 50563398835) then passed: it
    reproduced every committed output. The code was also that of `0b74418`, whose rerun had
    passed; the commits after it changed only this file.
  - On `main` at `c480e84`, every workflow passed: CI (run 50563662772), Security with
    `pip-audit` (run 50563662768), Release (run 50563662730), Scorecard (run 50563662708), and
    the ML pipeline (run 50563662679; the job took 12 min 34 s), which reproduced every
    committed output. It reran every stage but `download` and the search.

### Decided at the M1 STOP (2026-12-07)

The M1 report, §4, records each decision, its conditions and its state:
- ADR-0006, option (c), with the owner's conditions;
- A: ADR-0007 accepted; the regime feature goes into a separate `reporting` group (M2, #53);
- B: ADR-0008's rule confirmed and unchanged; counts reconciled in #63, **awaiting the owner's
  finalisation**;
- C: ADR-0009 accepted;
- D: ADR-0010 accepted, with the deviation from "no scraping" documented;
- E: RAS0101, only the unsealed years stored; done in #65, and every known copy of the old file
  is deleted;
- F1: both S4 analyses, specified in protocol 1.2; S4b only inside the authorised final test
  evaluation;
- F2: S2 validation only, with its 2024-information caveat;
- G: v0.1.0 without assets (data card); ADR-0003 amended after the release (#66). Superseded
  on 2026-12-10: v0.1.0 is never cut, and the first release is v0.2.0, with assets (#100);
- H: DagsHub, the preferred DVC backup; the remote is configured only after E is complete and
  the owner has supplied the credentials (#67);
- I: Dependabot alert #1 kept open, reassessed at every milestone STOP (#68);
- J: DfT's adoption dates used as published, no override from the record flag.

### Decided at the M2 STOP (2026-12-10)

The M2 report, §4, records each decision:
- ADR-0016 accepted, option (a): spec §7's workflow table amended, ADR-0003's consequence
  superseded on this point (#92);
- ADR-0011, ADR-0012, ADR-0013, ADR-0014 and ADR-0015 accepted, and the note on calibrators in
  ADR-0007 (#93);
- ADR-0011, question (a): the collisions recorded under a reporting system DfT lists as
  "Other" are a descriptive subgroup of the test and drift years, with the limitation stated
  (protocol 1.3, §3, §8, §10);
- ADR-0011, question (b): accepted; the RQ4 write-up says what the regime feature may absorb
  (recorded in ADR-0011);
- protocol 1.3: §6 points PR-AUC's ties to ADR-0014 and its history;
- ADR-0011's two checks that no artifact records go into the data-quality report in M3 (#94).

### Decided after the M2 STOP (2026-12-10 and 2026-12-12)

The M2 report, §4, records the first six; the last two are recorded here only:
- B: ADR-0008's counts are final, with the rule unchanged: 1,098 of 447,483 collisions in
  2019–2023 (0.25%), 369 of 78,512 in 2025 (0.47%) (#96);
- protocol 1.2's details 1, 2 and 4–9 confirmed as written; detail 3 accepted as written on
  2026-12-12, after a revised explanation: S4a uses the four flag-derived switch months (Sussex
  2019-06, Police Scotland 2019-07, Nottinghamshire 2022-01, Dyfed-Powys 2023-05), never
  described as verified adoption dates, fixed from 2019–2023 records only and stated with their
  limitations; the primary model keeps DfT's dates (protocol 1.4, #96);
- `uv.lock` is to become a dependency of the EDA and figure stages, so that DVC treats them as
  out of date after a package update, locally and on CI (#97, PR #101). A forced rerun on CI
  only was not accepted;
- "Reproduce the pipeline" is to become a required check, subject to verification: the
  workflow is to run on every pull request and skip only its job when no pipeline file changed
  (#98, PR #102);
- releases, option (b): the first release is v0.2.0, with its assets; v0.1.0 is never cut,
  which supersedes G (#100, PR #105). Before the release, the dry run's artifact check becomes
  a tested tool (#99, PR #104);
- H: DagsHub accepted as the backup; public visibility preferred, provided the data licence
  and its attribution requirement permit it; the token never in git, project files or chat; it
  does not block M3 (#67). Where the token is kept is still to be agreed with the owner;
- Dependabot #83, #84 and #89: merged on 2026-12-12 with the owner's authorisation (above);
- the scratch worktrees: nothing is deleted yet; the owner asked for an inventory first.

### Decided at the M3 GO (2026-12-12)

The five choices of the readiness assessment, and six boundaries:
- no CatBoost and no optional enrichment (ADR-0018);
- MLflow kept minimal: local runs only, never in git;
- the seven merges and the GO recorded in M3's first pull request (here);
- #17, #20 and #21 amended to match protocol 1.4. The four gaps were in these three issues:
  - #17 planned a 2025 drift check before the test run, which §4 forbids; it moves to #21;
  - the run without 2020 that §4 pre-specifies was in no issue; it is in #17;
  - #20's expected-risk model must exclude the `location` group (§9);
  - #21 cited protocol 1.2, and its checks before a frozen model is loaded were only in a
    comment;
- if CI's cross-platform reproduction or runtime check fails, work stops, and the evidence and
  options go to the owner. No workaround without the owner's approval;
- M3 stays within the specification and the agreed issues: no optional infrastructure, no
  unnecessary refactoring, no scope expansion;
- the validation year is protected. The protocol is followed as pre-specified, every experiment
  and deviation is documented, and no decision is tuned again and again to improve 2023 results;
- the 2024 test set stays completely sealed. Nothing downloads, reads, processes, scores or
  evaluates it before the owner's explicit approval at STOP 1, which is a separate decision
  from the GO;
- STOP 1 and STOP 2 are approval gates. Neither is passed without the owner's authorisation;
- release preparation is paused: #50 is not merged and no release is created. The Dependabot
  pull requests are left as they are, and no unrelated infrastructure work is done without
  authorisation.

### Decided for #72 and #17 (2026-12-20)

The owner approved the plan for #72 and #17 as recommended:
- E1: the borderline features get their own stage, module, table and report, so no frozen stage
  reruns (ADR-0022). Two of #72's acceptance criteria were reworded to match, in the issue;
- E2: one column per feature. Each set-valued feature holds the groups present in the
  collision's rows, joined by `+`; `carriageway_hazards` is the 2024-format code, checked
  against the historic fields (ADR-0022);
- E3: every #17 model uses the primary's frozen configuration (trial 59, 646 rounds,
  unweighted, the first seed), with no tuning and no early stopping;
- E4: per-year stability by expanding window (2019→2020, 2019–20→2021, 2019–21→2022); the 2023
  point is the primary;
- E5: the learning curve at 10, 25, 50, 75 and 100% of 2019–2022, nested subsamples stratified
  by year and label, the first seed, one fit per fraction;
- E6: the run without 2020 always reports both models, with the paired-bootstrap PR-AUC
  difference; "material" means its 95% interval excludes 0;
- E7: the borderline model gets its own 2023 calibrator (ADR-0013's rule) and 10/20/30%
  thresholds, is frozen, then registered `frozen` in a separate pull request.

Each variant reports PR-AUC, ROC-AUC and recall at 10, 20 and 30% on uncalibrated scores, with a
paired bootstrap against the primary on the same 2000 resamples. #17 comes in four pull
requests (ADR-0023 in the first): the shared fitting stage with the ablation of six groups and
the run without 2020; the learning curve and per-year stability; the frozen borderline model;
its registration. Each runs on the real data once, in its last commit, after its tests pass on
synthetic data. Limitations to state: fixed rounds; the year confounded with the training size.

### Decided for #18 (2026-12-23)

The owner approved the plan for #18 as recommended (ADR-0024):
- K1: fairlearn's `MetricFrame` for the subgroup estimates, the project's bootstrap for the
  intervals;
- K2: SHAP values from LightGBM's own `pred_contrib`, called through the gate, without the `shap`
  package. The gate test's list of approved calls gains that one call (ADR-0007, note of
  2026-12-23);
- K3: all of protocol §8's groups that exist in 2023, with "none of the three road-user groups".
  The reporting-regime groups are also #61's S1;
- K4: the age plot comes from the model with the borderline tier, labelled as such, since the
  primary model has no age feature;
- K5: a missed KSI collision is one ranked P3, outside the top 20% of risk; fatal collisions are
  also shown apart;
- K6: SHAP explains a random 20,000 of 2023's collisions, drawn with the first seed;
- K7: three local examples chosen by a rule, without collision indexes, dates or locations
  (amended the same day: no real collision is shown; see part 3 under "Next");
- K8: CI's "Reproduce the pipeline" job gets 90 minutes instead of 60.

K1 and K2 change inputs of 13 stages, listed in ADR-0024: the search, the later model stages, the
baselines and the EDA. They reran once (under "Next"). ADR-0021 allowed a rerun on 2023 only to
fix a bug, which the plan had not said. Asked about "the search and the 2023 stages" the same day,
the owner chose to allow a rerun forced by a change that is not meant to alter results, only if
every output comes out byte for byte identical; otherwise work stops (ADR-0021, "Protecting
2023").

### Decided for #61 (2026-12-24)

The owner approved the plan for #61 as recommended (ADR-0025):
- S2 (DfT-adjusted labels) goes ahead with 2024 sealed: it reads no 2024 row, but its labels carry
  some 2024 information, and every S2 result says so (F2, confirmed again);
- the rename of `evidence_switch_months` moves from S4a's pull request to issue #154, with the
  Pillow upgrade that is due about 2027-01-02, because `params.py` is now an input of 18 stages
  (changed on 2026-12-28, see "Decided on Pillow" below);
- S2's weighted training goes in its own module, with two more calls on the gate test's approved
  list;
- S3 gets its own 2023 calibrator and thresholds, frozen for the test run;
- the five metrics of #17 get intervals, the rest of protocol §6 point estimates;
- S4b's code is written in #21, with the test command, its only caller;
- S2's PR-AUC counts a collision's two rows as one unit, and the key secondary analysis recomputes
  the 20% budget and the bootstrap within injury-based collisions.

#61 comes in three pull requests: S3 and S4a; S2; the key secondary analysis with S1 beside it, and
the registration of the S3 and S4a models. S1 is #18's, reused.

### Decided for #19 (2026-12-24)

The owner approved the plan for #19 as recommended (ADR-0026):
- the fatal-only model gets its own search of 100 trials, with the primary's method;
- it is compared with the primary KSI model on fatal collisions, beside the baselines;
- "useful" is defined before any result on 2023: at the 20% budget, the paired 95% interval of its
  fatal recall minus the KSI model's is entirely above 0;
- it is not scored on 2024 or 2025, not saved and not registered;
- its decision curve covers risks from 0.3% to 3.5%, a deviation from §6 for this target only;
- the pipeline's CI limit goes from 90 to 120 minutes with the evaluation.

#19 comes in two pull requests: the search with ADR-0026; then the evaluation on 2023.

### Decided for #20 (2026-12-25)

The owner approved the plan for #20 as recommended (ADR-0027):
- the years mapped are 2019 to 2023, with each year's expected total matched to the recorded one;
- the expected risks come from the KSI model's configuration without the location, cross-fitted by
  local authority;
- hexagons of H3 resolution 6 (about 36 km²), and at least 30 collisions to show a place;
- the difference in KSI rate is shrunk, small places being pulled towards 0;
- "more severe than expected" means that the shrunk 95% interval is entirely above 0, and no place is
  ranked;
- two pull requests: the local authorities; then the hexagons and the regime map, with the H3 library
  and the Pillow upgrade (#154) together, so that both searches rerun once (changed on 2026-12-28: the
  upgrade is no longer part of it).

Two changes followed the reviewer's first reading, approved the same day and before any result: 2023
is cross-fitted too, and the trunk road flag is left out, because it gives the country away.

### Decided for #21 (2026-12-25)

The owner approved the plan for #21, the single test run, as recommended (ADR-0028). It covers building
and testing the command on synthetic data. It does not cover any merge, the rehearsal on 2023, STOP 1
or any access to 2024:
- the run is used up when scoring starts; before that, an interrupted run may continue;
- the owner starts it, at a terminal, by typing a sentence;
- it runs outside DVC and CI, which would repeat it;
- one rehearsal scores 2023 again before STOP 1 and compares the scores with the saved ones, when the
  owner says so;
- the predictions of 2024 stay private, and only their hash is published;
- S4b's intervals follow the rule of S3 and S4a;
- STOP 1 comes after #154 and part 2 of #20 (changed on 2026-12-28: after part 2 of #20 only);
- the key secondary analysis covers 2024 and 2025.

### Decided on Pillow (2026-12-28)

The owner asked for a technical justification of the upgrade to Pillow 13.1.0 (#154). None was found:
the one security fix that it was planned for concerns a function that the project never uses, and H3
does not depend on Pillow. The owner decided:
- Pillow stays at 13.0.0, and the upgrade leaves M3. It is no longer a prerequisite of part 2 of #20 or
  of STOP 1 (ADR-0027 and ADR-0028, amended);
- CVE-2026-137940 stays an accepted risk. SECURITY.md gives the reason and the conditions for coming
  back to it, and ADR-0017 records the exception, for Pillow only;
- the rename of `evidence_switch_months` is separated from #154. It is not necessary for M3 (ADR-0025,
  amended), and is open with the owner.

The same day, the owner separately approved installing H3 4.5.1 and completing part 2 of #20 with
Pillow 13.0.0. Both are done (#179).

The decision was recorded in #180, merged on 2026-12-29 as `e4ba3b8` with the owner's approval; `main`'s
tree is the approved one. All five workflows passed on `main`: CI (run 52493876726), Security (run
52493877117), Scorecard (run 52493876773), Release (run 52493876646) and the ML pipeline (run
52493876809), whose job was skipped because no pipeline file had changed.

### Decided at STOP 2 (2026-12-30)

The owner's answer to the [report](milestones/M3-stop2-report.md), which quotes it word for word:
- the results of 2024 are the final results of M3, "with all documented protocol deviations, limitations
  and unfavourable findings retained transparently";
- the model registry: adding the final test results is approved (ADR-0020);
- DfT's downloads: future pipeline downloads are allowed, "including releases containing 2024, provided the
  sealed-test protections and existing approval controls remain intact". The ruling of 2026-12-28 had not
  authorised them (ADR-0030);
- the pull request with the report is merged only with the owner's separate approval, and M4 does not start.

### Decided for M4 (2026-12-31)

The owner approved the plan with these eight choices:
1. The API has its own lock file, in `api/`. A test keeps its LightGBM and numpy equal to the pipeline's.
2. The API runs on Python 3.12 with its latest security patch, not on the pipeline's pinned 3.12.7.
3. The model's text file is committed, with an exception to the 500 KB limit on files for that file only. This
   makes the trained model public.
4. "Unknown" is accepted only where the training data had that code. The other fields are required, and codes
   that are not recognised are refused.
5. The caller gives the coordinates, the police force and the local authority. The API derives the severity
   reporting system from the force and the date.
6. A risk exactly on a cut-off gets the more urgent level.
7. Two Vercel projects. M4 connects only the API's, for previews only, and `main` is not deployed before M6. The
   contract tests run in CI, without a secret.
8. The map files are copied in M5 (#28), so one requirement moves out of #22.

And with these conditions:
- the model, its calibration, the thresholds and the feature encoding stay frozen: no retraining, and no change
  to `params.yaml`;
- the model is committed only once its contents are confirmed to hold no private or sensitive information, and
  the decision is documented;
- the model's expected checksum is protected and verified before loading, and is not presented as a complete
  security solution;
- the API's and the pipeline's dependencies stay compatible, and an automated test proves that the API's
  predictions match the frozen model's;
- no record or prediction of 2024 is read, downloaded, regenerated or analysed during M4;
- the project's normal Docker pipeline is not run;
- each major step needs evidence, a review and the owner's approval before its merge.

The same day, the owner decided that the project must cost nothing: only services that are free are used.

The steps, in order: the hosting trial (done), the export (#22), the API's base (#23), the triage endpoint and its
tests (#23, #24), then the preview deployment and the hosting's ADR (#25).

### Decided for M5 (2027-01-02)

The owner approved the plan with these eight choices:
1. A click on the map proposes a local authority and a police force, and the user can correct both. The authority comes from
   the boundaries of the Office for National Statistics, downloaded once by hand. The force comes from the training years.
2. The map's background is OpenFreeMap.
3. The website reaches the locked API through Vercel's Trusted Sources. No secret is stored, and the owner changes the
   settings.
4. The precision-recall curve is computed for 2023 only, by a new stage and one full pipeline run. 2024 gets none.
5. Lighthouse's check that search engines may visit is left out on previews, which Vercel hides from them. It runs in
   full on a build in CI.
6. The visitor statistics' code comes in M5, and is switched on in M6.
7. `ci.yml`, `security.yml`, `dependabot.yml` and a new `e2e.yml` may change, to cover the website only.
8. Nothing is public before M6, and the website's link on GitHub waits until then.

And with these conditions:
1. Step 1 only. No steps in parallel, and no next step without the owner's approval.
2. The source, licence, coordinate system and limits of the boundaries are documented, and the mapping to authorities and
   forces is tested with representative places. The website never guesses either one silently.
3. The records and predictions of 2024 stay sealed: only its published aggregate results are used. No new download, analysis, scoring
   or pipeline run on 2024.
4. The simulator says clearly that it is a research prototype, and implies no validation for real dispatch. It explains P1,
   P2 and P3, and the limits of the five factors.
5. Every number, chart and map value comes from an existing generated artifact or from an approved new pipeline output.
6. Copied artifacts keep their checksums and their origin. No raw record, private prediction, secret or needlessly large
   file is committed.
7. The website and the API stay private previews.
8. Free services only. Anything that costs money, or changes an account, needs the owner first.
9. Accessibility, small screens, security and automated tests are requirements, not finishing touches.
10. Technical decisions are explained in plain language.

The steps, in order: the base (#26), the website's data (parts of #28 and #29), the simulator (#27), the map (#28), the results
and the factors (#29), the method page (#30), then the tests on previews (#31) and a closing report.

### Next

M5, in the order of its plan:
1. #26, the website's base: in review (#206). It has the site's frame, its look, five pages that say they are not open yet,
   and the server code that calls the API (ADR-0036).
   - The Vercel project `goldenhour-web` exists since 2027-01-02, on the free plan (owner's go: "Create it"). The owner
     connected it to this repository, and added it to the API project's trusted sources.
     Vercel labels a project's first deployment "production". That one was cancelled before it was built, as planned, and the
     project has built previews of pull requests only since then.
   - Proven on the first preview (2027-01-02): the website gets its answers from the locked API, strangers are refused by both,
     and no token appears in a page, a script, an answer or a log (ADR-0036, "Confirmation").
   - `pnpm audit` runs on every pull request, but does not block a merge. Whether it should is the owner's decision, like every
     change of the repository's rules.

M3, in the order of the readiness assessment:
1. #15, LightGBM: complete ("Done" above). Its record follows; only its last item is open:
   - the search on the inner split (ADR-0018), in #121 (merged):
     - The search took about 59 minutes locally, against a 60-minute limit for CI's whole
       rerun. Work stopped (boundary 5), and on 2026-12-15 the owner approved raising the limit
       to 180 minutes to measure the job on CI.
     - That CI run measured nothing: DVC skipped the stage (run 49573077865). The stage's inputs
       reproduced byte for byte on Linux, and its one output is committed, so DVC treated it
       as up to date. The check passed in 5 min 32 s without rerunning the search.
     - Fixes from the review were applied. The search's rerun after them, on 2026-12-15 (55
       minutes), reproduced all 100 trials of 2026-12-12 exactly. The record now also holds the
       config and the sampler.
     - The owner decided on 2026-12-15 (option C) that CI does not rerun the search. CI checks
       that its inputs reproduce exactly on Linux, and the search is reproduced on the
       development machine. The job's limit is back at 60 minutes. LightGBM's cross-platform
       reproduction is checked on the refit in #15's second pull request; if that fails, work
       stops for the owner (ADR-0015, amendment of 2026-12-15).
     - The owner approved on 2026-12-16 the gate test's exemption for the two LightGBM calls
       inside the model's own `fit` and `predict_proba`, which only the gate reaches. The scan
       became stricter at the same time (ADR-0007, note of 2026-12-16).
     - The owner accepted ADR-0018 and authorised #121's merge on 2026-12-16. #121 was
       squash-merged on 2026-12-16 as b1a5484;
   - the refit and the class-weighting choice on 2023 (ADR-0019), in #15's second pull request:
     - The owner chose option B on 2026-12-16: one search, its best trial refit on 2019–2022
       with and without weighting, compared once on 2023.
     - ADR-0019 fixed the rule before the stage first read 2023: the first seed's models, the
       best trial's 646 rounds, no early stopping, and weighting kept only if its uncalibrated
       PR-AUC is strictly higher. The commit that fixed it (3869a2a) precedes the run. The
       owner chose B; Claude Code set the rest (which seed decides, no early stopping, what the
       stage writes) while ADR-0019 was proposed. The owner accepted ADR-0019 knowing the
       result, and authorised #125's merge, on 2026-12-16. #125 was squash-merged on
       2026-12-16 as 3441c07.
     - The stage `refit_lightgbm` ran once, on 2026-12-16, in 36 seconds. PR-AUC on 2023:
       0.4713 without weighting, 0.4706 with it (`reports/metrics/lightgbm.json`), so no
       weighting is kept. The rule decides on the point estimates, with no interval: this
       does not show that weighting hurts. B also leans towards no weighting, since the
       search was unweighted (ADR-0019).
     - The chosen model, `models/lightgbm.pkl`, is DVC-cached, so CI refits it and judges the
       record: LightGBM's cross-platform check (ADR-0015, amendment of 2026-12-15). Its first
       run, on #125 (run 49864547832), reproduced the record byte for byte: one run, with one
       seed, LightGBM 4.7.0 and four threads.
     - The choice is final (ADR-0019): a test pins it, so a later rerun that changes it fails
       and stops work for the owner;
   - last, the registry and MLflow (ADR-0020), in #126 (merged as `f8fbb8a`; "Done" above):
     - ADR-0020 was committed before any code (5987dc0), as the owner asked. A model version's
       source is the squash commit on `main` whose `dvc.lock` first records its hash, with its
       pull request: the merged, tested tree that produced it. So a version is registered after
       its merge, and the registry may trail each model by one version, no more.
     - `models/registry.json` (`make registry`) holds the baselines, frozen, from #81
       (ecbf584), and LightGBM, candidate, from #125 (3441c07). A policy test checks every
       entry against the files at its source; CI's `policy` and `python` jobs now fetch
       `main`'s history for it.
     - MLflow 3.18.1 refused the spec's file store when checked on 2026-12-16, so runs go to a
       local SQLite store, `mlruns/mlflow.db`, gitignored (`make track`). The command logs each
       registered version once and is not part of `dvc repro` or CI. MLflow 3 sends usage
       telemetry by default; the command switches it off before importing MLflow.
     - `mlflow-skinny` adds 22 locked packages; `pip-audit` found no known vulnerability in
       them on 2026-12-16. The lock change reran the four stages that depend on `uv.lock`, the
       search among them (22 minutes in all), and every output came out byte for byte the same.
     - The reviewer's pass on #126 found nothing blocking. Its fixes:
       - a version that a revert makes current again is registered again, with its first
         source;
       - the check is stricter: entries on `main` stay; each model's entries follow its merged
         versions in order, with no gap;
       - the telemetry test now fails if the switch comes too late;
       - a failed MLflow run is marked and logged again;
       - git's output is read as UTF-8 on Windows;
       - `evaluated` waits for the test evaluation.
     - For #16: the pull request that changes LightGBM cannot also freeze it. The freeze goes in
       the following pull request, which registers the new version (ADR-0020).
     - The owner accepted ADR-0020 and authorised #126's merge on 2026-12-18, once CI was
       green; it merged as `f8fbb8a`. ADR-0020 records two departures from the spec's
       wording: a local SQLite store in place of the file store, and "every run" read as every
       registered model version.
   - Still open from #121's review. `boosting.py` is one of the search's inputs, so a change
     to it, even to a docstring, reruns the search on the development machine. CI then skips
     the search only if its inputs reproduce on Linux (option C, ADR-0015); otherwise DVC
     reruns it on CI, where it has never been timed.
     The search's local timings so far: 59 and 55 minutes (2026-12-12 and 2026-12-15,
     ADR-0018), then about 22 minutes on 2026-12-16 for the four stages rerun after #126's
     lock change, almost all of it the search; the cause of the difference is not known.
     ADR-0015 expects a rerun on CI to exceed the job's 60-minute limit, from the first two
     timings. The third makes that uncertain; nothing has been changed because of it. The
     owner decided on 2026-12-18, in #16's plan, that the first item stays out of #16
     (ADR-0021, D4); both stay open:
     - `Boosting.fit` releases the early-stopping frame, so a second fit of the same object
       would run every round without early stopping. Refuse a second fit, or document it;
     - option C's residual risk: a `dvc commit` in place of a rerun would leave the search's
       record stale and pass every check (CONTRIBUTING.md forbids it). The stage could write
       its inputs' hashes into the record, with a policy test against them. That is not done
       without the owner. The same holds for `dvc repro -s refit_lightgbm`, which reruns the
       refit alone: the refit checks the search's config and seed, not the feature table or
       allowlist it ran with.
2. #16, calibration, thresholds and five seeds: complete ("Done" above). The owner approved its
   plan on 2026-12-18, with decisions D1 to D4 as recommended, recorded in ADR-0021 (accepted).
   Its record follows:
   - Part 1, PR #129 (merged as `42cbc14`): the `validate_lightgbm` stage. Each of the five seeds
     refits the search's best trial (trial 59, 646 rounds, unweighted) on 2019–2022, is
     calibrated on 2023 by ADR-0013's rule, and gets its 10, 20 and 30% cut-offs. P1 is above
     the 10% cut-off, P2 above the 20% cut-off and not P1, P3 the rest (D2). It writes the
     results table and `models/lightgbm_frozen.pkl`.
     - Its single run, 2026-12-18 (4 min 40 s locally): the first seed reproduced the refit's
       PR-AUC exactly, and the baselines' recomputed intervals equalled `baselines.json`'s.
       Every seed chose Platt scaling.
     - First seed on 2023: PR-AUC 0.471 (0.465 to 0.478), recall at 20% 0.355 (0.351 to
       0.360); across the five seeds, PR-AUC 0.471 ± 0.0004. These are slightly optimistic:
       the weighting and the calibration method were chosen on 2023. The first seed ranks 1
       of 5 in PR-AUC; the search and the refit used it.
     - The reviewer's pass was on `6d1fe9c`. Its findings were fixed in `ca39955` and
       `4fb04f8`, which no second pass reviewed, nor the later commits (`main` merged in,
       STATUS, ADR-0021's acceptance). The stage was rerun once for the table's text: every
       number and the cached outputs were identical. ADR-0021's History records both runs.
     - CI at `4fb04f8`: every check passed. The ML pipeline (run 50375475056) reproduced every
       committed output by ADR-0015's rules (largest gap in `lightgbm_validation.json`:
       2.2e-16); the job took 14 min 37 s, of which `validate_lightgbm` 6 min 7 s, and the
       search was skipped (option C).
     - At `d945e09` (`main` merged in, and STATUS), every workflow passed again and the
       pipeline reproduced (run 50405012442).
     - The owner accepted ADR-0021 and authorised #129's merge on 2026-12-19, once its
       required checks passed. At its head `e46d581` every workflow passed: CI (run
       50408329363), Security with `pip-audit` (run 50408329357) and the ML pipeline (run
       50408329298). It merged by auto-merge on 2026-12-19 (00:15 CET, 23:15 UTC on
       2026-12-18); the squash commit's tree is the same.
     - On `main` at `42cbc14`, every workflow passed: CI (run 50408656537), Security with
       `pip-audit` (run 50408656493), Release, Scorecard, and the ML pipeline (run
       50408656568; the job took 12 min 5 s). The pipeline reran every stage but `download`
       and the search (option C), and reproduced every committed output by ADR-0015's rules.
   - Part 2, PR #132 (merged as `5627071`): the `freeze_baseline_thresholds` stage (D3). It loads
     `models/baselines.pkl` only after its MD5 matches the one `dvc.lock` records for
     `validate_baselines`, applies the frozen baselines to the 2023 features through the gate,
     with no outcome, and writes each budget's cut-off to `baselines_thresholds.json`.
     - The reviewer's pass came before the run (`393ba8d`); its findings were fixed in
       `c5cebc9`, before the run. A second pass reviewed the whole pull request at `b15a88b`
       and found nothing blocking. Its findings were fixed in the docs and tests only, so the
       stage did not run again, except two left to the owner because they would change the
       module: the scikit-learn error message's wording, and `md5()`, now used only by tests.
     - Its single run, 2026-12-19, with `c5cebc9`'s code: the MD5 matched, every recomputed
       score equalled the saved one, and the pickle and the saved predictions were unchanged.
     - The cut-offs at 10, 20 and 30%. The prior rate's is 2023's KSI rate, with every
       collision tied. The heuristic's all fall on a score of 1, which 36,393 collisions share;
       only 6,396 score 2 or 3. The logistic regression's are 0.450, 0.377 and 0.328.
     - At `5ea701f`, every workflow passed: CI (run 50418850349), Security with `pip-audit`
       (run 50418850266) and the ML pipeline (run 50418850251). The pipeline reproduced every
       committed output by ADR-0015's rules: in `baselines_thresholds.json` the largest float
       gap is 7.6e-13 and every tie count is equal. The job took 12 min 52 s, the new stage
       2 s, and the search was skipped (option C). The metrics diff has 38 rows, all new keys
       of `baselines_thresholds.json`.
     - The stage adds two checks to D3's rules, recorded in ADR-0021's history: the
       scikit-learn version, and the saved scores. Neither changes a threshold.
     - At the final head `52a4a58`, every workflow passed: CI (run 50470244935), Security
       (run 50470244899) and the ML pipeline (run 50470244901, 9 min 58 s), which reproduced
       every committed output again. CI's tests ran the new symlink test on Linux.
     - The owner authorised the merge on 2026-12-19, having been told the two added checks
       were theirs to accept or reject there. It merged as `5627071` (10:59 CET); the squash
       commit's tree is the reviewed head's. On `main`, every workflow passed: CI (run
       50473636582), Security with `pip-audit` (run 50473636585), Release, Scorecard, and the
       ML pipeline (run 50473636574; the job took 12 min 11 s), which ran the new stage in
       about 2 s and reproduced every committed output.
   - Part 3, PR #133 (merged as `d2c2cc8`): registers the frozen model as `lightgbm_frozen`,
     status `frozen`, in `models/registry.json` (ADR-0020: a pull request that changes a model
     cannot promote it too). It closed #16.
     - Its entry: the model's hash `a1137f38…`, from #129 (`42cbc14`). Its params are the fixed
       settings, the refit's hyperparameters, rounds and weighting, the five seeds, each
       seed's calibrator (Platt for all five) and thresholds, and the priority levels. Its
       validation metric is the first seed's PR-AUC with its interval, and its mean and sd
       across the seeds. Like the candidate's entry, it says `calibrated: false` and
       `chosen_on_this_year: true`. The first seed is the candidate's fit, and on 2023 the
       suite ranks by the uncalibrated score, so its PR-AUC is the candidate's; the weighting
       was chosen on that year.
     - The `lightgbm` entry stays `candidate`: the uncalibrated first-seed refit.
     - At its head `81511c8`, every workflow passed: CI (run 50479824717), Security (run
       50479824644) and the ML pipeline (run 50479824758; the job took 9 min 38 s), which
       reproduced every committed output. The metrics diff found no committed metric changed.
3. #72 with #17: the plan was approved on 2026-12-20 ("Decided for #72 and #17" above).
   - #72: complete ("Done" above).
   - #17, in four pull requests (ADR-0023, accepted with E3 to E7): complete, closed by #140 on
     2026-12-23.
     - Part 1, PR #137 (merged as `1e9f39c`): ADR-0023, the shared module
       `goldenhour.evaluation.variants`, the `ablate_lightgbm` stage (the six feature groups and
       the run without 2020) and `report_ablation`.
       - The reviewer subagent's pass on `56077ef` found nothing blocking and requested fixes,
         made in `b9488a8`, among them a figure that would have stopped on an estimate outside
         its percentile interval. The same reviewer checked them and found nothing left.
       - The single run on the real data, on 2026-12-20 (15:10 CET, 945 s locally, of which
         about 9 min of paired bootstrap on 12 processes): the refitted primary reproduced its
         record and its five intervals exactly, and no other stage reran. By E6, the run
         without 2020 does not differ materially (`reports/tables/lightgbm_ablation.md`).
       - On the pull request, the ML pipeline reproduced every committed output (run
         50637724686; the job took 24 min 0 s, of which `ablate_lightgbm` 10 min 28 s). The
         metrics diff listed only the new `lightgbm_ablation.json`.
       - The owner authorised the merge once that job had passed ("Merge after pipeline"). It
         merged as `1e9f39c` (15:56 CET) at its head `067c1e9`; the squash commit's tree is the
         head's. On `main`, every workflow passed: CI (run 50640444838), Security (run
         50640444832), Release, Scorecard and the ML pipeline (run 50640444892; the job took
         25 min 13 s), which reproduced every committed output.
     - Part 2, PR #138 (merged as `5042c6a`): the `stability_lightgbm` stage (the learning curve, E5, and
       per-year stability, E4) and `report_stability`, with `ml/configs/stability.yaml`.
       - The reviewer subagent's pass on `e028619` found one blocking problem: per-year
         stability's 2022 window (train 2019–2021, score 2022) is the search's inner split, so
         its point is the search's own choice, scored on the year it was chosen on. Fixed in
         `75f9c8b`: the window is flagged, with the search's score beside it, and the table and
         the figure mark the point as optimistic; E4 keeps the point. The same reviewer's
         second pass found nothing blocking; its remaining points were fixed in `9f66fe9`,
         among them a check that the search's record is of the inner split.
       - The single run on the real data, on 2026-12-20 (18:01 to 18:17 CET, 976 s locally):
         the refitted primary reproduced its record and its five intervals exactly, and no other
         stage reran. The 2022 model's PR-AUC equals the search's best trial's to the last digit
         (0.45812697886908293). The results are in `reports/tables/lightgbm_stability.md`.
       - On the pull request, the ML pipeline reproduced every committed output (run
         50657085848; the job took 25 min 5 s, of which `stability_lightgbm` 7 min 4 s). The
         metrics diff listed only the new `lightgbm_stability.json`.
       - The owner authorised the merge once that job had passed ("Merge after pipeline"). It
         merged as `5042c6a` (18:58 CET) at its head `a24c830`; the squash commit's tree is the
         head's. On `main`, every workflow passed: CI (run 50659960791), Security (run
         50659960853), Release, Scorecard and the ML pipeline (run 50659960841), which
         reproduced every committed output. Its job took 34 min 44 s, against 25 min 13 s after
         part 1: every stage reran, `ablate_lightgbm` in 10 min 31 s and `stability_lightgbm`
         in 9 min 25 s (7 min 4 s on the pull request's runner). It is within the job's 60-minute
         limit; each later analysis stage adds to it.
     - Part 3, PR #139 (merged as `30c7c1a`): the `borderline_lightgbm` stage (E7) and
       `report_borderline`.
       The model with the borderline tier is compared with the primary model on 2023, given its
       own 2023 calibrator and thresholds, and frozen as `models/lightgbm_borderline_frozen.pkl`,
       which the release workflow now publishes (ADR-0016).
       - The reviewer subagent's pass on `6a1d3ab` found nothing blocking. Its requested fixes:
         a docstring move in `stability_report.py` dropped, since it would have rerun the merged
         `report_stability` stage; the table now gives the probability metrics before
         calibration and the primary table's calibration caveats; the ADR's wording on what is
         fitted on 2023 qualified; a test that the stage is set up for the committed primary
         model added (the test of the committed outputs comes with the run).
       - The same reviewer's second pass, on `d6b95b3`, found one problem to fix before the run:
         a joined string literal left a trailing space in the table, which the pre-commit hook
         would strip after `dvc.lock` recorded the file. Fixed, with a test for both methods.
         Its third pass found nothing left.
       - The single run on the real data, on 2026-12-20 (20:16 to 20:24 CET, 475 s locally): the
         refitted primary reproduced its record and its five intervals exactly, and no other
         stage reran. From `reports/tables/lightgbm_borderline.md`: PR-AUC 0.515 against the
         primary's 0.471, a paired difference of 0.0432 (0.0396 to 0.0468), whose interval
         excludes 0; recall at 20% rises by 0.0321 (0.0277 to 0.0361). Both are descriptive
         (protocol §7). The model was Platt-calibrated. The borderline features are not reliably
         known on the call (ADR-0007), so this is the pre-specified sensitivity run; the primary
         model is unchanged.
       - On the pull request, the ML pipeline reproduced every committed output (run
         50705422712; the job took 35 min 23 s, of which `borderline_lightgbm` 3 min 25 s). The
         metrics diff listed only the new `lightgbm_borderline.json`.
       - The owner authorised the merge once that job had passed ("Merge after pipeline"). It
         merged as `30c7c1a` (2026-12-21, 02:45 CET) at its head `30b0965`; the squash commit's
         tree is the head's. On `main`, every workflow passed: CI (run 50709569479), Security
         (run 50709569662), Release, Scorecard and the ML pipeline (run 50709569527), which
         reproduced every committed output. Its job took 38 min 34 s, of which
         `borderline_lightgbm` 3 min 42 s, within the 60-minute limit.
     - Part 4, PR #140 (merged as `283b42f`): registers the frozen borderline model as
       `lightgbm_borderline_frozen`, status `frozen`, in `models/registry.json` (ADR-0020: a pull
       request that changes a model cannot promote it too). It is the last part of #17.
       - Its entry: the model's hash `28ef017f…`, from #139 (`30c7c1a`). Its params are its role
         (`sensitivity`), the fixed settings, the refit's hyperparameters, seed, rounds and
         weighting, the borderline features, the borderline table's hash, the calibrator (Platt),
         the thresholds and the priority levels. Its validation metric is its own uncalibrated
         PR-AUC with its interval. Like the primary's entries, it says `calibrated: false` and
         `chosen_on_this_year: true`.
       - `lightgbm_frozen` stays the primary model. No model, metric or DVC stage changes, and
         the three earlier entries are unchanged.
       - The reviewer subagent's pass on `ae23a8b` found nothing blocking and approved it with
         two wording fixes, both made: a config comment that called `lightgbm_frozen` the only
         frozen LightGBM, and the entry's `role`, which can't be added once merged. It also
         found that part 3's records applied E6 to the borderline model; E6 covers only the run
         without 2020, so the wording is corrected here and in ADR-0023. No number changes.
       - At `c4fc90f`, CI (run 50957157918) and the ML pipeline (run 50957157909; the job took
         28 min 8 s) passed, but the required `pip-audit` failed on two new advisories that
         `main`'s versions match too. The owner accepted both temporarily (#142, merged as
         `0f1c058` on 2026-12-23, 01:15 CET), and this pull request was then updated from `main`.
       - At its head `ac7f32f`, every workflow passed: CI (run 51206708120), Security (run
         51206708127) and the ML pipeline (run 51206708121; the job took 38 min 48 s), which
         reproduced every committed output. No committed metric changed. The owner authorised
         the merge ("Merge both", with #142). It merged as `283b42f` (01:58 CET); the squash
         commit's tree is the head's.
       - On `main` at `283b42f`, every workflow passed: CI (run 51213650623), Security (run
         51213650659), Release (run 51213650517), Scorecard (run 51213650469) and the ML
         pipeline (run 51213650432; the job took 28 min 15 s), which reproduced every committed
         output.
   - #18, complete, in five pull requests (ADR-0024, accepted with K1 to K8):
     - Part 1, the groundwork (#149): ADR-0024; fairlearn 0.15.0, the only locked
       version added; `Boosting.predict_contributions` and `gate.explain_risk`; the bootstrap's
       rows and percentile interval made public for the subgroups; the 90-minute limit; and the
       rerun these force. No stage uses the new functions yet.
       - The rerun, on 2026-12-23 at `07c17f9`, took 1 h 57 min locally, 57 min of it the search.
         All 44 outputs of the pipeline are byte for byte those on `main`. In `dvc.lock`, only
         the hashes and sizes of `uv.lock`, `gate.py`, `boosting.py` and `bootstrap.py` changed.
       - Before it, the reviewer subagent's pass on `80b9b4b` found no blocker and nothing to
         change in the gate or the model code. It asked for the rules ADR-0024 had left open and
         for the full list of stages. Its second pass, on `b10ef4e`, cleared the rerun.
       - At its head `ae3edd3`, every workflow passed: CI (run 51353663814), Security (run
         51353663841) and the ML pipeline (run 51353663980; the job took 36 min 19 s), which
         reproduced every committed output. No committed metric changed. The owner authorised
         the merge ("Merge #149"). It merged as `f3a6f07` (18:12 CET); the squash commit's tree is
         the head's.
       - On `main` at `f3a6f07`, every workflow passed: CI (run 51391326888), Security (run
         51391327694), Release (run 51391327525), Scorecard (run 51391327040) and the ML
         pipeline (run 51391327346; the job took 28 min 14 s), which reproduced every committed
         output.
     - Part 2, the subgroups (#150): the stages `subgroups_lightgbm` and
       `report_subgroups`, which add no input to an existing stage, so nothing else reran.
       - The reviewer subagent's pass on `51e58de`, before any real data, found no error in a
         metric, a group or an interval. It asked for four fixes, made in `0856fca`: a clearer
         name for the severity-based group, a rounding tolerance (1e-9) on the check against the
         published metrics, the caveats on recording practice, and one overstated sentence.
       - The analysis ran once, on 2026-12-23 at `0856fca`, in about six minutes
         (`reports/tables/lightgbm_subgroups.md`; figure of the same name). The results are
         descriptive, without significance claims (protocol §7):
         - Average risk is close to the observed rate in every reported group: the calibration
           intercepts lie between -0.055 (no injury-based system: risk predicted too high) and
           0.080 (Scotland: too low).
         - Among the road-user groups, ROC-AUC is lowest for collisions with an injured pedestrian
           (0.618) and with a cyclist (0.639), against 0.662 with none of the three and 0.688 with
           a motorcycle. The year's 0.690 also counts ranking between groups, so a group can be
           below it for that reason alone.
         - One national 20% budget is shared very unevenly. Scotland gets alerts for 61.1% of its
           collisions, for a KSI rate of 44.2%; collisions with a motorcycle 53.7%, for 41.9%;
           collisions with none of the three road users 7.1%, for 20.8%.
         - Collisions with a cyclist get fewer alerts than the year's average (17.7%), although
           their KSI rate is higher (30.6% against 27.8%). Their average risk is close to the
           observed rate (intercept 0.036), but fewer than average are among the year's
           highest risks.
         - Forces without an injury-based system get fewer alerts (15.9% against 21.6%), for a
           lower recorded KSI rate (24.3% against 29.2%). This is the pattern that ADR-0006's
           equity risk would produce, and the model card must state that risk (issue #36). The
           data cannot say whether, or how much, recording explains it. Scotland's force has used
           an injury-based system since 2019, so the two systems alone do not explain Scotland's
           rate.
         - The 11 collisions whose area is unallocated or unknown are too few to report.
       - The reviewer subagent's pass on the results, at `eeff937`, confirmed the numbers and
         asked for more careful wording in the table, here and in the pull request. The table was
         rewritten from the saved results.
       - CI's pipeline check failed at `808eb78` (run 51405736537): every number was reproduced,
         but the new figure had different pixels. Float noise between machines can move one
         panel's title by a fraction of a pixel. Work stopped (boundary 5), and the owner chose to
         draw the figure from its values rounded to 9 decimals. The check is unchanged. Float
         noise is the likely cause, not a proven one: CI's own image was never compared.
       - At its final head `466cfc3`, every workflow passed: CI (run 51419798182), Security (run
         51419798078) and the ML pipeline (run 51419798086; the job took 54 min 31 s), which
         reproduced the outputs of every stage it ran (below). No existing metric changed. The
         reviewer approved it at `808eb78` and at `466cfc3`, and the owner authorised the merge ("Merge #150"). It merged
         as `9789cf9` (21:29 CET); the squash commit's tree is the head's.
       - On `main` at `9789cf9`, every workflow passed: CI (run 51431170554), Security (run
         51431170330), Release (run 51431170245), Scorecard (run 51431170269) and the ML
         pipeline (run 51431170422; the job took 52 min 35 s), which reproduced the outputs of
         every stage it ran.
       - **What "reproduced" covers.** This file said "every committed output" here, and still does
         for earlier runs. That can be too strong. DVC skips a stage whose inputs are byte for byte
         those that `dvc.lock` records, so there is no fresh result to compare. In the run on `main`
         above, it skipped four: the download, the search, and the reports of the ablation and the
         stability analysis. The figures and tables of a skipped report are not redrawn on CI's
         machine.
     - Part 3, SHAP (#151): the stages `explain_lightgbm` and `report_explanations`,
       which add no input to an existing stage. Two comments of part 2 now call float noise the
       likely cause, as the owner asked; `report_subgroups` reran for it, with byte-identical
       outputs.
       - The reviewer subagent's pass on `ed29169`, before any real data, found no error in a
         number, no leakage and no way to unpickle a file before its hash is checked. It held the
         run for four fixes: three more values that would point to a place or a date are now hidden
         in the examples (K7; the third was found in its second pass, on `2719324`); both models
         are checked before either is explained; the figures and the table say that contributions
         are before calibration; and the table says that groups of features may share credit too.
       - The analysis ran on 2026-12-23 at `096857d`, in 79 seconds with its report, and once more
         at `203f09e` without the examples (below), with the same results
         (`reports/tables/lightgbm_shap.md`; three figures, `lightgbm_shap_1` to `_3`). The numbers
         are mean contributions to the log-odds, before calibration. They describe the model, not
         what causes severe collisions, without significance claims (protocol §7). Below, "the
         risk" is the model's:
         - The vehicles and people involved move the risk most (mean absolute contribution 0.516),
           then the place (0.269), then the road and junction (0.177). Light and weather come last
           (0.053), but the hour of day may share credit with the lighting.
         - Of the values described, a motorcycle raises the log-odds most (+0.94 on average), then
           a cyclist (+0.67) and an injured pedestrian (+0.52). Each is an average over the
           collisions that have it. The number of vehicles, the second feature by importance
           (0.195), is not described by value.
         - Limits of 20 and 30 mph lower the risk about equally (-0.12 and -0.11). From 40 mph the
           limit raises it: +0.12, then +0.30 at 60 and +0.31 at 70 mph.
         - A road without lighting in the dark raises it (+0.16), more than a lit road (+0.05).
           Darkness with the lighting unknown lowers it (-0.14, 250 collisions), which may reflect
           the record rather than the road. Single carriageways are the only road type described
           that raises it (+0.05).
         - Within the place, the model gives most credit to the police force (0.140) and the local
           authority (0.127), and little to the coordinates (0.025 and 0.008). They carry
           overlapping information, so this split says little about which one matters. Part of the
           place's contribution can be how forces record severity, not how severe their collisions
           are (protocol §3, ADR-0006). The model card must say so (issue #36).
         - In the model with the borderline tier, an older person among the injured raises the risk
           (+0.53) and a child lowers it slightly (-0.10). An age that is not recorded lowers it most
           (-0.67, 217 collisions). A missing age is a fact about the record, not something known at
           the first call, so this should not be read as an effect of age. It changes no decision:
           ADR-0007 already keeps age out of the primary model.
       - The reviewer subagent's pass on the results, at `87f855f`, confirmed the numbers, the
         hidden values and the figures. It asked for more careful wording here and in the table's
         notes. The table was rewritten from the saved results.
       - **2025 totals printed by mistake.** On 2026-12-23 at 22:14:58 CET, during its second
         pass, the reviewer subagent ran a loop over every year of
         `reports/data_quality/features.json` instead of 2023 alone. For each of 2019 to 2023 and
         2025, it printed the number of collisions and how many lack a value in seven features
         (trunk road, pedestrian crossing, junction control, class of the other road, urban or
         rural, road surface, latitude). They are totals: no record, no outcome and no score. The
         report has been public in this repository since 2026-12-08. The only known copy of the
         printed line on the owner's computer is the subagent's transcript; like all session
         output, it also passed through Claude's service. It is not in the repository, the pull
         request or CI's logs, because the subagent ran locally. No choice in part 3 used it.
       - **2024 stayed sealed in part 3.** The report above has no 2024 entry, and no data,
         feature or prediction table on the development machine holds a 2024 row (the year column
         of each was checked). `explain_lightgbm` reads 2023 only. In the transcripts of part 3,
         every mention of 2024 is documentation, configuration or code.
       - The owner asked for an assessment of whether the three examples can be linked to real
         collisions. They can (ADR-0024, "K7 amended"). For this, 2023's stored scores and the
         values shown were compared with the examples, and only counts came out: each exact score
         matches one collision, and the values shown alone match 10 (P1), 10 (P2) and 1,057 (P3).
         Nothing was scored or explained again for it.
       - **The owner chose on 2026-12-23 to remove the examples** from #151 and to add invented
         calls in a later pull request (ADR-0024, "K7 amended"), and approved the second run of
         `explain_lightgbm` on 2023 that this needs. The examples stay in #151's earlier commits.
         - The second run, at `203f09e`, took 77 seconds. All 334 values that stay are exactly equal
           to the first run's, and the three figures that stay are byte for byte the same.
         - The reviewer subagent checked the change first, at `11b0e71`. It found that the new test
           missed a single collision's value in some places. Every key of the output is now checked.
         - It also found that CI's pipeline run on `cbed67c` (51442503212) would post the examples'
           numbers in the pull request's metrics comment. That run was cancelled before it posted
           anything. The next one checks the version without examples.
         - Its last pass, at `3cbe353`, approved the change and confirmed the second run's results
           from the committed files.
       - At its final head `ba6b580`, every workflow passed: CI (run 51450790146), Security (run
         51450790189) and the ML pipeline (run 51450790112; the job took 41 min 12 s). It ran 18 of
         the 23 stages and reproduced their outputs. `lightgbm_shap.json` is not among the files its
         rerun changed. It skipped
         `report_explanations` with the four above, so the three SHAP figures were not redrawn on
         CI. No metric of `main` changed. None of the examples' values are in the bot's comment, the
         log or the pull request's text. The files the run uploaded were not downloaded; the bot's
         list of them names no SHAP file.
       - The owner authorised the merge ("Merge #151") on 2026-12-24. The security audit was rerun
         that day and passed (ADR-0017). It merged as `56065d6` (00:22 CET); the squash commit's tree
         is the head's.
       - On `main` at `56065d6`, every workflow passed: CI (run 51462671892), Security (run
         51462671840), Release (run 51462671835), Scorecard (run 51462671859) and the ML pipeline
         (run 51462671776; the job took 53 min), which ran the same 18 stages and reproduced their
         outputs.
       - `models/frozen_files.py` repeats most of the loader in `baseline_thresholds.py`. Merging
         the two would rerun `freeze_baseline_thresholds`, so it is left for later.
     - Part 4, missed KSI and the decision curve (#152): the stages
       `missed_ksi_lightgbm`, `report_missed_ksi` and `report_decision_curve`, which add no input to
       an existing stage.
       - The reviewer subagent's pass on `c88f2a9`, before any real data, found the calculation
         right, but held the run. Exact missed numbers of the large groups, subtracted from the
         year's, would have given the number missed in a group too small to report. Groups' shares
         are now rounded, without their numbers (ADR-0024). Two wrong sentences in the tables and
         several test gaps were fixed too. Its second pass, on `7f4e00b`, approved the run.
       - The analysis ran once, on 2026-12-24 at `6873655`, in 88 seconds. The groups' sizes and
         shares, the comparison's mean log-odds and the decision curve were then recomputed from the
         saved scores with separate code, and agree. The results are in
         `reports/tables/lightgbm_missed_ksi.md` and `reports/tables/lightgbm_decision_curve.md`, with
         three figures. They are descriptive, without significance claims (protocol §7).
       - **The model misses 64.5% of the KSI collisions (64.0 to 64.9) at the 20% budget.** A perfect
         ranking would miss 28.2%, because there are more KSI collisions than alerts. A random one
         would miss 80% on average.
       - **Fatal collisions are missed less often than serious ones, but still nearly half of them:**
         48.8% against 65.6%. The model is trained on KSI and never told which collisions are fatal.
       - Where it misses most and least. The reasons given are hypotheses that this analysis does
         not test:
         - **Collisions without a pedestrian, cyclist or motorcycle: 85.5% missed.** They are 41% of
           the KSI collisions and about 55% of the missed ones. The model's features may say little
           that separates a severe collision of cars or other motor vehicles, single-vehicle
           crashes included, from a slight one: speed on impact, seat belts and the occupants'
           ages are not among them.
         - **Collisions with a motorcycle: 30.6% missed**, the lowest share by road user. Cyclists'
           collisions are missed more (71.1%) than those with an injured pedestrian (54.7%), though
           a cyclist raises the model's risk (part 3). Their other features may lower it, for
           example the low speed limits of towns.
         - **Low speed limits, one-way streets and roundabouts:** 79.1% at 20 mph and 70.6% at
           30 mph, against 45.2% at 60 mph; 87.7% on one-way streets and 81.1% at roundabouts. All
           of these lower the model's risk (part 3), so the severe collisions that do happen there
           tend to rank low. At 70 mph the share rises again (68.7%), although that limit itself
           raises the model's risk the most. Other features must lower it, perhaps the road type,
           or few pedestrians, cyclists and motorcycles.
         - **Scotland 24.9%, England 68.2%.** One cut-off serves the whole year, and part 2 showed
           that Scotland's collisions get far more alerts (61.1% against 17.6%).
         - **Forces without an injury-based system: 68.3% missed, against 63.2%.** Most of this
           gap is Scotland, which has an injury-based system and few missed. Without it, the other
           injury-based forces miss about 67.7%. The missed share counts only recorded KSI, so it
           cannot show severe injuries that a force records as slight. The equity risk of ADR-0006
           rests on the alert rates (part 2), and the model card must state it (issue #36). That
           gap narrows without Scotland too: 15.9% against about 18.6%, not 21.6%.
       - **What sets the missed collisions apart**, on the SHAP sample (3,638 missed and 1,962
         caught): the vehicles and people involved make up half of the difference in mean log-odds
         (0.62 of 1.23), the motorcycle feature alone a third (0.42), then the place (0.29) and the
         road and junction (0.16). For the missed collisions every group of features averages close
         to 0, so on average the model gives them about its base risk (log-odds -1.272 against
         -1.281). Single contributions can still be large and cancel out. The place's part can
         again be how forces record severity.
       - **Decision curve:** the calibrated model has the highest net benefit at every threshold
         from 6% to 50%, among itself, the rule, treating all and treating none. At 20% its net
         benefit is 0.122, against 0.098 for treating all and 0.096 for the rule. Up to about 10% it
         is hardly better than treating all (0.199 against 0.198 at 10%). So where one caught KSI
         collision is judged worth nine or more false alerts, the model adds little by this
         measure, which ignores that ambulances are limited. The curve has no interval (ADR-0014).
       - The reviewer subagent's pass on the results, at `5ec1fff`, confirmed the numbers, the
         figures and that no small group's missed number can be worked out. It asked for more
         careful wording here, above all on the reporting systems. No output changed.
       - At its final head `05046f5`, every workflow passed: CI (run 51472625084), Security (run
         51472625213) and the ML pipeline (run 51472625191; the job took 44 min). It ran 20 of the
         26 stages and reproduced their outputs. `lightgbm_missed_ksi.json` came out byte for byte
         the same, so DVC skipped `report_missed_ksi`: its two figures and its table were not
         redrawn on CI. It also skipped the five stages that #151's run skipped. The bot's comment
         shows totals, settings and means over many collisions, and nothing on a small group.
       - The owner authorised the merge in advance on 2026-12-24, if every check passed, the
         pipeline reproduced its results and the public comment showed only group summaries. It
         merged as `3a601ef` (02:09 CET); the squash commit's tree is the head's.
       - On `main` at `3a601ef`, every workflow passed: CI (run 51479809530), Security (run
         51479809609), Release (run 51479809543), Scorecard (run 51479809429) and the ML pipeline
         (run 51479809378; the job took 59 min 50 s), which ran the same 20 stages and reproduced
         their outputs.
       - **The owner decided on 2026-12-24 to leave part 2's exact alert rates as they are.**
         `lightgbm_subgroups.json` gives them for the urban and the rural collisions. Subtracted
         from the year's 20%, they give the number of alerts among the 11 collisions whose area is
         unallocated or unknown (4 of them KSI), but not which ones. With part 4's results, this
         still leaves anywhere from 0 to 4 of the 4 KSI collisions missed. Claude Code judged the
         risk low and recommended this. The published results stay unchanged.
     - Part 5, three invented calls (#153), for #18's "local" criterion (ADR-0024, "K7
       amended"): the stages `explain_calls` and `report_calls`, which add no input to an existing
       stage. #18 closed with it.
       - The owner chose the three kinds of call on 2026-12-24, before any was scored: a pedestrian
         hit on a city street at night, a motorcycle and a car at a rural junction by day, and a
         two-car shunt in a town by day.
       - The reviewer subagent's first pass held the scoring. The pedestrian's call gave the
         junction control the code "Not at junction", which DfT's guide lists. DfT's form
         instructions leave the field blank there, so the records appear to carry the code for
         missing data instead. The call was corrected, and the tests now tie each story to its
         codes. The second pass approved the run.
       - The calls were pushed at `86dcab5`, then scored once, at `af74fde`, in 28 seconds with
         their report. They were not changed afterwards. No collision data was read. The
         contributions, the levels, the cut-offs, the base value and the calibration's slope were
         then checked against the published files with separate code, and agree.
       - The results (`reports/tables/lightgbm_calls.md`; figure of the same name), which are
         examples and not evidence of how well the model works:
         - **The motorcycle's call: P1, estimated risk 65.3%.** The motorcycle raises it most
           (+1.071 in log-odds), then the 60 mph limit (+0.383) and the rural area (+0.174).
         - **The pedestrian's call: P1, 49.6%,** only just above the cut-off of 46.8%. The injured
           pedestrian raises it most (+0.452), then the single vehicle (+0.234) and the hour
           (+0.215). In the same units, the call is 0.116 above the cut-off, less than each of
           these, and less than the place's features together (+0.286), which may carry part of how
           the police force records severity (protocol §3). A contribution is not what the risk
           would be elsewhere or without the feature.
         - **The shunt's call: P3, 11.1%.** The morning hour lowers it most (-0.226), then the
           absence of a motorcycle (-0.194) and the two vehicles (-0.164).
         - None of the three is P2. They were not chosen by their level, and none was replaced.
       - The reviewer subagent's last pass, at `76ee234`, confirmed the results and approved the
         merge, given green CI. It found that the bot's comment would show an invented call without
         saying so, because the comment is cut at its size limit. The pull request's text says it
         first.
       - At its final head `0f32877`, every workflow passed: CI (run 51481321942), Security (run
         51481321915) and the ML pipeline (run 51481322066; the job took 59 min 57 s). It ran 22
         of the 28 stages, both new ones included, and reproduced their outputs. It skipped the six
         that #152's run skipped.
       - The owner authorised the merge in advance on 2026-12-24, if the reviewer approved and every
         check passed. It merged as `7735b14` (03:21 CET); the squash commit's tree is the head's.
       - On `main` at `7735b14`, every workflow passed: CI (run 51490713346), Security (run
         51490713338), Release (run 51490713333), Scorecard (run 51490713394) and the ML pipeline
         (run 51490713359; the job took 52 min 12 s), which ran the same 22 stages and reproduced
         their outputs.
   - #61, the label sensitivity analyses, in three pull requests (ADR-0025, accepted with the
     owner's seven choices of 2026-12-24):
     - Part 1, S3 and S4a (#155): the stages `regime_variants_lightgbm` and
       `report_regime_variants`, which add no input to an existing stage.
       - ADR-0025 was committed before any code. The reviewer subagent read the code before the run
         and found no blocker, but two of §6's metrics missing: the calibration curve and the
         decision curve. Both were added, and a second pass approved the run. The tests caught each
         of 64 mistakes planted in the code, the table and the pipeline.
       - The stage ran once, at `cd61d5b`, in 7 min 15 s, on 2019 to 2023 only. The refitted primary
         model matched its published PR-AUC and intervals exactly. The regime rebuilt with DfT's
         dates was the feature table's on every row.
       - The results on 2023 (`reports/tables/lightgbm_regime_variants.md`), as differences from the
         primary model with 95% intervals. They are descriptive (protocol §7):
         - **S3, without the regime feature:** PR-AUC -0.0020 (-0.0027 to -0.0012), ROC-AUC -0.0014
           (-0.0019 to -0.0009), recall at the 20% budget -0.0010 (-0.0027 to 0.0009) and at the 30%
           budget, the largest change in recall, -0.0027 (-0.0049 to -0.0006). On 2023 the feature adds
           little beside the police force, which stays in the model and tells it most of the regime.
           So S3 does not show that the model is free of recording practice. By DfT's dates, only one
           force switched during 2023, and five switch in 2024, so the test run may differ.
         - **S4a, flag-derived switch months:** PR-AUC 0.0001 (-0.0002 to 0.0004), recall at the 20%
           budget 0.0002 (-0.0013 to 0.0017). The months change the regime of 2,793 of the 363,917
           training collisions and of 93 of 2023's, the numbers the EDA gives. The results on 2023
           barely depend on these four known date errors. S4a says nothing about the test year's
           switchers, whose dates cannot be checked yet: that is S4b, in #21.
       - Both models are frozen with their own calibrators and thresholds for the test run, and added
         to the release assets. They are registered in part 3 (ADR-0020). Neither changed the primary
         model.
       - Tests check that no development stage depends on these results, and that nothing uses S4b's
         offsets before #21.
       - The reviewer subagent's last pass, at `0b2311c`, checked every number and approved the merge,
         given green CI. It asked for the limit to 2023 in S3's conclusion, now stated above.
       - Merged on 2026-12-24 as `c1c6d27`, with the owner's approval, after the full CI (run
         51557578877), Security (run 51557578872) and the ML pipeline (run 51557578910; the job took
         48 min 29 s) had passed at `bee7d2a`. The pipeline ran 24 of the 30 stages and reproduced
         their outputs. `main`'s tree is the head's. All five workflows then passed on `main`, the
         full CI (run 51606654340) and the ML pipeline (run 51606654310) among them. It ran the same
         24 stages and reproduced their outputs, but the job took 65 min 51 s: every long stage was
         slower, on another machine.
     - Part 2, S2, training on DfT-adjusted severity: the stages `adjusted_labels_lightgbm` and
       `report_adjusted_labels`, which add no input to an existing stage. **Caveat, for every S2
       number:** DfT revises the adjustments of every year when it adds one, so the 2019-2023
       adjusted labels carry some information from 2024, the sealed year, and from 2025. No row of
       either year is read. S2 is never selected and never scored on them.
       - S2's details were added to ADR-0025 before the run. Its two approved calls, and the second
         `import lightgbm` they need, are on the gate test's list (ADR-0007, note of 2026-12-24).
       - The reviewer subagent read the code before the run. It found no error in the computation
         and no path for a sealed row, but asked for changes: 2025 in the caveat, the decision
         curve's reference strategies against the adjusted label (§6), and the limit that each model
         is favoured on the label it was trained on. All were made before the run, and a second pass
         approved it. A last pass checked every published number. The tests caught each of 92
         mistakes planted in the code, the table, the pipeline and the gate.
       - The stage ran once, at `85d96c0`, in about 11 minutes, on 2019 to 2023 only. The refitted
         primary model matched its published metrics and intervals exactly. Separate code then found
         the primary's results against the adjusted label again, from its saved predictions.
       - The results on 2023 (`reports/tables/lightgbm_adjusted_labels.md`), S2 minus the primary
         model with 95% intervals. They are descriptive (protocol §7):
         - **against the recorded label:** PR-AUC -0.0036 (-0.0050 to -0.0022), recall at the 20%
           budget -0.0025 (-0.0051 to 0.0000);
         - **against the adjusted label:** PR-AUC 0.0075 (0.0063 to 0.0087), recall at the 20% budget
           0.0050 (0.0026 to 0.0073).
         - In the ranking metrics, each model's estimates are better on the label it was trained on, as
           expected. The one interval that includes 0 is recall at the 10% budget against the adjusted
           label, 0.0009 (-0.0005 to 0.0026). So S2 does not show which model is closer to the true
           severity: against the adjusted label it can gain by imitating DfT's own model.
         - Before calibration, S2's risks are closer to 2023's recorded rate than the primary's (ECE
           0.0107 against 0.0247). The primary's calibrator corrects its own gap.
       - S2's model and predictions are not kept. Nothing in the primary model changed.
       - Merged on 2026-12-24 as `21c77cf`, with the owner's approval, after the full CI (run
         51618129268), Security (run 51618129199) and the ML pipeline (run 51618129223; the job took
         52 min 9 s) had passed at `84099c0`. The pipeline ran 26 of the 32 stages and reproduced
         their outputs. `main`'s tree is the head's. All five workflows then passed on `main`, the
         full CI (run 51627488455) and the ML pipeline (run 51627488567) among them. It ran the same
         26 stages and reproduced their outputs, in 53 min 11 s.
     - Part 3, the key secondary analysis: the stages `key_secondary_lightgbm` and
       `report_key_secondary`, which add no input to an existing stage. The primary comparison (§7),
       among 2023's collisions in injury-based periods by DfT's dates.
       - Its details were added to ADR-0025 before the run. The reviewer subagent read the code first:
         it found no error in the computation and no path for a sealed row, and cleared the single run.
         Its findings were fixed before the run: a dependency missing from the table's stage, a gap in a
         guard test, and wording. The tests caught each of 40 mistakes planted in the code, the table,
         the pipeline and the registry.
       - The stage ran once, at `f6ebf59`, in under two minutes, on 2023's saved predictions. No model
         was loaded or fitted. It first gave the published comparison over the whole year again,
         exactly. Separate code then found the injury-based estimates and intervals again.
       - The result (`reports/tables/lightgbm_key_secondary.md`), descriptive (§7): at a 20% budget,
         LightGBM finds 34.9% of the KSI collisions and the heuristic 26.7%, a difference of 0.0820
         (0.0769 to 0.0869). Over the whole year it is 0.0846 (0.0801 to 0.0892). So on 2023 the model
         keeps its advantage where the two kinds of recording system cannot explain it. The two
         figures are not independent: most of the year's collisions (59,551 of 82,468) are in both.
         They are not on quite the same scale, and the gap between them has no interval. Nor does this
         show that the advantage is all about severity: forces with the same kind of system may still
         record differently, and the police force stays in the model.
       - S3's and S4a's frozen models are registered (ADR-0020), with the role `sensitivity`. The guard
         test that lists which modules may name them now allows the registry too. It also checks that no
         stage depends on the registry or its file, and that only the tracking command imports it.
       - The reviewer subagent's last pass, at `2969438`, checked every number and approved opening
         the pull request.
       - Merged on 2026-12-24 as `f01b930`, with the owner's approval, which closed #61. The full CI
         (run 51636308341), Security (run 51636308432) and the ML pipeline (run 51636308343; the job
         took 65 min 36 s) had passed at `e08d1ef`. The pipeline ran 28 of the 34 stages and
         reproduced their outputs. `main`'s tree is the head's. All five
         workflows then passed on `main`, the full CI (run 51658699191) and the ML pipeline (run
         51658699372) among them. It ran the same 28 stages and reproduced their outputs, in 53 min
         51 s.
     - What only the test run can do belongs to #21: S3 and S4a on 2024, S4b, and the key secondary
       analysis on 2024. With the owner's agreement, #21 gained three requirements of #61 for that
       write-up before the merge: the key secondary analysis's own 20% budget and resamples, S4a's
       limitations and wording, and the statement that recorded KSI reflects both severity and
       reporting practice.
   - #19, the fatal-only secondary model, in two pull requests (ADR-0026, accepted with the plan):
     - Part 1, PR #158, the search: the stage `tune_fatal_lightgbm`, which adds no input to an
       existing stage. It is the primary's search with only the label changed, on 2019 to 2022. The
       primary's functions are reused as they are, so the leakage gate's exemptions do not change.
       - ADR-0026 sets every rule of the evaluation before any fatal-only result, the wording of the
         conclusion among them. The reviewer subagent read the code and the rules before the run. It
         found no error in the code and cleared the run. Its findings on the rules were applied
         first: what the conclusion says about the baselines, and that the search is not revised. The
         tests caught each of 25 mistakes planted in the code and the pipeline.
       - The search ran once, at `868fefe`: 100 trials in 28 min 14 s. The best is trial 94, with 188
         rounds and a PR-AUC of 0.1149 on 2022, where 1.8% of the collisions are fatal. The ten best
         score 0.1140 to 0.1149. As the primary's, they sit near edges of the space (a low learning
         rate, a high `cat_smooth`), so a better optimum may lie outside it. The space is not
         widened (ADR-0026). `dvc.lock` gained this stage only.
       - Repeated once in 29 min 38 s, the search wrote a byte-identical record. Every test passes:
         1,359, and 2 skipped (symbolic links, on Windows).
       - Merged on 2026-12-24 as `f408348`, with the owner's approval; `main`'s tree is the head's.
         The full CI (run 51672993495), Security (run 51672993340) and the ML pipeline (run
         51672993384; the job took 63 min 53 s) had passed at `8a30f26`. The pipeline ran 28 of the
         35 stages and reproduced their outputs. The search is among the other seven, which were
         skipped because their inputs are byte-identical.
     - Part 2, PR #159, the evaluation on 2023: the stages `validate_fatal_lightgbm` and
       `report_fatal_lightgbm`. They add no input to an existing stage, call the primary's
       functions, and save no model and no prediction.
       - The reviewer subagent read the code before the run. It found no error in the computation
         and no path for a 2024 or 2025 row. It asked for corrections to the report's fixed text
         (ECE compared with an undefined value, for example) and for tests of its rows. They were
         made before the run, and a second reading cleared it. Three small changes followed, still
         before the run: the display of floating-point noise, a panel's title and more tests. A last
         reading, after the run, approved them. The tests catch each of 50 planted mistakes; some
         were missed at first, and tests were added for them.
       - The stages ran once, at `256f589`, in 19 min 39 s. By the rule fixed in advance, the model
         counts as useful on 2023: at the 20% budget it finds 0.613 of the fatal collisions,
         against 0.512 for the KSI model, a difference of 0.1005 (0.0732 to 0.1278). Its KSI recall
         is 0.0531 lower (0.0486 to 0.0580), about 1,219 fewer of the year's 22,964 KSI collisions.
       - It also finds more fatal collisions than the logistic regression, by 0.0284 (0.0089 to
         0.0460), and than the rule heuristic, by 0.2157 (0.1912 to 0.2383). At the 10% budget, the
         advantage over the logistic regression is not shown.
       - A separate script, with none of the project's code, refitted the model and recomputed the
         main results from the feature table and the saved scores: 26 checks, all in agreement. It does
         not cover the logistic regression or the subgroups.
       - Every test passes: 1,402, and 2 skipped (symbolic links, on Windows).
       - The model is untested on 2024, and is not scored on it (ADR-0026, decision 4). The
         pipeline's CI limit goes from 90 to 120 minutes (ADR-0015's amendment).
       - Merged on 2026-12-25 as `5f49384`, with the owner's approval; `main`'s tree is the head's, and
         #19 is closed. The full CI, Security and the ML pipeline (run 51682192347; the job took
         77 min 22 s of 120) had passed at `39cac9e`. The pipeline ran 30 of the 37 stages and
         reproduced their outputs. On `main`, all five workflows passed after the merge, the pipeline
         (run 51692531836) in 77 min 10 s.
   - #20, the spatial excess-severity layer, in two pull requests (ADR-0027, accepted with the plan):
     - Part 1, PR #160, excess severity by local authority: the stages `expected_risk_lightgbm`,
       `excess_by_authority` and `report_excess_by_authority`. They add no input to an existing stage,
       and nothing in the KSI model reads them (a test checks it).
       - ADR-0027 sets every rule before any severity by authority or hexagon. The reviewer subagent
         read the rules and the code before the run. It found no computation error, but two weaknesses
         of the plan: the trunk road flag gave the country away, and 2023's model had seen each
         authority's earlier outcomes. The owner approved both changes before any result. A second
         reading cleared the run. The tests catch each of 69 planted mistakes.
       - The stages ran once, at `95e1ebe`, in 2 min 55 s. By the rule fixed in advance, 87 of the 206
         authorities shown are more severe than expected, and 73 have an interval entirely below 0.
         Chance does not explain the spread: 160 are outside the funnel's 95% limits, against about 10
         by chance.
       - Scotland stands out: 30 of its 32 authorities are above 0, by 12.6 points on average. This is
         mostly one difference between countries, and it can show only because the trunk road flag was
         left out.
       - Seen after the result, and not planned: the differences largely follow police force areas. Of
         the 36 forces with two or more authorities shown, only one has authorities on both sides of 0
         by the rule. Recording practice may explain this as well as the places, so no authority's
         result is to be read as local danger. Part 2's write-up shows this beside its map.
       - A separate script, with none of the project's code, refitted the models and recomputed every
         statistic: 21 checks, all in agreement.
       - Every test passes: 1,475, and 2 skipped (symbolic links, on Windows).
       - Merged on 2026-12-25 as `ba962f4`, with the owner's approval; `main`'s tree is the head's, and
         #20 stayed open for part 2. The full CI (run 51704909796), Security (run 51704909806) and the
         ML pipeline (run 51704909937; the job took 104 min 45 s of 120, on a slower machine) had
         passed at `480df5e`. The pipeline ran 33 of the 40 stages and reproduced their outputs.
         After the merge, all five workflows passed on `main`: CI (run 51771252853), Security (run
         51771252906), Scorecard (run 51771252892), Release (run 51771252895) and the ML pipeline (run
         51771252943; 97 min).
     - Part 2, PR #179, the hexagons, the regime map and the map file: the stages `excess_by_hexagon`
       and `report_excess_by_hexagon`. Built on invented data first (2026-12-28), then completed with H3
       4.5.1 and Pillow 13.0.0, as the owner approved the same day. H3 is the only package added.
       - H3 changes `uv.lock`, an input of 33 of the 41 existing stages. They were rerun first, both
         searches included, in 2 h 49 min: all 79 recorded outputs kept their bytes.
       - The reviewer subagent read the code before the run and found no computation error. Its findings
         on the labels, the stages' declared inputs and the tests were fixed first. The tests catch each
         of the 14 mistakes planted on purpose, one of them only after a test was sharpened.
       - The two stages ran once, at `dc6d0e1`, in 35 seconds (2026-12-29). By the rule fixed in advance,
         173 of the 2,271 hexagons shown are more severe than expected, and 132 have an interval entirely
         below 0. Another 3,852 have fewer than 30 collisions and get no rate.
       - Chance does not explain the spread: 526 hexagons are outside the funnel's 95% limits, against
         about 114 by chance. 40 of the 173 are in Scotland, which has 121 of the hexagons shown (counted
         once, outside the pipeline). The 173 are not separate findings, and none is to be read as local
         danger.
       - The pipeline's count of the authorities' results by police force is the one made by hand in
         part 1.
       - A separate script, with none of the project's code, recomputed every hexagon: all in agreement.
       - The map layer is 313,858 bytes, about 100 KB with gzip, against the limit of 2 MB.
       - After the run, the reviewer subagent found that another machine could draw some letters' edges in
         the maps' titles and legends in a slightly different shade, which would fail the reproduction
         check. The corners are now rounded, and the maps were redrawn from the same numbers. No pixel of
         the maps themselves changed.
       - Every test passes: 2,220, and 2 skipped (symbolic links, on Windows).
       - Merged on 2026-12-29 as `a5bd376`, with the owner's approval; `main`'s tree is the head's, and
         #20 is closed. The full CI (run 52426619220), Security (run 52426619076) and the ML pipeline (run
         52426619000; the job took 77 min of 120) had passed at `1edf37d`. The pipeline ran 34 of the 43
         stages and reproduced their outputs. On GitHub's Linux machine, both figures had the committed
         pixels. After the merge, all five workflows passed on `main`: CI (run 52488081138), Security (run
         52488081232), Scorecard (run 52488081182), Release (run 52488080993) and the ML pipeline (run
         52488081101), which skipped the rerun (#172, above).
   - #94 alongside, complete (#168): a new stage, `feature_checks`, counts what ADR-0011 quotes from
     the processed table, and every number agrees with the ADR. The four coordinates are always
     missing together, in 2019 to 2023 and 2025. In 2023, 2,098 collisions of the population have no
     `pedestrian_crossing` code, 81% of them from November and December. No existing stage's inputs
     change, so no committed result changes.
     - Merged on 2026-12-27 as `9a68b6f` (#168), with the owner's approval. After the merge, all five
       workflows passed on `main`: CI (run 52165718207), Security (run 52165718199), Scorecard (run
       52165718190), Release (run 52165718169) and the ML pipeline (run 52165718215; the job took 94
       min of 120).
   - #87 alongside, complete (#169): Python 3.12.7, the release that made the committed outputs, is pinned
     for CI, the Docker image and the dev container (ADR-0015, amendment of 2026-12-27). Before, CI ran
     3.12.3 and the image 3.12.16. It came before the long rerun, in the end the one for H3 (#179), so
     that the rerun and STOP 1 use the final Python.
     - For the owner: 3.12.7 misses the security fixes of nine later releases, and its base image is
       two years old. On CI it replaces Ubuntu's 3.12.3, which still gets security updates. Neither
       3.12.7 nor the image serves anything today. The API's image (M4) needs its own decision.
     - Merged on 2026-12-27 as `0c5ff5d` (#169), with the owner's approval; `main`'s tree is the
       head's. The full CI (run 52180381669), Security (run 52180381623) and the ML pipeline (run
       52180381725; 78 min) had passed at `5caaad1`. After the merge, all five workflows passed on
       `main`: CI (run 52191444574), Security (run 52191444520), Scorecard (run 52191444475), Release
       (run 52191444483) and the ML pipeline (run 52191444591; the job took 79 min of 120).
4. #21's command, tested on synthetic data, its features and scoring rehearsed on 2023; then STOP 1.
   The run logs the data hash (protocol §10); for the borderline model, that is both tables' hashes. In
   three pull requests, and a fourth for a check of the calibrated risks (ADR-0028):
   - Part 1, the approval checks: what STOP 1 approves, the run's log, and the pass that every function
     reaching 2024 will ask for. It contains no code that can fetch 2024; part 3's command uses it. The
     tests try to get in without an approval, with a changed byte, twice, or from CI, on an invented
     repository. The independent review found eight gaps in two readings, all closed before the pull
     request: among them, a run finished in another copy of the repository could have been continued
     here.
     - Merged on 2026-12-25 as `5e82178` (#161), with the owner's approval; `main`'s tree is the
       head's. The full CI (run 51784878603), Security (run 51784878576) and the ML pipeline (run
       51784878557) had passed at `c2d287d`: the pipeline ran 33 of the 40 stages and reproduced their
       outputs. After the merge, all five workflows passed on `main`: CI (run 51796270087), Security
       (run 51796270004), Scorecard (run 51796270071), Release (run 51796270130) and the ML pipeline
       (run 51796270023; the job took 104 min of 120).
   - Part 2, the fetch, the contracts, the features and the scoring without outcomes. Before the
     rehearsal below, they had run on an invented release only, whose models the
     pipeline's own stages made; on its validation year, the run's features equal the pipeline's, and
     the baselines' and the five seeds' scores equal the saved ones. The log holds the hash of what was
     fetched, and the scoring compares it again.
     - For the owner: this code leaves S4a out of the 2023 rehearsal, as well as S4b. One of S4a's
       switch months changes the regime of some 2023 collisions, so the run's inputs for 2023 are not
       the ones it was fitted on. For 2024 they are (protocol §3). The pipeline saved no scores of the
       borderline model and of S3, so the rehearsal compares their published metrics, and since #165
       their cut-offs.
     - Merged on 2026-12-25 as `3c57817` (#162), with the owner's approval. The full CI (run
       51821539112), Security (run 51821539125) and the ML pipeline (run 51821539111) had passed at
       `533a725`. After the merge, all five workflows passed on `main`: CI (run 51832588906), Security
       (run 51832589010), Scorecard (run 51832588963), Release (run 51832588967) and the ML pipeline
       (run 51832588995; the job took 102 min of 120).
   - Part 3: S4b, the metrics, a second computation and an independent check of them, the tables, the
     owner's command and the rehearsal. Before the merge it had run on invented data only, from the
     approval to the published tables: in the tests, and once in real processes, with a terminal, a
     local HTTPS server, a dropped connection and a second attempt that is refused.
     - Decided by the owner on 2026-12-25: on the five forces that switch in 2024, S4b's alert budgets
       are shares of those forces' own collisions (ADR-0028).
     - For the owner: computing the metrics is expected to take about two hours on the laptop, twice.
       The predictions are saved before, so an interruption loses nothing.
     - The independent review found one fault that had to be fixed: for some numbers of collisions,
       the second opinion cut the calibration bins one collision differently, and would have refused
       correct results after hours of computing. Since the review, the log also records both years'
       predictions before S4b. If it is interrupted there, the primary comparison can still be computed,
       and the owner decides whether to publish it without S4b.
     - Merged on 2026-12-26 as `7d152e1` (#163), with the owner's approval; `main`'s tree is the
       head's. The full CI (run 51939264459), Security (run 51939264450) and the ML pipeline (run
       51939264491) had passed at `1270a16`. After the merge, all five workflows passed on `main`: CI
       (run 51949891772), Security (run 51949891818), Scorecard (run 51949891823), Release (run
       51949891800) and the ML pipeline (run 51949891826; the job took 73 min of 120).
   - The first rehearsal on 2023, on 2026-12-26 with the owner's approval, on `7d152e1` and on the
     owner's computer: **nothing that it compares differs from the pipeline, on all 82,468 collisions.**
     It took under three minutes.
     - Equal, value by value: the 36 columns that the run's own code built from the raw 2023 files
       (two keys, three outcomes and 31 features), and the saved scores of the prior rate, the
       heuristic, the logistic regression and the five LightGBM seeds.
     - Equal within ADR-0015's tolerance (1e-9): the published PR-AUC, ROC-AUC and recall at the three
       alert budgets of the borderline model and of S3. The pipeline did not save their scores.
     - Not covered: the calibrated risks and the frozen thresholds, which the metrics of 2024 and 2025
       use (checked since by the second rehearsal, below); S4a and S4b (ADR-0028); the approval file, the
       typed sentence, the log and the download; the scoring of 2025; the metrics, the tables and the
       publication. The run's code for these had been tested on invented data only.
     - The saved scores that it compares are the uncalibrated ones. The pipeline kept calibrated risks
       from the cross-fitting only, and the frozen calibrators do not give those.
     - It produced no new number and changed no file of the repository. It did not read 2024.
   - The check of the calibrated risks (ADR-0028, note of 2026-12-26): for every model that it scores,
     the rehearsal fixes the cut-offs again on the run's own calibrated risks, and each must equal the
     frozen one. The owner approved it on 2026-12-26, with a second rehearsal on 2023.
     - Merged on 2026-12-26 as `f7042be` (#165), with the owner's approval; `main`'s tree is the head's.
       The full CI (run 51976033841), Security (run 51976033834) and the ML pipeline (run 51976033854)
       had passed at `f7cd6ce`. After the merge, all five workflows passed on `main`: CI (run
       52008769846), Security (run 52008769687), Scorecard (run 52008769732), Release (run 52008769696)
       and the ML pipeline (run 52008769738; the job took 106 min of 120).
   - The second rehearsal on 2023, run once on 2026-12-26 on `f7042be` and on the owner's computer:
     **again, nothing that it compares differs from the pipeline, on all 82,468 collisions.** It took
     under four minutes.
     - New: the cut-offs at the three alert budgets, fixed again on the run's own calibrated risks (for
       the heuristic, on its score), are the frozen ones to the last digit. This holds for all ten models
       that it scores: the prior rate, the heuristic, the logistic regression, the five LightGBM seeds,
       the borderline model and S3.
     - Everything that the first rehearsal compared was compared again, with the same result.
     - The calibrated risks are checked through these cut-offs, not collision by collision.
     - Still not covered: S4a and S4b; the approval file, the typed sentence, the log, the download and
       the private files; the scoring of 2025; the metrics, the tables and the publication.
     - It produced no new number and changed no file of the repository. It did not read 2024.
   - The report for STOP 1, written on 2026-12-29 at the owner's request:
     [`M3-stop1-report.md`](milestones/M3-stop1-report.md). It was merged as `68745a8` (#181), before
     STOP 1 was approved. The report lists the 16 files that the command checks, with their SHA-256.
     - Two decisions had to come before STOP 1, because the approval names one commit. The owner took both
       on 2026-12-29 ("Accept both"): update DVC after STOP 2, and add a dated note to the protocol, whose
       wording was outdated in three places. The note stands beside each of them (§2, and §3 twice), the
       original text is unchanged, and no rule changed, so the protocol is still version 1.4.
     - Then a full run of the pipeline is started by hand on `main`, on the exact commit to be approved
       (ADR-0029). The report cannot name that run, since it is part of the commit. The run's result comes
       with the request for STOP 1. It could be recorded here only once the approved run had ended,
       because any change to `main` before then would have made the approval invalid.
     - The reviewer subagent recomputed the 16 hashes and found them right. It found four statements that
       were false or incomplete, on the past access to 2024's totals, on what CI reproduces, on the
       untried scoring of 2025 and on the years of the maps. They were corrected before the pull request,
       and a second reading confirmed it. Both this session and the reviewer read §2 of the protocol,
       which quotes two KSI rates of 2025. They have been public there since 2026-12-03, and were used for
       nothing.
     - The files' list came from `python -m goldenhour.test_run files`, run once with the network
       blocked. It hashes files; it opened no model and changed nothing. A second program agreed on every
       hash. The protocol's hash was then replaced by that of the file with the note.
   - The full run of the pipeline on `68745a8` passed on 2026-12-29 (run 52527071794): it reproduced
     every committed output. The owner then approved STOP 1 ("Go at STOP 1"), recorded by #182
     (`f57d7d7`).
   - The owner started `test-2024-run-1` the same day. **It stopped at a data contract, before any model
     saw 2024**: 26 vehicle rows of the 2024 data have an age of 2023. ADR-0031 accepts that exact value for
     2024 only. It was merged on 2026-12-29 as `abb316e` (#183), with the owner's approval.
   - The full run of the pipeline on `abb316e`, started by hand, passed the same day (run 52609821935; the job
     took 105 min of 120). It reproduced every committed output, by ADR-0015's rules. The owner then approved a
     second run ("Go for run 2"), recorded by #184 (`dcb6456`). After each of the merges #181 to #184, all
     five workflows passed on `main`.
   - **The owner's second run, `test-2024-run-2`, finished on 2026-12-30.** It is the single evaluation on
     2024. Its results are in [`reports/test_run/`](../reports/test_run/results.md) and the README, and its
     record is in the test-set log.
   - **STOP 2 was approved on 2026-12-30** ("Go at STOP 2"), on the report
     [`M3-stop2-report.md`](milestones/M3-stop2-report.md), written from the published files only. The
     reviewer subagent checked it twice before it was put to the owner. It found no wrong number, but claims
     that were too strong and unfavourable results that were missing; they were corrected.
   - The boxes of issue #21 were left to the owner. Its first one cannot be ticked as written (the report,
     §4).

The report's own pull request, #186, was merged on 2026-12-30 as `6cbbef8`, with the owner's separate
approval; `main`'s tree is the approved one. All five workflows passed on `main`: CI (run 52777445912),
Security (run 52777445995), Scorecard (run 52777445925), Release (run 52777446086) and the ML pipeline (run
52777446072), whose job was skipped because no pipeline file had changed.

What was then left of M3 is three pull requests, listed below. The same day the owner answered that list
with: "i expect it to be completed without me approving anything". Claude Code read this as approval for the
three, merges included, and told the owner so, with these conditions. Each is merged only if every check and
the full pipeline pass, the outputs are reproduced and the reviewer subagent approves. If an output changes
or a protection of 2024 would be weakened beyond what the owner allowed at STOP 2, it stays open for them.
- The model registry gets the test metrics of the five scored files and the status `evaluated`, copied by
  code from `reports/test_run/metrics.json`. A merged entry's test metrics can be filled once and never
  change after that (ADR-0020, amended). **Merged on 2026-12-30 as `46a4775` (#187)**, at its reviewed head
  `cad0a4a`: every check passed, and the full pipeline (run 52786156848, 79 min) reproduced every output with
  no committed metric changed. `main`'s tree is that commit's. All five workflows passed on `main`: CI (run
  52800898005), Security (run 52800898034), Scorecard (run 52800897924), Release (run 52800897967) and the ML
  pipeline (run 52800897933), which skipped its rerun because #187's run had proven the same files.
- DVC is updated to 3.68.0 (#68; SECURITY.md, and ADR-0017 on the removed import hook). Every output had to
  come out byte for byte identical, and did: on 2026-12-30, with downloads blocked by a dead proxy, the 35
  stages that depend on `uv.lock` ran again (2 h 39 min), and their 67 outputs kept their hashes. The other 8
  stages (16 outputs) do not depend on it and did not run. In `dvc.lock`, only the hash and size of `uv.lock`
  changed. **Merged on 2026-12-30 as `f89ed2e` (#189)**, at its reviewed head `0f22bbb`: every check passed, and
  the full pipeline (run 52820084340, 106 min of 120) reproduced every output with no committed metric changed.
  `main`'s tree is that commit's. All five workflows passed on `main`: CI (run 52838183783), Security (run
  52838183920), Scorecard (run 52838183857), Release (run 52838183848) and the ML pipeline (run 52838183970),
  which skipped its rerun because #189's run had proven the same files.
- The `download` stage and CI's download are restored (ADR-0030, whose amendment lists what changes and what
  stays). The stages of DfT's two small tables stay frozen. ADR-0030's own policy tests required the freeze of
  all three, so they changed: they now accept this one stage and CI's one step. They also refuse any command that
  reruns the pipeline outside the shared action. Running a download by hand still needs the owner's approval.
  **Merged on 2026-12-30 as `a5a0828` (#188)**, at its reviewed head `77e96a7`: every check passed, and the full
  pipeline (run 52801135027, 104 min of 120) reproduced every output with no committed metric changed. It used
  the saved raw data. `main`'s tree is that commit's. All five workflows passed on `main`: CI (run 52819637848),
  Security (run 52819637790), Scorecard (run 52819637841), Release (run 52819637988) and the ML pipeline (run
  52819638098). The last one ran in full (104 min), as ADR-0029 asks when the pipeline's own files change. It
  also used the saved raw data.

**Everything M3 had to deliver is merged, except its release, which is paused.** On 2026-12-30 the
owner asked for the pull request that closes the milestone ("Prepare it"). It added
[`M3-closing.md`](milestones/M3-closing.md), and the owner approved its merge the same day (#191, `5042014`;
documents only, so the pipeline did not run). #192 (`77d6488`) then removed the exception for the `diskcache`
advisory, also with their approval; it touched none of the pipeline's files.

**M3 is closed (owner, 2026-12-30).** #68 was closed at 22:55 UTC ("Close it"), then #21 and the milestone at
23:07 UTC ("Close out M3"). Of #21's 19 boxes, 17 are ticked. Boxes 1 and 6 are not true as written and stay
unticked, with a comment on the issue. The next milestone is M4, the API.

**M4: the plan is approved, and the hosting was tried (owner, 2026-12-31).** The owner approved the plan and,
to begin with, only a trial of the hosting: made-up numbers, no project data, nothing in this repository.
- On Vercel's own Python service, LightGBM 4.7.0 does not start: the system library it needs for OpenMP,
  `libgomp.so.1`, is missing there.
- In a container that installs that library, it trained, predicted and explained on Vercel's free plan. The
  first three predicted risks were identical, digit for digit, to those in Docker on the development machine.
  Vercel labels its containers Beta.
- Not tried: the real model, its memory use, several callers at once.

So the API cannot be the "Python function on Vercel" of spec §5 as planned. The hosting decision, a container or
something else, needs its ADR (#25).

**M4's step 1, the export (#22): merged on 2027-01-01 with #196** (go to start on 2026-12-31).
- The new stage `export_model` writes the frozen primary model as text files, and stops unless they give its
  exact answers on 253 calls, three invented and 250 made up. Nothing was trained, and `params.yaml` is
  unchanged.
- `make export` copies them to `api/model/` with every checksum verified. Committing them makes the trained model
  public.
- The privacy check found nothing private. Some numbers in the model do come from single collisions: the four
  extreme coordinates, the largest number of vehicles, and the coordinates that the trees split between. DfT
  publishes them itself (ADR-0032).
- The map layers moved to #28 (choice 8).
- The full pipeline reproduced every committed output on the pull request, and the push to `main` skipped it as a
  proven repeat.

**M4's step 2, the API's base (#23): merged on 2027-01-01 with #197** (go to start the same day).
- `api/` is a uv project of its own, with four packages to answer requests and Python 3.12.16. Its LightGBM and NumPy
  are the pipeline's versions.
- `/v1/health` and `/v1/model` answer. The API checks every model file against a hash in its code and does not
  start if one differs.
- Errors follow RFC 9457. Logs are JSON and hold nothing that a caller wrote, checked on a real server.
- CI types, tests and audits it. Nothing was deployed at this step.
- Every check passed on the pull request and on `main`. The full pipeline was not needed: no file it watches
  changed.

**M4's step 3, the triage route (#23, #24): merged on 2027-01-01 with #200** (go to start the same day).
- `POST /v1/triage` takes what is known at the first call, and answers with the calibrated risk, the priority level
  and the five factors that weighed most (ADR-0034).
- Its answers to the 253 stored calls are the frozen model's, and CI compares them on every pull request that
  changes the API. Nothing was trained, and `params.yaml` is unchanged.
- Codes that the model does not know are refused, and nothing of a call reaches the logs.
- In the data a bicycle counts as a vehicle. Counting only the car turned P3 into P1 in one example, and the API cannot
  always notice, so the field's description says it and the website must ask it clearly (M5).
- Speed, on the development machine and without a network: in each of four runs, 95% of 400 requests took at most
  15 to 22 ms, against the target of 300 ms. The host's times are in ADR-0035 (#25).
- The owner approved one exemption from the leakage test on 2027-01-01, for the API's two calls to LightGBM
  (ADR-0007). That test is in `ml/`, so the full pipeline ran on the pull request. It reproduced every committed
  output, and the push to `main` skipped it as a proven repeat.

**M4's step 4, the preview (#25): merged on 2027-01-02 with #201, as `5031532`** (go to start on 2027-01-01).
- The API runs in a container (ADR-0035). CI builds it, starts it, and runs the API's tests inside it. It was
  also tested on the owner's computer.
- The Vercel project `goldenhour-api` exists since 2027-01-01, on the free plan (owner's go: "Set it up"). The owner
  connected it to this repository. Its first deployment was cancelled on purpose, so there is no production version.
- The preview of #201 works. Its answers to 198 stored calls are the frozen model's, and 95% of the requests of one caller
  took under 269 ms, network included. Requests with neither the owner's login nor the temporary link below were refused.
  ADR-0035 has all the measurements.
- For that test the owner approved a temporary link ("Create the link"). It was cancelled after the test, and
  no longer opens anything.
- [`M4-closing.md`](milestones/M4-closing.md) gives the evidence for each box of M4's issues, and what the owner decided.
- Every check passed on the pull request and on `main`. The full pipeline was not needed: no file it watches changed. The
  merge deployed nothing to production.

**M4 is closed (owner, 2027-01-02: "Close M4").** Of the seven boxes of #23 and #24, five are ticked. Boxes 2 and 3 of #23 are
not true as written and stay unticked, with a comment on the issue. #154 was taken out of the milestone and stays open. The
next milestone is M5, the website ("Decided for M5" above).

The trial also showed that this repository's base image lacks the same library, so its Docker image could
not run any stage that uses LightGBM (#194). #195 installs it, and CI now trains and predicts with LightGBM
inside the image. No published result came from that image.

With the owner, none of them blocking M3 or M4:
- Whether to dismiss code-scanning alert 7, new since #201. Scorecard wants the base image of `api/tests/Dockerfile`
  pinned by its hash. That image is built in the same CI job just before, so its hash cannot be known in advance.
- Whether ADR-0030's scan for downloads also reads the API's two Dockerfiles
  ([`M4-closing.md`](milestones/M4-closing.md), section 5).
- Whether to add the caution on recorded KSI to five generated tables made before the test
  ([`M3-closing.md`](milestones/M3-closing.md), box 18). It changes the stages that write them.
- Whether and when to rename `evidence_switch_months` to `flag_switch_months` (ADR-0025, choice 2). A
  comment in `dvc.yaml` still says that the old name lasts "until issue #154". The rename changes
  `params.yaml`, after which the metrics of 2024 cannot be computed again (ADR-0028).
- One point left open by #177: a second weekly pipeline run would give the saved raw data more margin before
  GitHub may delete them (ADR-0030).
- **Before the first release:** `release-assets.yml` would publish every 2023 collision's index,
  outcome and scores (`lightgbm_validation_predictions.parquet`, and the baselines' file). Anyone
  can rebuild them from the public code and data, but a release would hand them over ready-made.
  The owner is to decide whether to publish them with the index, without it, or not at all. A
  release would also publish the processed and feature tables, so leaving out the index alone may
  not prevent matching; this is not tested.
- v0.2.0 (#66, #50): paused by the owner on 2026-12-12. Release-please adds each merge to #50,
  so the first release will hold the M3 work merged by then, still labelled 0.2.0.
- Dependabot #117, #122, #143, #144, #146, #170, #171 and #190: left untouched until the owner
  decides. #170 and #171 replaced #147 and #145 on 2026-12-27, and #174 replaced #148 on 2026-12-28.
  After #189's merge on 2026-12-30, Dependabot replaced #174 with #190, for its other five tools.
  Since M4 there are also #198 and #202 to #204, for `api/`. #146, #203 and #204 propose the same uv image, which has to
  change in all three Dockerfiles at once (CONTRIBUTING).
  Dependabot itself closed #118 and #119 on 2026-12-16, superseded by #123 and #124, and closed those
  two on 2026-12-23, the day it opened #146 and #148 for the same updates. #122 (scikit-learn
  1.10.0) would rerun the search. Since #132's merge, it would also stop
  `freeze_baseline_thresholds` locally, since the frozen baselines were fitted with 1.9.1. On CI,
  the job now stops at the stale `dvc.lock`; with an updated lock, the reproduction check would flag
  the version in `baselines_thresholds.json`. Committing
  a rerun of `validate_baselines` (the baselines refit on 2019 to 2022, their calibrators on
  2023) is the owner's decision (ADR-0021's history).
- `release-assets.yml` builds a release by running the same pipeline, with a 60-minute limit of
  its own. K8 raised only `ml-pipeline.yml`'s. The same 24 of 30 stages took 48 min 29 s on #155 and
  65 min 51 s on `main` just after, so the machine decides, and a run like the second would fail a
  release build. Since then the 12 latest full runs took 72 to 106 min, so a release build cannot
  finish within its limit. It needs a decision before the first release.
- A test that can fail on a loaded machine: `test_borderline.py`'s
  `test_each_collision_gets_its_own_rows_whatever_their_order` once took 208.61 ms against
  Hypothesis's 200 ms deadline in a full local run (2026-12-22), and 301.34 ms in another, with
  eight groups of tests at once (2026-12-23). It passes alone and on CI. It has no issue yet.
- "Reproduce the pipeline" as a required check: a ruleset change, the owner's. #120's two
  observations are made (ADR-0004): a docs-only pull request skips the job, and a failed change
  detection runs it. Its policy tests (#167) forbid `continue-on-error` on every step of the check
  and, by the owner's decision, pin what leads to its verdict. ADR-0004 gives examples of edits that
  they would still miss.
- H: the DagsHub account and token, and where the token is kept (#67).
- #104's two questions:
  - should the build's dependency hashes be judged against the commit, not just listed?
  - should the verifier require a checkout *at* the tag?
- The scratch worktrees: nothing is deleted until the owner approves it.
- Left from #16, each the owner's to decide:
  - `freeze_baseline_thresholds`: its scikit-learn error message says "refitting them on the
    validation year", where `validate_baselines` refits the baselines on 2019 to 2022 and
    their calibrators on 2023; and `md5()` is now used only by the tests. The stage's code is
    one of its dependencies in `dvc.yaml`, so changing either reruns the stage on 2023, which
    ADR-0021 ("Protecting 2023") allows only to fix a bug, with a test that would catch it, or
    if every output comes out byte for byte identical;
  - the registry: a stronger check that the refit's record it reads at the source is the
    file `validate_lightgbm` read, by the MD5 `dvc.lock` records, in place of the trial,
    rounds and weighting compared now. The same goes for `borderline_lightgbm` (#17);
  - `make track`: `EXTRA_RECORDS` could add `lightgbm.json` to the frozen model's MLflow
    run, since its hyperparameters come from that file, and to the borderline model's.
- A question from #110's review: whether a second job named `pip-audit` or `CI OK`, in any
  workflow, could satisfy a required check is unverified. A policy test could forbid such a
  name outside its own job. The gap predates #110.

### Release checklist (from v0.2.0; ADR-0016)

After release-please creates a release:
- check that the dispatched "Release assets" run passed; if it failed, re-dispatch it by hand
  with `gh workflow run release-assets.yml --ref <tag> -f tag=<tag>`;
- download the assets into an empty directory (`gh release download <tag> --dir <dir>`),
  and run `python -m goldenhour.release_assets <dir> --commit <tag>` in a checkout that has the
  tag (#99). Against the tag's commit, it checks the checksums, that no unexpected file,
  subdirectory or link is present, `SOURCE_COMMIT`, the build's `dvc.lock`, the published
  reports by ADR-0015's rules at the commit's tolerance, and that no row is from a sealed year
  or lacks a year. It never unpickles anything. It passed on the dry run's download (run
  48583494665, commit `a6ef252`);
- #16 froze the models for the test run: `lightgbm_frozen.pkl` holds the five seeds with
  their calibrators and thresholds, registered as `frozen` (#133); #129 added it and its 2023
  predictions to the assets. `lightgbm.pkl` stays the uncalibrated first-seed refit
  (ADR-0019), a candidate;
- #17 froze the sensitivity model with the borderline tier: #139 added
  `lightgbm_borderline_frozen.pkl` to the assets, with its calibrator and thresholds;
- #72 (#136) added the borderline table to the assets, as `borderline_features.parquet`.

### Blockers and open items

- **The run's private folder, `data/test_run`,** holds the saved predictions of 2024. The metrics cannot be
  computed again without it and the run's private log, `.git/goldenhour-test-run`. Both have a private backup
  since 2026-12-30 (ADR-0028): one file on the owner's computer, whose 22 files have the same hashes as the
  originals. The owner says that they also made a copy off the computer; it has not been checked. Never publish,
  change or delete either folder or the backup.
- **CI's restored download has not run yet** (ADR-0030, amended). It runs only if no raw data are saved for the
  committed manifest: GitHub may delete them once they are unused for 7 days, and any change to
  `data/manifest.json` asks for new ones. The run's report then says "downloaded from DfT". How long the
  download takes there is not known. The pipeline's job has taken up to 106 of its 120 minutes without it, so
  such a run could be stopped by the limit. The data are saved before `dvc repro`, so a rerun of the same pull
  request would find them, and every run would once `main` has saved them. A release build saves nothing.
- **Do not run the pipeline at a commit from before ADR-0030, rerun an old run on GitHub, or approve one
  that has been waiting since before the merge of #177** (2026-12-28, 21:38 UTC). They use the old code,
  which also reads DfT's table with 2024's national totals. For the waiting runs this is inferred, not
  tested: a run keeps the commit it was
  created for. On that day there were 42 of them, all on release-please's branch (#50).
- **Do not run the pipeline at a revision before `593a2b7` (#71).** Its `reference` stage
  stores RAS0101 as published, 2024's national totals included.
- **Dependabot alert #1 is closed:** GHSA-w8v5-vhqr-4h9v / CVE-2025-69872 (the same advisory as SECURITY.md's
  PYSEC-2026-2447), on `diskcache` ≤ 5.6.3, which DVC brings. GitHub marked it as fixed on 2026-12-30 at 20:56
  UTC, after the merge of DVC 3.68.0 (#189). Nobody dismissed it. The fix is in `dvc-data` 3.18.5; the locked
  `diskcache` 5.6.4 is only outside the advisory's range. `tests/test_dvc_cache_pickles.py` checks the fix. The
  same releases fix a second flaw, GHSA-q99v-x3gx-qh5f (SECURITY.md), so a DVC remote (#67) no longer has to wait
  for them. #68 is closed.
- **The exception for PYSEC-2026-2447 is removed** from `security.yml` (owner, 2026-12-30: "Remove it"). It
  covered nothing any more. If the advisory is extended to 5.6.4, `pip-audit` now fails on every pull request
  until it is assessed again. SECURITY.md keeps the reasons and the protection that stays, in "DVC's cache
  folder": still use `make repro` (or set `DVC_SITE_CACHE_DIR`).
- **Accepted risks (owner, 2026-12-22, #141):** two advisories with no fixed release, documented
  in SECURITY.md. They failed `pip-audit` on #140 and would have on every pull request.
  - CVE-2026-92786, `lightgbm` 4.7.0 (Dependabot alert #2, high): a crafted model file can
    corrupt memory. Load only models this project trained, after checking their hash. Reassessed
    in #18's parts 1 and 3 (2026-12-23): the exposure is unchanged. Part 3 is the first to load
    frozen LightGBM models from their files, each only after its MD5 matches `dvc.lock`. Reassessed
    for the export (#22, 2026-12-31), and for the API and its first deployment (#23 and #25,
    2027-01-01): the exposure is unchanged. Reassess it again before the API is open to the public
    (M6) and at every milestone STOP.
  - CVE-2026-137940, `pillow` 13.0.0 (Dependabot alert #3, medium): a crafted image can crash
    `ImageMath`, which nothing here uses. The fix is due in 13.1.0, planned for 2027-01-02. The
    owner keeps 13.0.0 all the same (2026-12-28): the upgrade waits for a technical requirement.
    SECURITY.md lists the conditions; reassess it at every milestone STOP (last on 2027-01-02,
    at the end of M4: `ImageMath` is still named by Pillow's own module only, and the API does not
    install Pillow).
- **`pip-audit` is a required check (owner, 2026-12-11):** the `main` ruleset requires it beside
  `CI OK`. A PR whose own audit fails cannot merge until the cause is handled (ADR-0017,
  "pip-audit as a required check"):
  - a fixed version exists: update the package (one exception since 2026-12-28, decided by the owner:
    Pillow stays at 13.0.0);
  - no fix: the owner decides; an accepted advisory gets its ID in `ACCEPTED_ADVISORIES` and a
    section in SECURITY.md, in one PR;
  - a new `orjson` advisory: assess it for `meteorjson` (SECURITY.md, "Advisories inherited from
    orjson");
  - a package that cannot be audited: fix the lock;
  - an outage of PyPI (advisory data or downloads), OSV, GitHub Actions or the download of uv
    (Astral's mirror, GitHub Releases as fallback): rerun the job once the service is back, or
    start a new run if none exists. There is no bypass. During a GitHub Actions outage, wait.
    For a PyPI or OSV outage, only the owner, or someone acting on their explicit
    authorisation, may lift the requirement: record it here with the dates and the PRs merged
    meanwhile, restore it, then dispatch the Security workflow on `main`;
  - a pass is not re-checked when an advisory is published later: before merging a PR whose
    audit ran on an earlier day, rerun it.
- **`orjson` replaced by `meteorjson` (#110, ADR-0017):**
  - since the update of DVC (#68), DVC's own packages use `meteorjson`, and the import hook is gone;
  - `meteorjson` is a fork that Trail of Bits maintains only until 2027-05-31; decide the exit
    by 2027-05-01;
  - reassess at every milestone STOP, and whenever either pip-audit step fails, a new `orjson`
    or `meteorjson` release appears, `dvc-data` or `sqltrie` drop `meteorjson`, or CVE-2026-120505
    is published (SECURITY.md, "Advisories inherited from orjson").
- **Unconfirmed until later:**
  - release-please end to end. ADR-0003's mechanism did not work as designed. On #50 the
    dispatched CI passed and its `CI OK` check is on the head commit, but the PR does not show
    it and stays blocked, while GitHub's `pull_request` runs for the bot's PR await a
    maintainer's approval. #66 lists the steps and fallbacks, each to be authorised by the
    owner; they now apply to v0.2.0, the first release (#100). ADR-0003 is amended after it.
    Release PRs will usually need "Update branch" before merging (ADR-0004). They now also need
    a passing `pip-audit`. The release workflow dispatches only `ci.yml`, so the Security
    workflow's run is approved, or the workflow is dispatched on the release branch (ADR-0017).
    #66's steps 1, 5 and 7 have included `pip-audit` since 2026-12-12. release-please rebuilds
    #50 from `main` after each `docs`, `feat` or `fix` merge, and has after others too;
    otherwise "Update branch" (#66, step 3) brings `main` in. Either way its lock is then
    `main`'s, which has no `orjson`. Its Security run is among the `pull_request` runs awaiting
    approval, so it has no `pip-audit` result yet;
  - SHA-pinning enforcement on Dependabot's own workflows (Release and Scorecard ran with it);
  - the full dev container in a Codespace.
- **Owner decision, optional:** protect the `badges` branch with a ruleset (no deletion, no
  force push). See ADR-0004, Consequences.
- **Local tooling:**
  - `pnpm` is not installed (the npm registry is unreachable from the Claude Code sandbox; it
    is needed from M5);
  - no `make` on Windows.

### Decisions

- ADR-0001: MADR for decisions.
- ADR-0002: M0 scope and deviations from the spec.
- ADR-0003: release-please with `GITHUB_TOKEN` and dispatched CI.
- ADR-0004: repository settings after the M0 review.
- ADR-0005: STATS19 sources, filtered while streaming; the 2024 seal.
- ADR-0006: the label is KSI as recorded, with the reporting regime as a feature (owner, with
  conditions).
- ADR-0007: the call-time feature allowlist (owner, 2026-12-07; the regime in a `reporting`
  group).
- ADR-0008: the population excludes self-completion reports and self-reported codes (owner).
- ADR-0009: the data guide's defects, listed and handled explicitly (owner, 2026-12-07).
- ADR-0010: DfT's adoption dates read from its HTML guide, pinned by content, used as published
  (owner, 2026-12-07, with the deviation from "no scraping" documented).
- ADR-0011: the feature table, from DfT's 2024-format columns, with one gate per model call
  (owner, 2026-12-10, with questions (a) and (b) decided; protocol 1.3).
- ADR-0012: the baselines, with median imputation for the logistic regression (owner,
  2026-12-10).
- ADR-0013: calibration, Platt on logit(p) and a gate-made input (owner, 2026-12-10).
- ADR-0014: reporting on the validation year (owner, 2026-12-10).
- ADR-0015: what a CI rerun must reproduce, and where CI gets the raw data (owner,
  2026-12-10).
- ADR-0016: release assets from a dispatched workflow that publishes one reproduced build (owner,
  2026-12-10, option (a) at the M2 STOP). Spec §7's workflow table is amended to match, and
  ADR-0003's consequence is superseded on this point.
- ADR-0017: `orjson` replaced by `meteorjson`, and pip-audit run on exactly the locked set
  (owner: chose the replacement on 2026-12-11, accepted on 2026-12-12; merged in #110).
  `pip-audit` is a required check (owner, 2026-12-11), with an exception process for advisories
  without a fix and for outages. On 2026-12-28 the owner added one exception: Pillow stays at 13.0.0
  even once a fix is released.
- ADR-0018: LightGBM as the main model, with a fixed search space (owner: no CatBoost and no
  optional enrichment at the M3 GO; accepted on 2026-12-16, #121).
- ADR-0019: one search, then refits with and without class weighting, chosen on 2023 (owner:
  option B; accepted on 2026-12-16, #125).
- ADR-0020: the model registry and local MLflow tracking (owner, accepted on 2026-12-18, #126).
- ADR-0021: LightGBM's five seeds, their calibration and the thresholds frozen from 2023
  (owner: #16's plan and D1 to D4 approved on 2026-12-18; accepted on 2026-12-19, #129).
  Amended on 2026-12-23: byte-identical reruns are allowed (owner, #18).
- ADR-0022: the borderline features in their own stage and table (owner, 2026-12-20, #136).
- ADR-0023: #17's analyses of the frozen LightGBM (owner: E3 to E7, 2026-12-20, #137).
- ADR-0024: #18's subgroups, SHAP, missed KSI and decision curve (owner: K1 to K8, 2026-12-23).
- ADR-0025: the label sensitivity analyses S1 to S4 and the key secondary analysis (owner: the plan
  for #61 and its seven choices, 2026-12-24).
- ADR-0026: the fatal-only secondary model on 2023 (owner: the plan for #19 and its six choices,
  2026-12-24).
- ADR-0027: excess severity by place (owner: the plan for #20 and its seven choices, then two changes
  before any result, 2026-12-25).
- ADR-0028: how the single test run is approved, run once and recorded (owner: the plan for #21 and its
  eight choices, 2026-12-25).
- ADR-0029: when CI may stop or skip the full pipeline (owner: the two changes and their conditions,
  2026-12-28, #172; accepted with the merge of #173).
- ADR-0030: no rerun downloads DfT's files before STOP 2 (owner: what counts as access to 2024, and the
  local build of the proposal, 2026-12-28; accepted with the merge of #177). Amended on 2026-12-30: the raw
  data may be downloaded again (owner, STOP 2).
- ADR-0031: one impossible vehicle age, 2023, is accepted for 2024 only (owner; accepted with the merge of
  #183, 2026-12-29). It is a deviation from the protocol, reported with the results.
- ADR-0032: the API gets the frozen model as checked text files, kept in git (owner: M4's choices 3, 6 and 8
  and its conditions, 2026-12-31; accepted with the merge of #196, 2027-01-01).
- ADR-0033: the API is a small project of its own, and starts only with the approved model (owner: M4's
  choices 1 and 2 and its conditions 4 and 5, 2026-12-31; accepted with the merge of #197, 2027-01-01).
- ADR-0034: what the triage route takes and answers, and how its answers are checked (owner: M4's choices 4 to 6
  and its conditions 1, 4 and 5, 2026-12-31; the rest was merged with #200).
- ADR-0035: the API runs in a container on Vercel's free plan, in a project of its own (owner: M4's choice 7
  and "no cost", 2026-12-31; the rest accepted with the merge of #201, 2027-01-02).

## Test-set evaluation log

**2024 was evaluated once, on 2026-12-30,** in the run `test-2024-run-2` (at the end of this section). No
model had seen it before. Until the first test run, on 2026-12-29, no 2024 collision, vehicle or casualty
record had been stored or analysed. Its rows passed
through the download stream (DfT's only files with 2019-2020 also contain 2024) and were discarded
unstored, uncounted and unlogged (ADR-0005). The one exception is removed (item E, #65). Until
then, DfT's RAS0101 table was stored as published, 2024's national totals included: in
`data/reference/ras0101.ods` with its DVC cache copy, and in a scratch directory outside the
repository, where it was downloaded on 2026-12-02 to pin its hash. The code dropped the 2024 row
on reading, and no 2024 total was printed, logged or used: pattern scans of the session
transcripts (2026-12-07) and of the session and subagent transcripts (2026-12-08) found none.
Since #65 only the unsealed years' rows are stored. The repository's copies are deleted, and
the scratch copy was deleted on 2026-12-08 with the owner's approval (CLAUDE.md rule 5). Sweeps
of the C: and D: drives by size and MD5 then found no other copy; folders they could not read
were not searched. The sweeps matched files by size and MD5 only; no file's content was parsed
or displayed.

**The owner's ruling of 2026-12-28.** Streaming and discarding 2024's records also counts as access,
its national totals included, and is not authorised. By this definition, 2024 had been accessed in
passing:
- **Its collision, vehicle and casualty records**, whenever DfT's complete files were downloaded.
  Locally that was on 2026-12-02 and 2026-12-03. On CI it was last on 2026-12-10, when the cache still
  in use was saved. The owner had accepted this on 2026-12-02 (ADR-0005).
- **Its national totals** (RAS0101), whenever the `reference` stage ran. Locally that was until
  2026-12-08. On CI it was in every full run from before ADR-0030, the last of which started on
  2026-12-28 at 13:55 UTC. The owner had accepted this at the M1 STOP (item E). The M3 GO of 2026-12-12
  then said that nothing downloads 2024 before STOP 1. The stage was not changed to match, and it ran in
  more than 100 CI jobs after that date.

The stages dropped the rows of 2024's collisions, vehicles and casualties in memory and wrote only the
unsealed years. For the national totals, this holds since #65. Before that, the stored RAS0101 table
still held 2024's totals (above), and the code that read it dropped that row. The ML pipeline workflow
was paused on the day of the ruling, until ADR-0030 was merged the same day (#177). No rerun of a commit
that has it downloads these files before STOP 2. On 2026-12-30, at STOP 2, the owner allowed future pipeline
downloads on conditions ("Decided at STOP 2" above).

The test set is evaluated exactly once, at the M3 final evaluation STOP, and that run is
logged here.

**`test-2024-run-1`, 2026-12-29: stopped before scoring.** The owner approved it at STOP 1 and started it,
on commit `f57d7d7`.
- It started at 15:02 UTC and fetched the three tables of 2024: 100,927 collisions, 183,514 vehicles and
  128,272 casualties. It also fetched DfT's national totals for 2024 (RAS0101). The SHA-256 of DfT's files
  are those of the training data's release. The rows and the totals are stored in `data/test_run`, which
  git ignores. The run stopped before comparing the totals with the rows. It did not display them, and
  Claude Code has not looked at them (a search once read the file with the totals, below).
- It stopped at 16:51 UTC, because one contract failed: `vehicle.age_of_vehicle: integer_in_range, 26 rows`.
  Nothing was scored, so the single evaluation is not used up.
- With the owner's permission, Claude Code then opened one private file, the list of failures. All 26 rows
  have the value 2023, which is no vehicle's age and almost certainly an error in DfT's published file. No
  other 2024 record was opened.
- **Deviation from the protocol (§10):** ADR-0031 changes a contract after 2024 was fetched. It accepts this
  exact value, in this column, for 2024 only. No model, label or exclusion rule reads the column. The ADR
  lists what was learned about 2024, and the checks that had not run then.
- The run's log was committed with the results of the second run, not before: the command takes a committed
  log as a finished run (ADR-0028).

**`test-2024-run-2`, 2026-12-30: the single evaluation, finished.** The owner approved it ("Go for run 2",
#184) and started it. It scored 2024 once, and 2025 in the same run, with every model, calibrator and
threshold frozen from 2023. The single evaluation is used up: no model is ever asked to score 2024 again.

| What | Value |
|---|---|
| Commit | `dcb6456211ba1679ffa3c160d491e9af2dd4aa75` |
| Approval | [`M3-stop1-approval.yaml`](milestones/M3-stop1-approval.yaml), with the SHA-256 of the 16 files that the command checked |
| Models: LightGBM's five seeds | `models/lightgbm_frozen.pkl`, SHA-256 `41891e663e223fcfaae02a9ec5cc1cd7c593c68023bce7f607e551e3f39f8885` |
| Models: the baselines | `models/baselines.pkl`, SHA-256 `d02afcf4ae9a722d83b87e5a2c62435586132b4a4157b1b181751dc6a42ed36b` |
| Thresholds, as the run saved them (private) | SHA-256 `3f6ef7e72565060455d5cadb6a5629d0ff174ae6268279937cf5357951e302ba` |
| Data: the record of DfT's files and of 2024's rows | SHA-256 `56814d16d560ba20477df47f5f4bad25a0b867a06c35e2e4d061792dd9079eff`, the same in both runs |
| Data: 2024's features, and its outcomes | SHA-256 `a9e295ff4b3420a6304dcaf4d9261b6a162c29d7e570cf7aa054b0b5d9032e75` and `9a2170fa48b4f4cac4d1498b98e526bb1490d38c03b088a5855fcb3591465ac3` |
| Predictions of 2024, of 2025, and with S4b's dates (all private) | SHA-256 `9e0b33477a3d1c3f29612336700d48131edc7fb344a53d5c9f680aa1cace6702`, `0e8dde8d018b088236656d0e090e8d12a01e5c02bba2f1888354babb47641d98` and `61c9c71e1ce77510aa044693da7db146400302eb3a536ea4f736c5a3a7889917` |
| Data: 2025's features | `data/features/collisions.parquet` and `borderline.parquet`, by the hashes in the approval |
| Full metrics | [`metrics.json`](../reports/test_run/metrics.json), SHA-256 `a62421fb7448b5ece6cff04779a64e56e5035ec67d344ac9c2892bff05156a03` |

- **Course.** It started at 00:11 UTC, on the copy of 2024 that the first run had stored, after checking it
  against the log. Scoring began at 00:12 and every prediction was saved by 00:13. The metrics were recorded
  at 02:14.
- **Checks in the run.** Every contract passed, those that the first run had not reached included, and the
  counts equalled DfT's totals for the year; the run stops otherwise. The metrics were computed twice with the
  same result. By the command's own output, an independent implementation agreed with 5,409 numbers: the
  estimates, the sizes and the interval of the primary comparison. It did not compute the other intervals, and
  it started from the same loaded files (ADR-0028).
- **Checks after it.** Claude Code checked the published files against the log's hashes, without running or
  opening anything private. They hold summaries only, and no collision identifier.
- **A search that read private files, 2026-12-30.** After STOP 2, while gathering evidence for closing M3, Claude
  Code searched the project folder for three published results (0.0771, 0.343 and 0.464) and forgot to leave out
  the run's private files. It was not authorised.
  - **What was read.** The search left out the owner's `evidence/` folder, and covered files ending in `.md`,
    `.json` and `.yaml` only. That is 14 private files: the nine steps of the private log, which the published
    log repeats; and five in `data/test_run`: `computed.json` and the kept copy of the metrics,
    `thresholds.json`, `contract_failures.json`, and `fetched.json`, which holds DfT's national totals for 2024.
    By the owner's ruling of 2026-12-28, reading those totals is an access to 2024.
  - **What was shown.** The names of the files that matched: the two copies of the metrics and `thresholds.json`.
    None of their content was shown, and no file was changed.
  - **What was not read.** The rows of 2024, the features, the outcomes and the predictions are `.csv` and
    `.parquet` files.
  - **Effect on the results: none.** The evaluation was finished and published, and every model was frozen.
  - The owner was told in the same session, at first with too low a number (five files); the reviewer subagent's
    questions led to the full count.
- **The backup, 2026-12-30.** At the owner's request ("Make the zip"), Claude Code packed the 22 private files of
  the run into one file and compared their hashes. This read all of them, the rows of 2024 and DfT's national
  totals included. None of their content was shown, no original was changed, and nothing was computed from them
  but the hashes.
- **Deviation from the protocol (§10):** one data contract had been changed after 2024 was fetched. The value
  2023, an impossible vehicle age, is accepted in 26 vehicle rows of the 2024 data (ADR-0031, accepted with
  the merge of #183). The rows belong to collisions of 2024. No model, label or exclusion rule reads the
  column. The generated tables do not mention it, because they are made from the metrics only.
- **How to read it.** Recorded KSI reflects both injury severity and how each police force records it, so a
  better score is not automatically a better identification of severe injuries (protocol §3). The README and
  the generated report give the other limits.
- **Not reproducible by CI,** because a second evaluation is what the protocol forbids (ADR-0028). The
  predictions stay private, and their hashes above let a later copy be checked.
- **From now on,** nothing about a model may change, and any later analysis of 2024 is post hoc (protocol §10).

The generated report, [`results.md`](../reports/test_run/results.md), holds every table and how to read them.
The lines below are copied from it unchanged, and a test checks them.

**The primary comparison (protocol §7).** On 2024, when each flags the top 20% of the collisions, LightGBM's KSI recall minus the rule heuristic's is 0.0771 (0.0727 to 0.0817). This interval is entirely above 0, so by the protocol's rule **the model beats the heuristic**. Every other comparison below is descriptive.

2024, the test year (79,096 collisions, 22,769 KSI):

| Metric | Prior rate | Rule heuristic | Logistic regression | LightGBM (first seed) | LightGBM, 5 seeds, mean ± sd |
|---|---|---|---|---|---|
| PR-AUC | 0.288 (0.285 to 0.291) | 0.369 (0.363 to 0.374) | 0.429 (0.422 to 0.436) | 0.464 (0.457 to 0.471) | 0.463 ± 0.0003 |
| ROC-AUC | 0.500 (0.500 to 0.500) | 0.595 (0.591 to 0.599) | 0.653 (0.649 to 0.657) | 0.675 (0.670 to 0.678) | 0.674 ± 0.0002 |
| Recall at 10% | 0.100 (0.100 to 0.100) | 0.150 (0.147 to 0.154) | 0.181 (0.177 to 0.185) | 0.198 (0.194 to 0.202) | 0.198 ± 0.0003 |
| Recall at 20% | 0.200 (0.200 to 0.200) | 0.266 (0.263 to 0.270) | 0.323 (0.318 to 0.328) | 0.343 (0.339 to 0.348) | 0.343 ± 0.0007 |
| Recall at 30% | 0.300 (0.300 to 0.300) | 0.382 (0.379 to 0.386) | 0.444 (0.439 to 0.450) | 0.464 (0.459 to 0.470) | 0.463 ± 0.0006 |
| Precision at 10% | 0.288 (0.285 to 0.291) | 0.433 (0.423 to 0.443) | 0.522 (0.511 to 0.532) | 0.571 (0.559 to 0.583) | 0.570 ± 0.0010 |
| Precision at 20% | 0.288 (0.285 to 0.291) | 0.383 (0.378 to 0.389) | 0.465 (0.457 to 0.473) | 0.494 (0.486 to 0.503) | 0.493 ± 0.0010 |
| Precision at 30% | 0.288 (0.285 to 0.291) | 0.367 (0.362 to 0.372) | 0.426 (0.420 to 0.433) | 0.445 (0.440 to 0.452) | 0.445 ± 0.0006 |
| Brier score | 0.205 (0.204 to 0.206) | not a probability | 0.193 (0.191 to 0.194) | 0.188 (0.187 to 0.189) | 0.188 ± 0.0000 |
| Log loss | 0.600 (0.598 to 0.603) | not a probability | 0.571 (0.567 to 0.574) | 0.559 (0.556 to 0.563) | 0.559 ± 0.0001 |
| Calibration intercept | 0.046 (0.032 to 0.062) | not a probability | 0.112 (0.097 to 0.129) | 0.064 (0.049 to 0.081) | 0.065 ± 0.0012 |
| Calibration slope | undefined | not a probability | 0.901 (0.875 to 0.927) | 0.923 (0.899 to 0.946) | 0.922 ± 0.0019 |
| ECE | undefined | not a probability | 0.021 (0.018 to 0.024) | 0.013 (0.011 to 0.016) | 0.014 ± 0.0005 |

| Comparison | Metric | Difference |
|---|---|---|
| LightGBM minus rule heuristic | Recall at 20% | 0.0771 (0.0727 to 0.0817) |
| LightGBM minus rule heuristic | PR-AUC | 0.0951 (0.0901 to 0.1003) |
| LightGBM minus logistic regression | Recall at 20% | 0.0206 (0.0171 to 0.0244) |
| LightGBM minus logistic regression | PR-AUC | 0.0350 (0.0316 to 0.0383) |

2025, the robustness check (78,143 collisions, 23,783 KSI):

| Metric | Prior rate | Rule heuristic | Logistic regression | LightGBM (first seed) | LightGBM, 5 seeds, mean ± sd |
|---|---|---|---|---|---|
| PR-AUC | 0.304 (0.301 to 0.308) | 0.386 (0.380 to 0.391) | 0.447 (0.441 to 0.454) | 0.475 (0.469 to 0.482) | 0.475 ± 0.0002 |
| ROC-AUC | 0.500 (0.500 to 0.500) | 0.594 (0.590 to 0.598) | 0.651 (0.647 to 0.655) | 0.668 (0.664 to 0.672) | 0.668 ± 0.0002 |
| Recall at 10% | 0.100 (0.100 to 0.100) | 0.149 (0.146 to 0.152) | 0.178 (0.175 to 0.182) | 0.192 (0.189 to 0.196) | 0.192 ± 0.0001 |
| Recall at 20% | 0.200 (0.200 to 0.200) | 0.264 (0.261 to 0.267) | 0.319 (0.314 to 0.323) | 0.335 (0.330 to 0.340) | 0.336 ± 0.0005 |
| Recall at 30% | 0.300 (0.300 to 0.300) | 0.380 (0.376 to 0.383) | 0.441 (0.436 to 0.446) | 0.459 (0.453 to 0.464) | 0.458 ± 0.0006 |
| Precision at 10% | 0.304 (0.301 to 0.308) | 0.454 (0.443 to 0.464) | 0.543 (0.531 to 0.554) | 0.585 (0.575 to 0.597) | 0.585 ± 0.0004 |
| Precision at 20% | 0.304 (0.301 to 0.308) | 0.402 (0.396 to 0.408) | 0.485 (0.477 to 0.493) | 0.510 (0.502 to 0.518) | 0.511 ± 0.0007 |
| Precision at 30% | 0.304 (0.301 to 0.308) | 0.385 (0.380 to 0.390) | 0.448 (0.441 to 0.454) | 0.465 (0.459 to 0.472) | 0.465 ± 0.0006 |
| Brier score | 0.212 (0.211 to 0.214) | not a probability | 0.199 (0.197 to 0.200) | 0.195 (0.194 to 0.197) | 0.195 ± 0.0000 |
| Log loss | 0.616 (0.613 to 0.619) | not a probability | 0.585 (0.581 to 0.588) | 0.576 (0.573 to 0.580) | 0.576 ± 0.0001 |
| Calibration intercept | 0.125 (0.110 to 0.140) | not a probability | 0.087 (0.070 to 0.102) | 0.100 (0.083 to 0.115) | 0.101 ± 0.0013 |
| Calibration slope | undefined | not a probability | 0.871 (0.845 to 0.897) | 0.886 (0.862 to 0.909) | 0.887 ± 0.0016 |
| ECE | undefined | not a probability | 0.018 (0.015 to 0.021) | 0.019 (0.016 to 0.022) | 0.019 ± 0.0002 |

| Comparison | Metric | Difference |
|---|---|---|
| LightGBM minus rule heuristic | Recall at 20% | 0.0709 (0.0664 to 0.0755) |
| LightGBM minus rule heuristic | PR-AUC | 0.0897 (0.0847 to 0.0945) |
| LightGBM minus logistic regression | Recall at 20% | 0.0163 (0.0127 to 0.0203) |
| LightGBM minus logistic regression | PR-AUC | 0.0281 (0.0246 to 0.0315) |
