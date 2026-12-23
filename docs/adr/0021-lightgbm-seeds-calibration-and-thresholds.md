---
status: accepted
date: 2026-12-18
decision-makers: project owner (#16's plan and its decisions D1 to D4 approved on 2026-12-18; accepted on 2026-12-19 knowing the results, #129); Claude Code (proposed in #16)
---

# LightGBM's five seeds, their calibration, and the thresholds frozen from 2023

## Context and Problem Statement

Issue #16 completes the primary model on the validation year (2023). The protocol fixes most of
it:

* every stochastic model is trained with the five seeds of `params.yaml`; the first seed's model
  is the primary model, reported with its intervals, and the mean ± sd across seeds is shown
  next to it (§7);
* every probabilistic model is calibrated on 2023: isotonic against Platt by cross-fitted log
  loss, the winner refit on all of 2023 (§5, implemented by ADR-0013);
* the fixed thresholds are the 2023 risk quantiles that flag 10, 20 and 30% of the collisions,
  with the cut-off score and its tied fraction carried over unchanged (§6);
* every model, calibrator and threshold is frozen from 2023 for the single test run (§10).

The spec adds priority levels P1/P2/P3 to the triage API, with "thresholds from validation"
(spec §5, `POST /v1/triage`). Neither document defines the levels.

The protocol leaves open:

* whether each seed's calibrator is chosen by the rule, or one method is used for all seeds;
* which thresholds define P1, P2 and P3;
* whether the baselines' thresholds are frozen now or at the test run;
* which numbers the stage reports and checks, and what it writes.

This ADR fixes them before the stage first reads 2023, as ADR-0019 did for the class weighting.

## Decision Drivers

* Protect 2023 (the M3 GO's second boundary): the only choice the stage makes from 2023's
  outcomes is the protocol's calibrator rule. Nothing is tuned to improve a 2023 result.
* Keep the search's inputs untouched (option C, ADR-0015). `boosting.py`, `metrics.py`,
  `validation.py`, `gate.py`, `params.py`, `params.yaml` and the allowlist are not changed, so
  neither the search nor the baselines rerun.
* Reuse M2's calibration (ADR-0013) and reporting (ADR-0014) unchanged, so LightGBM and the
  baselines are measured the same way.
* 2024 stays sealed: the stage reads the training and validation years only.

## Considered Options

* **D1, the calibrator of seeds 1 to 4:** (a) each seed's calibrator is chosen by the protocol's
  rule; (b) every seed uses the method chosen for the first seed.
* **D2, the priority levels:** (a) P1 is the top 10% of 2023's calibrated risk, P2 the next 10%
  (10 to 20%), P3 the rest; (b) three levels at 10, 20 and 30%, with a fourth for the rest;
  (c) levels at fixed probabilities, chosen by judgement.
* **D3, the baselines' thresholds:** (a) frozen now, in a separate stage that loads the frozen
  baselines; (b) computed by the test-run command; (c) added to `validate_baselines`.
* **D4, `Boosting.fit` refusing a second fit** (from #121's review): (a) left out of #16;
  (b) done in #16.

## Decision Outcome

Chosen options: D1 (a), D2 (a), D3 (a) and D4 (a), the owner's decisions of 2026-12-18.

* **D1 (a)**, because the protocol calibrates "every probabilistic model" by the rule, and each
  seed's model is one. The method may then differ between seeds; each seed's method and both
  log losses are reported.
* **D2 (a)**, because it reuses two of the protocol's budgets, one of them the primary budget
  (20%) of the primary comparison. The 30% threshold is frozen for the protocol's secondary
  evaluation only. A fixed-probability scheme (c) would be a new judgement with no
  pre-specified basis.
* **D3 (a)**, because §10 freezes every threshold from 2023, the baselines' included, and doing
  it now lets the owner review them before STOP 1. Option (c) changes `validation.py`, an input of
  the search, so it would rerun the search.
* **D4 (a)**, because `boosting.py` is an input of the search (ADR-0019's consequences). Each seed
  here builds a new model.

### The stage `validate_lightgbm`

It runs `python -m goldenhour.evaluation.lightgbm_validation`.

**What it reads.**

* The feature table's training (2019–2022) and validation (2023) years only, through
  `read_years`, which fails on any other year.
* The refit's record (`reports/metrics/lightgbm.json`): the best trial's hyperparameters, its
  rounds, the weighting choice and the positive weight.
* The search's record: its best trial, which must be the one the refit's record names, and its
  config and seed, so that a LightGBM config or first seed that differs from the search's is
  refused, as the refit does.
* The baselines' saved 2023 predictions and metrics, for the comparisons and a check (below).

**Five seeds.**

* Each seed of `params.yaml`, in order, refits LightGBM through the gate on 2019–2022. It uses the
  best trial's hyperparameters and rounds and the refit's weighting choice (unweighted, ADR-0019).
  The settings come from the same function as the refit's, moved out of `compare` in `refit.py`.
  Only the seed differs between the five models. LightGBM derives its other seeds from it: the
  bagging, the feature subsampling, and the sample of rows (200,000 of the training years'
  363,917) from which it builds its histogram bins.
* The first seed's model must be the refit's model. The stage stops unless its 2023 PR-AUC equals
  the refit record's exactly. This checks it without loading `models/lightgbm.pkl`.
* No seed is chosen by its results. The first seed is the primary model because the protocol
  says so.
* The search (on 2022) and the refit used the first seed, so the hyperparameters and the number
  of rounds were chosen together with that seed's fits; seeds 1 to 4 reuse them. The first seed
  may therefore fit better than a typical seed would. The table states this, with the first
  seed's PR-AUC rank among the five (added after the review, below).

**Calibration (D1).**

* Each seed is calibrated by ADR-0013's code, unchanged. The method is chosen by pooled log loss
  over the 5 stratified folds, shuffled with the first seed. A tie within `TIE_TOLERANCE`, a
  relative tolerance, keeps Platt.
* The chosen method is refit on all of 2023. A Platt calibrator that reverses the ranking is
  refused, as for the baselines.
* The folds depend only on the outcomes and the seed, so they are the baselines' folds. The stage
  checks this against the baselines' saved folds.

**Thresholds (D2).**

* For each seed, the refit calibrator is applied to the seed's 2023 risk. `budget_cutoff` then
  gives each budget's cut-off probability and the fraction of the collisions tied at it that the
  budget flags (§6).
* No outcome is used. On 2023 the thresholds flag exactly each budget's share by construction,
  so no metric is reported at them on 2023 (ADR-0014).
* The priority levels:
  * **P1:** the collisions above the 10% cut-off.
  * **P2:** the collisions above the 20% cut-off that are not P1.
  * **P3:** the rest.
* A collision exactly at a cut-off is flagged with the tied fraction, which an expected-value
  metric can use but a single call cannot. Isotonic regression is a step function, so such ties
  are common if it wins. How the API assigns a level to a tied call is decided in M4, from the
  frozen cut-off and fraction.

**What it reports.** The same suite as the baselines (ADR-0014).

* **The first seed:**
  * every metric of §6 with its 95% interval: 2,000 resamples of the 2023 collisions with the
    first seed;
  * the ranking metrics from the uncalibrated score, and the probability metrics from the
    cross-fitted predictions;
  * the probability metrics before calibration, as a diagnostic.
* **Every seed:** the point estimate of every metric, its calibration method and both log losses,
  its before-calibration diagnostic, and its thresholds with the number of collisions at each
  cut-off.
* **Across the five seeds:**
  * each metric's mean and sample standard deviation (n − 1), shown next to the first seed's
    estimate;
  * the standard deviation measures the fitting randomness alone, with the data and the
    hyperparameters fixed. It is not a sampling interval.
* **Against the baselines:**
  * the first seed minus the heuristic, and minus the logistic regression, in KSI recall at 20%
    and in PR-AUC, each with a paired bootstrap interval over the same resamples;
  * descriptive, with no significance claim. The primary comparison is on 2024 (§7).
  * The baselines' scores come from their saved predictions, matched by `collision_index`. The
    stage checks that the labels and the folds are identical. It also checks that the heuristic's
    and the logistic regression's recomputed ranking intervals equal `baselines.json`'s, which
    shows the same rows and resamples were used.
* **Curves:** the first seed's calibration curve and decision curve, with the heuristic's rule,
  treat-all and treat-none (§6). The figures are #18's.

**What it writes.**

* Committed:
  * `reports/metrics/lightgbm_validation.json`, the metrics and thresholds (DVC metrics);
  * `reports/tables/lightgbm_validation.md`, generated from that file only;
  * `reports/metrics/lightgbm_curves.json`.
* DVC-cached:
  * `data/predictions/lightgbm_validation.parquet`: each seed's uncalibrated score and
    cross-fitted prediction per collision, with its key, label and fold;
  * `models/lightgbm_frozen.pkl`: the five models, their refit calibrators and thresholds, the
    priority levels, and LightGBM's and scikit-learn's versions. The class is defined in
    `goldenhour.models.frozen`, not in the stage that pickles it (as `FrozenBaselines` is).

### The stage `freeze_baseline_thresholds` (D3)

* It checks `models/baselines.pkl`'s MD5 against the one `dvc.lock` records for
  `validate_baselines`, and only then loads the file. The MD5 check guards against loading a
  pickle the pipeline did not write.
* It reads the validation year only.
* For the prior rate and the logistic regression, it applies each frozen model and its refit
  calibrator through the gate. For the heuristic, it uses the score with its frozen speed limit.
  It then fixes each budget's cut-off and tied fraction.
* It writes `reports/metrics/baselines_thresholds.json`, committed. `models/baselines.pkl` is not
  changed.

### Protecting 2023

* These rules are committed before any of the stages' code.
* The stages are developed and tested on synthetic data. Their first run on the real data is in
  the last commit of their pull requests, once, after the tests pass.
* After that run nothing is changed to improve a 2023 result. A rerun happens only to fix a bug,
  with a test that would have caught it. Both results are then recorded in this ADR's history.
  * **Amended on 2026-12-23 (owner, #18): identical reruns.** A rerun is also allowed when it is
    forced by a change that is not meant to alter results, such as a dependency update, a new
    function that these stages do not call, or code reorganised without changing what it
    computes. It counts only if every output comes out byte for byte identical on the development
    machine. Otherwise nothing is committed, and work stops for the owner. The same holds for
    every other stage that reads 2023: the EDA, the baselines (ADR-0012 to ADR-0014, and the
    history of 2026-12-19 below), the refit (ADR-0019) and #17's analyses (ADR-0023).
* The 2023 numbers are slightly optimistic, and the results table says so:
  * the weighting was chosen on 2023's PR-AUC (a gap of 0.0007, ADR-0019);
  * each calibrator's method is chosen on 2023.

  The test year gives the unbiased estimate.

### Pull requests

1. This ADR, the refactor of `refit.py`, `validate_lightgbm`, its tests and its single run.
   * `refit_lightgbm` reruns because `refit.py` changes. Its record and model must come out
     byte for byte identical, or work stops.
2. `freeze_baseline_thresholds`, its tests and its single run.
3. The frozen model's registration: an entry `lightgbm_frozen` with status `frozen` in
   `ml/configs/registry.yaml`, and a reader for its record in `registry.py` (ADR-0020). This
   pull request closes #16.
   * A pull request that changes a model cannot also promote it (ADR-0020), so this comes after
     the first one merges.
   * The `lightgbm` entry stays `candidate`: it is the same first-seed fit, without a calibrator.

### Consequences

* Good: every LightGBM number on 2023 comes from the protocol's rules, fixed before the run. The
  comparisons with the baselines use the same suite, rows and resamples.
* Good: CI keeps no DVC-cached output, so it reruns the new stage on every pipeline run. The
  reproduction check judges its committed outputs. This extends LightGBM's cross-platform check
  to the four new seeds, the calibrators and the thresholds.
* Bad: the stage reruns five LightGBM fits (the first seed's again, and four new ones) and a
  bootstrap on every pipeline run. Its runtime is
  measured locally and on CI before the merge. If the job nears its 60-minute limit, or an output
  does not reproduce, work stops and the owner decides (the M3 GO's fifth boundary).
* Bad: the method may differ between seeds (D1), so the across-seed spread of the calibration
  metrics includes the method choice.
* Neutral: P1/P2/P3 are fixed here; their tie rule for single calls is left to M4.

### Confirmation

Tests on synthetic data:

* the stage reads only the training and validation years;
* every fit and prediction goes through the gate;
* each seed's model uses the refit's settings with its own seed;
* the first seed's PR-AUC check stops the stage on a mismatch;
* each seed's calibrator is chosen by the rule, and the thresholds come from the refit calibrator
  without outcomes;
* the comparisons' alignment checks fail on a mismatched label, fold or interval;
* the mean ± sd uses the sample standard deviation;
* the table is generated from the metrics file alone;
* the frozen file holds what this ADR lists;
* the baseline thresholds' MD5 check refuses a changed file before loading it.

On the real data: CI's pipeline run; and, for the refactor of `refit.py`, `dvc.lock`'s
unchanged hashes of `lightgbm.json` and `lightgbm.pkl` after `refit_lightgbm` reruns.

## Pros and Cons of the Options

### D1 (b), the first seed's method for every seed

* Good: one method for all five seeds, so the spread across seeds reflects the fit alone.
* Bad: seeds 1 to 4 would not be calibrated by the protocol's rule.

### D2 (b), levels at 10, 20 and 30%

* Good: uses all three budgets.
* Bad: four levels where the spec names three.

### D3 (b), thresholds computed by the test-run command

* Good: no new stage.
* Bad: the thresholds would first appear in the single test run, unreviewed.

### D4 (b), the refusal in #16

* Good: closes #121's review item.
* Bad: any change to `boosting.py` reruns the search locally (55 to 59 minutes, once about 22;
  ADR-0015's amendment of 2026-12-15).

## More Information

* Protocol §5 to §7 and §10 (`docs/EVALUATION_PROTOCOL.md`, version 1.4).
* ADR-0013 (calibration), ADR-0014 (reporting), ADR-0015 (reproduction on CI), ADR-0018 (the
  search), ADR-0019 (the refit and the weighting), ADR-0020 (the registry).
* Issue #16; #18 draws the figures.

## History

* 2026-12-18 (`6d1fe9c`): the stage's first run on the real data, 4 min 40 s locally.
  * The first seed reproduced the refit's PR-AUC exactly.
  * The baselines' recomputed intervals equalled `baselines.json`'s.
  * Every seed chose Platt scaling.
* 2026-12-18, after the reviewer's pass: the table's text was corrected, with tests, and the stage
  was rerun once (4 min 40 s), as this ADR requires for any rerun.
  * The table now says that the first seed is also the search's seed, with its PR-AUC rank: 1 of
    5.
  * It says that a Platt-calibrated model's cross-fitted calibration intercept and slope, and
    here their spread across seeds, are close to 0 and 1 by construction.
  * It gives the number of collisions at each cut-off: one, at every cut-off of every seed.
  * The metrics file gained only those counts. Every other number is identical to the first
    run's. The curves, the predictions and the frozen models are identical byte for byte.
* 2026-12-18: CI's pipeline reran the stage on Linux at `4fb04f8` and `d945e09` and reproduced
  its outputs by ADR-0015's rules (largest gap 2.2e-16); the job took 14 min 37 s at `4fb04f8`.
* 2026-12-19: accepted by the owner, who authorised #129's merge.
* 2026-12-19, #16's second part, before its run: `freeze_baseline_thresholds` adds two checks
  to D3's rules. Neither changes a threshold.
  * It refuses frozen baselines fitted with another scikit-learn version than the installed
    one, which `uv sync --locked` makes the locked one. `uv.lock` is one of its dependencies,
    but not of `validate_baselines`. So, locally, a change of scikit-learn reruns this stage
    but not `validate_baselines`, and the stage stops. On CI, where the pipeline reruns
    `validate_baselines`, the reproduction check flags the new version in
    `baselines_thresholds.json` instead. Either way, committing a rerun of `validate_baselines`
    (the baselines refit on 2019 to 2022, their calibrators on 2023) needs the owner's
    decision.
  * It stops unless each recomputed score equals, exactly, the one `validate_baselines` saved
    for the same collision. From that file it reads only the collisions' keys and those scores,
    never a label.
* 2026-12-19: the stage's single run on the real data, with `c5cebc9`'s code (the reviewer's
  fixes, made before the run), committed in `5ea701f`.
  * The pickle's MD5 matched `dvc.lock`'s, and every recomputed score equalled the saved one.
  * `models/baselines.pkl` and the saved predictions were unchanged, byte for byte.
  * The prior rate's cut-off is 2023's KSI rate, tied for every collision.
  * The heuristic's three cut-offs all fall on a score of 1 (36,393 collisions). The 6,396 that
    score 2 or 3 are fewer than any budget's alerts, so every budget flags them all.
  * The logistic regression has one collision at each cut-off.
  * The prior rate's and the regression's cut-offs are on the calibrated scale. So they depend
    on the calibrators `validate_baselines` refit on 2023's outcomes, as protocol §4 and §5
    prescribe; the stage itself uses no outcome.
* 2026-12-19: CI's pipeline reran the stage on Linux at `5ea701f` (run 50418850251), in 2 s,
  and reproduced its output by ADR-0015's rules: the largest gap is 7.6e-13, and every tie
  count is equal.
* 2026-12-19: the owner authorised #132's merge (`5627071`). On `main`, the pipeline reran the
  stage and reproduced its output (run 50473636574; the job took 12 min 11 s, the stage about
  2 s).
* 2026-12-19, #16's third part: `lightgbm_frozen` registered as `frozen` in
  `models/registry.json`, its source #129 (`42cbc14`); `lightgbm` stays `candidate`.
  * Its params: the fixed settings, the refit's hyperparameters, rounds and weighting, the five
    seeds, each seed's calibrator and thresholds (the test run scores every seed), and the
    priority levels.
  * Its validation metric, PR-AUC as ADR-0020 has it: the first seed's, with its interval, and
    its mean and sd across the five seeds. Like the candidate's entry, it says the PR-AUC is
    uncalibrated and chosen on this year. The first seed is the candidate's fit (the stage
    requires its PR-AUC to equal the refit's), and on 2023 the suite ranks by the uncalibrated
    score (ADR-0014), so its PR-AUC is the candidate's; the weighting was chosen on 2023
    (ADR-0019).
  * The registry reads the hyperparameters from the refit's record at the source, and refuses
    one that is not the frozen model's trial, rounds and weighting.
* 2026-12-23, #18's first part: `validate_lightgbm` and `freeze_baseline_thresholds` reran under
  the rule for identical reruns above, with the stages before and after them (ADR-0024). Every
  output is byte for byte the committed one.
