---
status: accepted
date: 2026-12-24
decision-makers: project owner (the plan for #61 and its seven choices, approved as recommended on 2026-12-24); Claude Code (proposed in #61; the details under "Set in #61" below)
---

# The label sensitivity analyses S1 to S4 and the key secondary analysis, on 2023

## Context and Problem Statement

Recorded KSI reflects both how severe a collision was and how its police force records severity.
Protocol §3 therefore requires four sensitivity analyses on the label, and a key secondary
analysis within injury-based periods. Issue #61 implements them on the validation year (2023).

The protocol already fixes what each analysis is, that all of them run after the primary model, its
calibrator and its thresholds are frozen, that S2 and S4a reuse the primary's configuration, and
that no result feeds back into development. It leaves open:

* whether S2 fits the owner's instruction of 2026-12-24 to keep 2024 completely sealed;
* when to rename the parameter that holds S4a's months;
* where S2's weighted training is written, since the gate and the LightGBM wrapper have no weights;
* what S3 needs before the single test run;
* which metrics get intervals;
* where S4b's code is written, since only the test run may perform it;
* two computations: PR-AUC against a soft label, and the 20% budget within a part of the year.

## Decision Drivers

* No influence on development, and 2024 sealed (protocol §3, §4 and §10).
* No change to what the protocol says; only what it leaves open is decided here.
* The leakage gate covers every fit and every prediction (ADR-0007).
* No rerun of finished stages without a reason: `params.py`, `gate.py`, `boosting.py` and
  `uv.lock` are inputs of the search and of most model stages.

## Considered Options

1. **S2 and the sealed year:** (a) **run it, with the caveat on every result**; (b) drop it.
2. **The rename of `evidence_switch_months`:** (a) **with the Pillow upgrade, in issue #154**; (b) in
   S4a's pull request, as decided on 2026-12-12.
3. **S2's weighted training:** (a) **in S2's own module, with two more approved calls in the gate
   test's list**; (b) weights added to `gate.py` and `boosting.py`.
4. **S3 before the test run:** (a) **its own 2023 calibrator and thresholds, frozen and
   registered**; (b) its uncalibrated scores only.
5. **Intervals:** (a) **for the five metrics of ADR-0023, with point estimates for the rest of
   §6**; (b) for every metric.
6. **S4b's code:** (a) **in #21, with the test command**; (b) here, unused until then.
7. **The two computations:** (a) **as set below**; (b) left to the implementation.

## Decision Outcome

Chosen: (a) for each, approved by the owner on 2026-12-24.

1. **S2 runs** (it confirms the owner's decision F2 of 2026-12-07). It reads no 2024 row. Its labels
   still carry some 2024 information, because DfT revises the adjustments of every year when it adds
   one. Every S2 result says so, and S2 is never scored on 2024 or 2025. The same holds for 2025, the
   drift year, whose data the published adjustments also used (ADR-0006). The protocol's caveat names
   2024 only; S2's outputs name both years.
2. **The rename waits for the Pillow upgrade** (issue #154, due about 2027-01-02). On 2026-12-12
   `params.py` was an input of six stages; it is now an input of 18, the search among them. The
   upgrade reruns 21 stages anyway, and the rename adds five. Until then the parameter keeps its
   name, and every output calls the months "flag-derived switch months".
   *Amended on 2026-12-28:* the owner took the Pillow upgrade out of M3 and separated the rename from
   it. Nothing depends on the rename. It corrects a misleading name in `params.yaml` and the code,
   but changes no result, and the outputs, the comment beside the key and the protocol (§3) already
   say what the months are. It would touch `params.py`, an input of 28 of the 43 stages since part 2 of
   issue #20. Five of them run and do not depend on `uv.lock`, so the rerun for H3 did not cover
   them: `build`, `features`, `borderline_features`, `feature_checks` and `validate_baselines`. (A sixth,
   `reference`, is frozen.) The protocol also names the key, and would need an editorial change. Whether
   and when to rename is open with the owner; until then the parameter keeps its name.
3. **S2's training is in S2's own module.** Its features pass the allowlist's check as in every other
   fit. The gate test's list of approved calls gains two, weighted training and weighted
   calibration, with a dated note in ADR-0007. This is done in S2's pull request.
4. **S3 gets its own calibrator and thresholds on 2023**, like the model with the borderline tier
   (ADR-0023, E7), because the test run scores it (§10) and its raw scores differ from the primary
   model's. S4a has them already by the protocol. Both models are frozen for the test run and
   registered (ADR-0020). S2's model is not kept.
5. **PR-AUC, ROC-AUC and KSI recall at 10, 20 and 30%** get a bootstrap interval, and a paired one for
   the difference from the primary model, as in #17. The other §6 metrics are point estimates, the
   calibration curve and the decision curve among them.
   Precision at a budget is recall times a factor that is the same for every model, so recall's
   comparison covers it.
6. **S4b is written in #21,** with the test command, its only caller. Here a test checks that nothing
   in the package uses S4b's settings.
7. **The two computations** are under "S2" and "The key secondary analysis" below.

**#61 comes in three pull requests:** S3 and S4a with this ADR; S2; the key secondary analysis, with
S1 beside it and the registration of the S3 and S4a models. As in #17 and #18, each analysis runs on
the real data once, after its tests pass on synthetic data and the reviewer subagent has read the
code. New modules only: no input of an existing stage changes.

### Set in #61

Claude Code set these details on 2026-12-24, before any analysis below had run. These results on 2023
were already known:

* the KSI rates by reporting regime and by police force, and the numbers of collisions that S4a
  changes (`eda.json`);
* the baselines' results, the primary model's and its five seeds', and the primary comparison over
  the whole year;
* #17's analyses: the ablation, the run without 2020, the learning curve, per-year stability and the
  model with the borderline tier;
* #18's: the subgroups with S1, the SHAP values (the regime feature's among them), the missed KSI and
  the decision curve.

**S1** is reused from `reports/metrics/lightgbm_subgroups.json` and is not computed again.

**S3 and S4a** (the `regime_variants_lightgbm` stage):

* Both are fitted on 2019–2022 with the primary's frozen configuration and first seed (ADR-0023,
  E3). S3 is the primary model without the allowlist's `reporting` group, whose only feature is
  `reporting_regime`.
* The primary model is refitted by the same code. The stage stops unless its PR-AUC and its
  intervals are the published ones exactly, as in #17.
* **S4a's regime** is rebuilt from the feature table's own force, year and month, by the function that
  built the original. The stage first rebuilds it with DfT's dates and stops unless it is the table's
  feature on every row read. It then replaces the date of the four forces only. The feature is rebuilt
  for 2019–2022 and for 2023, so Dyfed-Powys's May 2023 changes in the validation year too.
* The output gives the number of collisions whose regime changes, by force, and the five limitations
  that protocol §3 lists. It also says that S4a's 2023 comparison mixes two effects: what training with
  the months changes, and the different inputs of Dyfed-Powys's collisions of May 2023, a month
  derived from 2023's own records.
* **The curves** are computed as the primary model's: the calibration curve over ten bins and the
  decision curve on §6's grid, both on the cross-fitted calibrated predictions. The primary's are
  copied from `lightgbm_curves.json`. The first version left both curves out. The reviewer subagent
  found it before the run.
* **The primary's class weighting was chosen on 2023** with DfT's regime feature (ADR-0019), and both
  variants inherit it. This can tilt the comparisons slightly towards the primary model, and the table
  says so.
* **S3 does not remove recording practice from the model.** The police force stays among its features,
  and it tells the model most of the regime. S3 measures what the feature adds beside the force, and
  the write-up says so.

**S2:**

* Each collision becomes two rows, KSI with weight p and not KSI with weight 1 − p, next to each other.
  A row of weight 0 is dropped. With labels of only 0 and 1 the training set, and so the model, is
  then exactly the primary's: a test checks it.
* The primary model is unweighted (ADR-0019), so S2 has no class weight.
* LightGBM counts rows, not weights, towards its minimum leaf size, and its bagging can separate a
  collision's two rows. Both are stated with the result. LightGBM's `cross_entropy` objective takes a
  soft label directly, but the protocol fixes the two rows.
* **Both models on both labels.** Each keeps its own calibration: the primary's was fitted to the
  recorded label, S2's to the adjusted one. The calibration metrics therefore favour each model on its
  own label by construction, and the write-up says so.
* Against the adjusted label, every §6 metric is computed on the two weighted rows. For **PR-AUC**, a
  collision's two rows are one unit in the ranking: they always have the same score, so splitting
  them would create ties that are not in the data. In a group of n tied collisions with r collisions
  ranked above, let h be the sum of p over those above, S the group's sum of p and Q its sum of p².
  The group adds, for each position j from 1 to n,

      [h·S/n + Q/n + (j − 1)·(S² − Q) / (n·(n − 1))] / (r + j)

  to the total, which is divided by the year's sum of p (for n = 1 the last term is 0). With labels
  of 0 and 1 this is ADR-0014's formula: a test checks it.
* The folds are the primary's, drawn over collisions and stratified on the recorded label. The
  resamples are the primary's too.

These details of S2 were completed with its code, before its run. By then the results of S3 and S4a
were known, and so were DfT's adjusted KSI rates by year, by regime and by force (`eda.json`).

* **Calibration on one row per collision.** Fitting Platt scaling or isotonic regression to p, with one
  row per collision, gives the same calibrator as the two weighted rows: the two objectives differ by
  a constant at most. Tests compare them.
* **ROC-AUC** is the weighted ROC-AUC of the two rows, ties counting one half. As usual, that includes a
  collision's own pair, about one pair in 80,000 for each collision.
* **Two checks of the years.** The reader loads 2019 to 2023 only. The stage then checks the rows it
  received, and checks them again before S2's fit and before its predictions. A row of any other year
  stops it.
* **Checks on the primary model.** The stage stops unless the primary is frozen (its calibrator and
  thresholds are published), and unless its refit gives every published metric exactly, before and
  after calibration, and its published intervals. It also stops if the primary weights its positive
  class, because S2 would then need that weight on the expected counts.
* **Outputs:** one metrics file and one table. Neither the model nor its predictions are saved.

The reviewer subagent read the code before the run. It found no error in the computation and no path
for a 2024 or 2025 row. Its findings were fixed or answered before the run, these among them:

* **The decision curve's reference strategies.** Protocol §6 asks for the rule heuristic, treat-all and
  treat-none beside the model. They depend on the label, so the published ones do not serve for the
  adjusted label. The stage now computes them against both, from the heuristic's saved scores.
* **2025 in the caveat**, as above.
* **The training label's own effect.** Each model is favoured on the label it was trained on, before
  any calibration. S2 can gain against the adjusted label by imitating DfT's model: where DfT
  adjusts a label, that model's output is both what S2 learns and what it is compared with. The
  table says so. This limit was written down before any result of S2 existed.
* **More rows.** LightGBM also counts rows where it splits categorical features, not only towards the
  minimum leaf size. The reviewer showed the effect on synthetic data; its size here is not known.

**The key secondary analysis** (protocol §3): the primary comparison, LightGBM minus the heuristic in KSI
recall at the 20% budget (§7), on the 2023 collisions in injury-based periods by DfT's dates.

* Each model flags the top 20% **of those collisions**, and the bootstrap resamples them alone. The
  budget is therefore 20% of what is compared, for both models, not whatever share of the year's
  alerts falls there.
* The saved predictions of both models are used; nothing is scored again.
* On 2023 it is descriptive. The comparison that counts is on 2024, in the single test run.

Claude Code added these details on 2026-12-24, before the analysis had run (the
`key_secondary_lightgbm` stage). S2's, S3's and S4a's results were known by then. So were two results of
the primary model among the same collisions: S1's metrics, and the 63.2% of their KSI that it misses at
the **whole year's** budget (`lightgbm_missed_ksi.json`). Its recall at their own 20% budget was not
known, but these two results already placed it between about 31% and 37%. Nothing was known of the
heuristic's results there, nor therefore of the difference.

* **One metric,** KSI recall at the 20% budget, for each model and for their paired difference, as in
  the primary comparison. No other metric or budget is computed.
* **A check on the method.** The same function first repeats the comparison over the whole year. Its
  estimates and intervals must equal the published ones exactly, or the stage stops.
* **The label among these collisions.** The protocol says that the recorded label equals DfT's adjusted
  one there. By DfT's dates this holds almost exactly on 2023: DfT adjusted 0.02% of these collisions,
  against 65.9% of the others (`eda.json`, `rates_by_regime`).
* **What it does not remove.** Forces with the same kind of system may still record differently, and
  the police force stays among the model's features. The table says so.
* **S1 beside it** is copied from `lightgbm_subgroups.json`. The table's stage stops unless S1's
  injury-based group has the same year, collisions and KSI.
* **The two rows' recalls** are not on the same scale: a 20% budget can reach at most 20% divided by the
  KSI rate, which differs between the rows. The table gives both limits.

**Wording.** Every output says that recorded KSI reflects both injury severity and reporting practice, so
a gain is not automatically a better identification of severe injuries (§3). The comparisons make no
significance claim (§7).

### Consequences

* Good, because every choice above was written down before its result existed.
* Good, because no finished stage reruns.
* Bad, because the parameter keeps the name "evidence" for a few more days, and the code has to say
  "flag-derived" around it.
* Bad, because "Reproduce the pipeline" takes longer on CI, of its 90 minutes. The plan estimated 12 to
  15 minutes more for the three parts; S3 and S4a's stage took about 4. The release build runs the
  same pipeline with a 60-minute limit, which it can exceed: the first part's run took 48 minutes on
  its pull request and 66 on `main`, for the same 24 of 30 stages. The owner decides on that limit
  before the first release.

### Confirmation

* `ml/tests/test_regime_variants.py`, on synthetic data: S3 and S4a are the shared fit in the primary's
  configuration, each with its own calibrator and thresholds; the regime rebuilt with DfT's dates is
  the feature; the four months change only their forces' rows; the stage reads only 2019 to 2023; a
  refitted primary that is not the published one stops it; no development stage depends on a
  sensitivity analysis, and no module but its table imports the stage; nothing in the package uses
  S4b's settings.
* `ml/tests/test_soft_labels.py` and `ml/tests/test_adjusted_labels.py`, on synthetic data: with labels of
  0 and 1, S2's model, calibrators and metrics are the primary's; otherwise they are those of two
  explicit weighted rows; PR-AUC with ties is the mean over every order of the tied collisions; a
  2024 or 2025 row stops the stage; it runs only after the primary is frozen; the caveat is in the
  metrics file and opens the table; no other stage or module uses S2's outputs or code.
* `ml/tests/test_key_secondary.py`, on synthetic data: the budget and the resamples are the injury-based
  collisions' own; the whole year must be the published comparison; only the validation year is read,
  and a sealed year's prediction stops the stage; no other stage or module uses its output or code.
* `ml/tests/test_registry.py`: S3's and S4a's entries each hold their own change, calibrator and
  thresholds, read at the source commit.
* On the committed outputs: the changed collisions and the adjusted labels are those of `eda.json`, and
  the tables are generated from the metrics files.
* "Reproduce the pipeline" reruns each analysis on CI (ADR-0015).

Since part 3 of issue #21 (2026-12-26), the test run's modules are the exceptions, each named in these
tests: `test_run/shifts.py` uses S4b's settings, `test_run/measure.py` the key secondary analysis's code,
and `test_run/rehearse.py` reads S3's published metrics (ADR-0028).

## Pros and Cons of the Options

### 1 (b), S2 dropped

* Good, because no label then carries 2024 information.
* Bad, because the protocol requires S2 where feasible, and it is the only analysis that asks what the
  model would look like if every force recorded severity in the same way.

### 2 (b), the rename in S4a's pull request

* Good, because the name would be right from S4a's first result.
* Bad, because 18 stages would rerun, about two hours, a few days before the upgrade reruns 13 of them
  again.

### 3 (b), weights in the gate

* Good, because every fit would go through one function.
* Bad, because 11 finished stages would rerun, and every later model could be given weights.

### 4 (b), S3 without a calibrator

* Good, because it is less to freeze.
* Bad, because S3's calibration and its fixed thresholds could not be reported on 2024, and a
  calibrator fitted after the test run would break the protocol.

### 5 (b), intervals for every metric

* Good, because the tables would be uniform.
* Bad, because it more than doubles the bootstrap runs, on CI too, for secondary and descriptive
  results.

### 6 (b), S4b's code now

* Good, because it could be reviewed early.
* Bad, because code that only the test run may use would sit unused, within reach of other callers.

### 7 (b), the computations left to the implementation

* Bad, because a choice made after a result is known can be made for the result.

## More Information

* Issue #61; protocol §3, §6, §7, §8 and §10; `docs/milestones/M1-report.md` (F1, F2, J).
* ADR-0006 (the label), ADR-0010 (the regime feature), ADR-0013 (calibration), ADR-0014 (ties and
  intervals), ADR-0021 (thresholds), ADR-0023 (the configuration every variant reuses), ADR-0024 (S1).

### History

* 2026-12-24: accepted with the owner's approval of the plan for #61.
* 2026-12-24: S2's details completed before its run, and the CI time corrected with the first part's
  measured time. Choice unchanged.
* 2026-12-24: the key secondary analysis's details added before its run. Choice unchanged.
* 2026-12-28: choice 2 amended by the owner: the rename is separated from the Pillow upgrade.
