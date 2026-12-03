# Evaluation protocol

_Status: committed in M1, before any model code exists (spec §3). Version 1.0, 2026-12-03._
_The label decision (ADR-0006) is proposed for the owner's decision at the M1 STOP; if it
changes, this protocol is updated **before** any model code is written, and the change is
recorded in its history._

This protocol fixes, **before any model is trained**, how GoldenHour will be evaluated: the
population, the label, the splits, the comparisons, the metrics and the statistics. Anything done
differently later is a **deviation**. It is recorded in an ADR and reported as such, never silently
folded into the results. The git history shows that this file predates all model code.

Every number fixed here lives in `params.yaml`, and a test pins the values this document
quotes, so the protocol and the code cannot drift apart unnoticed:
* `splits.*`: the years;
* `seeds`;
* `evaluation.*`: resamples, confidence level, budgets, the primary budget, calibration bins,
  the decision-curve range and the subgroup minimums;
* `baselines.*`: the heuristic.

## 1. Questions

* **RQ1.** Using only information available at the first report, how well can KSI collisions be
  told apart from slight ones, and are the predicted probabilities calibrated?
* **RQ2.** At a fixed alert budget (flagging the top 10, 20 or 30% of reports), how many more KSI
  collisions does the model catch than a transparent rule-based heuristic?
* **RQ3.** Are performance and calibration consistent across countries, urban and rural areas, day
  and night, and road-user groups?
* **RQ4.** Where are collisions systematically more severe than the model expects given their
  conditions?

## 2. Data and population

* **Source.** DfT STATS19 final data, as pinned by `data/manifest.json`: the SHA-256 of every
  upstream file (ADR-0005). The year 2024 is never downloaded before the test step.
* **Unit.** One collision.
* **Population (ADR-0008).** Collisions with police attendance code 1, 2 or −1. Self-completion
  reports (code 3) are excluded from **every** split. They are not emergency calls, and
  their "unknown (self reported)" codes would leak police attendance.
* **Features.** Only those in `ml/configs/features_allowlist.yaml` (ADR-0007). The primary model
  uses the `allowed` tier. The pre-specified sensitivity run adds the `borderline` tier. Fields
  recoded by the 2024 STATS19 specification are used only through harmonised features (ADR-0009).

## 3. Label

* **Label (ADR-0006, proposed).** `ksi` is true when the collision's **recorded** severity is
  fatal or serious. Every metric on validation, test and drift is computed against it.
* **Why recorded and not DfT-adjusted.**
  * DfT's severity adjustments are another model's outputs.
  * They are re-estimated at every release using all years, including the sealed 2024.
  * Training or evaluating on them would bring test-year information in through the labels.
* **Reporting regime.** Police forces recorded severity under two regimes (injury-based or
  officer-judged) during the development years. Recorded KSI differs strongly between them (EDA,
  `reports/metrics/eda.json`).
  * The primary model therefore receives a force-and-year `reporting_regime` feature, known in
    advance at call time (issue #53).
  * For 2024 and 2025 the lookup carries the 2023 regime forward.
* **Pre-specified sensitivity analyses on the label.** They are reported; none is used to select
  a model.
  * **S1:** discrimination and calibration within each regime.
  * **S2:** a model trained with DfT-adjusted soft labels, compared on validation against
    recorded and adjusted labels.
  * **S3:** the primary model without the regime feature.
* **Secondary target.** Fatal only (spec §4), evaluated in the same way, with the same caveats
  about its rarity.

## 4. Splits (time-based, never random)

| Role | Years | Used for |
|---|---|---|
| Training | 2019–2022 | fitting every model |
| Inner tuning | train 2019–2021, validate 2022 | hyperparameter search only |
| Validation | 2023 | model selection, calibration, decision thresholds, all M2/M3 analyses |
| **Test (sealed)** | **2024** | **one evaluation, once, after the M3 STOP** |
| Drift check | 2025 (final data) | out-of-time robustness, reported only |

* **Calibration and thresholds** are fitted on 2023 only, after the model is frozen, and applied
  unchanged to 2024 and 2025.
* **2025 is never used for any decision.** It comes after the test year. Selecting, tuning or
  calibrating on it would use the future to evaluate the past. Its results are reported as a
  robustness check.
* **COVID-19 (2020).** Traffic volumes and the mix of collisions changed in 2020. The primary
  model trains on all of 2019–2022. A pre-specified sensitivity run trains without 2020 and is
  compared on validation only. If the two differ materially, both are reported and the primary
  model is unchanged.
* **Base-rate drift.** Recorded KSI in the population rose from 2019 to 2023, partly because
  forces switched regime and partly within forces. Calibration fitted on 2023 may therefore be
  off in 2024. Calibration in the large on the test year is reported, and **no recalibration on
  the test year is allowed**.
* **Specification change (2024).** Training and validation years were recorded under the 2011
  STATS19 specification and are carried in DfT's 2024-format columns by DfT's conversion. The test
  and drift years were recorded natively under the 2024 specification. Validation therefore
  cannot reveal problems caused by the change. This is a limitation, reported with the test
  result. Per-year stability (2019–2025, computed in M3) is the only evidence before the test.

## 5. Models compared

All models see the same population and the same allowlisted inputs.

1. **Prior rate.** Every collision gets the training-years KSI rate.
2. **Rule-based heuristic**, pre-specified here and written as transparent code. A collision is
   flagged if any of these holds:
   * a pedestrian casualty or a motorcycle is involved;
   * the speed limit is 60 mph or more;
   * it is dark with no street lighting (`light_conditions` "Darkness - no lighting").

   For ranking at fixed budgets, its score is the number of criteria met (0–3).
3. **Logistic regression** with one-hot features.
4. **LightGBM** (main model), tuned with Optuna (≥ 50 trials) on the inner split, then
   calibrated on 2023 (isotonic or Platt, whichever has the lower validation log loss).

## 6. Metrics

Each is computed on one evaluation year at a time.

* **Primary: PR-AUC**, computed as average precision. KSI is the minority class.
* **Discrimination:** ROC-AUC.
* **Probabilistic accuracy:** Brier score and log loss.
* **Calibration** (Van Calster et al., 2019):
  * the calibration curve over 10 equal-frequency bins of predicted risk;
  * ECE, the frequency-weighted mean absolute gap between predicted and observed rates over the
    same bins;
  * the calibration intercept (logistic recalibration with the logit of the prediction as an
    offset);
  * the calibration slope (coefficient of that logit).
* **Operational:** KSI recall and precision at alert budgets of 10, 20 and 30%.
  * For each budget, the threshold is the risk quantile that flags that share of **2023**
    collisions. It is applied unchanged to other years, whose realised alert rate is reported.
  * For the heuristic, ties at the cut-off are resolved by **expected value under random
    tie-breaking**: the tied group contributes in proportion to the fraction of it needed to
    reach the budget. No arbitrary order is used.
* **Decision value:** decision curve analysis (Vickers & Elkin, 2006). This plots net benefit
  against threshold probability from 0.05 to 0.50, for the model, the heuristic, treat-all and
  treat-none.

## 7. Statistics

* **Uncertainty.**
  * 95% confidence intervals come from 2,000 bootstrap resamples of collisions within the
    evaluation year (percentile method).
  * Model-vs-baseline differences use a **paired** bootstrap: the same resampled collisions for
    both models.
* **Seeds.**
  * Every stochastic model is trained with the five seeds in `params.yaml`.
  * Point metrics are reported as mean ± sd across seeds.
  * Confidence intervals refer to the model trained with the first seed, which is the
    pre-specified primary model.
* **Primary comparison (one, pre-specified):** for RQ2, the difference in KSI recall at the
  primary budget (`evaluation.primary_alert_budget` = 20%) between the calibrated LightGBM model
  and the heuristic on the test year, with its paired bootstrap CI. Every other comparison is
  secondary and reported descriptively, without significance claims.

## 8. Subgroups (RQ3)

* **Groups:**
  * country (England, Scotland or Wales, from the police force);
  * reporting regime (S1);
  * urban or rural;
  * day or night (daylight versus any darkness code);
  * pedestrian, cyclist and motorcycle involvement.
* **Metrics per group:** PR-AUC, ROC-AUC, calibration intercept and slope, and ECE, each with a
  bootstrap CI.
* **Minimum size:** a group is reported only if it has at least 500 collisions and 50 KSI
  collisions in the evaluation year (`evaluation.subgroup_min_collisions`,
  `evaluation.subgroup_min_ksi`). Smaller groups are listed as "too small".

## 9. Spatial analysis (RQ4)

* **Model.** Expected KSI per collision comes from an expected-risk model that excludes the
  `location` feature group (ADR-0007), so place effects are not absorbed.
* **Aggregation.** Observed and expected counts are aggregated to H3 hexagons and to local
  authorities.
* **Excess.** Excess is shown with empirical-Bayes shrinkage, a minimum count and a funnel plot.
* **Reporting regime.** The expected-risk model includes `reporting_regime` (ADR-0006), so
  excess severity is not driven by how a force records severity. The regime map is shown
  alongside the excess map.

## 10. The test set

* **Sealed.** 2024 is downloaded and evaluated **once**, after the M3 STOP and only with the
  owner's explicit approval, by one command.
* **Logged.** The run is logged in `docs/STATUS.md` with:
  * the git SHA, the model hash and the data hash;
  * the date and the full metrics.
* **Same release.** 2024 must come from the same DfT release as the training data (manifest hash,
  ADR-0005). If DfT has republished in the meantime, the M3 STOP decides how to proceed, before
  anything is evaluated.
* **No changes afterwards.** Nothing about any model may change after the test evaluation. Any
  later analysis of 2024 is labelled post hoc.

## 11. Reporting

* **TRIPOD+AI.** The report follows TRIPOD+AI (Collins et al., 2024), the current version as
  verified on 2026-12-02. It supersedes TRIPOD 2015. The completed 27-item checklist is an appendix
  of `docs/report/REPORT.md`.
* **Every number generated.** Every reported number is generated by code from `reports/`.

## References

* Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting
  clinical prediction models that use regression or machine learning methods. *BMJ*
  2024;385:e078378. doi:10.1136/bmj-2023-078378
* Van Calster B, McLernon DJ, van Smeden M, Wynants L, Steyerberg EW. Calibration: the Achilles
  heel of predictive analytics. *BMC Medicine* 2019;17:230. doi:10.1186/s12916-019-1466-7
* Vickers AJ, Elkin EB. Decision curve analysis: a novel method for evaluating prediction models.
  *Medical Decision Making* 2006;26(6):565–574. doi:10.1177/0272989X06295361
