# Evaluation protocol

_Status: committed in M1, before any model code exists (spec §3). Version 1.1, 2026-12-07,
with its history at the end. The owner accepted the label decision (ADR-0006) with conditions
on 2026-12-07. One design choice is still pending (S4, §3): it is fixed here before any model
code._

This protocol fixes, **before any model is trained**, how GoldenHour will be evaluated: the
population, the label, the splits, the comparisons, the metrics and the statistics. Anything done
differently later is a **deviation**. It is recorded in an ADR and reported as such, never silently
folded into the results. The git history shows that this file predates all model code.

Every number fixed here lives in `params.yaml`. `test_repository_protocol_values` pins each value
this document quotes, so the protocol and the code cannot drift apart unnoticed:
* `splits.*`: the years;
* `seeds`;
* `tuning.*`: trials and early stopping;
* `evaluation.*`: resamples, confidence level, budgets, the primary budget, calibration bins,
  the decision-curve range, the subgroup minimums, and the calibrator choice (`calibration.*`);
* `baselines.*`: the heuristic and the logistic regression.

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
  upstream file (ADR-0005). No 2024 row is stored before the test step. DfT's only files with
  2019 and 2020 also contain 2024, so those rows pass through the download stream and are
  discarded unstored.
* **Unit.** One collision.
* **Population (ADR-0008).** The same in every split: collisions that are not self-completion
  reports (police attendance code 1, 2 or −1) **and** carry no code that the data guide labels
  as self-reported, in any table. The processed table's `in_population` flag defines it, and the
  build fails if a self-reported code is left in it.
* **Features.** Only those in `ml/configs/features_allowlist.yaml` (ADR-0007). The primary model
  uses the `allowed` tier. The pre-specified sensitivity run adds the `borderline` tier. Fields
  recoded by the 2024 STATS19 specification are used only through harmonised features (ADR-0009).
* **Data already seen, before this protocol.**
  * **2019–2023:** the EDA (`reports/metrics/eda.json`) and the data-quality report. The EDA
    includes outcomes of the validation year 2023, and it informed the label decision (ADR-0006)
    and the population (ADR-0008). No model has been fitted or scored on any year.
  * **2025** (`reports/data_quality/contracts.json`):
    * row counts, contract results and the exclusion counts of the population;
    * the national totals: collisions, fatal, and KSI recorded and adjusted. Recorded KSI is
      26.2% of all 2025 collisions, against 23.9% in 2023;
    * code counts from the data-quality checks (unlisted ONS codes, self-reported codes per
      column).
    * The PR #52 review reported one 2025 subgroup rate: collisions with `junction_detail` −1
      in the population (24.7% KSI).
    * No 2025 model score has been computed.
  * **2024:** nothing. Its rows were never stored, and its row of DfT's RAS0101 table is dropped
    when the table is read.

  None of these informed a modelling decision, and none may.

## 3. Label

* **Label (ADR-0006, accepted with conditions).** `ksi` is true when the collision's **recorded**
  severity is fatal or serious. It is the primary target, and every metric on validation, test
  and drift is computed against it.
* **Interpretation (the owner's condition).** Recorded KSI reflects both the underlying severity
  of the collision and police reporting practice. A gain in predictive performance must not
  automatically be read as better identification of actual injury severity.
* **Why recorded and not DfT-adjusted.**
  * DfT's severity adjustments are another model's outputs.
  * DfT revises the whole back series each time new data is added, so the published
    adjustments for 2019–2023 come from a model updated with the sealed 2024.
  * Training or evaluating on them would bring test-year information in through the labels.
* **Reporting regime.** Police forces recorded severity under two regimes (injury-based or
  officer-judged) during the development years, and recorded KSI differs strongly between them
  (`eda.json`, figure 4).
  * The primary model receives a `reporting_regime` feature (#53): the regime in force on the
    collision's date, from DfT's published adoption date for its force
    (`goldenhour.data.reporting_systems`).
  * A force's reporting system is known to the force on the day of the call. The same rule
    therefore applies to every year, the test and drift years included. Nothing is carried
    forward from 2023.
  * **Limitation.** DfT calls its dates indicative. In 2019–2023, 4 of the 6 switchers' dates
    were off by at least a month (`eda.json` → `switch_month_mismatches`). Whether any date
    is overridden is the owner's decision (M1 report, §5, item J); until then, DfT's Table 2
    is used as published. Five forces switched in 2024 (Leicestershire, Northamptonshire, Cheshire,
    Cleveland, Derbyshire), and their dates cannot be checked before the test. The regime
    feature may therefore be wrong for some months of the test year; this is reported with the
    test result.
* **Required sensitivity analyses on the label** (the owner's conditions; #61). They are
  reported, and none is used to select a model.
  * **S1:** discrimination, calibration and alert rates separately for each reporting regime.
  * **S2:** where feasible, a model trained with DfT-adjusted soft labels, compared on
    validation only, against recorded and adjusted labels. It never replaces the primary
    target.
  * **S3:** the primary model with and without the regime feature.
  * **S4:** sensitivity of the results to the uncertain adoption dates. **Design pending the
    owner's confirmation** (M1 report, §5). It is fixed in this section, as version 1.2, before
    any model code. No 2024 data informs that design.
* **Key secondary analysis.** The primary comparison (§7), restricted to collisions in
  injury-based periods. There the recorded label equals DfT's adjusted one, so a model advantage
  cannot come from learning which forces record more KSI.
* **Secondary target.** Fatal only (spec §4). It is evaluated in the same way, with the same
  budgets and subgroup minimums, and with the same caveats about its rarity.
* **Test-set protection (the owner's condition).** No 2024 data may be accessed for feature
  selection, tuning, the design of any sensitivity analysis, or model selection. §4 and §10
  apply unchanged.

## 4. Splits (time-based, never random)

| Role | Years | Used for |
|---|---|---|
| Training | 2019–2022 | fitting every model |
| Inner tuning | train 2019–2021, validate 2022 | hyperparameter search and early stopping only |
| Validation | 2023 | model selection, calibration, decision thresholds, all M2/M3 analyses |
| **Test (sealed)** | **2024** | **one evaluation, once, after the M3 STOP** |
| Drift check | 2025 (final data) | out-of-time robustness, reported only |

* **Calibration and thresholds** are fitted on 2023 only, after the model is frozen. They are
  applied unchanged to 2024 and 2025.
* **2025 is never used for any decision.** It comes after the test year. Selecting, tuning or
  calibrating on it would use the future to evaluate the past.
  * Allowed before the test: download, data contracts, row and label counts in the data-quality
    report.
  * Not allowed: scoring any model on 2025, or using 2025 distributions to design features or
    harmonisation.
  * 2025 is scored in the **same single run as 2024** (§10) and reported as a robustness check.
* **COVID-19 (2020).** The 2020 population had 82,064 collisions against 107,125 in 2019, with
  recorded KSI of 23.4% against 22.4% (`eda.json`).
  * The primary model trains on all of 2019–2022.
  * A pre-specified sensitivity run trains without 2020 and is compared on validation only.
  * If the two differ materially, both are reported, and the primary model is unchanged.
* **Base-rate drift.** Recorded KSI in the population rose from 22.4% (2019) to 27.8% (2023).
  Three mechanisms contribute (`eda.json`):
  * forces switching to injury-based reporting: the severity-based share of the population fell
    from 38.0% to 27.8%;
  * a rise within the injury-based regime, from 23.0% to 29.2%;
  * slight collisions moving into self-completion reports, which the population excludes. Their
    share of all collisions rose from 8.5% to 20.4%, at a KSI rate of 5.9–9.0%. Over all
    collisions, recorded KSI rose less, from 21.0% to 23.9% (`contracts.json`).

  Calibration fitted on 2023 may therefore be off in 2024. Calibration in the large on the test
  year is reported, and **no recalibration on the test year is allowed**.
* **Specification change (2024).**
  * Training and validation years were recorded under the 2011 STATS19 specification and are
    carried in DfT's 2024-format columns by DfT's conversion.
  * The test and drift years were recorded natively under the 2024 specification.
  * Validation therefore cannot reveal problems caused by the change. This is a limitation,
    reported with the test result.
  * Before the test, per-year stability covers **2019–2023 only**. 2024 and 2025 are scored
    together after the model, the calibrator and the thresholds are frozen.

## 5. Models compared

All models see the same population and the same allowlisted inputs. Every encoder, scaler or
binning step is fitted on the training years only (on the inner training years during tuning),
then applied unchanged.

1. **Prior rate.** Every collision gets the training-years KSI rate.
2. **Rule-based heuristic**, pre-specified here and written as transparent code. A collision
   meets a criterion when:
   * **vulnerable road user:** any casualty is a pedestrian (`casualty_class` 3), or any vehicle
     is a motorcycle (`vehicle_type` 2, 3, 4, 5, 23 or 97: every motorcycle size, electric,
     unknown cc);
   * **speed:** the speed limit is at least 60 mph (`speed_limit` 60 or 70; the missing codes −1
     and 99 never count);
   * **unlit darkness:** `light_conditions` 6, "Darkness - no lighting". Codes 5 (lights
     unlit), 7 (lighting unknown) and −1 do not count.

   Its score is the number of criteria met (0–3), used for ranking at fixed budgets. In the
   decision curve it is the binary rule "score ≥ 1". Its score distribution on 2023 is
   reported. The rule is not redesigned on 2023 data.
3. **Logistic regression** with one-hot categorical features and standardised numeric
   features. L2 penalty with C = 1 (`baselines.logistic_regression_c`), not tuned.
4. **LightGBM** (main model), with deterministic settings.
   * **Tuning:** 100 Optuna trials (`tuning.optuna_trials`; the spec requires at least 50),
     sampled with the first seed, on the inner split. The objective is PR-AUC on 2022.
   * **Early stopping:** on 2022 only, after 100 rounds without improvement
     (`tuning.early_stopping_rounds`).
   * **Refit:** the chosen hyperparameters are refit on 2019–2022 with the best number of
     rounds found.
   * **Class weighting:** weighting the positive class by the negative-to-positive ratio of the
     training years, against no weighting. It is chosen by the 2023 PR-AUC of the uncalibrated
     model. The higher wins; an exact tie keeps no weighting.
   * **Optional enrichment** (spec §2: sunrise/sunset darkness, an urban/rural classification):
     kept only if the paired-bootstrap 95% CI of its 2023 PR-AUC gain excludes 0.
   * **CatBoost** is tried only if an ADR, written first, gives a reason. It would then be kept
     only under the same rule as enrichment.

**Calibration.** Every probabilistic model (prior, logistic regression, LightGBM) is calibrated
on 2023 in the same way. For the constant prior model, this gives the 2023 rate.
* Isotonic and Platt are compared by **cross-fitted** log loss within 2023: 5 stratified folds
  (`evaluation.calibration.cv_folds`), shuffled with the first seed. Each calibrator is fitted on
  four folds and scores the fifth.
* The calibrator with the lower pooled log loss is refit on all of 2023. The 2023 calibration
  metrics are reported from the cross-fitted predictions, never in-sample.
* Probabilities are clipped to [ε, 1 − ε], with ε = 10⁻⁶
  (`evaluation.calibration.probability_epsilon`), before any log or logit.

## 6. Metrics

Each metric is computed on one evaluation year at a time.

* **Primary metric: PR-AUC**, computed as average precision (KSI is the minority class). It
  answers RQ1. The single primary *comparison* (§7) answers RQ2.
* **Discrimination:** ROC-AUC.
* **Probabilistic accuracy:** Brier score and log loss.
* **Calibration:**
  * the calibration curve over 10 equal-frequency bins of predicted risk. The bins are computed
    per evaluation year from quantiles of that year's predictions. Tied predictions always fall
    in the same bin, so bins can be unequal, and a constant prediction gives a single bin;
  * ECE: the frequency-weighted mean absolute gap between predicted and observed rates over the
    same bins (a common summary, reported alongside the curve);
  * the calibration intercept (calibration in the large): a logistic regression of the outcome
    on an intercept only, with logit(p̂) as an offset;
  * the calibration slope: b in logit P(y = 1) = a + b·logit(p̂). Both are fitted by
    **unpenalised** maximum likelihood (Van Calster et al., 2019).
* **Operational:** KSI recall and precision at alert budgets of 10, 20 and 30%.
  * **Primary form, matched budget:** within each evaluation year, each model flags the top 10,
    20 or 30% of that year's collisions by its own score. Every model then raises the same
    number of alerts.
  * **Secondary form, fixed thresholds:** each threshold is the risk quantile that flags the
    budget's share of **2023** collisions. It is applied unchanged to other years, and the
    realised alert rate is reported. This is how a deployed system would run.
  * **Ties, for every model,** are resolved by expected value under random tie-breaking: the
    tied group at the cut-off contributes in proportion to the fraction of it needed to reach
    the budget. For fixed thresholds, the 2023 cut-off score and the 2023 tied fraction are
    carried over unchanged.
* **Decision value:** decision curve analysis (Vickers & Elkin, 2006). Net benefit is plotted
  against threshold probability, from 0.05 to 0.50 in steps of 0.01, both ends included: from a
  fifth to twice the population's base rate of about 25%. The curve covers the model, the
  heuristic, treat-all and treat-none.

## 7. Statistics

* **Uncertainty.**
  * 95% confidence intervals come from 2,000 bootstrap resamples of collisions within the
    evaluation year (percentile method). The matched budget is recomputed within each resample.
  * Model-vs-baseline differences use a **paired** bootstrap: the same resampled collisions for
    both models.
  * **Limits.** The intervals are conditional on the calibrator and thresholds fitted on 2023.
    Resampling individual collisions ignores clustering by force and over time, so the
    intervals are likely too narrow. This is reported as a limitation.
* **Seeds.**
  * Every stochastic model is trained with the five seeds in `params.yaml`.
  * The headline table reports the model trained with the first seed, the pre-specified
    primary model, with its confidence intervals. The mean ± sd across seeds is shown next to it.
* **Primary comparison (one, pre-specified):** for RQ2, the difference in KSI recall at the
  primary budget (`evaluation.primary_alert_budget` = 20%, matched budget) between the
  calibrated LightGBM model and the heuristic, on the test year, with its paired bootstrap CI.
  * **Decision rule:** the model is said to beat the heuristic only if the two-sided 95% CI of
    the difference lies entirely above 0.
  * Every other comparison is secondary and reported descriptively, without significance claims.
    That includes the key secondary analysis (§3) and the fixed-threshold form.

## 8. Subgroups (RQ3)

* **Groups:**
  * country (England, Scotland or Wales, from the police force);
  * reporting regime, by DfT's dates (S1);
  * urban or rural;
  * day or night (daylight versus any darkness code);
  * pedestrian, cyclist and motorcycle involvement.
* **Metrics per group:**
  * PR-AUC, ROC-AUC, calibration intercept and slope, and ECE, each with a bootstrap CI;
  * the alert rate at the primary budget, so that a group receiving fewer alerts is visible.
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

* **Sealed.** 2024 is stored and evaluated **once**, after the M3 STOP and only with the owner's
  explicit approval, by one command. 2025 is scored in the same run.
* **Contracts first.** The 2024 data must pass the same data contracts first. If it fails,
  nothing is scored; the owner decides at a STOP, recorded in an ADR.
* **Same release.** 2024 must come from the same DfT release as the training data (manifest hash,
  ADR-0005). If DfT has republished in the meantime, the M3 STOP decides how to proceed, before
  anything is evaluated.
* **Contents of the run.** Every model, calibrator and threshold is frozen from 2023.
  * Scored:
    * the prior rate, the heuristic and the logistic regression;
    * LightGBM with each of the five seeds;
    * LightGBM with the `borderline` tier and S3 (without the regime), both with the first
      seed.
  * Never scored on 2024 or 2025: S2, the run without 2020, tuning models, and any candidate
    not selected on 2023.
  * S4: as its confirmed design specifies (pending, §3).
  * S1 groups and the key secondary analysis use DfT's adoption dates for each year.
* **Predictions are saved.** If a metric bug is found after the run, the bug is fixed with a
  test, and the metrics are recomputed from the saved predictions of the same frozen models. No
  model is retrained. Both results are logged, and the change is reported as a deviation.
* **Logged.** The run is logged in `docs/STATUS.md` with:
  * the git SHA, the model hash and the data hash;
  * the date and the full metrics.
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

## History

* **1.0 (2026-12-03).** First version, committed before any model code (PR #54).
* **1.1 (2026-12-07).** The owner accepted ADR-0006, option (c), with conditions. Added: the
  interpretation statement, S4 (design pending the owner's confirmation), the explicit
  test-set protection, and S2's "where feasible". S1 and S3 are reworded to match the
  conditions, with the same meaning, and the override of DfT's dates is now the owner's
  decision instead of #53's. Nothing else changed.
