# Evaluation protocol

_Status: committed in M1, before any model code exists (spec §3). Version 1.4, 2026-12-12,
with its history at the end. Version 1.4 records the owner's acceptance of detail 3, S4a's
flag-derived switch months, and version 1.3 the owner's M2 STOP decisions, both before any model
has seen the test year. On 2026-12-07 the owner accepted the label decision (ADR-0006) with
conditions, then S2 as a validation-only analysis (decision F2) and both S4 analyses (decision
F1). Version 1.2 specified them before any model code. The details that the owner's decisions
did not fix, numbered as in the M1 report's list (§4), were proposals until confirmed; a change
to any of them is a new version. On 2026-12-10 the owner confirmed details 1, 2 and 4–9, and on
2026-12-12 detail 3, so no detail is pending: each mark in §3 gives the date of its
confirmation._

This protocol fixes, **before any model is trained**, how GoldenHour will be evaluated: the
population, the label, the splits, the comparisons, the metrics and the statistics. Anything done
differently later is a **deviation**. It is recorded in an ADR and reported as such, never silently
folded into the results. The git history shows that this file predates all model code.

Every number fixed here lives in `params.yaml`, except the two EDA settings that S4a's months
rest on (`ml/configs/eda.yaml`, quoted in §3). `test_repository_protocol_values` pins each
`params.yaml` value this document quotes, so the protocol and the code cannot drift apart
unnoticed:
* `splits.*`: the years;
* `seeds`;
* `tuning.*`: trials and early stopping;
* `evaluation.*`: resamples, confidence level, budgets, the primary budget, calibration bins,
  the decision-curve range, the subgroup minimums, and the calibrator choice (`calibration.*`);
* `baselines.*`: the heuristic and the logistic regression;
* `sensitivity.*`: S4a's flag-derived switch months (`evidence_switch_months`) and S4b's date
  shifts. A second test checks them against `eda.json`.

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
  * **2024:** nothing. Its rows were never stored. Until #65, DfT's RAS0101 table was stored
    as published, 2024's national totals included; the code dropped that row on reading and
    never printed, logged or used it. Since #65 only the unsealed years' rows are written.
    * _Note of 2026-12-29._ On 2026-12-28 the owner ruled that streaming and discarding 2024's
      rows also counts as access. By that definition 2024 had been accessed in passing: its
      records in DfT's complete files, last on 2026-12-10, and its national totals, last on
      2026-12-28. None of it was printed, logged or used. The full account is in
      `docs/STATUS.md`, "Test-set evaluation log".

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
    _Note of 2026-12-29:_ and with 2025 (ADR-0006).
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
  * **No overrides (the owner's decision J, 2026-12-07).** DfT's Table 2 is used as
    published, for every force and every year. No date is overridden on the evidence of the
    record-level flag. The regime feature, the S1 groups, S2, S3's model with the regime, the
    key secondary analysis and the drift year all use it unchanged. The one use of the flag's
    months is the sensitivity analysis S4a (decision F1), which changes nothing in the primary
    model (this reading of J's scope was confirmed by the owner, 2026-12-10, detail 9).
  * **Limitation.** DfT calls its dates indicative. In 2019–2023, 4 of the 6 switchers' dates
    were off by at least a month (`eda.json` → `switch_month_mismatches`). Five forces switched
    in 2024 (Leicestershire, Northamptonshire, Cheshire, Cleveland, Derbyshire), and their dates
    cannot be checked before the test. The regime feature may therefore be wrong for some
    months of the test year; this is reported with the test result. S4 measures both.
  * **Limitation: reporting systems unseen in training** (the owner's decision, M2 STOP,
    2026-12-10; ADR-0011). In DfT's Table 2, every force that adopted injury-based reporting by
    2023 uses CRASH or COPA. All five 2024 switchers, and five of the six 2025 switchers, use a
    system the table lists as "Other". The models learn the regime's effect from CRASH and COPA
    forces only, and apply it to these forces in the test and drift years. S4 does not cover
    this. The collisions these forces record under their new system are therefore reported as
    a descriptive subgroup (§8), and the limitation is reported with the test result.
* **Required sensitivity analyses on the label** (the owner's conditions; #61). They are
  reported, and none is used to select a model.
  * **No influence on development.** No sensitivity analysis feeds feature selection, tuning,
    model selection, calibration, thresholds or any other development decision. S2, S3 and S4
    run only after the primary model, its calibrator and its thresholds are frozen on 2023 (§4),
    and S1 is computed on the frozen primary model (confirmed by the owner, 2026-12-10, detail 1).
  * **Same configuration** (confirmed by the owner, 2026-12-10, detail 2). S2 and S4a reuse the
    primary LightGBM's tuned hyperparameters, its number of boosting rounds and its
    class-weighting choice (§5), with no tuning, early stopping or weighting choice of their
    own, and the first seed.
  * **S1:** discrimination, calibration and alert rates separately for each reporting regime.
  * **S2: DfT-adjusted severity, a validation-only secondary analysis** (its scope: the owner's
    decision F2, 2026-12-07).
    * Where feasible: the primary configuration (above), trained on 2019–2022 with DfT-adjusted
      soft labels (ADR-0006), compared with the primary model on 2023, against both the recorded
      and the adjusted label.
    * **How** (confirmed by the owner, 2026-12-10, detail 5):
      * a soft label p (DfT's adjusted KSI probability) enters training as two weighted rows,
        KSI with weight p and not KSI with weight 1 − p. If the primary model weights the
        positive class, the KSI rows are weighted by the same kind of ratio, computed on these
        expected counts (Σ(1 − p) / Σp over 2019–2022);
      * S2 is calibrated on 2023 in the same way as the primary model (§5), against the adjusted
        label with the same two-row weighting. Its 2023 results come from the cross-fitted
        predictions;
      * against the recorded label, the §6 metrics are computed as for any model. Against the
        adjusted label, the same metrics are computed on the two-row weighting, so that each
        collision counts as p of a KSI and 1 − p of a non-KSI. Both models are compared on both
        labels;
      * a collision's two rows always stay together: calibration folds and bootstrap resamples
        are drawn over collisions, and the folds are stratified on the recorded label.
    * It never replaces the primary target, is never selected, and is never scored on 2024 or
      2025.
    * **The caveat, stated with every S2 result.** DfT revises the adjustments of the whole
      back series with each release, so the 2019–2023 adjusted labels come from a model updated
      with 2024 data. S2's training and validation labels therefore carry information from the
      sealed test year. _Note of 2026-12-29:_ the model was updated with 2025 data as well
      (ADR-0006), so these labels also carry information from the drift year.
    * **No test-set leakage.** Beyond the rule above, S2's model and outputs are kept apart
      from the primary pipeline and the test run, and no 2024 or 2025 row is ever passed to it.
      The 2024 information in its labels therefore stays inside S2's own reported result.
    * If S2 proves infeasible, the reason goes to the owner, who decides whether to drop it. It
      is never dropped silently.
  * **S3:** the primary model with and without the regime feature.
  * **S4: sensitivity to the uncertain adoption dates** (both analyses: the owner's decision
    F1, 2026-12-07). Two analyses, specified here before any model code. Their values are in
    `params.yaml` (`sensitivity.adoption_dates`), checked against `eda.json` by a test. No 2024
    data informs either design: the evidence is the 2019–2023 records, and DfT's table is
    metadata about forces.
    * **S4a, the known errors of 2019–2023.**
      * For the four switchers whose DfT date disagrees with the record flag (`eda.json` →
        `switch_month_mismatches`), the **flag-derived switch month**, the month from which the
        flag shows injury-based recording, replaces DfT's date (confirmed by the owner,
        2026-12-12, detail 3). A month counts as injury-based when at least half of the force's
        records that month carry the flag (`ml/configs/eda.yaml` → `injury_based_majority`,
        0.5). The flag must switch once, cleanly, with both sides of the switch observed within
        the EDA's 12-month window:

        | Force | DfT's date | Flag-derived switch month | Offset |
        |---|---|---|---|
        | Sussex | 2019-04 | 2019-06 | +2 |
        | Police Scotland | 2019-06 | 2019-07 | +1 |
        | Nottinghamshire | 2021-02 | 2022-01 | +11 |
        | Dyfed-Powys | 2023-06 | 2023-05 | −1 |

        Every other force keeps DfT's date.
      * The primary configuration (above) is retrained on 2019–2022 with the regime feature built
        from these months (and DfT's dates for every other force). It gets its own calibrator and
        thresholds, refitted on 2023 in the same way as the primary model's, because its raw scores
        differ from the primary model's (confirmed by the owner, 2026-12-10, detail 4, rather than
        reusing the primary model's).
      * It is compared with the primary model (first seed) on 2023 and, in the single test run,
        on 2024, with the §6 metrics. It is not scored on 2025 (detail 4). In 2024 both models
        receive the same inputs, because all four months precede 2024; only the model differs.
      * The flag is used here only as evidence about these four dates, inside a sensitivity
        analysis. The primary feature keeps DfT's dates (decision J). S4a uses neither DfT's
        adjusted labels nor any 2024 information. The option put to the owner also used DfT's
        adjustments as evidence; they are left out because they carry 2024 information (M1
        report, finding 10; detail 3).
      * **Not adoption dates** (confirmed by the owner, 2026-12-12, detail 3). These four months
        are flag-derived switch months, never verified adoption dates, and every S4a result
        calls them that. They are fixed from the 2019–2023 records alone and never revised with
        later data, 2024's included. Every S4a result states their limitations:
        * a flag-derived switch month is the month from which most of the force's records carry
          the flag, which need not be the month the force adopted its system: a roll-out can be
          gradual, and records can be entered late;
        * the majority threshold, 0.5, is a convention, fixed before any model;
        * the resolution is one month;
        * only these four forces are corrected; every other force keeps DfT's date, which DfT
          calls indicative;
        * all four months precede 2024, so in 2024 S4a and the primary model receive the same
          inputs, and S4a shows only what training with these months changes.
    * **S4b, the unknown errors of the test-year switchers.** Performed **only inside the
      authorised final test evaluation** (§10).
      * The five forces whose DfT date falls in 2024 (Leicestershire, Northamptonshire,
        Cheshire, Cleveland, Derbyshire) have their dates shifted together by the same whole
        number of months, one run per offset, for every offset from −1 (a month before DfT's
        date) to +11, except 0. The range is that of S4a's offsets (confirmed by the owner,
        2026-12-10, detail 6, with the two items below).
      * The frozen primary model (first seed), calibrator and thresholds re-score 2024 with the
        shifted regime feature. Nothing is retrained, recalibrated or re-thresholded.
      * Reported for each offset: the §6 metrics on all of 2024 and on the five forces' 2024
        collisions (subject to the §8 minimums), their change from DfT's dates, and the number
        of collisions whose regime changes. No offset is chosen; all are reported.
      * Only the model's input changes: S1 groups keep DfT's dates.
      * Before the test run, S4b's code is exercised only by unit tests on synthetic data, never
        on real data of any year (confirmed by the owner, 2026-12-10, detail 8). Shifting the
        2019–2023 switchers on real data would be a new analysis of development data.
      * Scope (confirmed by the owner, 2026-12-10, detail 7): 2024 only. The six forces dated in
        2025 (Avon and Somerset, Dorset, Wiltshire, Hampshire, Thames Valley, South Wales) are
        not shifted, so the one case that would reach back into 2024 (Avon and Somerset,
        January 2025, at −1) is not covered. The 2025 drift
        results use DfT's dates, and their own date uncertainty is a stated limitation.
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
  * **Ties** count by their expected value under random tie-breaking, as in the budget metrics
    below. ADR-0014 gives the formula. Its History records that this rule was set in review
    after a first full run on 2023, whose PR-AUC used scikit-learn's convention and was not
    published. On 2023 the rule raised the heuristic's PR-AUC (ADR-0014). It leaves the
    primary comparison unchanged.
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
  * pedestrian, cyclist and motorcycle involvement;
  * test and drift years only: the collisions recorded under a reporting system that DfT's
    Table 2 lists as "Other", from each force's adoption date (§3). The group is defined from
    Table 2 alone, and is descriptive.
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
    * LightGBM with the `borderline` tier and S3 (without the regime), each with the first
      seed;
    * S4a (flag-derived switch months, first seed), on 2024 only (§3);
    * S4b: the primary LightGBM (first seed) re-scored on 2024 with each shifted date (§3).
      This is the only place S4b exists.
  * Never scored on 2024 or 2025: S2, the run without 2020, tuning models, and any candidate
    not selected on 2023.
  * S1 groups, the "Other"-system group (§8) and the key secondary analysis use DfT's
    adoption dates for each year.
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
* **1.2 (2026-12-07).** The owner confirmed the remaining M1 STOP decisions (M1 report, §4), still
  before any model code. Recorded:
  * S4 (decision F1): both analyses, S4a and S4b, with S4b only inside the final test
    evaluation;
  * S2 (decision F2): validation only, with its caveat and its separation from the test run;
  * no override of DfT's dates (decision J).

  Added: the rule that no sensitivity analysis feeds a development decision, the specification
  of S2 and S4, S4's values in `params.yaml` with their tests, and S4a and S4b in the test run
  (§10). The details that the owner's decisions did not fix are marked in §3 as pending the
  owner's confirmation and listed in the M1 report (§4). Nothing else changed.
* **1.2, editorial (2026-12-07, #65).** §2 describes how RAS0101 is now stored. No rule
  changed.
* **1.3 (2026-12-10, #93).** The owner's M2 STOP decisions, made after the baselines' validation
  results and before any model has seen the test year. Added:
  * §6: PR-AUC's ties, pointing to ADR-0014 and its history;
  * §3, §8 and §10: the limitation on reporting systems unseen in training, and the
    descriptive "Other"-system group in the test and drift years (ADR-0011, question (a)).

  The header is updated to match. The nine details pending since 1.2 are still pending. Nothing
  else changed.
* **1.3, confirmations (2026-12-10, #96).** The owner confirmed details 1, 2 and 4–9 of the M1
  report's list as written: each mark in §3 now says so. No rule changed, so the version is
  unchanged. Detail 3, the source of S4a's alternative months, is still pending: the owner
  asked for a revised explanation first.
* **1.4 (2026-12-12, #96).** After the revised explanation, the owner accepted detail 3 as written,
  before any model has seen the test year and before any LightGBM model or S4a analysis code exists
  (only S4a's parameters and their validation do; the M2 baselines are the only models): S4a uses
  the four flag-derived switch months, described as such and never as verified adoption dates, fixed
  from 2019–2023 records only; the primary model keeps DfT's dates (decision J). §3 now says so,
  under "Not adoption dates", with the limitations that every S4a result states. That text adds
  rules on how S4a's months are named, fixed and reported, so this is a new version. The list of
  `params.yaml` values and §10 use the same name; the key keeps its name, `evidence_switch_months`.
  The analysis, its months and its data are unchanged. No detail of the M1 report's list is pending.
* **1.4, notes (2026-12-29, #21).** Before STOP 1, after the results on 2023 and before any model
  has seen the test year, the owner approved a dated note on wording that no longer matched the
  record. It stands beside each of the three passages, whose own text is unchanged: §2, on what
  had been seen of 2024, and §3, twice, on the data behind DfT's adjusted labels. No rule,
  parameter or analysis changed, so the version is unchanged.
