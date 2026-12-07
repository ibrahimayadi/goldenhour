---
status: accepted
date: 2026-12-07
decision-makers: project owner (accepted (c) with conditions, 2026-12-07); Claude Code (proposed)
---

# Label: KSI as recorded, with the reporting regime as a feature and pre-specified sensitivity analyses

## Context and Problem Statement

GoldenHour's label is whether a collision was fatal or serious (KSI). Police forces moved, at
different times, from officers judging severity to injury-based reporting systems (IBRS: CRASH,
COPA and others). For the same injuries, an IBRS records "serious" more often. DfT therefore
publishes record-level severity-adjustment probabilities: the estimated chance that each
non-fatal collision would have been recorded as serious under an IBRS. Spec §2 asks us to study
this in the EDA and to choose:
* **(a)** adjusted probabilities as soft labels or weights;
* **(b)** restrict to forces on IBRS;
* **(c)** reporting system as a feature, plus a sensitivity analysis.

### Evidence

The evidence comes from the development years 2019–2023, modelling population only (ADR-0008).
All numbers are in `reports/metrics/eda.json`, from `goldenhour.eda`, with figures 2–4 in
`reports/figures/`.

Each collision's regime follows **DfT's published adoption date** for its force: Table 2 of DfT's
"Guide to severity adjustments for reported road casualties, Great Britain". It is read by code,
and the parsed table's hash is pinned (`goldenhour.data.reporting_systems`,
`ml/configs/reporting_systems.yaml`, ADR-0010). The whole adoption month counts as
injury-based. DfT calls the dates indicative.

* **Checked against DfT's own data** (the record-level flag, and the records DfT adjusts):
  * At the year level, outside switch years, the dates agree with both. DfT adjusts 66–72% of
    records in severity-based periods.
  * The exception is the Metropolitan Police, the largest force. It is injury-based by DfT's
    date (COPA), and DfT never adjusts its records, yet its `collision_injury_based` flag is
    almost always 0. The flag alone cannot define the regime.
  * Month by month, 4 of the 6 switchers are off by at least a month: Sussex, Police Scotland,
    Nottinghamshire (February–December 2021; in effect it switched in January 2022) and
    Dyfed-Powys. In those months the flag and DfT's adjustments agree with each other against
    the date. They hold 2,886 population collisions, and most of the 0.0–2.3% of records DfT
    adjusts in injury-based periods (`switch_month_mismatches`).
* **The regime moves the recorded label.** In 2023, recorded KSI was 29.2% of collisions under
  injury-based reporting and 24.3% under severity-based reporting; DfT's adjustment brings both
  to 29.2% (figure 4). That comparison is confounded with region; the switching forces show the
  effect within a force.
* **Switching forces show the shift directly** (recorded KSI, by year):
  * West Yorkshire, which switched in 2021: 21.2% (2020), 26.6% (2021) and 28.9% (2022), while
    its collision count rose (2,764, 3,885 and 4,397).
  * Nottinghamshire: 20.5% (2021) and 27.4% (2022). Table 2 dates its switch to February 2021,
    but in 2021 DfT still adjusted 76% of its records; in effect it switched in 2022.
  * Greater Manchester: 19.2% (2020) and 38.4% (2022). Its collision count also halved over the
    period, which confounds this comparison.
* **Regime coverage.**
  * Over 2019–2023, 22 of 44 forces were injury-based throughout, 16 severity-based throughout,
    and 6 switched.
  * Severity-based periods hold **31.8%** of the 2019–2023 population. The share fell from 38.0%
    (2019) to 27.8% (2023). They include every Welsh force in 2019–2022; London (the Met and the
    City of London) is injury-based throughout.
* **DfT's adjustment can also lower a force's rate.** Hampshire, severity-based throughout: 25.3%
  recorded, 23.5% adjusted (2023).
* **The base rate drifts upward even for forces whose regime never changed:** from 21.9% (2019)
  to 27.3% (2023) for the 22 forces injury-based throughout, and from 21.4% to 24.2% for the 16
  severity-based throughout (`rates_by_adoption_group`).
* **DfT revises the adjustments for the whole back series as data is added.** Its severity
  adjustment guidance (docx) says the adjustments "are updated alongside each publication" and
  that "the back series of data is revised each time new data is added". The adjusted values
  published for 2019–2023 in the 2025-edition release therefore come from a model updated with
  the 2024 and 2025 data.

## Decision Drivers

* The label used for evaluation must be an observation, not another model's output.
* No information from the sealed year may reach training (CLAUDE.md rule 2).
* The population must stay representative (Wales and every region are needed for RQ3).
* The measurement problem must be reported, not hidden.

## Considered Options

* **(a) DfT-adjusted probabilities as soft labels or weights.**
* **(b) Injury-based forces only.**
* **(c) Recorded KSI, with the reporting regime as a feature, plus sensitivity analyses.**
* A hybrid: train on adjusted soft labels, and evaluate only on injury-based periods.

## Decision Outcome

Chosen option: **(c)**. The owner accepted it on 2026-12-07, with the conditions below, which are
part of this decision.

### The owner's conditions (2026-12-07)

1. **Label.** Recorded KSI stays the primary target. The reporting regime becomes a model
   feature in the M2 feature allowlist. It is derived from DfT's adoption dates and the police
   force, not from the unreliable record-level flag. The known inaccuracies of the adoption
   dates, and their limitations, are documented.
2. **Required sensitivity analyses** (M2/M3), recorded in `docs/EVALUATION_PROTOCOL.md`:
   * performance with and without the reporting-regime feature (S3);
   * discrimination and calibration separately for each reporting regime (S1);
   * sensitivity to the uncertain adoption dates (S4);
   * where feasible, a comparison against DfT-adjusted severity as a secondary analysis (S2),
     which never replaces the primary target.
3. **Interpretation.** Recorded KSI reflects both the underlying severity of the collision and
   police reporting practice. A gain in predictive performance must not automatically be read as
   better identification of actual injury severity.
4. **Test-set protection.** No 2024 data may be accessed for feature selection, tuning, the
   design of any sensitivity analysis, or model selection. The sealed-test protocol is kept
   unchanged.

Later the same day (M1 report, §4), the owner accepted both S4 analyses, S4a and S4b (decision
F1), and S2 as a validation-only analysis (decision F2). Protocol version 1.2 specifies them.
The details these decisions did not fix await the owner's confirmation.

* **Label.** `ksi` = the collision's recorded severity is fatal or serious. All metrics on
  validation, test and drift are computed against this label.
* **Reporting-regime feature** (`reporting_regime`: injury-based or severity-based), built in M2
  (#53).
  * Each collision gets the regime in force on its date: injury-based from the first day of
    DfT's adoption month for its force.
  * Its inputs are `police_force` and `date`, both allowed, and DfT's published table, which is
    metadata about forces rather than about any collision. The record flag and the adjusted
    values are **not** inputs; the EDA uses them only to check the dates.
  * A force's reporting system is an administrative fact that the force knows on the day of the
    call, so the regime is known at first report. The same rule applies to every year, the test
    and drift years included.
  * DfT's dates are used as published, with no override based on the record-level flag, even
    for the four mis-dated switchers (the owner's decision J, 2026-12-07; ADR-0010). S4
    measures the effect of their errors.
  * The forces that switched in 2024 cannot be checked before the test; the protocol states this
    as a limitation.
  * It goes into the allowlist (ADR-0007) in M2 (#53).
* **Pre-specified sensitivity analyses** (`docs/EVALUATION_PROTOCOL.md`):
  * **S1:** discrimination, calibration and alert rates within each regime (a subgroup of RQ3).
  * **S2:** where feasible, the model trained on DfT-adjusted soft labels (each non-fatal
    collision weighted by its adjusted probability). It is compared with the primary model on
    validation, against both recorded and adjusted labels. It is reported, never selected, and
    never scored on the test year. Its training labels carry information from the sealed year
    (see the evidence), which is stated with its results. The owner accepted it on 2026-12-07 as
    a validation-only secondary analysis that must not introduce test-set leakage; protocol
    version 1.2 states how.
  * **S3:** the primary model with and without the regime feature.
  * **S4:** sensitivity of the results to the uncertain adoption dates. The owner accepted both
    analyses on 2026-12-07; protocol version 1.2 specifies them before any model code:
    * **S4a** retrains the primary configuration with the switch months the record flag shows
      for the four mis-dated switchers, and compares it with the primary model;
    * **S4b** re-scores the frozen model with the 2024 switchers' dates shifted, only inside the
      authorised final test evaluation, with no influence on any development decision.
  * **Key secondary:** the primary comparison restricted to injury-based periods, where the
    recorded label equals DfT's adjusted one.
* **RQ4.** The expected-risk model includes the regime, so "more severe than expected" is not
  driven by how a force records severity. The regime map is shown next to the excess map.

### Consequences

* Good, because every reported metric is against an observed outcome.
* Bad, because that outcome mixes injury severity with reporting practice: a better score on
  recorded KSI is not, by itself, better identification of actual injury severity (the owner's
  condition 3).
* Good, because no training label depends on a model updated with the sealed year.
* Good, because the population keeps every force, and the regime effect is measured (S1–S4, key
  secondary) instead of assumed away.
* Bad, because recorded KSI under-counts serious injuries in severity-based forces. With the
  regime feature, predictions for those forces partly reproduce their recording practice. The
  model card must say that a prediction means "would be recorded as KSI under the force's
  system".
* Bad, because part of the model's advantage over the heuristic may come from learning which
  forces record more KSI: the model sees the force, the location and the regime, and the
  heuristic does not. The key secondary analysis isolates the comparison where recording is
  comparable.
* Bad, because under a shared alert budget, calls from severity-based forces may receive fewer
  alerts because of how those forces record severity, not because their collisions are less
  severe. S1 reports the alert rate per regime, and the model card must state this equity risk.
* Bad, because the base rate drifts upward, so calibration fitted on 2023 may not hold in 2024.
  The protocol reports calibration in the large on the test year and forbids recalibrating on
  it.
* Bad, because the regime is confounded with region (Wales was severity-based throughout
  2019–2022). Subgroup results by country and by regime must be read together.

### Confirmation

* M2 builds the regime feature with a test that reproduces the EDA's regimes, including the Met
  (injury-based) and the switch years (#53).
* The protocol (version 1.2) pre-specifies the label, S1–S4 (S4's design included), the key
  secondary analysis, the interpretation statement and the test-set protection, before any
  model code.
* #61 tracks the label sensitivity analyses in M3.

## Pros and Cons of the Options

### (a) Adjusted probabilities

* Good, because they estimate an IBRS-equivalent severity for every force, which is closest to
  "how badly hurt".
* Bad, because they are a DfT model's outputs, revised as years are added, including the sealed
  2024. Training on them would let test-year information into the labels, and test labels for
  severity-based forces would themselves be model outputs. That is why they are kept for S2 only.

### (b) Injury-based forces only

* Good, because the labels are the most comparable.
* Bad, because it removes 31.8% of the 2019–2023 population, including all of Wales in
  2019–2022 and 16 forces throughout. That makes the population unrepresentative and weakens RQ3.

### (c) Regime feature plus sensitivity analyses

* Good, because it is observable, representative and transparent.
* Bad, because of the consequences listed above.

### Hybrid: adjusted training labels, injury-based evaluation

* Good, because training would see an IBRS-equivalent label everywhere.
* Bad, because it combines (a)'s risk on the training side with (b)'s loss of representativeness
  on the evaluation side. Its useful parts are kept separately: S2 trains on adjusted labels, and
  the key secondary analysis evaluates on injury-based periods.

## More Information

* Issue #7. Spec §2 ("Label measurement issue"). ADR-0005 (back-series revisions), ADR-0007
  (allowlist), ADR-0008 (population).
* DfT, "Guide to severity adjustments for reported road casualties, Great Britain" (gov.uk,
  checked 2026-12-03): Table 2 (adoption dates); the adjustment estimates slight and serious
  injuries "as if all police forces were using injury-based reporting systems"; all Scottish
  forces are grouped as Police Scotland in the model.
* DfT, "Road safety open data – severity adjustment guidance" (docx, gov.uk, checked
  2026-12-03): the back series is revised each time new data is added; fatal casualties and
  collisions "are not given an adjustment probability". In the data their adjusted values are
  0 and 0, and treating them as certainly KSI reproduces RAS0101's adjusted totals exactly
  (`reports/data_quality/contracts.json`).
* `police_force` is harmonised in M2: Scotland is recorded under eight legacy force codes (91–98)
  in 2019 and as Police Scotland (99) from 2020. The regime lookup already maps them
  (`reporting_systems.yaml`).
