---
status: proposed
date: 2026-12-03
decision-makers: Claude Code (proposed; for the owner's decision at the M1 STOP)
---

# Label: KSI as recorded, with the reporting regime as a feature and pre-specified sensitivity analyses

## Context and Problem Statement

GoldenHour's label is whether a collision was fatal or serious (KSI). Police forces moved, at
different times, from officers judging severity to injury-based reporting systems (IBRS: CRaSH,
COPA). For the same injuries, an IBRS records "serious" more often. DfT therefore publishes
record-level severity-adjustment probabilities: the estimated chance that each non-fatal
collision would have been recorded as serious under an IBRS. Spec §2 asks us to study this in
the EDA and to choose:
* **(a)** adjusted probabilities as soft labels or weights;
* **(b)** restrict to forces on IBRS;
* **(c)** reporting system as a feature, plus a sensitivity analysis.

### Evidence

The evidence comes from the development years 2019–2023, modelling population only (ADR-0008).
All numbers are in `reports/metrics/eda.json`, from `goldenhour.eda`, and figures 2–4 are in
`reports/figures/`.

* **The regime moves the recorded label a lot.** In 2023, KSI was 30.8% of collisions in
  injury-based force-years and 23.7% in severity-based ones. DfT's adjusted rate for the
  severity-based force-years was 26.9%.
* **Switching forces show the shift directly.**
  * Greater Manchester: recorded KSI rose from 17.4% (2019) to 30.8% (2021, the year it
    switched) and 38.4% (2022). DfT's adjusted series moved smoothly: 26.5%, 31.9%, 38.5%.
  * West Yorkshire: the same pattern; it switched in 2021.
* **Regime coverage.**
  * 26 forces are injury-based in every development year, 22 in none, and 4 switched.
  * Severity-based force-years are **47.8%** of the population. They include the Metropolitan
    Police (London) and every Welsh force; Dyfed-Powys switched partly in 2023.
* **DfT's record-level flag is not the whole story.**
  * The Met's `collision_injury_based` flag is 0 in every year, yet DfT's adjusted value equals
    the recorded one for all Met records: DfT made no adjustment.
  * DfT's adjustment can also *lower* a force's rate. Hampshire: 25.3% recorded, 23.5%
    adjusted (2023).
* **The base rate drifts upward even within injury-based forces.** Police Scotland: 38.7% (2020)
  to 44.0% (2023). Recorded KSI in the population rose from 22.4% (2019) to 27.8% (2023).
* **DfT re-estimates the adjustments for the whole back series at every release** (ADR-0005).
  The current values for 2019–2023 come from a model fitted on data that includes 2024 and 2025.

## Decision Drivers

* The label used for evaluation must be an observation, not another model's output.
* No information from the sealed year may reach training (CLAUDE.md rule 2).
* The population must stay representative (London, Wales and Scotland are needed for RQ3).
* The measurement problem must be reported, not hidden.

## Considered Options

* **(a) DfT-adjusted probabilities as soft labels or weights.**
* **(b) Injury-based forces only.**
* **(c) Recorded KSI, with the reporting regime as a feature, plus sensitivity analyses.**

## Decision Outcome

Proposed: **(c)**.

* **Label.** `ksi` = the collision's recorded severity is fatal or serious. All metrics on
  validation, test and drift are computed against this label.
* **Reporting-regime feature.** A force-and-year lookup (`reporting_regime`: injury-based or
  severity-based). It is built in M2 as a reviewed config from DfT's data. A force-year counts as
  injury-based when most of its records carry DfT's injury-based flag, **or** when DfT made no
  adjustment to its records (the Met case).
  * The regime is a property of the force on the date of the call, so it is known at first
    report.
  * For years after the last development year (the test year 2024 and the drift year 2025),
    the lookup carries the 2023 regime forward. That is what a dispatch system would know in
    advance. A force that switched after 2023 is therefore misclassified there; this is
    reported.
  * It goes into the allowlist (ADR-0007) once accepted. Its sources, `police_force` and
    `date`, are already allowed.
* **Pre-specified sensitivity analyses** (`docs/EVALUATION_PROTOCOL.md`):
  * **S1:** discrimination and calibration within each regime (a subgroup of RQ3).
  * **S2:** the model trained on DfT-adjusted soft labels (each non-fatal collision weighted by
    its adjusted probability). It is compared with the primary model on validation, against both
    recorded and adjusted labels. It is reported, never selected.
  * **S3:** the primary model without the regime feature.
* **RQ4.** The expected-risk model includes the regime, so "more severe than expected" is not
  driven by how a force records severity. The regime map is shown next to the excess map.

### Consequences

* Good, because every reported metric is against an observed outcome.
* Good, because no training label depends on a model fitted with the sealed year.
* Good, because the population keeps London, Wales and Scotland, and the regime effect is
  measured (S1–S3) instead of assumed away.
* Bad, because recorded KSI under-counts serious injuries in severity-based forces. With the
  regime feature, predictions for those forces partly reproduce their recording practice. The
  model card must say that a prediction means "would be recorded as KSI under the force's
  system".
* Bad, because the upward drift of the base rate, together with forces switching after 2023,
  means calibration fitted on 2023 may not hold in 2024. The protocol reports calibration in the
  large on the test year and forbids recalibrating on it.
* Bad, because the regime is confounded with region (for example London and Wales). Subgroup
  results by country and by regime must be read together.

### Confirmation

* M2 builds the regime lookup with a test that reproduces the classification above from
  `eda.json`, including the Met.
* The protocol pre-specifies S1–S3 and the label.
* The owner accepts or changes this ADR at the M1 STOP, before any model code exists.

## Pros and Cons of the Options

### (a) Adjusted probabilities

* Good, because they estimate an IBRS-equivalent severity for every force, which is closest to
  "how badly hurt".
* Bad, because they are a DfT model's outputs, re-fitted at each release on all years, including
  the sealed 2024. Training on them lets test-year information into the labels, and test labels
  for severity-based forces would themselves be model outputs. That is why they are kept for S2
  only.

### (b) Injury-based forces only

* Good, because the labels are the most comparable.
* Bad, because it removes 47.8% of the population, including London and almost all of Wales.
  That makes the population unrepresentative and breaks RQ3.

### (c) Regime feature plus sensitivity analyses

* Good, because it is observable, representative and transparent.
* Bad, because of the consequences listed above.

## More Information

* Issue #7. Spec §2 ("Label measurement issue"). ADR-0005 (back-series revisions), ADR-0007
  (allowlist), ADR-0008 (population).
* DfT, "Road safety open data – severity adjustment guidance" (gov.uk): adjustments are
  probabilities of being serious or slight "as if all forces were using injury-based reporting
  systems". Fatal collisions are not adjusted.
* M2 also harmonises `police_force`. Scotland is recorded under eight legacy force codes (91–98)
  in 2019 and as Police Scotland (99) from 2020.
