---
status: accepted
date: 2026-12-03
decision-makers: project owner (Ibrahim Ayadi), Claude Code
---

# The modelling population excludes self-completion reports and self-reported codes

## Context and Problem Statement

STATS19 records how each collision reached the police in
`did_police_officer_attend_scene_of_accident`:
* 1: police attended;
* 2: police did not attend, but were told at the time;
* 3: a **self-completion form**: a member of the public reported the collision later, typically
  at a police station;
* −1: missing.

GoldenHour predicts severity **at the first emergency call**. A self-completion report is, almost
by definition, not an emergency call.

The reviewer of PR #48 measured the 2019–2022 training years (unsealed):
* self-completion reports are about 12% of collisions, with a KSI rate of about 7% against about
  23% for the rest;
* several "unknown (self reported)" codes of **allowed** columns occur **only** in these reports:
  * `junction_detail_historic` 99;
  * `junction_control` 9;
  * `pedestrian_crossing` 99;
  * `carriageway_hazards` 99;
  * `special_conditions_at_site` 9;
  * `road_surface_conditions` 9.

So the police-attendance information, which is excluded as a column (ADR-0007), would leak back
in through the *values* of allowed columns. Recoding the codes to "missing" does not help: in the
2024-specification columns, the same records are already −1. The ADR-0007 review raised this as
a blocker.

Which collisions form the modelling population?

## Decision Drivers

* The population must match the use case: collisions that generate an emergency call.
* No label information may reach a model, through column names or through values.
* The same population definition must apply to every split (train, validation, test, drift).

## Considered Options

* **Exclude self-completion reports** (attendance code 3) from every split.
* **Keep all collisions** and recode the self-report-only codes to missing.
* Decide later (at the M1 STOP).

## Decision Outcome

Chosen option: **exclude self-completion reports**. The owner decided this on 2026-12-02, and
extended it on 2026-12-03 (amendment below).

* The modelling population is every collision that:
  * is not a self-completion report (attendance code 1, 2 or −1), **and**
  * carries **no code that the data guide labels as self-reported** ("… (self reported)",
    "… (self rep only)") in any column of the collision, vehicle or casualty tables.

  The same rule applies to every split. The processed table keeps every collision with three
  flags (`self_completion_report`, `self_report_coded`, `in_population`), so the data card and
  EDA can describe what was excluded.
* The build checks, row by row, that no self-report code is left in the population, and fails
  if one is (`no_self_report_code_in_population`).
* Attendance stays an excluded column. It is used only to define the population, never as a
  feature.

### Amendment (2026-12-03, owner's decision)

The first real build showed that self-report codes also occur outside self-completion reports.
The PR #52 review found a coherent batch in 2023: about 490 collisions with police attendance
code 2, mostly in November and December, carrying several collision-table self-report codes at
once, with a KSI rate well below the population's. In 2019–2022, by contrast, at most one
collision a year that is not a self-completion report carries a collision-table self-report code
(`contracts.json`, `self_report_coded_by_source`). The batch sits in 2023, the year used to fit
calibration and choose thresholds.

Masking the codes to missing was rejected for the reason given below: missingness itself would
mark the records. The owner chose to **exclude these collisions too**.

The rule covers every column, not only feature columns, so the population does not change when
the feature list changes. The build's counts (`reports/data_quality/contracts.json`, per year under
`population`; `self_report_coded_by_source` gives the count for each column):

| Year | Self-completion reports excluded | Not self-completion reports (`not_self_completion_reports`) | Excluded for a self-report code (`self_report_coded_excluded`) | Share of the not-self-completion reports | Of which, the code is in a feature column (`self_report_coded_in_feature_columns`) | Population |
|---|---|---|---|---|---|---|
| 2019 | 9,942 | 107,594 | 469 | 0.44% | 4 | 107,125 |
| 2020 | 9,118 | 82,081 | 17 | 0.02% | 10 | 82,064 |
| 2021 | 14,364 | 86,723 | 25 | 0.03% | 8 | 86,698 |
| 2022 | 17,944 | 88,060 | 30 | 0.03% | 11 | 88,030 |
| 2023 | 21,233 | 83,025 | 557 | 0.67% | 518 | 82,468 |
| **2019–2023** | **72,601** | **447,483** | **1,098** | **0.25%** | **551** | **446,385** |
| 2025 | 23,013 | 78,512 | 369 | 0.47% | 292 | 78,143 |

* **The denominator** of the exclusion is every collision that is not a self-completion report:
  police attended (attendance code 1), were told at the time (2), or attendance is missing (−1).
  Self-completion reports reach the police too, but later and on a form; they are excluded
  first, whatever codes they carry.
* **The narrower count.** When the owner decided, the counts quoted to them covered only columns
  that feed an allowlisted feature (allowed or borderline): 4, 10, 8, 11, 518 and 292. These are
  the figures under allowlist version 1, whose feature sources `contracts.json` identifies
  (`feature_columns`: the allowlist's version and the SHA-256 of its sorted source columns). If
  the allowlist's sources change in M2, the build recomputes the count, and the report shows
  that it used another list. The owner chose the rule over every column.
* **The 2019 batch.** 465 of the 469 exclusions in 2019 carry a code only in columns that feed no
  feature. 452 carry the self-report code of `vehicle_direction_from`, and 452 that of
  `vehicle_direction_to` (`self_report_coded_by_source`).

### Reconciliation (2026-12-07, #63)

At the M1 STOP the owner confirmed the rule but not the counts. The M1 report gave the per-year
figures and "a gap of 547 collisions in 2019–2023", and 547 read as a total, while the figures sum
to 1,098. The figures were right, but the report did not say what 547 was, nor give a denominator:
* **The total.** In 2019–2023 the rule excludes **1,098** of the **447,483** collisions that are
  not self-completion reports (0.25%). In 2025, 369 of 78,512 (0.47%).
* **What 547 was.** The gap between the rule and the narrower count first quoted:
  1,098 − 551 = 547 collisions excluded although no feature column carries their code (in 2025:
  369 − 292 = 77).
* **What changed.** Only the documentation and the report. The build's report now also gives
  the denominator, the feature-column count and the allowlist it used, so every figure above
  comes from `contracts.json`. The rule and the population are unchanged (the processed table's
  hash is unchanged).
* **Status.** Final: the owner accepted the reconciled counts on 2026-12-10, with the rule
  unchanged.

### Consequences

* Good, because the population matches the call-time use case.
* Good, because the self-report leakage path disappears by construction, and a failing check
  guards it.
* Good, because the population is the same whatever features a model uses.
* Bad, because population membership is itself decided after the event. At deployment, though,
  every call *is* in the population, because self-completion reports never arrive as calls. The
  model card must say that the model does not apply to collisions reported later.
* Bad, because the base rate of the population is higher than that of all reported collisions.
  The rate on all collisions is not comparable with DfT's published headline figures, and the
  EDA reports both.
* Bad, because a few collisions that are not self-completion reports are excluded although only
  a non-feature column carries the code: 547 in 2019–2023 and 77 in 2025.

### Confirmation

* The processed table carries `self_completion_report`, `self_report_coded` and
  `in_population`; its contract checks that `in_population` follows the rule above.
* `reports/data_quality/contracts.json` shows, per year, both exclusion counts, their
  denominator, the feature-column count, the counts per source column, and no
  `no_self_report_code_in_population` failure.
* #49: the feature builder keeps only `in_population` rows, with a test.
* `EVALUATION_PROTOCOL.md` states the population.

## Pros and Cons of the Options

### Keep all collisions, recode the codes

* Bad, because missingness itself marks the self-reports, so leakage remains. It would also keep
  in the population collisions that never generate a call.

## More Information

* Issue #8, the PR #48 review. ADR-0007 (allowlist), ADR-0006 (label handling).
