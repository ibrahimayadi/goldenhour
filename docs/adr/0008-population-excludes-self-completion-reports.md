---
status: accepted
date: 2026-12-02
decision-makers: project owner (Ibrahim Ayadi), Claude Code
---

# The modelling population excludes self-completion reports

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

Chosen option: **exclude self-completion reports**. The owner decided this on 2026-12-02.

* The modelling population is collisions with attendance code 1, 2 or −1, in every split. The
  processed table keeps every collision and a flag, so the data card and EDA can describe what
  was excluded.
* The build counts, per year and per feature source column, the population records that still
  carry a code the guide labels as self-reported. The first real build (2026-12-03) found:
  * 4–25 records a year in 2019–2022;
  * about 3,000 in 2023, mostly about 490 collisions with several such codes at once;
  * 356 in 2025.

  These are reported, not a build failure. M2's feature builder applies the population filter
  and then **masks these codes to missing** before any feature is built (#49).
* Attendance stays an excluded column. It is used only to define the population, never as a
  feature.

### Consequences

* Good, because the population matches the call-time use case.
* Good, because the self-report leakage path disappears by construction, and a check guards it.
* Bad, because population membership is itself decided after the event. At deployment, though,
  every call *is* in the population, because self-completion reports never arrive as calls. The
  model card must say that the model does not apply to collisions reported later.
* Bad, because the base rate of the population is higher than that of all reported collisions.
  The rate on all collisions is not comparable with DfT's published headline figures, and the
  EDA reports both.

### Confirmation

* The processed table carries `self_completion_report`.
* `reports/data_quality/contracts.json` shows, per year, the number of self-completion reports
  excluded and the count of self-report codes left in the population (masked in M2).
* #49 must include a test that no self-report code reaches a model input.
* `EVALUATION_PROTOCOL.md` states the population.

## Pros and Cons of the Options

### Keep all collisions, recode the codes

* Bad, because missingness itself marks the self-reports, so leakage remains. It would also keep
  in the population collisions that never generate a call.

## More Information

* Issue #8, the PR #48 review. ADR-0007 (allowlist), ADR-0006 (label handling).
