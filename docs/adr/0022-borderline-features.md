---
status: accepted
date: 2026-12-20
decision-makers: project owner (decisions E1 and E2 of the plan for #72 and #17, approved as recommended on 2026-12-20); Claude Code (proposed in #72)
---

# The borderline features: their own stage and table, one column each

## Context and Problem Statement

The allowlist's borderline tier has five features that are plausible on a call but recorded by
police afterwards (ADR-0007). They are used only in the pre-specified "with borderline"
sensitivity run: LightGBM with the first seed, calibrated and thresholded on 2023 like the
primary model, and scored in the single test run (protocol §1 and §10). Issue #72 builds them;
#17 runs the comparison.

Two facts of the repository constrain how:

* **Every frozen model stage depends on the feature code.** `validate_baselines`,
  `freeze_baseline_thresholds`, `tune_lightgbm`, `refit_lightgbm` and `validate_lightgbm` depend
  on `features/table.py`, `features/allowlist.py`, `features_allowlist.yaml` and the feature
  table, and `build` depends on `involvement.yaml`. Changing any of them reruns the search
  (59 minutes locally) and every stage on 2023. The registry records the frozen models' hashes,
  and its entries on `main` cannot change except for their status (ADR-0020).
* **The gate checks names, one column per allowlisted name** (ADR-0007). Two borderline features
  are vehicle-level, with one value per vehicle, and one is casualty-level.

What the data guide says, checked for this ADR:

* the 2024-format `carriageway_hazards` (codes 11–21) merges three 2011 fields: the old
  `carriageway_hazards` (now `carriageway_hazards_historic`, mapped to 16–20),
  `special_conditions_at_site` (mapped to 11–15 and 21), and `road_surface_conditions` 6 and 7
  (oil or diesel, mud, mapped to 14 and 15);
* the 2024-format `vehicle_manoeuvre` keeps codes 1–15, merges the three "going ahead" codes
  16–18 into 19, and adds 20, "parking".

## Decision Drivers

* Change nothing a frozen stage depends on: the frozen models, their registry entries and their
  2023 results stay as they are.
* No leakage: each feature reads only its allowlisted sources, and the gate is unchanged
  (CLAUDE.md rule 3).
* One coding across 2019–2023, the 2025 drift year and the test years, as ADR-0011.
* Groups designed from the data guide's labels alone: never from outcomes, and never from 2025's
  distributions (protocol §4).

## Considered Options

* **E1, where the features are built:**
  * (a) **their own stage, module, table and report**;
  * (b) in `feature_specs` and `involvement.yaml`, into the feature table.
* **E2, how a multi-valued feature becomes one column:**
  * (a) **one categorical column holding the set of groups present in the collision**;
  * (b) one flag per group, under new allowlist names;
  * (c) one code per collision, chosen by an order of precedence.

## Decision Outcome

Chosen: E1 (a) and E2 (a), approved by the owner on 2026-12-20.

### The stage `borderline_features`

* `python -m goldenhour.features.borderline`; the code groups are in `ml/configs/borderline.yaml`.
* It reads the processed table (keys, labels, population flag and the collision columns it needs;
  the labels are dropped and never written) and the raw vehicle and casualty shards of the
  processed table's years. Each shard is checked against
  the SHA-256 that `data/manifest.json` records before it is read, and a year that is not
  unsealed (`unsealed_years`) stops the stage.
* It writes:
  * `data/features/borderline.parquet`: one row per population collision, with its keys and
    the five features, in the feature table's order;
  * `reports/data_quality/borderline_features.json`, in `features.json`'s format: per year, the
    rows, each feature's missing share, and each categorical feature's shift from the training
    years. It also records the raw vehicle and casualty rows of the population collisions, per
    year (`population_rows`).
* `with_borderline(table, borderline)` adds the five columns to the feature table and refuses any
  difference in the collisions or their order. `select(..., include_borderline=True)` then
  returns the allowed and borderline features through the unchanged gate.
* `table.py`, `allowlist.py`, `features_allowlist.yaml`, `involvement.yaml` and `build.py` are
  unchanged. The module reuses `table.py`'s `Spec`, `build_table` and `year_report`, and imports
  its private `_harmonised` and `_number` rather than copying them, so each coding rule exists
  once.

### The five features

| Feature | Kind | Coding |
|---|---|---|
| `carriageway_hazards` | categorical | DfT's 2024-format code, as ADR-0011: the stage fails if `carriageway_hazards_historic` or `special_conditions_at_site` has a code where it has none. `road_surface_conditions` is not read: it is not one of the feature's sources, and its oil and mud codes reach the feature only through DfT's conversion. |
| `number_of_casualties` | numeric | as `number_of_vehicles`: blank or `-1` is missing, any other non-number stops the build |
| `vehicle_manoeuvres` | categorical | the manoeuvre groups of the collision's vehicles, from the 2024-format code. The stage fails if a vehicle has a historic code but no 2024-format code. |
| `vehicle_impact_circumstances` | categorical | the circumstances of the collision's vehicles: `overturned` (`skidding_and_overturning` 2, 4, 5), `left_carriageway` (`vehicle_leaving_carriageway` 1–8), `hit_object_off_carriageway` (1–11), `hit_object_in_carriageway` (1, 2, 4–12) |
| `child_or_older_casualty` | categorical | `child` (`age_band_of_casualty` 1–3, aged 0–15) and `older` (10–11, aged 66 and over) among the casualties |

A set-valued feature's value is its groups present in any row of the collision, joined by `+` in
the configuration's order (for example `turning+going_ahead`). It is `none` when no group is
present but some row has a known code in the feature's columns, and `-1` ("data missing") when
every code is missing. A population collision with no row in the table stops the stage: the build
requires a vehicle and a casualty row for every collision, so a missing one means the rows given
are not the table's. A group may not list `-1` or a code the guide labels as self-reported.

The manoeuvre groups, from the guide's labels of the 2024-format codes:

| Group | Codes | Labels |
|---|---|---|
| `reversing` | 1 | Reversing |
| `parked_or_parking` | 2, 20 | Parked; Parking |
| `waiting_or_slowing` | 3, 4, 8, 10 | Waiting to go ahead; Slowing or stopping; Waiting to turn left or right |
| `moving_off` | 5 | Moving off |
| `turning` | 6, 7, 9 | U-turn; Turning left; Turning right |
| `changing_lane` | 11, 12 | Changing lane to left or right |
| `overtaking` | 13, 14, 15 | the three overtaking codes |
| `going_ahead` | 19 | Going ahead |

Every code of the 2024-format field is in exactly one group, except `-1` and the self-reported
`99`. The stage checks this against the data guide on every run. The impact circumstances' first
three groups and the child and older groups use `involvement.yaml`'s codes for the EDA's flags,
and a test checks that they agree.

A code that the guide labels as self-reported never reaches the table: the population excludes
such collisions (ADR-0008), and the stage refuses one left in any column it reads.

Checked on the data for this ADR, before the stage existed, by a script that read 2019–2023 codes
alone (no outcome, and nothing from 2025): in the 446,385 population collisions and their 818,025
vehicles, no row has a historic code without the 2024-format code, for either recoded field. The
stage's report confirms the vehicle count: its `population_rows` for 2019–2023 sum to 818,025.

If a check fails on 2025's rows, or in #21 on the test year's, the stage stops and the owner
decides. No fix is designed from those years' data (protocol §4).

### Consequences

* Good, because no frozen stage reruns: the frozen models, their registry entries and their 2023
  results are untouched.
* Good, because the allowlist and its gate are unchanged, and each borderline name is one column.
* Good, because the groups were fixed from the guide's labels before any distribution was seen.
* Bad, because the sensitivity run joins two tables. A mismatch is refused, not repaired.
* Bad, because `vehicle_manoeuvres` can take many values (eight groups, in combination).
  LightGBM learns rare combinations poorly, and a value unseen in training is scored as missing
  (`goldenhour.models.boosting`).
* Bad, because the module imports two private helpers of `table.py`; copying them would make two
  versions of one rule.
* The report shows each year's distributions, 2025's included, as `features.json` does. No
  grouping used them.
* The stage builds 2025's rows now, with every check. The test run (#21) builds 2024's with the
  same functions. Both years are recorded in the 2024 specification itself, so for them the
  conversion check does not test DfT's conversion, as for the allowed recoded features
  (ADR-0011).

### Confirmation

`ml/tests/test_borderline.py`:

* the five features are exactly the allowlist's borderline tier, and every column a feature reads
  is one of its allowlisted sources;
* a feature sees only the columns it declares;
* the conversion checks, the self-reported refusal, the set coding (with hypothesis tests against
  a direct computation), `none` and `-1`, and the refusal of a collision without rows;
* each collision gets its own rows whatever their order and the population (a hypothesis test);
  the categorical columns have the feature table's text type;
* the groups: each code's label in the real guide, the manoeuvre groups' coverage, agreement with
  `involvement.yaml`, and the refusal of `-1` and of self-reported codes;
* the stage: a shard whose hash differs from the manifest, a table or year the manifest lacks,
  and a sealed year, stop it; the table and report it writes; `with_borderline` and `select`
  together.

## Pros and Cons of the Options

### E1 (b), in the feature table

* Good, because the sensitivity run would read one table.
* Bad, because it reruns the search and every 2023 stage, and any change in a frozen pickle's
  bytes would break its registry entry.

### E2 (b), one flag per group

* Good, because a flag is the simplest input for a model.
* Bad, because the new names would change the allowlist, which reruns every frozen stage, as
  E1 (b) does.

### E2 (c), one code by precedence

* Good, because it gives few categories.
* Bad, because any order of precedence is arbitrary, and it discards the other vehicles.

## More Information

* Issues #72 (the features) and #17 (the "with borderline" comparison, which uses them).
* ADR-0007 (the allowlist and its tiers), ADR-0008 (the population), ADR-0011 (the feature table
  and the conversion check), ADR-0016 (release assets), ADR-0020 (the registry), ADR-0021 (the
  frozen models).

## History

* 2026-12-20: accepted with the owner's approval of E1 and E2 (#72).
* 2026-12-20, 01:46 CET: the stage's single run on the real data (133 s locally), in #72's run
  commit. It wrote 524,528 population collisions of 2019–2023 and 2025: the feature table's rows,
  in its order. Every check passed: the shards' hashes, the unsealed years, both conversion
  checks, the groups against the guide, and the self-reported codes. `dvc status` reported every
  other stage unchanged. Before the run, the reviewer's two passes were fixed in `7afb6a5` and
  `3fb2a94`.
