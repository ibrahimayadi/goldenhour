---
status: accepted
date: 2026-12-10
decision-makers: project owner (accepted at the M2 STOP, 2026-12-10); Claude Code (proposed, #49, #53)
---

# The feature table: DfT's 2024-format columns, STATS19 codes as categories, one gate per model call

## Context and Problem Statement

M2's baselines and M3's model need one feature table built from the processed collisions
(`data/processed/collisions.parquet`). The allowlist (ADR-0007) says which features a model may
see and which raw columns each may come from. It does not say how each feature is encoded, nor
how the fields that the 2024 STATS19 specification recoded are harmonised. Its gate also checks
names only, so the builder must make sure that each feature really comes from its listed sources.

## Decision Drivers

* No leakage: a feature must read only its allowlisted sources, and a model must receive only
  allowlisted columns (CLAUDE.md rule 3).
* One coding per feature across 2019–2023 and the 2025 drift year.
* Missing values stay visible rather than being silently imputed in the table.
* Model-agnostic: the logistic regression baseline and LightGBM read the same table.

## Considered Options

* For the recoded fields (`junction_detail`, `pedestrian_crossing`, and later
  `carriageway_hazards`):
  * **use DfT's 2024-format column, and check on every run that it is filled wherever a historic
    column has a code;**
  * apply the guide's 2011-to-2024 conversion to the historic columns ourselves.
* For codes: **keep each STATS19 code as a category, `-1` ("data missing") included**; or map
  codes to labels.

## Decision Outcome

* **Recoded fields: DfT's 2024-format column.** DfT publishes both codings for 2019–2023. In
  every population row of 2019–2023 and 2025, a historic column never has a code when the
  2024-format column is missing. The builder checks this on every run and fails if it breaks, so
  a future release with a gap stops the pipeline. Converting the historic columns ourselves would
  only reproduce DfT's own conversion, with the guide's reviewed defects (ADR-0009) to handle.
* **Encodings** (`goldenhour.features.table.feature_specs`, one `Spec` per feature):
  * categorical: the STATS19 code as text, `-1` kept as its own category. This covers
    `hour_of_day` (from `time`), `month` (from `date`), and every coded field;
  * numeric: `latitude`, `longitude`, `speed_limit` and `number_of_vehicles`. A blank or `-1`
    is missing (NaN), and any other non-number stops the build;
  * binary: the involvement flags the build aggregates from `vehicle_type` and `casualty_class`,
    and `reporting_regime`.
* **Police forces (#53).** Two features need facts about forces, read once per run from the data
  guide and DfT's pinned adoption table (`Forces`):
  * `police_force` maps the eight former Scottish forces (codes 91–98, used only in 2019) to
    Police Scotland (99), as `reporting_systems.yaml` already does for the regime. Otherwise
    2019's Scottish collisions would sit in eight categories that no later year uses;
  * `reporting_regime` is true when the force recorded the collision under injury-based
    reporting: from the first day of its adoption month in DfT's Table 2, used as published for
    every force and year (the owner's decision J; ADR-0010). The record-level flag is never
    read. The feature is in its own allowlist group, `reporting`, so RQ4's expected-risk model
    keeps it when it drops `location` (ADR-0007 amendment).
* **Coordinates: latitude and longitude only.** The OSGR easting and northing are missing in
  exactly the same rows of the processed table in 2019–2023 and 2025
  (`reports/data_quality/feature_checks.json` → `coordinates`, #94), so they add nothing.
* **Report:** `reports/data_quality/features.json` gives, per year, each feature's missing share
  and each categorical feature's shift from the training years (total variation distance
  between the category shares), and the rows where each binary feature is true.
* **Rows:** population only (ADR-0008), every unsealed year (2019–2023 and the 2025 drift year).
  2024 is not in the processed table (ADR-0005).
* **Sources:** each `Spec` lists the processed columns it reads, and its derivation receives
  only those columns. A test traces each one to its raw source and checks that it is among the
  feature's allowlisted sources. The builder also
  refuses a self-reported code in any column it reads, which the build already removes (defence
  in depth).
* **One gate per model call:** `select` builds the model input from the permitted features
  only, and `goldenhour.models.gate.fit` / `predict_risk` check the exact frame again before the
  model sees it. A frame containing the label raises `LeakageError`.
* **Borderline features** are built later, for M3's "with borderline" sensitivity run (#72).
  Until then, that run fails in `select` with a clear error.

### Consequences

* Good, because each feature has one coding, and a gap in DfT's conversion stops the pipeline
  rather than leaking in as missing values.
* Good, because the gate runs twice, once on building the input and once at the model call.
* Bad, because one coding is not one distribution. Rows recorded natively under the 2024
  specification differ from the rows DfT converted. In `features.json`, the largest category
  shifts from the training years are in 2025: `second_road_class` (0.18) and `junction_detail`
  (0.077, which is also missing in 5.8% of 2025 rows against almost none in 2019–2023). In
  2019–2023 no shift exceeds 0.075 (`month` in 2020, the COVID year); for 2019–2022 the
  reference pool includes the year itself, so their shifts are understated. The sealed 2024 test
  year was probably recorded under the 2024 specification too and cannot be checked before the
  test run, so the M3 test and drift results must discuss it.
* Bad, because `road_surface_conditions` code 5 changed meaning in 2024 (flood "over 3cm" became
  "over 3mm"; ADR-0009). Rows recorded under the 2011 specification (2019–2022, and most of
  2023) use the old definition; rows recorded under the 2024 specification (2025, probably the
  sealed 2024 test year, and possibly late 2023: see the next point) use the new one. The M3 test
  and drift results must say so.
* Bad, because the validation year has more missing codes in two fields. `pedestrian_crossing`
  is −1 in 2.5% of 2023 rows against at most 0.21% in 2019–2022 (`features.json`). Of those 2,098
  rows, 81% are from November and December 2023, and 98% also lack `carriageway_hazards`. The
  collisions excluded in 2023 for a self-reported code (not the self-completion reports) show the
  same pattern: 467 of 557 are from November and December. In those two months, both come from
  about 25 forces (26 and 25), so they look like one recording change in late 2023, probably
  forces moving to the 2024 specification. The counts are in `feature_checks.json` →
  `recording_change` (#94). Calibration and thresholds are fitted on 2023, so the −1 category is
  over-represented there.
* Neutral: `junction_control` is −1 in 44–46% and `trunk_road_flag` in 8–9% of rows,
  stable across years (`features.json`); −1 stays its own category.
* Bad, because DfT calls its adoption dates indicative. In 2019–2023, 4 of the 6 switchers'
  dates disagree with the record flag by at least a month, for 2,886 population collisions
  (`eda.json` → `switch_month_mismatches`), and the five 2024 switchers cannot be checked before
  the test. `reporting_regime` uses the dates as published all the same (decision J); the
  protocol reports this limitation and S4 (#61) measures its effect.
* Bad, because the regime is one flag for different systems. In DfT's Table 2
  (`data/reference/reporting_systems.csv`), every force that adopted by 2023 uses CRASH or COPA,
  while all five 2024 switchers and five of the six 2025 switchers use "Other". The models learn
  the regime's effect from CRASH and COPA forces only and apply it to these forces in the test
  and drift years. S4 does not cover this. The owner decided at the M2 STOP (2026-12-10,
  question (a)) that the collisions these forces record under their new system are reported as
  a descriptive subgroup of the test and drift years, and the protocol states the limitation
  (protocol 1.3, §3, §8 and §10).
* Neutral, for RQ4: `reporting_regime` is false only for the forces without an injury-based
  system on the date. By Table 2, that is 17 of the 44 forces in early 2023 (16 after
  Dyfed-Powys switched in June), and in 2025 from 10 forces in January down to the five that
  never adopted by December. A model without `location` can therefore use it to tell those
  forces apart. That is what keeping the regime intends (excess severity must not come from how
  a force records it), but it also absorbs any genuine place effect shared by those forces.
  RQ4's write-up must say so: the owner accepted this at the M2 STOP (2026-12-10, question
  (b)).
* Neutral: categories unseen in training (a new code in 2025) are each model's concern. The
  logistic regression will be configured to ignore them; LightGBM's handling is set in M3.

### Confirmation

* `ml/tests/test_features.py`: source tracing, a feature that reads an undeclared column,
  population, self-reported codes (unit and through the stage with the guide's labels), the
  conversion check, encodings (with hypothesis tests for time and date), the gate with a stub
  model, no model call outside the gate, and the stage end to end.
* The same file, for the forces (#53): the former Scottish codes map to Police Scotland; the
  regime agrees with the EDA's separate year and month logic on every month of 2019–2025; it
  switches, through the stage, on the first day of each force's month in the saved table, and a
  saved table that is not the pinned one stops the stage; it rejects a bad date or an unknown
  force itself; the committed `features.json` and `eda.json` count the same injury-based
  collisions in every development year; and, where the data guide and the adoption table are
  present, the regime reproduces the EDA's switch months and counts the Metropolitan Police as
  injury-based. `test_reporting_systems.py` checks that the config has no
  field that could override a date.
* The `features` DVC stage runs on the real data, which includes the conversion check.
* The `feature_checks` stage counts what this ADR quotes from the processed table (#94), and
  `ml/tests/test_feature_checks.py` checks the counts that `eda.json` and `features.json` also
  publish, and the figures quoted here. The stage is not part of `features`, whose module the
  stages that train models depend on, nor of the EDA, which never reads 2025. Of 2025, it reads the
  year and the coordinates only.

## More Information

* ADR-0005 (seal), ADR-0006 (label and reporting regime), ADR-0007 (allowlist), ADR-0008
  (population), ADR-0009 (guide defects), ADR-0010 (adoption dates), #49, #53, #72.
