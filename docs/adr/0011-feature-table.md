---
status: proposed
date: 2026-12-08
decision-makers: Claude Code (proposed and implemented in #49); for the owner's review at the M2 STOP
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
* **Encodings** (`goldenhour.features.table.SPECS`, one `Spec` per feature):
  * categorical: the STATS19 code as text, `-1` kept as its own category. This covers
    `hour_of_day` (from `time`), `month` (from `date`), and every coded field;
  * numeric: `latitude`, `longitude`, `speed_limit` and `number_of_vehicles`. A blank or `-1`
    is missing (NaN), and any other non-number stops the build;
  * binary: the involvement flags the build aggregates from `vehicle_type` and `casualty_class`.
* **Coordinates: latitude and longitude only.** In 2019–2023 the OSGR easting and northing are
  missing in exactly the same rows, so they add nothing. Missing shares per year are in
  `reports/data_quality/features.json`.
* **Rows:** population only (ADR-0008), every unsealed year (2019–2023 and the 2025 drift year).
  2024 is not in the processed table (ADR-0005).
* **Sources:** each `Spec` lists the processed columns it reads. A test traces each one to its
  raw source and checks that it is among the feature's allowlisted sources. The builder also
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
* Bad, because `road_surface_conditions` code 5 changed meaning in 2024 (flood "over 3cm" became
  "over 3mm"; ADR-0009). Every 2019–2023 row was recorded under the 2011 definition, so only the
  2025 drift year is affected; the drift results must say so.
* Neutral: categories unseen in training (a new code in 2025) are each model's concern. The
  logistic regression ignores them; LightGBM's handling is set in M3.

### Confirmation

* `ml/tests/test_features.py`: source tracing, population, self-reported codes, the conversion
  check, encodings (with hypothesis tests for time and date), the gate with a stub model, and
  the stage end to end.
* The `features` DVC stage runs on the real data, which includes the conversion check.

## More Information

* ADR-0005 (seal), ADR-0007 (allowlist), ADR-0008 (population), ADR-0009 (guide defects), #49, #72.
