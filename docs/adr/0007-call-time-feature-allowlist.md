---
status: accepted
date: 2026-12-02
decision-makers: project owner (Ibrahim Ayadi), Claude Code
---

# Call-time features: an explicit allowlist with three tiers, enforced at the model input

## Context and Problem Statement

STATS19 records are completed by police **after** a collision, often days later. Many fields
describe what investigation found (manoeuvres, impact points, journey purpose), data matched
afterwards (vehicle registration, home postcodes), or the outcome itself (severity, severity
adjustments, police attendance). GoldenHour predicts at the moment of the **first emergency
call**. Every field that reaches a model must therefore be plausibly known then. No field may be
assumed available just because it is in the dataset (owner's instruction, 2026-12-02).

Which fields may reach a model, how is that decided, and how is it enforced?

## Decision Drivers

* Leakage of outcome or post-investigation information would make every reported metric
  meaningless (CLAUDE.md rule 3).
* Some fields are partly known on a call (callers mention an overturned car or the number of
  people hurt) but are recorded later by police. These must neither be silently used nor
  silently dropped (spec §4: "train with and without them and report both").
* RQ4 looks for places that are more severe than expected. A model that knows the place would
  absorb that effect.
* The decision must be reviewable column by column.

## Considered Options

* An explicit allowlist covering **every** raw column, with three tiers (allowed, borderline,
  excluded) and a gate at the model input.
* A denylist of known leaky columns.
* Allowed features only, with no borderline tier.

## Decision Outcome

Chosen option: **the full-coverage allowlist with three tiers**.

The list is `ml/configs/features_allowlist.yaml`:

* **Allowed (25 features):**
  * time and calendar;
  * location (coordinates, police force, local authority);
  * area type;
  * fixed road attributes (class, type, speed limit, junction layout and control, crossings,
    trunk status);
  * environment (light, weather, surface);
  * involvement visible to a caller (number of vehicles, and pedestrian, cyclist, motorcycle,
    HGV or bus involvement).

  Each feature carries a justification that begins "Known at first report because…".
* **Borderline (5 features):**
  * number of casualties;
  * vehicle manoeuvres;
  * overturned or left the road;
  * carriageway hazards;
  * child or older casualty.

  Each is plausible on a call but recorded by police afterwards. They are used only in the
  pre-specified "with borderline" sensitivity run, and both results are reported.
* **Excluded (63 raw columns), each with a reason:**
  * identifiers and the year (a split key);
  * outcome and label-measurement fields: severity, enhanced severity, severity adjustments,
    the injury-based flag, police attendance;
  * post-investigation reconstructions;
  * registration lookups and home-postcode derivatives;
  * fields that only exist in recent years (`escooter_flag`).
* **The `location` group** (coordinates, force, local authority) is a separate ablation group.
  The RQ4 expected-risk model drops it.
* Fields recoded by the 2024 STATS19 specification are used only through features harmonised
  to one coding across years (the conversion sheet of the data guide; built in M2).

Enforcement (`goldenhour.features.allowlist.enforce`): it is called on the exact columns of every
model input. A column that is not permitted for that run (not allowlisted, borderline without the
flag, or in a dropped group) raises `LeakageError`.

### Consequences

* Good, because every one of the 100 raw columns has a recorded decision, and a test fails if a
  new or renamed column appears without one.
* Good, because outcome fields are blocked twice: by the allowlist, and by a test with a fixed
  list and a name pattern (`severity|adjusted|injury_based|attend`) that may only ever be
  extended.
* Good, because borderline information is measured, not argued about.
* Bad, because "known at first report" is a judgement. Fixed road attributes are recorded by the
  attending officer, and a real dispatch system would look them up from a map. The model card
  must say that the training data uses police-recorded values.
* Bad, because excluding post-investigation mechanics (impact point, direction) probably lowers
  accuracy. That is the price of an honest call-time model.

### Confirmation

`ml/tests/test_allowlist.py`. It was mutation-checked: removing the exclusion of police
attendance, sourcing a feature from it, and disabling the gate each make the tests fail.

## Pros and Cons of the Options

### Full-coverage allowlist with three tiers

* Good, because nothing is decided by omission.
* Bad, because it is long and must be updated when DfT changes the schema (the test forces this).

### Denylist

* Bad, because a new or renamed outcome column would pass by default.

### Allowed only

* Bad, because it would hide how much the borderline fields matter, which spec §4 requires us
  to report.

## More Information

* Spec §4 (features, leakage control), RQ4. Issue #8. ADR-0005 (data sources). ADR-0006 (label
  handling, issue #7) decides how the injury-based reporting change is treated. That flag is
  excluded here as a feature at record level.
