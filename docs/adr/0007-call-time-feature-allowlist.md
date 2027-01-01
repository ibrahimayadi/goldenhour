---
status: accepted
date: 2026-12-07
decision-makers: project owner (accepted at the M1 STOP, 2026-12-07); Claude Code (proposed 2026-12-02)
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
  excluded), and a gate at the model input.
* A denylist of known leaky columns.
* Allowed features only, with no borderline tier.

## Decision Outcome

Chosen option: **the full-coverage allowlist with three tiers**. Proposed on 2026-12-02, accepted
by the owner at the M1 STOP on 2026-12-07 (amendment below).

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
  * impact circumstances (overturned, left the road, hit an object);
  * carriageway hazards;
  * child or older casualty.

  Each is plausible on a call but recorded by police afterwards. They are used only in the
  pre-specified "with borderline" sensitivity run, and both results are reported.
* **Excluded (62 raw columns), each with a reason:**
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

Enforcement (`goldenhour.features.allowlist.enforce`):
* **From M2** it will be called on the exact columns of every model input. A column that is not
  permitted for that run raises `LeakageError`: not allowlisted, borderline without the flag, or
  in a dropped group.
* Run settings that would widen the gate silently are refused: a string or unknown group, or a
  non-boolean borderline flag.
* The gate checks **names**. The M2 feature builder must derive each feature only from the raw
  columns listed as its sources. Wiring the gate into the train and predict entry points is
  tracked as an M2 issue.

Leakage through **values** as well as names: "unknown (self reported)" codes of several allowed
columns occur only in self-completion reports, which leaks police attendance. ADR-0008 (owner's
decision) removes those reports from the population, and the data contracts check that the codes
are gone.

Notes from review:
* The groups refine spec §4's ablation groups: "spatial" is split into `location` and `area`.
* `local_authority` uses DfT's current-boundary highway-authority code, because district codes
  change with reorganisations.
* The record-level `collision_injury_based` flag stays excluded. ADR-0006 chose spec §2
  option (c), so the reporting-system feature comes from a force-and-date lookup (amendment
  below).
* For RQ4, dropping `location` is necessary but not sufficient:
  * `police_force` also carries the label-measurement regime (injury-based reporting), so the
    RQ4 design depends on ADR-0006;
  * `trunk_road_flag` −1 is concentrated in Scottish forces, so it partly encodes country. RQ4
    (M3) must recode it or report it.

### Amendment (2026-12-07, owner's decision at the M1 STOP)

* The owner accepted this ADR as proposed.
* **A separate `reporting` group.** ADR-0006, as the owner accepted it, adds the reporting-regime
  feature (`reporting_regime`) to the allowlist in M2 (#53). It goes into a new group,
  `reporting`, not `location`: RQ4's expected-risk model drops `location` but must keep the
  regime (protocol §9), so the two can never be dropped together by mistake.
* Its sources are `collision.police_force` and `collision.date`, both already allowed, and DfT's
  published adoption dates (ADR-0010), which are metadata about forces. The record-level flag
  stays excluded.
* Nothing changes in `features_allowlist.yaml` before M2: the feature, the new group and their
  tests are added by #53, with the same review as any allowlist change.

### Consequences

* Good, because every one of the 100 raw columns has a recorded decision. A test fails if a
  column in `raw_columns.yaml` has none, and the raw contracts (#5) fail if the data's header
  differs from that file.
* Good, because outcome fields are blocked twice: by the allowlist, and by a test with a fixed
  list and a name pattern (`severity|adjusted|injury_based|attend|ksi|fatal|serious|slight|killed`)
  that may only ever be extended.
* Good, because the exact source columns of the primary model and the borderline tier are
  pinned in a test, so promoting a column is a visible, reviewed edit.
* Good, because borderline information is measured, not argued about.
* Bad, because "known at first report" is a judgement. Fixed road attributes are recorded by the
  attending officer, and a real dispatch system would look them up from a map. The model card
  must say that the training data uses police-recorded values.
* Bad, because excluding post-investigation mechanics (impact point, direction) probably lowers
  accuracy. That is the price of an honest call-time model.

### Note (2026-12-08, #12): calibrators take only a checked model's output

A calibrator (protocol §5) is a second model whose input is another model's probabilities,
not columns, so `enforce` cannot check it by name. Its input must instead be a
`goldenhour.models.gate.Risk`, which only the gate makes: `predict_risk` makes one after
`enforce` has checked the model's columns, and `calibrate` makes one by applying a calibrator
to another. Every calibration function refuses anything else with `LeakageError`, so neither
a feature column nor the label can reach a calibrator. `ml/tests/test_features.py` checks
that no module but the gate constructs a `Risk`, next to the unchanged check that no module
but the gate fits a model or asks it for predictions. This extends the gate to calibrators;
it adds no exception to it (ADR-0013). The owner accepted this note at the M2 STOP (2026-12-10).

### Note (2026-12-16, #121): LightGBM's own two calls, the gate test's one exemption

`goldenhour.models.boosting.Boosting` (ADR-0018) is a model like the baselines: only the gate
calls its `fit` and `predict_proba`, after `enforce` has checked the columns. Inside them it
calls LightGBM itself, `lightgbm.train(` and `self.booster_.predict(`. The test that no module
but the gate fits a model or asks it for predictions now allows exactly those two calls, as
written, in that one file. Another call there or anywhere else fails the test, and so do a
second copy of either call and a missing one. The early-stopping frame reaches LightGBM
without passing the gate, so `Boosting` refuses it unless its columns are exactly the ones the
gate checked for the fit, and a test checks that the label is refused there.

The scan became stricter at the same time:
* it also catches `.cv(` and `.refit(`;
* a second test requires that LightGBM is imported whole, as `import lightgbm`, in that module
  only, since `from lightgbm import train` would hide a call from the scan;
* a third test reads the module's syntax tree and requires each exempt call to sit in its
  method, `Boosting.fit` or `Boosting.predict_proba`, so it cannot move into a helper that
  another module could call.

A mutation check confirmed that each of these fails the tests: a third call, a second copy, an
imported `train`, and the call moved into a helper. The owner approved the exemption on
2026-12-16.

### Note (2026-12-23, #18): LightGBM's SHAP values, a third approved call

SHAP values need one more call to LightGBM: `self.booster_.predict(` with `pred_contrib`, inside
`Boosting.predict_contributions` (ADR-0024). Only the gate calls that method, from
`explain_risk`, after the same `enforce` check as a prediction. The list of approved calls
therefore holds `self.booster_.predict(` twice, and the syntax-tree test requires one in
`Boosting.predict_proba` and one in `Boosting.predict_contributions`.

Nothing else is relaxed, and the scan became stricter: a call to `predict_contributions` outside
the gate now fails it, like a call to `predict_proba`. The owner approved the entry on 2026-12-23
(decision K2).

### Note (2026-12-24, #61): the soft labels of S2, two more approved calls in their own module

The sensitivity analysis S2 trains LightGBM on weighted rows and calibrates it on a soft label
(ADR-0025). The gate and the LightGBM wrapper have no weights, and adding them would rerun 12
finished stages. S2's module, `evaluation/soft_labels.py`, therefore holds two more approved calls,
which the owner approved on 2026-12-24 (ADR-0025, choice 3):

* `lightgbm.train(`, inside `SoftBoosting.fit`. The gate calls that method, after the same `enforce`
  check of the columns as for every other fit.
* `regression.fit(`, inside `fit_soft_isotonic`. Like the gate's own calibration, it takes only a
  `Risk`, which only the gate makes, and an outcome. It never sees a feature.

One consequence was not spelled out in the approved plan. The first call needs `import lightgbm` in
S2's module, and the test allowed that import in `models/boosting.py` only. It now allows it in the
modules of the approved list and nowhere else, whole as before. The syntax-tree test pins each of
the five calls to its method or function, and a new test checks that every module of the list is
pinned. Another test checks that only S2's stage imports the module. The scan is otherwise
unchanged.

### Note (2027-01-01, #23): the API's two calls, the first to give features to a model without the gate

*Proposed, and waiting for the owner's approval.* The API answers a request with the exported model
(ADR-0034). That needs two calls in its own module, `api/src/goldenhour_api/frozen_model.py`, both inside
`FrozenModel.answer`:
* `self._booster.predict(`, for the risk;
* `self._booster.predict(` with `pred_contrib`, for the factors.

The module also has `import lightgbm`, whole, which the import test allows in the modules of the approved list
only. Loading the model, `lightgbm.Booster(model_str=…)`, is not a call that the scan looks for. It is in the same
module. If another module of the API got hold of LightGBM, a prediction there would still fail the scan.

Of the five calls approved before, four run inside a model that only the gate reaches. The fifth, S2's isotonic
calibration, is outside the gate too, but it never sees a feature. These two do. The gate is part of the
pipeline's package, which the API does not install. What replaces it:
* the model is already trained, and the API has no code that trains one. The scan would catch `lightgbm.train(`, but
  not `Booster.update(`, a gap that is older than this note;
* `tests/test_api_model.py` checks that the model's inputs are exactly the features the allowlist permits;
* `FrozenModel.answer` refuses inputs that are not exactly the model's, and the request refuses any field that
  is not listed.

One call would be enough, since the factors and their base add up to the model's log-odds before calibration, from
which the risk follows. Two are kept so that the risk comes from the model's ordinary prediction, as it did in
the evaluation.

The syntax-tree test pins both calls to `FrozenModel.answer`. The scan and the other tests are unchanged, and
still read every Python file of `api/`.

### Confirmation

`ml/tests/test_allowlist.py`. It was mutation-checked; each of these makes the tests fail:
* removing the exclusion of police attendance;
* sourcing a feature from it;
* disabling the gate;
* promoting a borderline feature to allowed;
* sourcing an allowed feature from `first_point_of_impact`.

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
