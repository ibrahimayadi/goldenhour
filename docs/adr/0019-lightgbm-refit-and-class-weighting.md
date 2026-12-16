---
status: accepted
date: 2026-12-16
decision-makers: project owner (one search, then refits with and without weighting: option B, 2026-12-16; accepted on 2026-12-16 knowing the result, #125); Claude Code (proposed in #15)
---

# LightGBM's refit, and class weighting chosen with one search

## Context and Problem Statement

ADR-0018's search on the inner split chose trial 59: its hyperparameters and 646 rounds
(`reports/metrics/lightgbm_tuning.json`). The protocol (§5) then:
* refits the chosen hyperparameters on 2019–2022 with the best number of rounds found;
* compares weighting the positive class by the training years' negative-to-positive ratio with
  no weighting, by the 2023 PR-AUC of the uncalibrated model. The higher wins; an exact tie
  keeps no weighting.

The protocol leaves three things open:
* how weighting combines with the search;
* which model's PR-AUC decides, since every model is fitted with five seeds (§7);
* what the refit writes.

This is LightGBM's first use of 2023, so all three are fixed here, before the stage reads it.

## Decision Drivers

* This choice reads 2023 once, by a rule fixed beforehand (the M3 GO's boundary that protects
  the 2023 validation set).
* No modelling choice the protocol does not make.
* Leakage control: every fit and prediction goes through the gate (ADR-0007).
* CI checks LightGBM's cross-platform reproduction on this refit (ADR-0015, amendment of
  2026-12-15).

## Considered Options

* A. A second 100-trial search with weighting on the inner split. Each search's best trial is
  refit, and the two are compared once on 2023.
* B. One search: its best trial refit twice, with and without weighting, and compared once on
  2023.

## Decision Outcome

Chosen: B, the owner's decision on 2026-12-16. It is the protocol's literal reading, adds no
search and no modelling choice, and reads 2023 once. Its known bias: the hyperparameters were
tuned without weighting, so they may suit the weighted model less, and B leans towards no
weighting. The result is reported with this caveat.

The owner chose B. Claude Code fixed the rest of this ADR, while it was proposed, in the commit
that precedes the stage's first run (`3869a2a`): which seed's models decide, that neither refit
stops early, and what the stage writes. The owner accepts it knowing the result.

The refit, `goldenhour.models.refit` (DVC stage `refit_lightgbm`):
* takes the best trial's hyperparameters and rounds from the search's record, with the fixed
  settings of `ml/configs/lightgbm.yaml`. It refuses to run if the config or the first seed
  differs from the search's;
* fits two models through the gate on 2019–2022, with the first seed and the best trial's
  rounds. Neither stops early, so no year after the training years shapes either fit:
  * unweighted;
  * weighted: LightGBM's `scale_pos_weight` is the training years' negative-to-positive ratio,
    which the stage computes and records;
* scores each on 2023, uncalibrated, by the protocol's PR-AUC (§6, ADR-0014). Weighting is kept
  only if its PR-AUC is strictly higher.

**The first seed's models decide.** The protocol makes the first seed's model the primary model
(§7), and the search used the first seed. #16 fits the other four seeds with the chosen
weighting, and the protocol reports the mean ± sd across all five seeds (§7). They do not
revisit the choice.

**The choice is final.** The stage reruns whenever an input changes, such as a library version,
and re-derives the choice each time. A rerun that changes it is not adopted: a test pins the
committed choice, so the change fails the tests, and work stops for the owner, as for a failed
reproduction.

**What it writes:**
* `models/lightgbm.pkl`, the chosen model, DVC-cached and published with each release. #16
  calibrates it;
* `reports/metrics/lightgbm.json`, committed: both PR-AUCs, the choice, the ratio, the rounds,
  the hyperparameters, the collisions read and LightGBM's version.

CI keeps no copy of the model, so it reruns this stage on every pipeline run, and the
reproduction check judges the whole record: its floats within ADR-0015's tolerance, its
integers and strings, the choice included, exactly. This is LightGBM's cross-platform check. If
it fails, work stops and the owner decides; the tolerance is not widened (ADR-0015, amendment
of 2026-12-15). Its first run, on #125 (run 49864547832), reproduced the record byte for byte:
one run, with one seed, LightGBM 4.7.0 and four threads.

### Consequences

* Good: one comparison on 2023, decided by a rule fixed before it ran, and no second search.
* Good: CI refits the main model on Linux on every pipeline run.
* Bad: the comparison leans towards no weighting (above).
* Neutral: weighting raises the predicted probabilities, so a weighted model is miscalibrated
  until #16 calibrates it. PR-AUC depends only on the ranking, so this does not bias the choice.
* Neutral: `ml/src/goldenhour/models/boosting.py` is unchanged. It is an input of the search,
  so changing it means rerunning the search locally, about an hour, before CI's check passes.
  Refusing a second fit of one `Boosting` (from #121's review) waits for a change that has to
  touch that file anyway. Each refit here builds a new model.
* The model registry and MLflow follow in #15's last pull request.

### Confirmation

* `ml/tests/test_refit.py`, on synthetic data:
  * the stage reads only the training and validation years;
  * both refits use the best trial's hyperparameters and rounds, the first seed, the training
    years' rows and label, and no early stopping. Only the weighted one sets
    `scale_pos_weight`, to the training years' ratio;
  * both models score the validation year;
  * weighting is kept only when strictly higher, and the saved model is the chosen one;
  * a config or first seed that differs from the search's is refused before any data is read,
    and nothing is written;
  * two runs write the same record;
  * the committed choice is the one made on 2026-12-16.
* `ml-pipeline.yml` reruns the stage on Linux and judges the record (ADR-0015).

## More Information

* `docs/EVALUATION_PROTOCOL.md` §5–§7; ADR-0007, ADR-0014, ADR-0015, ADR-0018.
* Issue #15 (class weighting) and issue #16 (five seeds, calibration).
