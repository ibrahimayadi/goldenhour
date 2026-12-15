---
status: proposed
date: 2026-12-12
decision-makers: project owner (no CatBoost and no optional enrichment, at the M3 GO, 2026-12-12); Claude Code (proposed in #15)
---

# LightGBM as the main model: no CatBoost, a fixed search space, deterministic settings

## Context and Problem Statement

The spec (§4) makes LightGBM the main model and asks for an ADR either way on CatBoost. The
evaluation protocol (§5) fixes how it is tuned:
* 100 Optuna trials (`tuning.optuna_trials`), sampled with the first seed, on the inner split
  (train 2019–2021, validate 2022);
* the objective is PR-AUC on 2022, with early stopping on 2022 after 100 rounds without
  improvement;
* the chosen hyperparameters are refit on 2019–2022 with the best number of rounds;
* weighting the positive class is compared with no weighting on 2023.

The protocol leaves the following open, and each must be fixed before the first tuning run,
because changing them after seeing a run's results would be tuning by another name:
* the search space;
* the settings every fit shares, determinism included;
* how categorical features are encoded;
* which metric stops a fit early, and how a trial is scored;
* the most rounds a fit may run;
* how a tie between trials is broken.

How class weighting combines with the tuning is a separate question. The weighting choice is
the first use of 2023, so it is settled, with the owner, before that comparison runs, in #15's
second pull request.

## Decision Drivers

* Everything is fixed before any LightGBM model is fitted on real data, and no year after 2022
  is read. The validation year 2023 is first used by the weighting choice; the test year is
  sealed.
* Leakage control: every fit and prediction goes through the gate (ADR-0007).
* Reproducibility: the same inputs give the same model on one machine, and CI's rerun must
  reproduce the committed record (ADR-0015).
* Fewer forking paths: the owner chose no CatBoost and no optional enrichment at the M3 GO.

## Considered Options

* **Model:** LightGBM alone; LightGBM and CatBoost.
* **Categorical features:** LightGBM's native categorical splits; one-hot encoding, as for the
  logistic regression.
* **Early stopping:** LightGBM's built-in average precision at every round; the protocol's
  PR-AUC (ADR-0014) at every round.

## Decision Outcome

**LightGBM alone.** No CatBoost: there is no reason to expect it to change the answer to RQ1 or
RQ2, and each extra candidate is another comparison on 2023 (the owner's choice at the M3 GO).

**Native categorical splits.** `goldenhour.models.boosting.Boosting` turns each text feature
into a LightGBM categorical feature whose categories are the values in the frame it is fitted
on, so they come from the training years only (protocol §5). A value not seen in the fit is
treated as missing. Numeric features keep NaN as missing, which LightGBM handles natively. Flags
become 0.0 and 1.0.

**Settings and search space** (`ml/configs/lightgbm.yaml`):
* **Fixed for every fit:**
  * `objective: binary`;
  * `deterministic: true` and `force_row_wise: true`;
  * `num_threads: 4`;
  * `bagging_freq: 1`.

  The seed comes from `params.yaml` for each fit.
* **Searched**, by Optuna's TPE sampler seeded with the first seed, one trial after another:

  | Parameter | Range | Scale |
  |---|---|---|
  | `learning_rate` | 0.02–0.3 | log |
  | `num_leaves` | 15–255 | log, integer |
  | `min_data_in_leaf` | 20–1000 | log, integer |
  | `feature_fraction` | 0.5–1.0 | linear |
  | `bagging_fraction` | 0.5–1.0 | linear |
  | `lambda_l1` | 1e-8–10 | log |
  | `lambda_l2` | 1e-8–10 | log |
  | `cat_smooth` | 1–100 | log |

  These are LightGBM's usual regularisation and capacity parameters, at conventional ranges.
  `cat_smooth` is included because `police_force` and `local_authority` have many levels.
* **Rounds:** at most 5,000. Early stopping ends a tuning fit sooner.

**Early stopping and scoring.**
* LightGBM's built-in `average_precision`, computed by LightGBM at every round, stops a tuning
  fit after 100 rounds without improvement on 2022. The fit keeps its best round.
* The trial's score is the protocol's PR-AUC (§6, ADR-0014) on 2022 at that round. Computing
  the protocol's PR-AUC at every round would cost a sort of 2022's 88,030 collisions per round.
  The two differ only when tied scores span the cut, and LightGBM's continuous scores rarely tie.
* The best trial has the highest PR-AUC. An exact tie keeps the earliest trial.
* Its parameters and its number of rounds are the ones refit on 2019–2022.

**The record.** The stage `tune_lightgbm` writes every trial to
`reports/metrics/lightgbm_tuning.json`:
* its parameters, rounds and 2022 PR-AUC;
* the best trial;
* the years and collision counts read;
* the seed;
* the LightGBM and Optuna versions.

The stage reads only 2019–2022.

### Consequences

* Good, because every choice that shapes the search is in the reviewed diff before the first
  run, and the record shows every trial, not just the winner.
* Good, because the gate checks every fit, and the early-stopping frame must have exactly the
  columns the gate checked.
* Bad, because LightGBM documents that results can differ between systems and compilers even
  with `deterministic: true`. CI's Linux rerun is the check. If it does not reproduce the
  record within ADR-0015's rule, work stops and the owner decides; the tolerance is not
  widened (ADR-0015).
* Bad, because the search is slow. The 100 trials took about 59 minutes on the development
  machine (2026-12-12), and CI's rerun of the whole pipeline was limited to 60 minutes. The owner
  raised that limit to 180 minutes on 2026-12-15 so the job's real duration on CI can be
  measured. How the search is handled on CI from then on is decided with that evidence.
* Bad, because the search space is a judgement. It is reported with the result, and it is not
  revised after a run.
* Neutral: the optional enrichment (spec §2) is not built, by the owner's choice at the M3 GO.

### Confirmation

* `ml/tests/test_boosting.py` and `ml/tests/test_tuning.py`, on synthetic data:
  * the gate refuses the label;
  * one seed gives identical predictions;
  * categories come from the fit, and an unseen one is treated as missing;
  * early stopping sets the rounds the predictions use;
  * the stage reads only the inner split's years;
  * two runs write the same bytes;
  * a tie keeps the earliest trial.
* `ml-pipeline.yml` reruns the stage on Linux and judges the record by ADR-0015.

## More Information

* Spec §4; `docs/EVALUATION_PROTOCOL.md` §5 and §6; ADR-0007, ADR-0011, ADR-0014, ADR-0015.
* Issue #15. The class-weighting choice, the five-seed refit, the model registry and MLflow
  follow in #15's second pull request.
