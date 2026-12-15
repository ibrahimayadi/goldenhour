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

* Everything is fixed before the search runs, and no year after 2022 is read. The validation
  year 2023 is first used by the weighting choice; the test year is sealed.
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
  * `verbosity: -1`, which silences LightGBM's log;
  * `bagging_freq: 1`.

  Every tuning fit uses the first seed of `params.yaml` (`seeds[0]`). The five seeds are for
  the refit, in #15's second pull request.
* **What the config may set:** only the LightGBM settings that `boosting.SETTINGS` lists, by
  their main names. An alias or a misspelt name is refused, because LightGBM would only warn
  about it, and `verbosity: -1` hides the warning. The settings the code sets are refused in
  both sections: the seed, the metric, the rounds, early stopping, and the class weighting
  (`scale_pos_weight`, `is_unbalance`), which is chosen on 2023 (protocol §5). The objective
  must be `binary`.
* **The sampler:** Optuna 5.1.0's TPE sampler with its defaults, seeded with the first seed.
  The first 10 trials are drawn at random, then multivariate TPE draws the rest. Trials run one
  at a time, so the sampler sees the same history on every run. `uv.lock` pins the version, and
  the record names it.
* **Searched:**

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
  LightGBM's average precision differs from it only where a group of tied scores holds both KSI
  and non-KSI collisions. That can change only which round a fit keeps, never how a trial is
  scored.
* The best trial has the highest PR-AUC. An exact tie keeps the earliest trial.
* Its parameters and its number of rounds are the ones refit on 2019–2022.

**The record.** The stage `tune_lightgbm` writes every trial to
`reports/metrics/lightgbm_tuning.json`:
* its parameters, rounds and 2022 PR-AUC;
* the best trial;
* the years and collision counts read;
* the seed and the sampler;
* the config it ran with: the fixed settings, the search space, the most rounds and the
  early-stopping metric;
* the LightGBM and Optuna versions.

The stage reads only 2019–2022.

### Consequences

* Good, because the record shows every trial, not just the winner, with the config it ran
  with.
* Neutral, on the order of events, which git cannot show: the config, this ADR and the record
  are committed together. On 2026-12-12 the config and the code came first. Then a two-trial
  timing test ran on the inner split and scored 2022 (PR-AUC 0.4530 and 0.4472). The config was
  not changed after it. Then this ADR was written, and then the full search ran. The code
  changes made in review after the full run do not change what the search does. The rerun after
  them, on 2026-12-15, reproduced all 100 trials exactly; the record gained only the config and
  the sampler.
* Good, because the gate checks every fit, and the early-stopping frame must have exactly the
  columns the gate checked.
* Bad, because LightGBM documents that results can differ between systems and compilers even
  with `deterministic: true`. The sampler also picks each trial from the earlier scores, so one
  differing score can change every later trial. Whether CI's Linux rerun reproduces the record
  is not yet known (next point). If it does not, within ADR-0015's rule, work stops and the
  owner decides; the tolerance is not widened (ADR-0015).
* Bad, because the search is slow. The 100 trials took about 59 minutes on the development
  machine (2026-12-12), and CI's rerun of the whole pipeline was limited to 60 minutes. The owner
  raised that limit to 180 minutes on 2026-12-15 so the job's real duration on CI could be
  measured. That run measured nothing: DVC skipped the stage (run 49573077865). The stage's
  inputs reproduced byte for byte on Linux and its one output is committed, so DVC treated it as
  up to date. CI reruns this stage only if it is forced to, or if its inputs change on Linux.
  How the search is checked on CI is the owner's decision. The release-asset build runs the
  same reproduction with a 60-minute limit, which a forced rerun would also exceed.
* Bad, because the search space is a judgement, and it is not revised after a run. In the run
  of 2026-12-12, the ten best trials sit at edges of the space: `learning_rate` 0.021–0.030
  (floor 0.02), `feature_fraction` 0.501–0.541 (floor 0.5), and `cat_smooth` 56.7–99.9 (ceiling
  100). A better optimum may lie outside the space. The ten best scores span 0.4578–0.4581.
* Neutral: the optional enrichment (spec §2) is not built, by the owner's choice at the M3 GO.

### Confirmation

* `ml/tests/test_boosting.py` and `ml/tests/test_tuning.py`, on synthetic data:
  * the gate refuses the label, in the fit and in the early-stopping frame;
  * one seed gives identical predictions, and another seed different ones;
  * categories come from the fit, and an unseen one is treated as missing;
  * early stopping uses the configured metric and sets the rounds the predictions use;
  * the fitted model holds no early-stopping rows;
  * the config is pinned to this ADR's values, and a setting the code sets, an alias, or a
    misspelt name is refused;
  * every fit is on the inner training years with the first seed, and every fit stops early
    and is scored on the inner validation year;
  * the stage reads only the inner split's years;
  * two runs write the same bytes;
  * a tie keeps the earliest trial.
* `ml-pipeline.yml` judges the record by ADR-0015 when it reruns the stage on Linux. On
  2026-12-15 it did not rerun it (see Consequences).

## More Information

* Spec §4; `docs/EVALUATION_PROTOCOL.md` §5 and §6; ADR-0007, ADR-0011, ADR-0014, ADR-0015.
* Issue #15. The class-weighting choice, the five-seed refit, the model registry and MLflow
  follow in #15's second pull request.
