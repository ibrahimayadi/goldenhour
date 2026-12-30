# M3 (Model & analysis): closing the milestone

_Date: 2026-12-30 · Milestone: M3 · Status: **for the owner, who ticks the boxes and closes the issues.**_

Everything M3 had to deliver is merged, except its release, which the owner paused. Its results are in the
[report for STOP 2](M3-stop2-report.md), which the owner approved on 2026-12-30, and nothing here changes them.
This page gives the evidence for each box of the two issues still open, so that each can be ticked, or left,
knowingly.

Of the 19 boxes of issue #21, 14 are met, 3 are met with a note (16, 17 and 18), and 2 are not met as written
(1 and 6). Of the three boxes of issue #68, two are done and the third does not apply.

## 1. What M3 had to deliver

The list is that of the specification (§4 and §9).

| Asked | Where it is |
|---|---|
| Tuning on the inner split, class weighting compared on 2023, calibration, five seeds | [`lightgbm_validation.md`](../../reports/tables/lightgbm_validation.md); ADR-0018, ADR-0019 and ADR-0021 |
| Ablation by feature group | [`lightgbm_ablation.md`](../../reports/tables/lightgbm_ablation.md) |
| Learning curve, and stability by year | [`lightgbm_stability.md`](../../reports/tables/lightgbm_stability.md), for 2020 to 2023: 2019 has no earlier year to train on (ADR-0023). 2024 and 2025 are in the [results](../../reports/test_run/results.md), with the frozen model. |
| Training with and without the borderline fields | [`lightgbm_borderline.md`](../../reports/tables/lightgbm_borderline.md) |
| Subgroups, discrimination and calibration | [`lightgbm_subgroups.md`](../../reports/tables/lightgbm_subgroups.md) |
| SHAP, global and for single calls; missed KSI collisions; decision curve | [`lightgbm_shap.md`](../../reports/tables/lightgbm_shap.md), [`lightgbm_calls.md`](../../reports/tables/lightgbm_calls.md), [`lightgbm_missed_ksi.md`](../../reports/tables/lightgbm_missed_ksi.md) and [`lightgbm_decision_curve.md`](../../reports/tables/lightgbm_decision_curve.md) |
| Fatal-only model | [`lightgbm_fatal.md`](../../reports/tables/lightgbm_fatal.md) |
| Excess severity by local authority and by hexagon, with shrinkage and a funnel plot | [`excess_by_authority.md`](../../reports/tables/excess_by_authority.md) and [`excess_by_hexagon.md`](../../reports/tables/excess_by_hexagon.md) |
| Stop before the test year, then one evaluation, then stop with the results | [STOP 1](M3-stop1-report.md), [the results](../../reports/test_run/results.md) and [STOP 2](M3-stop2-report.md) |
| Registry with the test metrics and the status of each model | [`registry.json`](../../models/registry.json) (#187) |
| Experiment tracking with MLflow | Less than the specification asks, by the owner's choice at the M3 GO (ADR-0020): `make track` logs each registered version to a local store. Not every run is logged, and the store holds the validation metrics only. |

**Not delivered: the release** that the specification gives M3 (v0.3.0). The owner paused all release work on
2026-12-12. No earlier release was made either, so the first one will be labelled 0.2.0. What it still needs is
in [STATUS](../STATUS.md), under "With the owner".

## 2. Issue #21, the single evaluation

"Log" is the run's published [log](../../reports/test_run/log.jsonl), and "results" the generated
[report](../../reports/test_run/results.md). The tests named are in `ml/tests` or `tests`, and CI runs them
whenever the code changes. The evidence comes from published files, code and tests only. While it was being
gathered, a text search read 14 private files of the run by mistake, one of them with DfT's totals for 2024. It
showed none of their content. [STATUS](../STATUS.md) gives the details ("Test-set evaluation log").

### Before STOP 1

| Box | Met? | Evidence |
|---|---|---|
| 1. One command, tried before STOP 1 on synthetic data only; nothing of 2024 downloaded or read | **Not as written** | It is one command, `python -m goldenhour.test_run`. But it was also rehearsed twice on the real 2023, with the owner's approval (ADR-0028). And 2024 had been accessed in passing: its rows were streamed and dropped, and its national totals were stored until 8 December. CI went on downloading those totals until the 28th, in more than 100 jobs after the M3 GO had said that nothing would. No model saw any of it ([STATUS](../STATUS.md), "Test-set evaluation log"). |
| 2. STOP 1 lists every frozen file with its hash, and the command refuses any other | Yes | [STOP 1 report](M3-stop1-report.md), §5: 16 files. `test_one_changed_byte_in_a_model_or_an_input_closes_the_seal` covers the models and the data, and `test_one_changed_byte_in_a_rule_a_setting_or_the_code_closes_the_seal` the thresholds, the settings and the code. For the second run the owner approved the list again. Of the 16 files only `dvc.lock` had changed. The data contracts, which are not on the list, had changed too (ADR-0031); the approval covers them through the commit it names. |
| 3. A frozen model's MD5 is checked against `dvc.lock` before it is unpickled | Yes | `test_a_file_with_another_hash_is_not_unpickled` for LightGBM, `test_a_model_the_lock_does_not_vouch_for_is_not_loaded` for the baselines |
| 4. Another version of scikit-learn or LightGBM is refused | Yes | `test_a_model_of_another_library_version_is_refused` and `test_baselines_fitted_with_another_scikit_learn_are_refused` |

### The run

| Box | Met? | Evidence |
|---|---|---|
| 5. The same DfT release as the training data | Yes | The command compares the hashes of DfT's files with `data/manifest.json` and stops if one differs: `test_a_republished_file_stops_the_run_and_nothing_is_kept`. Both runs used the same copy: the log has the same hash for it. |
| 6. The same data contracts as the training years; if one fails, nothing is scored and the owner decides, in an ADR | **Not as written** | One failed. Nothing was scored, and the owner decided (ADR-0031), so the second half was met. The first was not: the second run used a contract changed for 2024, which accepts one impossible vehicle age, in 26 rows. This is the deviation from the protocol that the README and the reports state. |
| 7. Evaluated once, 2025 in the same run, logged in STATUS with the hashes and the full metrics | Yes | The log has one `scoring` step, and `test_the_log_vouches_for_the_metrics_and_shows_one_scoring` checks it. STATUS gives the commit, the date, the data's hashes and the main tables of both years. For the rest it links to `metrics.json`, with its hash, and to the [approval](M3-stop1-approval.yaml), which has the hashes of all five model files; STATUS itself shows two of them. |
| 8. Three baselines, five seeds, the borderline model and S3 are scored | Yes | Results, "Every model" and "Sensitivity models", for both years |
| 9. Results against the baselines, with 95% intervals and paired-bootstrap differences; the primary comparison follows its rule | Yes | Results, first paragraph and "Differences", against the rule heuristic and the logistic regression. `test_the_model_beats_the_heuristic_only_if_its_whole_interval_is_above_0` |
| 10. Calibration in the large is reported, and nothing is recalibrated | Yes | Results, "Calibration intercept". The calibrators are inside the approved files. |
| 11. The regime groups, the "Other" systems and the key secondary analysis use DfT's dates | Yes | Results, "Subgroups of LightGBM". `test_the_groups_are_the_protocol_s_with_the_other_systems` |
| 12. The key secondary analysis has its own 20% budget and bootstrap | Yes | Results, "Key secondary analysis". `test_the_key_secondary_analysis_has_its_own_budget`; the intervals resample the injury-based collisions alone (`measure.py`, `_key_secondary`). |
| 13. S4a is scored on 2024 only, beside the primary model | Yes | Results, "Sensitivity models": it is in 2024's table and not in 2025's. `test_a_drift_year_with_s4a_is_refused` |
| 14. S4b moves the five switchers' dates by −1 and +1 to +11 months; all offsets are reported | Yes | Results, "S4b", all 12 offsets. `test_s4b_changes_the_switchers_regime_and_nothing_else`. Both rehearsals on 2023 left S4b out (`rehearse.py`). |
| 15. S2, the model without 2020, the tuning models and any candidate are never scored | Yes | The run opens five model files and none of these is among them: `test_no_other_model_is_opened` |
| 16. The predictions are saved. A wrong metric is fixed with a test, computed again from them, never by retraining, and reported as a deviation | **Yes, with a note** | The log has the hashes of the three files, which stay private, and no metric has needed it so far. But a correction is possible only while, among other conditions, `data/test_run` and the private log exist and `params.yaml` is still the approved one, so it must come before a later milestone changes that file (ADR-0028). Both folders are on one computer, and no backup is confirmed. If a PR-AUC changed, the owner would also have to approve a change to the registry's check (ADR-0020). |
| 17. Every S4a result states its limits and says "flag-derived switch months" | **Yes, with a note** | The results, both STOP reports and the table of 2023 do. Some secondary places give S4a's numbers under the right name but without the limits: the metrics files of 2024 (`metrics.json`) and of 2023 (`lightgbm_regime_variants.json`), the registry, and STATUS where it sums up 2023. |
| 18. Every write-up says that recorded KSI also reflects reporting practice | **Yes, with a note** | The README ("Limits"), the results ("How to read these results"), both STOP reports and STATUS's log do. Five generated tables made before the test do not: `lightgbm_validation.md`, `baselines_validation.md`, `lightgbm_ablation.md`, `lightgbm_borderline.md` and `lightgbm_stability.md`. Adding it changes the stages that write them. |
| 19. The README says whether and by how much the model beats the rule | Yes | README, "Results". `test_the_readme_says_what_the_metrics_say` |

## 3. Issue #68, the `diskcache` alert

| Box | State |
|---|---|
| The advisory, `diskcache` and DVC are checked for a fix, and the result recorded | Done at STOP 1 and STOP 2 ([report](M3-stop2-report.md), §5) and in [STATUS](../STATUS.md) |
| If a fix exists, the upgrade is proposed, and the alert is not dismissed without the owner | Done. The owner chose the update, #189 merged it, and nobody dismissed the alert: GitHub marked it as fixed on 2026-12-30 at 20:56 UTC, about a minute after the merge. It did so because the locked `diskcache` 5.6.4 is outside the advisory's range, not because that version is fixed: it has the same code as 5.6.3. The real fix is in `dvc-data` 3.18.5, which came with the update, and `tests/test_dvc_cache_pickles.py` checks it. |
| If the alert is still open, the issue moves to the next milestone | Does not apply: the alert is closed. |

## 4. What the owner decides

1. **First, the backup.** Make a private backup of `data/test_run` and of the run's private log,
   `.git/goldenhour-test-run`, before closing issue #21 or starting M4. The predictions exist nowhere else, and
   without either folder no metric of 2024 can be corrected.
2. **Issue #21.** Tick the boxes that are met. Boxes 17 and 18 say "every", and their rows name exceptions in
   secondary files: tick them if you accept those. Boxes 1 and 6 are not true as written. Leaving them unticked,
   and closing the issue with a link to this page, is recommended. The other way is to tick them with that link,
   which is tidier but says less.
3. **The exception for the `diskcache` alert in the security check.** `security.yml` still ignores
   PYSEC-2026-2447, which matches nothing today. `diskcache` 5.6.4 has the same code as the version before it, so
   the advisory could be extended to it. Without the exception, the check would then fail on every pull request,
   and nothing could be merged until the advisory was handled. With it, the change would pass unnoticed. Removing
   it is recommended, in a pull request of its own, with its section in SECURITY.md. **Decided the same day:**
   the owner chose to remove it, and it is removed. SECURITY.md keeps the reasons, in "DVC's cache folder".
4. **Issue #68.** Keep it open until the exception is decided, because SECURITY.md refers that decision to this
   issue, and the pull request can be linked to it. Then close it. This differs from the plan in the STOP 2
   report, which was to close it with the alert. The exception is now decided, so nothing in SECURITY.md waits for
   this issue any more.
5. **The five tables of box 18.** Add the sentence to them, or leave them as they are. It is not needed to close
   M3.
6. **The M3 milestone.** Close it once both issues are closed.

M4, the API, starts only when the owner says so.
