---
status: accepted
date: 2026-12-23
decision-makers: project owner (decisions K1 to K8 of the plan for #18, approved as recommended on 2026-12-23, the rule on identical reruns and K7's amendment, both chosen the same day); Claude Code (proposed in #18; the details under "Set in #18" below)
---

# Subgroups, explanations, missed KSI and the decision curve of the frozen LightGBM

## Context and Problem Statement

Issue #18 asks for four analyses of the frozen primary model on 2023 (spec §4): subgroups with
fairlearn's `MetricFrame`, SHAP (global, dependence and local), an error analysis of missed KSI
collisions, and the decision curve. Like #17's analyses (ADR-0023), they describe the model. None
of them changes a feature, the calibrator, a threshold or any other development decision.

The protocol fixes the groups, their metrics and their minimum size (§8), the decision curve's
grid and comparators (§6), and that these comparisons are descriptive (§7). It leaves open the
tools, what counts as a missed KSI collision, which collisions SHAP explains, and how single
collisions are chosen and shown.

Two facts shape the choices:

* **The primary model has no age feature.** Spec §4 asks for a dependence plot on age, but age
  is known only as `child_or_older_casualty`, a borderline feature (ADR-0007), so only the model
  with the borderline tier has it.
* **`uv.lock`, `gate.py` and `boosting.py` are inputs of the search and of the later model
  stages.** Changing them reruns those stages, about two hours locally.

## Decision Drivers

* No influence on development, and the validation year protected (protocol §3 and §4; the M3
  GO's boundaries). Every rule below is fixed before a stage of #18 reads 2023.
* The leakage gate covers every call to a model (ADR-0007).
* The published pages show nothing that identifies the people in a collision.
* Every number reproduces on CI, within the job's time limit (ADR-0015).

## Considered Options

* **K1, subgroups:** (a) **fairlearn's `MetricFrame` for the estimates, the project's bootstrap
  for the intervals**; (b) the project's code alone.
* **K2, SHAP values:** (a) **LightGBM's own TreeSHAP (`pred_contrib`), called through the gate**;
  (b) the `shap` package.
* **K3, the groups:** (a) **all of §8's groups that exist in 2023**, and "none of the three
  road-user groups"; (b) only the four that issue #18 lists.
* **K4, age:** (a) **from the model with the borderline tier, labelled as such**; (b) no age plot.
* **K5, a missed KSI collision:** (a) **a KSI collision outside the 20% of the year with the
  highest risk (priority P3)**; (b) one outside the top 30%.
* **K6, the collisions SHAP explains:** (a) **a random 20,000 of 2023's**; (b) all 82,468.
* **K7, local examples:** (a) chosen by a rule, without identifying values; (b) chosen by hand;
  (c) **no real collision, as amended below**.
* **K8, CI's time limit:** (a) **90 minutes**; (b) 60, as before.

## Decision Outcome

Chosen: (a) for each, approved by the owner on 2026-12-23. K7 was amended the same day, to (c).

* **K1.** The spec and the issue name fairlearn. `MetricFrame` splits the year into groups and
  computes each group's estimates. The intervals come from the same percentile bootstrap as
  every other interval of the project (§7), not from `MetricFrame`'s own.
* **K2.** LightGBM computes TreeSHAP values itself, and for a LightGBM model the `shap`
  package calls that same function. The spec's API uses it too (spec §5), so the report and the API
  explain a prediction the same way, and no package is added.
  * They are the path-dependent kind: the base value and the effect of leaving a feature out come
    from the training collisions in each leaf, not from a separate background sample.
  * `Boosting.predict_contributions` makes the call. Only `gate.explain_risk` calls it, after the
    same allowlist check as a prediction. The gate test's list of approved calls gains this one
    (ADR-0007, note of 2026-12-23).
  * `explain_risk` refuses contributions that do not add up to the model's own prediction.
* **K3.** Country (England, Scotland, Wales), reporting regime by DfT's dates, urban or rural, day
  or night, and pedestrian, cyclist or motorcycle involved, with "none of these three". The
  reporting-regime groups are also S1 of #61 (protocol §3), computed once, here.
* **K4.** The age plot is drawn from the frozen model with the borderline tier and says so. The
  other plots and the global importance are the primary model's.
* **K5.** P3 is what the tool would call low priority (ADR-0021), so a missed KSI collision is a
  KSI collision the tool would not have prioritised. Fatal and serious collisions are also shown
  apart.
* **K6.** The sample is drawn with the first seed. The model with the borderline tier explains
  the same collisions.
* **K7.** Approved as one collision for each of P1, P2 and P3, the one at the level's median risk,
  without its index, date or location. Amended the same day: no real collision is shown (below).
* **K8.** `ml-pipeline.yml`'s "Reproduce the pipeline" job gets 90 minutes. Its slowest run took
  38 min 48 s (2026-12-23), and #18's and #61's analyses add to it.

**#18 comes in four pull requests** (five in the end, see "K7 amended")**:** this ADR with fairlearn, the gate's new call, the CI limit
and the rerun they force; the subgroups; SHAP; missed KSI and the decision curve. As in #17, each
analysis runs on the real data once, in its pull request's last commit, after its tests pass on
synthetic data.

### Set in #18

Claude Code set these details, before any stage of #18 existed:

* **fairlearn 0.15.0, not 0.16.0.** 0.16.0 was uploaded on 2026-12-22, the day before. 0.15.0 has
  been public since 2026-10-12, has `MetricFrame`, and accepts every version in the lock. Adding
  it changed no other locked version.
* **Groups.** Night is any darkness code (`light_conditions` 4 to 7, §8). The road-user groups
  overlap: a collision with a pedestrian and a motorcycle is in both. Each road-user flag is
  therefore its own split. In the other dimensions, a code outside the groups, such as an
  unallocated area, is listed with its size like any other group, so the sizes add up to the
  year. §8's minimum size applies to every group.
* **Subgroup metrics.** As in ADR-0014, PR-AUC and ROC-AUC use the uncalibrated score, and the
  calibration metrics use the cross-fitted calibrated predictions. The alert rate is the group's
  share of collisions in the year's top 20%, with the tied fraction at the cut-off. ECE uses the
  year's bins, as §6 defines them, not the group's own quantiles, so a bin is the same range of
  risk for every group. Each resample is of the whole year, the same resamples as the primary
  model's intervals, and the cut-off and the bins are recomputed in it.
  * The analysis reads the predictions that `validate_lightgbm` saved. It loads no model. The
    whole year's estimates, recomputed from them, must agree with the published ones within
    ADR-0015's 1e-9, or the stage stops.
* **Missed KSI.** The cut-off is the year's 20% matched budget on the uncalibrated score, tied
  fraction included, so the missed share is exactly 1 minus the published recall at 20%. It is
  given for each group of K3, and by speed limit, road type, light conditions and number of
  vehicles, with the same bootstrap intervals as the subgroups. A level is reported only with §8's
  minimum size. Missed and caught KSI collisions are also compared by each feature's mean
  contribution, on K6's sample, without intervals.
* **The decision curve** is drawn from `reports/metrics/lightgbm_curves.json`, which already holds
  §6's list (the model, the heuristic, treat-all and treat-none) on §6's grid. It is shown without
  intervals (ADR-0014). Nothing is scored again.
* **Global importance** is the mean absolute contribution, per feature and per allowlist group.
  For a group, the contributions are added within each collision first, because related features
  share credit.
* **Units.** Contributions are in log-odds, before calibration.
* **Loading a frozen model.** A stage that explains a model loads this project's own frozen file,
  only if its MD5 is the one `dvc.lock` records (SECURITY.md, CVE-2026-92786).
* **Where the code goes.** After this pull request, #18 adds new modules and new files under
  `ml/configs/`, and edits no input of an existing stage, so nothing reruns again (as in
  ADR-0023). The subgroups need the bootstrap's rows and its percentile interval, so
  `bootstrap.py` makes both public now, with no change to what they compute.

### Set in part 3, before its run

Claude Code set these details of the SHAP analysis on 2026-12-23, before it read any real data:

* **The sample** is drawn without replacement, by NumPy's generator with the first seed, from
  2023's collisions ordered by `collision_index`.
* **Dependence is given value by value**, because every feature the spec names is a category, a
  flag or a speed limit: the mean contribution at each value, with the middle 90% and the middle
  half of the collisions. A value with fewer than 100 of the sample's collisions is listed with its
  size only.
* **Vulnerable road users** are three separate flags: a pedestrian injured, a cyclist involved and a
  motorcycle involved. The protocol's own definition has only the first and the third (§5);
  cyclists are added because K3's subgroups have them.
* **Age** has the borderline table's values: a child (0 to 15) or an older person (66 or over)
  among the injured, both, neither, or age not recorded.
* **Both models are checked** before either is explained: their PR-AUC on 2023 must be the
  published one within ADR-0015's 1e-9. The outcomes serve only that check.
* **Drawing.** The figures are drawn from values rounded to 9 decimals, as the subgroups' figure is,
  so that float noise between machines cannot move a pixel.
* **Names.** Codes have the data guide's own labels. The plain names of the features and groups, and
  every setting above, are in `ml/configs/explanations.yaml`.

### Set in part 4, before its run

Claude Code set these details of the missed-KSI analysis on 2026-12-24, before it ran. The year's
recall and the results by subgroup and by SHAP value on 2023 were already known. The missed shares
by group and the comparison of contributions were not:

* **Values.** Speed limits, road types and light conditions are given code by code, with the data
  guide's labels where it has them. Four or more vehicles are one group. Unknown, missing and unlisted codes are
  "other or unknown". The list is in `ml/configs/missed_ksi.yaml`.
* **Fatal and serious** collisions are shown apart for the whole year only, because most groups have
  too few fatal ones. §8's minimum size applies to every group.
* **A collision tied at the cut-off** counts as partly missed, in the shares and in the mean
  contributions. The numbers of missed collisions are therefore expected values.
* **No small group's missed number can be worked out exactly.** Exact missed numbers of the other groups,
  subtracted from the year's, would give its own, sometimes for a handful of collisions (K7, as
  amended). So a group's share is written to 3 decimals, without its missed number. Over the year's
  22,964 KSI collisions, that leaves the subtraction uncertain by up to about 11 collisions either
  way, less for the lighting codes, whose sum the "Darkness" group also gives. Rounding protects by
  chance, not by guarantee, so what subtraction gives is checked on the real output before it is
  committed. If it pins a small group to one number, work stops for the owner.
* **The comparison** covers the KSI collisions of `explain_lightgbm`'s sample. A group of features has
  the sum of its features' means, so with the base value they add up to the model's mean log-odds.
  The missed collisions have the lower scores by definition, so only the split between features is
  informative.
* **What a perfect ranking would miss** is given beside the missed share: with more KSI collisions
  than alerts, no ranking can catch them all.
* **The stage stops** unless the saved predictions give the published metrics; the year's missed share
  and both ends of its interval are 1 minus the published recall; the frozen model gives the saved
  scores; and the sample's importance is the published one. Each is checked within ADR-0015's 1e-9.
* **The decision curve's table** gives every fifth threshold, and which strategy has the highest net
  benefit over the whole grid, compared after rounding to 9 decimals. It says that a threshold is
  not an alert budget.

### Set in part 5, before its run

The owner chose the three kinds of call on 2026-12-24, before any was scored: a pedestrian hit on a
30 mph city street at night, a motorcycle and a car at a rural 60 mph junction by day, and a two-car
shunt on a 30 mph town road by day. The results by subgroup, the SHAP summaries and the missed KSI
were already known, so a contrast between the calls was to be expected. Claude Code set these details,
also before any was scored:

* **The inputs** are `ml/configs/invented_calls.yaml`. They are committed before the calls are scored
  and not changed afterwards, whatever the model says of them. That limits the choice of flattering
  examples; it does not make three calls representative.
* **What a story does not mention has its simplest value:** fine weather, a dry surface, a single
  carriageway, no pedestrian crossing, a road that is not a trunk road, no cyclist, lorry or bus.
* **Away from a junction, the junction control is DfT's code for missing data,** -1. DfT's
  instructions for the report form say to leave the field blank there
  ([STATS20](https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/995423/stats20-2011.pdf),
  September 2011, item 1.17, note A), and 44% of the modelled collisions of 2019 to 2023 have that
  code (`features.json`). The first version of the pedestrian's call had 0, "Not at junction", which
  DfT's guide lists. The reviewer subagent found it before any call was scored. The model was trained
  with -1 as a category of its own (ADR-0011).
* **The place is a real area,** because the model needs one: Leeds, rural Norfolk and a town in
  Suffolk, with coordinates rounded to 0.1 degrees. No date is given beyond the month, the weekday
  and the hour. K7's reason against a place does not apply, because no real collision is described.
* **The three forces used injury-based reporting all through 2023,** so a difference in reporting
  system does not separate the calls. The stage checks this against DfT's table (ADR-0010). The place
  can still carry part of how a force records severity.
* **No collision data is read.** The stage reads the calls, the frozen model and the lookups that
  name their codes. It stops on a code the model never saw in training, which LightGBM would treat
  as missing without a word.
* **The priority level** compares the calibrated risk with the cut-offs frozen in the model's file
  (ADR-0021). A risk exactly at a cut-off stops the stage, because the rule for a single tied call is
  left to M4.
* **What is shown:** the 8 largest contributions in the figure and every one in the table, by group
  first. An invented call describes nobody, though a real collision may resemble it by
  chance.

### K7 amended: no real collision as an example

The three examples were computed on 2026-12-23 and removed the same day, before the merge of #151.
The owner asked how someone could link them to real collisions. Measured on 2023, counts only:

* An example's contributions and the base value add up to its exact score, and that score belongs to
  one collision. The scores can be rebuilt from the public code and data, and a release is set up to
  include them.
* The rule alone, the collision at a level's median risk, finds the same collision without any value
  from the page. So hiding or rounding more values cannot help.
* The values shown match 10 collisions for P1, 10 for P2 and 1,057 for P3, without any score.

A collision found this way leads, in DfT's open files, to its date, time, coordinates and recorded
severity, and to each casualty's age, sex and home area. The files have no names, but news reports
can give one. The added harm is low, because these facts are already open. What the page added was
the model's judgement of a real event. K7 was approved "without dates or locations", which did not
hold in effect, so the owner chose to remove the examples.

* `explain_lightgbm` therefore runs on 2023 a second time, with the owner's approval. ADR-0021's
  rule for identical reruns does not cover it, because its output changes. The rerun is accepted
  only if every number that stays is exactly equal, and the other three figures are byte for byte
  the same.
* The examples remain in #151's earlier commits, which GitHub keeps. They are not in `main`.
* Spec §4 asks for local explanations. Invented calls are to give them in a later pull request of
  #18: their inputs are committed before they are scored, and no collision data is read. The
  triage simulator needs three such calls too (spec §6).

### Identical reruns

This pull request changes `uv.lock`, `gate.py`, `boosting.py` and `bootstrap.py`, so 13 stages
rerun:

* the baselines: `validate_baselines`, `freeze_baseline_thresholds` and `plot_baselines`;
* the main model: `tune_lightgbm` (the search), `refit_lightgbm` and `validate_lightgbm`;
* #17's analyses and their reports: `ablate_lightgbm`, `stability_lightgbm`,
  `borderline_lightgbm`, `report_ablation`, `report_stability` and `report_borderline`;
* `eda`, for its figures and notebook.

Most of them read 2023, and some refit the calibrators and thresholds that the test run will
use. ADR-0021 allowed a rerun of its stages only to fix a bug. The owner was told that this
one, "the search and the 2023 stages", is not a bug fix, and chose on 2026-12-23 to allow a rerun
forced by a change that is not meant to alter results, only if every output comes out byte for
byte identical. Otherwise work stops for the owner. The rule is in ADR-0021 ("Protecting 2023").

### Consequences

* Good, because every call to a model, SHAP included, still goes through one checked gate.
* Good, because the report, the website and the API explain predictions with the same values.
* Good, because the groups and the definition of a missed KSI collision were fixed before their
  results were known.
* Good, because no report, figure or metrics file describes a single real collision.
* Bad, because a group's PR-AUC depends on its KSI rate, so PR-AUC cannot be compared directly
  between groups. The tables give each group's KSI rate and say so.
* Bad, because ECE is biased upward by sampling noise, more so in a small group.
* Bad, because SHAP explains the model, not what causes severe collisions. Features that carry the
  same information, such as the police force and the coordinates, share credit.
* Bad, because the age plot is not the primary model's.
* Bad, because a sample of 20,000 adds a little sampling noise to the SHAP summaries.
* Bad, because the patterns in missed KSI are found by looking at 2023. The reasons given for
  them are hypotheses.
* Bad, because the only local explanations are of three invented calls. They show how the model
  scores calls that Claude Code wrote, of kinds the owner chose, not a sample of real ones.
* Bad, because fairlearn is one more package to audit and update.
* Neutral: `release-assets.yml` runs the same pipeline with its own 60-minute limit, which K8 does
  not cover. No release is being prepared, so it is left to the owner (STATUS).

### Confirmation

* `ml/tests/test_features.py`: the scan also catches `predict_contributions`, and each approved
  call must sit in its own method of `Boosting`; `explain_risk` refuses a column not permitted for
  the run before it reaches the model, and contributions of the wrong shape, without one base
  value, or that do not add up to the prediction.
* `ml/tests/test_boosting.py`: the contributions add up to the prediction, sit in their own
  feature's column, and use the rounds the predictions use.
* `ml/tests/test_evaluation.py`: the public rows and percentile interval give `bootstrap`'s own
  result.
* `ml/tests/test_subgroups.py`: the groups are K3's, each force has its country (against the data
  guide), `MetricFrame`'s estimates are the project's metrics on the group's own rows, a group of
  everyone has the published metrics and intervals exactly, and a group's intervals match an
  independent resampling of the whole year.
* `ml/tests/test_frozen_files.py`: a model file is unpickled only if its MD5 is the one the lock
  records for the stage that wrote it; another kind of model, or another library version, is
  refused.
* `ml/tests/test_explanations.py`: importance adds a group's features within each collision first;
  the contributions and the base value add up to the risk; no output, the committed one included,
  describes a single collision or holds an index; age comes from the borderline model alone; only
  2023 is read; flipping the outcomes changes nothing but the check; the figures ignore float
  noise.
* `ml/tests/test_missed_ksi.py`: each group's missed share, and the intervals checked, match a separate
  calculation from the definition, with ties at the cut-off; the year's is 1 minus its recall; the
  contributions add up to the model's scores; the stage stops on another model, sample, importance or
  recall; only 2023 is read; the output has no key beyond the known summaries; and subtraction gives no
  exact number for a small group.
* `ml/tests/test_decision_curve_report.py`: the strategies and the grid are §6's, the figure draws the
  published values, and ties and float noise do not change which strategy is highest.
* `ml/tests/test_invented_calls.py`: the calls are the three kinds the owner chose, and each story
  matches the codes the model is given; a missing, extra or never-seen value, another reporting
  system or a risk at a cut-off stops the stage; the risk, the level and the contributions match a
  separate call to the model; scoring the calls opens no file but the model's, its lock and the
  output; and the committed results are the committed calls'.
* The rerun: `git status` shows `dvc.lock` and no other output, and the outputs' MD5s in
  `dvc.lock` are unchanged.
* Each analysis adds its own tests in its pull request.

## Pros and Cons of the Options

### K1 (b), the project's code alone

* Good, because it adds no dependency.
* Bad, because it departs from the spec for no gain in the results.

### K2 (b), the `shap` package

* Good, because it has ready-made plots.
* Bad, because it adds two packages to call the function LightGBM already has, outside the gate.

### K5 (b), outside the top 30%

* Bad, because no priority level ends there, so it matches nothing the tool shows.

### K6 (b), every collision

* Good, because it has no sampling noise.
* Bad, because it takes about four times as long, on every CI run: 1.5 to 3 minutes per model
  locally, scaled up from two timings on synthetic data with models of the primary's size.

### K7 (a), real collisions chosen by a rule

* Good, because the rule leaves no room to pick an example that flatters the model.
* Bad, because the rule, the score or the contributions lead to a real collision.

### K7 (b), examples chosen by hand

* Bad, because a chosen example can be picked to flatter the model. Invented calls share this
  risk, so their inputs are to be fixed before they are scored, and every result kept.

### K8 (b), 60 minutes

* Bad, because the estimate with #18 is 50 to 55 minutes, before #61, and a run that times out
  shows nothing.

## More Information

* Issue #18; #61 (S1); spec §4 and §5; protocol §6, §7 and §8.
* ADR-0007 (the gate), ADR-0014 (which predictions each metric uses), ADR-0015 (reproduction and
  the job's limit), ADR-0021 (the frozen model and the priority levels), ADR-0023 (#17).
* `shap`'s call for LightGBM models: `shap/explainers/_tree.py` in
  [shap/shap](https://github.com/shap/shap), read on 2026-12-23.

## History

* 2026-12-23: accepted with the owner's approval of K1 to K8 (#18).
* 2026-12-23: the 13 stages reran at `07c17f9`, in 1 h 57 min on the development machine. All 44
  outputs of the pipeline are byte for byte those on `main` at `283b42f`. In `dvc.lock`, only the
  hashes and sizes of the four changed inputs differ.
* 2026-12-23: `subgroups_lightgbm` ran once, at `0856fca`, after the reviewer subagent's pass on
  its code. The whole year's metrics agreed with the published ones. The results are in
  `reports/tables/lightgbm_subgroups.md`, and STATUS sums them up. They change no rule here. The
  figure was then redrawn from the saved results, because one panel's axis labels ran into each
  other. So was the table, for more careful reading notes after the reviewer's second pass.
* 2026-12-23: CI's pipeline check failed on #150 (run 51405736537). It reproduced every number, but
  the new figure had different pixels. Locally, float noise of the size CI reported (2.2e-16)
  sometimes moves one panel's title by a fraction of a pixel. Work stopped, and the owner chose
  to draw the figure from its values rounded to 9 decimals. The check itself (ADR-0015:
  identical pixels) is unchanged.
* 2026-12-23: the same run took 56 min 14 s, 17 of them for the subgroups, so K8's estimate of 50 to
  55 minutes with all of #18 was too low. The limit stays at 90 minutes.
* 2026-12-23: `explain_lightgbm` ran at `096857d`, in 79 seconds with its report, after two passes
  of the reviewer subagent on its code. Both models had their published PR-AUC. The results are in
  `reports/tables/lightgbm_shap.md`, and STATUS sums them up.
* 2026-12-23: K7 was amended by the owner, and `explain_lightgbm` ran again, at `203f09e`, in 77
  seconds with its report, after another pass of the reviewer subagent. All 334 values that stay in
  its output are exactly equal to the first run's, and the three figures that stay are byte for byte
  the same. The results change no other rule here.
* 2026-12-24: `missed_ksi_lightgbm` ran once, at `6873655`, in 88 seconds, after two passes of the
  reviewer subagent on its code. Its first pass found that exact missed numbers would give a small
  group's by subtraction, hence the rounded shares. The scores, the recall and the sample were the
  published ones. On the real output, subtraction leaves the group with 4 KSI collisions anywhere
  from 0 to 4 missed, and the one with 110 anywhere from about 78 to 101. A test repeats this check
  on the committed file. The results are in `reports/tables/lightgbm_missed_ksi.md` and
  `reports/tables/lightgbm_decision_curve.md`, and STATUS sums them up. They change no rule here.
* 2026-12-24: the invented calls were pushed at `86dcab5` (02:10 CET), after two passes of the
  reviewer subagent, and scored once, at `af74fde` (02:11 CET). Both commits stay in the pull
  request, because the squash merge keeps only their sum. The base value and the cut-offs are the
  published ones. The results are in `reports/tables/lightgbm_calls.md`, and STATUS sums them up.
  They change no rule here, and no call was changed or replaced.
