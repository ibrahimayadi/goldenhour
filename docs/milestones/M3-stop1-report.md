# M3 (Model & analysis): report for STOP 1, before the test year

_Date: 2026-12-29 · Milestone: M3 · Status: **approved by the owner on 2026-12-29.**_

_Note of 2026-12-30: the text below is unchanged, and describes the situation before the approval. The first
run stopped at a data contract, before any model saw 2024. ADR-0031 changed that contract, and with it the hash
of `dvc.lock` in §5. The owner approved a second run, which finished on 2026-12-30:
[STATUS](../STATUS.md), "Test-set evaluation log"._

M3 trained the project's model, froze it, and studied it on the validation year, 2023. What is left is
one evaluation on 2024, which cannot be repeated. This report gives the evidence for deciding whether to
run it.

**Words used.** KSI: killed or seriously injured. ECE: the mean gap between predicted and observed rates.
SHAP: how much each feature moves a prediction. STOP 1 is your decision before the test run, and STOP 2 your
review of its results.

**Where the numbers come from.** §2 reports the results. Its three notes and four tables are copied unchanged
from the generated [`lightgbm_validation.md`](../../reports/tables/lightgbm_validation.md), and each number
in the table of analyses is in the generated table that its row links to. `tests/test_milestone_reports.py`
fails if one of them is not, or if §5 does not name exactly the files that the test run checks. It does not
check what a number describes, nor the values of the hashes. The rest of the text is not tested. The evidence
on CI comes from GitHub's runs.

## 1. What you are asked to decide

**STOP 1: may 2024 be evaluated, once, as §4 describes?** The decision comes after the full pipeline run on
the exact commit to approve (§6).

**My recommendation: go, if that run passes.** Every analysis planned before the test is done, and waiting
raises the risk that DfT replaces the data (§9). Against it: the download, the scoring of 2025 and the metrics
have run on invented data only (§4).

You took two other decisions on 2026-12-29, before STOP 1, because the approval names one commit and anything
merged between STOP 1 and the run makes it invalid:

| Question | Your decision |
|---|---|
| Two flaws in the locked version of DVC now have a real fix (§8). Update before the test run, or after STOP 2? | After STOP 2. |
| The protocol's wording was outdated in three places (§7). Add a dated note that changes no rule, or leave the text? | Add the note. It is in the same pull request as this report. |

## 2. Results on the validation year (2023)

82,468 collisions, of which 22,964 KSI (27.8%). LightGBM is refit on the training years with the search's best trial (trial 59, 646 rounds, unweighted) once per seed (0, 1, 2, 3, 4); only the seed differs. The first seed's model is the primary model (protocol §7). Its estimates come with their 95% percentile bootstrap intervals (2,000 resamples of the year's collisions, seed 0), the same resamples as the baselines' table. Next to them is the mean ± sd of the 5 seeds' estimates: the sd is the spread due to the seed alone, not a sampling interval. ADR-0014 says which predictions each metric uses.

The search (on 2022) and the refit used the first seed, so the hyperparameters and the number of rounds were chosen with that seed's fits; the other seeds reuse them. On this year the first seed's PR-AUC ranks 1 of 5 (1 is the highest).

These results are slightly optimistic: the class weighting (ADR-0019) and each seed's calibration method were chosen on this year. The intervals resample collisions only. They hold the fitted models and the calibrators fixed, and ignore clustering by police force and over time, so they are likely too narrow (protocol §7).

The table before calibration is in the generated file only.

### Ranking (uncalibrated score)

| Metric | First seed (95% CI) | 5 seeds, mean ± sd |
|---|---|---|
| PR-AUC | 0.471 (0.465 to 0.478) | 0.471 ± 0.0004 |
| ROC-AUC | 0.690 (0.686 to 0.694) | 0.689 ± 0.0003 |

### Alerts at matched budgets (the model flags its top share of the year)

| Metric | First seed (95% CI) | 5 seeds, mean ± sd |
|---|---|---|
| Recall at 10% | 0.209 (0.205 to 0.212) | 0.208 ± 0.0002 |
| Recall at 20% | 0.355 (0.351 to 0.360) | 0.355 ± 0.0003 |
| Recall at 30% | 0.482 (0.477 to 0.487) | 0.482 ± 0.0002 |
| Precision at 10% | 0.581 (0.571 to 0.591) | 0.580 ± 0.0006 |
| Precision at 20% | 0.495 (0.487 to 0.503) | 0.495 ± 0.0004 |
| Precision at 30% | 0.447 (0.441 to 0.454) | 0.447 ± 0.0002 |

### Probability and calibration (cross-fitted calibrated predictions)

| Metric | First seed (95% CI) | 5 seeds, mean ± sd |
|---|---|---|
| Brier score | 0.181 (0.180 to 0.183) | 0.182 ± 0.0001 |
| Log loss | 0.543 (0.540 to 0.547) | 0.543 ± 0.0001 |
| Calibration intercept | 0.000 (-0.016 to 0.016) | 0.000 ± 0.0000 |
| Calibration slope | 1.000 (0.976 to 1.023) | 1.000 ± 0.0000 |
| ECE | 0.005 (0.004 to 0.009) | 0.006 ± 0.0004 |

Platt scaling fits an intercept and a slope on logit(p), so a Platt-calibrated seed's cross-fitted calibration intercept and slope are close to 0 and 1 by construction, and so is their spread across seeds, since every seed is Platt-calibrated: there they do not measure how well the model is calibrated. The table before calibration shows how far the training years' fit was off. ECE is a mean of absolute gaps, so sampling noise only adds to it: the estimate and its interval are biased upward.

### Descriptive comparisons with the baselines (first seed, paired bootstrap)

Not the protocol's primary comparison, which is on the test year (§7); no significance claim is made. The baselines' own results are in `baselines_validation.md`.

| Difference | Metric | Estimate |
|---|---|---|
| LightGBM minus rule heuristic | Recall at 20% | 0.085 (0.080 to 0.089) |
| LightGBM minus rule heuristic | PR-AUC | 0.109 (0.104 to 0.114) |
| LightGBM minus logistic regression | Recall at 20% | 0.016 (0.012 to 0.020) |
| LightGBM minus logistic regression | PR-AUC | 0.030 (0.027 to 0.034) |

### What each analysis found

The specification (§4) and the protocol ask for these before the test. All are done. The results are on
2023 unless the row says otherwise. None of them changed the primary model, its calibrator or its
thresholds.

| Analysis | Finding | Generated table |
|---|---|---|
| The comparison that 2024 will decide | At the 20% budget, LightGBM finds 0.355 (0.351 to 0.360) of the KSI collisions and the rule heuristic 0.271 (0.268 to 0.274). Flagging 20% can reach at most 71.8%. | [key secondary](../../reports/tables/lightgbm_key_secondary.md) |
| The same, in injury-based periods only | The gain is 0.0820 (0.0769 to 0.0869), against 0.0846 (0.0801 to 0.0892) over the whole year. So it does not come only from telling the two kinds of recording system apart. | [key secondary](../../reports/tables/lightgbm_key_secondary.md) |
| S1: by kind of recording system | ROC-AUC is 0.685 (0.680 to 0.689) for collisions under an injury-based system and 0.695 (0.687 to 0.703) for the others. Of the first, a share of 0.216 gets an alert; of the others, 0.159. | [key secondary](../../reports/tables/lightgbm_key_secondary.md) |
| Ablation by feature group | Leaving out who and what was involved costs the most PR-AUC: -0.0904 (-0.0953 to -0.0853). The next is the road group: -0.0119 (-0.0139 to -0.0100). | [ablation](../../reports/tables/lightgbm_ablation.md) |
| Training without 2020 | PR-AUC changes by -0.0007 (-0.0015 to 0.0001): no material difference, by the rule fixed in advance. | [ablation](../../reports/tables/lightgbm_ablation.md) |
| Learning curve | With 50% of the training data, PR-AUC changes by -0.0048 (-0.0060 to -0.0035); with 75%, by -0.0020 (-0.0028 to -0.0011). More of the same data would probably add little. | [stability](../../reports/tables/lightgbm_stability.md) |
| Stability by year | Trained only on earlier years, ROC-AUC is 0.701 on 2020 and 0.690 on 2023. The points for 2024 and 2025 come from the test run. | [stability](../../reports/tables/lightgbm_stability.md) |
| Subgroups | Alerts are not spread evenly: 61.1% of Scotland's collisions get one and 17.6% of England's, but only 7.1% of those with no pedestrian, cyclist or motorcycle. ECE is 0.027 in Scotland and 0.025 in Wales, against 0.005 for the year; small groups raise it. Part of this can be recording: 44.2% of Scotland's collisions are recorded as KSI, and 26.9% of England's. | [subgroups](../../reports/tables/lightgbm_subgroups.md) |
| What moves the risk (SHAP) | Most of all: a motorcycle involved (0.281), the number of vehicles (0.195) and an injured pedestrian (0.193). The police force (0.140) and the local authority (0.127) matter too. | [SHAP](../../reports/tables/lightgbm_shap.md) |
| The KSI collisions it misses | At the 20% budget it misses 64.5% (64.0 to 64.9) of them: 30.6% when a motorcycle is involved, and 85.5% when there is no pedestrian, cyclist or motorcycle. | [missed KSI](../../reports/tables/lightgbm_missed_ksi.md) |
| Decision curve | The calibrated model has the highest net benefit of the four strategies from 6% to 50%. At 5%, treating every collision does. | [decision curve](../../reports/tables/lightgbm_decision_curve.md) |
| Fatal-only model | At the 20% budget it finds 0.613 (0.587 to 0.637) of the fatal collisions, against 0.512 (0.487 to 0.536) for the KSI model, but its KSI recall is lower: -0.0531 (-0.0580 to -0.0486). It is not scored on 2024. | [fatal-only](../../reports/tables/lightgbm_fatal.md) |
| With the borderline features | PR-AUC rises by 0.0432 (0.0396 to 0.0468), with fields that are not reliably known on the call. The primary model does not use them. | [borderline](../../reports/tables/lightgbm_borderline.md) |
| S2: trained on DfT-adjusted severity | PR-AUC changes by -0.0036 (-0.0050 to -0.0022) against the recorded label, and by 0.0075 (0.0063 to 0.0087) against the adjusted one. DfT updated these labels with 2024 and 2025 data, so S2 carries some information from the test year. It is never scored on 2024 or 2025. | [S2](../../reports/tables/lightgbm_adjusted_labels.md) |
| S3: without the reporting regime | PR-AUC changes by -0.0020 (-0.0027 to -0.0012). | [S3 and S4a](../../reports/tables/lightgbm_regime_variants.md) |
| S4a: flag-derived switch months | PR-AUC changes by 0.0001 (-0.0002 to 0.0004). For 93 collisions of 2023 the inputs change as well as the model. | [S3 and S4a](../../reports/tables/lightgbm_regime_variants.md) |
| Places more severe than expected | Over 2019 to 2023: 87 of the 206 local authorities and 173 of the 2,271 hexagons with at least 30 collisions. It is severity once a collision has happened, not collision risk, and it can come from how a force records severity. | [authorities](../../reports/tables/excess_by_authority.md), [hexagons](../../reports/tables/excess_by_hexagon.md) |

S4a's months are flag-derived switch months, never verified adoption dates. A roll-out can be gradual and
records can be entered late; the majority threshold behind the months is a convention; they are exact to a
month at best; only four forces are corrected; and all four months precede 2024, so on 2024 S4a shows only
what training with them changes (protocol §3).

The figures are in [`reports/figures/`](../../reports/figures/). The label analyses (S2 to S4a), the key
secondary analysis and the borderline model have tables only. Two examples, the subgroups and the hexagons:

![Subgroups](../../reports/figures/lightgbm_subgroups.png)

![Hexagons](../../reports/figures/excess_by_hexagon_maps.png)

### How to read the results

- **On 2023 the gain is modest.** At the 20% budget, LightGBM finds 8.5 points more of the KSI collisions than
  the rule, and 1.6 points more than the logistic regression. This is descriptive; 2024 decides.
- **Recorded KSI is not injury severity alone.** It also reflects how each police force records severity
  (protocol §3). A better score is not automatically a better identification of severe injuries.
- **2023 is slightly flattering.** The class weighting and the calibration methods were chosen on it. 2024
  gives the estimate that no choice has touched.
- **The intervals are probably too narrow.** They ignore clustering by police force and over time.

## 3. How 2023 was used

- **Rules first.** Each analysis had its rules in an ADR before its result existed, was built on invented
  data, and then ran on 2023. No result was used to improve the model.
- **Forced repeats.** Most later repeats came from changes that were not meant to alter a result, such as a
  new package. They were allowed only if every output came out byte for byte identical, and it did (ADR-0021).
- **Repeats that changed an output, but no existing result.** The main results ran again to correct the
  table's text and add counts (ADR-0021). The SHAP analysis ran again, with your approval, to remove three
  examples that could be linked to real collisions (ADR-0024). The hexagon maps were redrawn (ADR-0027).
- **Departures from the protocol or the plan**, each recorded when it was made:

| What | Where |
|---|---|
| The rule for ties in PR-AUC was set after a first run of the baselines on 2023. It favours the baseline, and does not touch the primary comparison. | Protocol 1.3, ADR-0014 |
| The fatal-only model's decision curve covers other thresholds than the KSI model's, because fatal collisions are rarer. | ADR-0026 |
| The model behind the maps leaves out the trunk road flag as well as the location, and scores every authority with a model that has not seen its outcomes. Decided before any result. | ADR-0027 |
| Issue #21 planned to try the test run's code on invented data only. With your approval it also ran on the real 2023, twice. | ADR-0028 |
| The authorities' results were also counted by police force, after they were seen. It is labelled as not planned. | ADR-0027 |

## 4. The test run

### What it does

One command, started by you at a terminal, evaluates 2024 once and 2025 in the same run (protocol §10).
2025 is a robustness check only.

- **Scored on both years:** the prior rate, the rule heuristic, the logistic regression, LightGBM's five
  seeds, the model with the borderline features, and S3.
- **Scored on 2024 only:** S4a and S4b. S4b moves the switch dates of the five forces that change system
  in 2024, and re-scores the frozen primary model.
- **Never scored:** S2, the model without 2020, the tuning models and the fatal-only model.
- **The one test:** LightGBM beats the rule heuristic only if the 95% interval of the difference in KSI
  recall, at the 20% budget on 2024, is entirely above 0 (protocol §7). Everything else is descriptive.
- **No second try.** Whatever the result, it is published, and no model, calibrator or threshold changes.

### What stops it

Before any request to DfT, the command refuses unless the approval is on `main`, nothing but the approval
changed since the approved commit, all 16 files of §5 have their approved hash, Python and every package
have their locked version, no earlier result exists, and you type a sentence. Then:

| If | Then |
|---|---|
| The download is cut short | The same run continues. No model has seen 2024. |
| DfT has published a new release, 2024 fails a data contract, or a network sends another page in place of a file | Nothing is scored, and you decide. Use a connection without a sign-in page. |
| The scoring is cut short, on 2024 or on 2025 | The run is used up. It is never repeated, and you decide what to report. 2024 is scored and saved first. |
| A metric fails or proves wrong later | It is computed again from the saved predictions. No model is asked again. |

### What has been tried, and what has not

| Checked | How |
|---|---|
| Features and scores | Two rehearsals on the real 2023, on 2026-12-26 (at `7d152e1`, then `f7042be`), on all 82,468 collisions. The run's code has not changed since. The features, the baselines' scores and the five seeds' scores were equal to the pipeline's, value by value. |
| Borderline model and S3 | The same rehearsals, through their published metrics, because the pipeline did not save their scores. |
| Calibrated risks | The second rehearsal, through the frozen cut-offs, to the last digit. Not collision by collision. |
| The approval, the typed sentence, the log, the download, the metrics and the publication | Tests on invented data only, once in real processes with a local server. |
| Scoring 2025 | Tests on invented data only. Its columns and types are checked before the scoring starts. |
| S4a and S4b | Tests on invented data only. The protocol forbids trying S4b on real data before the run. |

So the run itself is the first real download of 2024, the first real scoring of 2025, S4a and S4b, and the
first real computation of these metrics. The predictions are saved before any metric is computed, so a fault
in the metrics can be repaired without asking a model again. A fault while scoring 2025 cannot: the command
would publish nothing, and you would decide what to do with 2024's saved predictions. So keep the window's
text: it holds their hash, which the log records only once 2025 is scored.

## 5. The files to approve

These are the 16 files that the command checks, with their SHA-256. Its own list printed them on 2026-12-29 at
`e4ba3b8`, on the owner's computer, and a second program confirmed them. The protocol's hash is newer: it is
that of the file with the note of §7, from the second program. Python is 3.12.7. Each file written by the
pipeline has the MD5 that `dvc.lock` records.

The approval names a later commit, the one that `main` has once this report is merged. The list is printed
again there, and every hash must equal the one below.

| File | SHA-256 |
|---|---|
| `models/baselines.pkl` | `d02afcf4ae9a722d83b87e5a2c62435586132b4a4157b1b181751dc6a42ed36b` |
| `models/lightgbm_frozen.pkl` | `41891e663e223fcfaae02a9ec5cc1cd7c593c68023bce7f607e551e3f39f8885` |
| `models/lightgbm_borderline_frozen.pkl` | `1eeacdef0ab872787db994cf8b9d7f3eb5af1fcc7ea856f528fa3b6c23439211` |
| `models/lightgbm_no_regime_frozen.pkl` | `98e81607d760e12c726f4e93d96bb41c80a1793a58928b4d6205eb984fdd677c` |
| `models/lightgbm_flag_months_frozen.pkl` | `551bb943c29d41057d9a021a5da9cf909c2db96f770211703abde451ab8b485d` |
| `reports/metrics/baselines_thresholds.json` | `49392759226cc719e1acedfbdc3793ccf45a101fae3fb3c8f67d0c03eddd621a` |
| `docs/EVALUATION_PROTOCOL.md` | `874b6c4dbf0a9109b6b989a3de32dfff42c093e6e2aa21c42d60938e4f2ff556` |
| `ml/configs/features_allowlist.yaml` | `318e29d53790f6bd5af4e21b53224b6e2f272e109aca66593ee089426f820c9a` |
| `params.yaml` | `2885324f7a5005a330b19fe41118d08231756176ca5aa004fd16397dbc48ed2b` |
| `dvc.lock` | `14d6b64251259bd37652cd42d6559e76490c6f746e3d6d23e167b4e9b43ae17b` |
| `uv.lock` | `c4e87f3a872d243616c2aead6387d826232745ecfb4d624e76eeb27afbe9680c` |
| `data/manifest.json` | `4230005b1f9c0408ae31062d1b17c8c8297a8c046efc24e44ef6b2b705b945ed` |
| `data/raw/data-guide.xlsx` | `51b08606ef3dad1ae5d4c8726241b022fc8e4bbdc910ef0e5cc2fb92b054fc12` |
| `data/reference/reporting_systems.csv` | `599d6171a8304215fa5e428bc2ad965d6ca572c32593aae80fd8e4627aaa6493` |
| `data/features/collisions.parquet` | `ed2c4d2730b305a55f0e5270feb9d1145b6a00821ce38db20c839c183d61a763` |
| `data/features/borderline.parquet` | `06728e7183b895de5d9b7ce389cd151e832d201568c6433ffb56127c40fb7628` |

`lightgbm_frozen.pkl` holds the five seeds. Each LightGBM file, and the baselines' file, also holds its
calibrators; the LightGBM files hold their thresholds too. The baselines' thresholds are in the JSON file.

## 6. Reproducibility

- **The last change to the pipeline** was [#179](https://github.com/ibrahimayadi/goldenhour/pull/179). Its
  full run, [52426619000](https://github.com/ibrahimayadi/goldenhour/actions/runs/52426619000), reran 34 of
  the 43 stages on GitHub's Linux machine in 77 minutes and reproduced their outputs, within the tolerance of
  ADR-0015 (1e-9) and to the pixel for the figures. The other nine were skipped: the three frozen downloads,
  four tables whose inputs had not changed, and the two hyperparameter searches. The files of the pipeline
  have not changed since.
- **Still to do, on the exact commit to approve.** ADR-0028 and ADR-0029 ask for a full run started by hand
  on `main`. A report cannot name the run of the commit that contains it, so it starts after this report is
  merged. Its result comes with the request for STOP 1. It goes into STATUS with the test results, because any
  earlier change to `main` would change the commit.
- **What that run can and cannot show.** It shows that the code and the data give the committed results on
  another machine. It does not make the model files of §5: those are the ones made on the owner's computer,
  because the last digits differ between machines. Their hashes tie them to `dvc.lock`. Nor does it rerun
  the two searches that chose the settings: those were repeated on your computer only, with byte-identical
  results (ADR-0015, ADR-0027).
- **2024 cannot be checked by CI,** because a second evaluation is what the protocol forbids. Instead the
  metrics are computed twice and compared, and separate code computes the estimates and the primary
  comparison's interval again. It starts from the same loaded files, so a mistake in loading would not show.

## 7. Has 2024 been seen?

- **No model has seen 2024, and no result on it exists.** No collision, vehicle or casualty record of 2024
  was ever stored, analysed or evaluated.
- **It has been accessed in passing,** by your ruling of 2026-12-28 that streaming and discarding counts.
  DfT's only files with 2019 and 2020 also hold 2024, and its rows went through the download and were
  dropped. The last such download was on 2026-12-10, on CI.
- **DfT's table of national totals was read for longer than it should have been.** It was stored with its 2024
  row until 2026-12-08. After that only the other years were stored, but CI still downloaded the table in every
  full run until 2026-12-28. More than 100 of those jobs came after your GO for M3, which had said that nothing
  downloads 2024 before STOP 1: the stage had not been changed to match. The code dropped the row each time, and
  never printed or used it. [STATUS](../STATUS.md) has the full log ("Test-set evaluation log").
- **Since 2026-12-28 no rerun of the current code can download DfT's files** (ADR-0030, #177). A full run uses
  the raw data that CI saved, which hold no 2024 row. Old code can still download them: do not rerun an old run
  or commit, and do not approve a run that has been waiting since before that date.
- **2025, the drift year:** no model has scored it. Its row counts, label totals, code counts and missing-value
  counts have been seen, and the KSI rate of one subgroup. None was used for a decision (protocol §2, STATUS).

**The protocol's wording.** Three places no longer matched what is recorded elsewhere:
- §2 said of 2024: "nothing", under the data already seen. It said itself that the rows passed through the
  download, but not that this counts as access.
- §3 said twice, on the choice of label and on S2, that DfT's adjusted labels come from a model updated with
  2024. ADR-0006 and every S2 result say 2024 and 2025.

You decided on 2026-12-29 to add a dated note. It stands beside each of the three, and the original text is
unchanged. It points to the log and adds 2025. It changes no rule, no parameter and no analysis, so the
protocol is still version 1.4. An edit just before the test can look like a late change of the rules. The
protocol's history therefore says when it was made, and that the results on 2023 were already known.

## 8. Security, reassessed on 2026-12-29

Issue #68 and SECURITY.md ask for this at every milestone STOP. `pip-audit` passed on `main` the same day.

| Advisory | What changed | Position |
|---|---|---|
| `diskcache`, CVE-2025-69872 (alert #1) | **A real fix exists, but not where the scanners look.** `diskcache` 5.6.4 (2026-12-15) changes no library code but its version number, so it only silences the alert. The fix is in `dvc-data` 3.18.5 (2026-12-25), which refuses to load anything but plain data. | Update after STOP 2, as you decided |
| DVC, GHSA-q99v-x3gx-qh5f | **New (2026-12-25), medium.** `dvc pull` from a tampered remote can write files outside the project. Fixed in DVC 3.68.0. Not yet in the databases that `pip-audit` reads. | Update after STOP 2, as you decided |
| `orjson`, replaced by `meteorjson` (ADR-0017) | `dvc-data` 3.18.4 and `sqltrie` 0.13.0 now use `meteorjson` themselves. Updating DVC lets the project drop the import hook, but `meteorjson` stays, and its maintenance still ends on 2027-05-31. | With DVC's update |
| LightGBM, CVE-2026-92786 (alert #2) | Rated high. No fixed release: the proposed fix is still open. The project loads only models that it trained, after checking their hash; the test run checks MD5 and SHA-256. | Unchanged |
| Pillow, CVE-2026-137940 (alert #3) | No fixed release yet. The search for `ImageMath` was repeated: of 13,652 installed Python files, only Pillow's own module names it, and none of the project's does. | Unchanged, as you decided |

**DVC: you decided on 2026-12-29 to update after STOP 2.** Neither flaw can be reached today. The first needs
someone else who can write to DVC's cache folder. Your computer has one user, each CI machine is used once,
and with `DVC_SITE_CACHE_DIR` set, as `make repro` does, the folder stays inside the project. The second needs
a DVC remote, and none is configured. The test run does not use DVC at all. This is what was weighed:

| | Before the test run | After STOP 2 (decided) |
|---|---|---|
| Work | `uv.lock` is an input of 35 of the 43 stages. They are rerun on your computer (the last time, 33 stages took 2 h 49 min), and every output must be byte for byte identical. Then a pull request with its full CI run. | The same rerun, which M4 needs anyway, because the API adds packages to the same file. |
| Benefit | Both flaws are gone before the run. | No new version in the environment just before an evaluation that cannot be repeated. |
| Risk | If an output differs, work stops just before STOP 1. | If the second flaw enters the databases between STOP 1 and the run, `pip-audit` blocks the pull request that records your approval. Handling it changes `main`, so STOP 1 has to be given again. The pull request with the results could be blocked too. |
| If an output differs | It can still be examined before the test. | It is harder to handle, since nothing about a model may change after the test (protocol §10). DVC runs the stages and computes none of the numbers, so this is unlikely. |

A third way was to accept the second flaw in SECURITY.md before STOP 1, without changing `uv.lock`. It goes
against the project's rule of updating when a fix exists, and I have not tested that `pip-audit` takes an
advisory it does not know yet. No DVC remote (#67) is to be set up before the update.

## 9. Limits and risks to accept with STOP 1

- **DfT may have published a new release, or may do so soon.** Nobody has looked, because asking DfT is part of
  the run. If it has, the run stops before anything is scored. The 2024 rows of the training data's release
  could then no longer be downloaded, and the evaluation as planned might not be possible (ADR-0028). The
  longer STOP 1 waits, the greater this risk.
- **DVC stays at its locked version until after STOP 2** (§8). If the second flaw enters the databases of
  `pip-audit` before the run, STOP 1 may have to be given again.
- **2024 was recorded under a new specification.** 2023 cannot show problems that this causes (protocol §4).
- **The share of KSI has risen every year,** so calibration fitted on 2023 may be off on 2024. This is
  reported, and nothing is recalibrated.
- **Five forces change their recording system in 2024,** to systems the models never saw in training. S4b
  and the group "Other" describe this; they do not correct it.
- **The safeguards stop accidents,** not someone who sets out to go round them. DfT's data is public.
- **CI's saved raw data** may be deleted after 7 days without use (ADR-0030). They were last used on 2026-12-29.
  The weekly run is due for the first time on 2027-01-04, and alone it leaves no margin. If the data are lost,
  the full run before STOP 1 needs a new download, which is access to 2024, or another source. Either needs
  your approval.

## 10. What happens after a "go"

1. You say "go" at STOP 1, in your own words. They are quoted in the approval, with the date.
2. A pull request adds one file, `docs/milestones/M3-stop1-approval.yaml`, and nothing else: the run's name
   (proposed: `test-2024-run-1`), your words, the commit, Python's version and the hashes. You approve its
   merge.
3. Nothing else is merged until the run is over.
4. You start the run in PowerShell, from the project's folder, with `main` up to date and no changed file. You
   type the sentence it shows:

   ```powershell
   .venv\Scripts\python.exe -m goldenhour.test_run run
   ```

   Keep the computer awake and online. The download should take about an hour. Computing the metrics twice
   should take about four hours; that is an estimate from invented data. If something stops it, the command
   says what is still possible: `continue` before the scoring, or `measure` after it, in place of `run`. If a
   check stopped the run, or the scoring was cut short, neither works, and you decide.
5. You make a private backup of `data/test_run`, which holds the predictions. It is never published.
6. The results go into a pull request, and I present them at STOP 2, with every number generated.
