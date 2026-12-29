# M3 (Model & analysis): report for STOP 1, before the test year

_Date: 2026-12-29 · Milestone: M3 · Status: **not approved. The test year, 2024, stays sealed until the
owner says "go" at STOP 1.** This report asks for nothing to be downloaded or scored yet._

M3 trained the project's model, froze it, and studied it on the validation year, 2023. What is left is
one evaluation on 2024, which cannot be repeated. This report gives the evidence for deciding whether to
run it.

**Where the numbers come from.** §2 reports the results. Its notes and four tables are copied unchanged
from the generated [`lightgbm_validation.md`](../../reports/tables/lightgbm_validation.md), and each number
in the table of analyses is in the generated table that its row links to. `tests/test_milestone_reports.py`
fails if one of them is not, or if §5 does not name exactly the files that the test run checks. The rest
of the text is not tested. The evidence on CI comes from GitHub's runs.

## 1. What you are asked to decide

| | Decision | My recommendation | When |
|---|---|---|---|
| 1 | **STOP 1**: may 2024 be evaluated, once, as §4 describes? | Decide only once the full pipeline run on the exact commit has passed (§6). | After that run |
| 2 | **DVC's update** (§8): two flaws in the locked version now have a real fix. Update before the test run, or after STOP 2? | After STOP 2. Neither flaw can be reached here today, and M4 changes the same lock file anyway. | Before STOP 1 |
| 3 | **Two outdated sentences in the protocol** (§7): add a dated note that changes no rule, or leave the text as it is? | Add the note. The approval freezes the file, so it is now or after the run. | Before STOP 1 |

Decisions 2 and 3 come first because the approval names one commit. Anything merged between STOP 1 and
the run makes the approval invalid.

## 2. Results on the validation year (2023)

82,468 collisions, of which 22,964 KSI (27.8%). LightGBM is refit on the training years with the search's best trial (trial 59, 646 rounds, unweighted) once per seed (0, 1, 2, 3, 4); only the seed differs. The first seed's model is the primary model (protocol §7). Its estimates come with their 95% percentile bootstrap intervals (2,000 resamples of the year's collisions, seed 0), the same resamples as the baselines' table. Next to them is the mean ± sd of the 5 seeds' estimates: the sd is the spread due to the seed alone, not a sampling interval. ADR-0014 says which predictions each metric uses.

These results are slightly optimistic: the class weighting (ADR-0019) and each seed's calibration method were chosen on this year. The intervals resample collisions only. They hold the fitted models and the calibrators fixed, and ignore clustering by police force and over time, so they are likely too narrow (protocol §7).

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

The specification (§4) and the protocol ask for these on 2023. All are done. None of them changed the
primary model, its calibrator or its thresholds.

| Analysis | Finding on 2023 | Generated table |
|---|---|---|
| The comparison that 2024 will decide | At the 20% budget, LightGBM finds 0.355 (0.351 to 0.360) of the KSI collisions and the rule heuristic 0.271 (0.268 to 0.274). Flagging 20% can reach at most 71.8%. | [key secondary](../../reports/tables/lightgbm_key_secondary.md) |
| The same, in injury-based periods only | The gain is 0.0820 (0.0769 to 0.0869), against 0.0846 (0.0801 to 0.0892) over the whole year. So it does not come only from telling the two kinds of recording system apart. | [key secondary](../../reports/tables/lightgbm_key_secondary.md) |
| Ablation by feature group | Leaving out who and what was involved costs the most PR-AUC: -0.0904 (-0.0953 to -0.0853). The next is the road group: -0.0119 (-0.0139 to -0.0100). | [ablation](../../reports/tables/lightgbm_ablation.md) |
| Training without 2020 | PR-AUC changes by -0.0007 (-0.0015 to 0.0001): no material difference, by the rule fixed in advance. | [ablation](../../reports/tables/lightgbm_ablation.md) |
| Learning curve | With 50% of the training data, PR-AUC changes by -0.0048 (-0.0060 to -0.0035); with 75%, by -0.0020 (-0.0028 to -0.0011). More of the same data would probably add little. | [stability](../../reports/tables/lightgbm_stability.md) |
| Stability by year | Trained only on earlier years, ROC-AUC is 0.701 on 2020 and 0.690 on 2023. The points for 2024 and 2025 come from the test run. | [stability](../../reports/tables/lightgbm_stability.md) |
| Subgroups | Alerts are not spread evenly: 61.1% of Scotland's collisions get one and 17.6% of England's, but only 7.1% of those with no pedestrian, cyclist or motorcycle. ECE is 0.027 in Scotland and 0.025 in Wales, against 0.005 for the year; small groups raise it. | [subgroups](../../reports/tables/lightgbm_subgroups.md) |
| What moves the risk (SHAP) | Most of all: a motorcycle involved (0.281), the number of vehicles (0.195) and an injured pedestrian (0.193). The police force (0.140) and the local authority (0.127) matter too. | [SHAP](../../reports/tables/lightgbm_shap.md) |
| The KSI collisions it misses | At the 20% budget it misses 64.5% (64.0 to 64.9) of them: 30.6% when a motorcycle is involved, and 85.5% when there is no pedestrian, cyclist or motorcycle. | [missed KSI](../../reports/tables/lightgbm_missed_ksi.md) |
| Decision curve | The calibrated model has the highest net benefit of the four strategies from 6% to 50%. At 5%, treating every collision does. | [decision curve](../../reports/tables/lightgbm_decision_curve.md) |
| Fatal-only model | At the 20% budget it finds 0.613 (0.587 to 0.637) of the fatal collisions, against 0.512 (0.487 to 0.536) for the KSI model, but its KSI recall is lower: -0.0531 (-0.0580 to -0.0486). It is not scored on 2024. | [fatal-only](../../reports/tables/lightgbm_fatal.md) |
| With the borderline features | PR-AUC rises by 0.0432 (0.0396 to 0.0468), with fields that are not reliably known on the call. The primary model does not use them. | [borderline](../../reports/tables/lightgbm_borderline.md) |
| S2: trained on DfT-adjusted severity | PR-AUC changes by -0.0036 (-0.0050 to -0.0022) against the recorded label, and by 0.0075 (0.0063 to 0.0087) against the adjusted one. DfT updated these labels with 2024 and 2025 data, so S2 carries some information from the test year. It is never scored on 2024. | [S2](../../reports/tables/lightgbm_adjusted_labels.md) |
| S3: without the reporting regime | PR-AUC changes by -0.0020 (-0.0027 to -0.0012). | [S3 and S4a](../../reports/tables/lightgbm_regime_variants.md) |
| S4a: flag-derived switch months | PR-AUC changes by 0.0001 (-0.0002 to 0.0004). | [S3 and S4a](../../reports/tables/lightgbm_regime_variants.md) |
| Places more severe than expected | 87 of the 206 local authorities and 173 of the 2,271 hexagons with at least 30 collisions. It is severity once a collision has happened, not collision risk, and it can come from how a force records severity. | [authorities](../../reports/tables/excess_by_authority.md), [hexagons](../../reports/tables/excess_by_hexagon.md) |

S4a's months are flag-derived switch months, never verified adoption dates. A roll-out can be gradual and
records can be entered late; the majority threshold behind the months is a convention; they are exact to a
month at best; only four forces are corrected; and all four months precede 2024, so on 2024 S4a shows only
what training with them changes (protocol §3).

The figures are in [`reports/figures/`](../../reports/figures/), one or more for each analysis. For
example, the subgroups and the hexagons:

![Subgroups](../../reports/figures/lightgbm_subgroups.png)

![Hexagons](../../reports/figures/excess_by_hexagon_maps.png)

### How to read the results

- **The gain is real on 2023 but modest.** LightGBM is clearly better than the transparent rule, and only a
  little better than the logistic regression. That is worth saying in the final report, whatever 2024 shows.
- **Recorded KSI is not injury severity alone.** It also reflects how each police force records severity
  (protocol §3). A better score is not automatically a better identification of severe injuries.
- **2023 is slightly flattering.** The class weighting and the calibration methods were chosen on it. 2024
  gives the estimate that no choice has touched.
- **The intervals are probably too narrow.** They ignore clustering by police force and over time.

## 3. How 2023 was used

- **Rules first.** Each analysis had its rules in an ADR before its result existed, was built on invented
  data, and then ran on 2023. No result was used to improve the model.
- **Repeats.** Later repeats were forced by changes that were not meant to alter a result, such as a new
  package. They were allowed only if every output came out byte for byte identical (ADR-0021), and it did.
- **One planned second run.** With your approval, the SHAP analysis ran again to remove three examples that
  could be linked to real collisions. Every value that stayed was equal to the first run's (ADR-0024).
- **Departures from the protocol**, each recorded when it was made:

| What | Where |
|---|---|
| The rule for ties in PR-AUC was set after a first run of the baselines on 2023. It favours the baseline, and does not touch the primary comparison. | Protocol 1.3, ADR-0014 |
| The fatal-only model's decision curve covers other thresholds than the KSI model's, because fatal collisions are rarer. | ADR-0026 |
| The model behind the maps leaves out the trunk road flag as well as the location, and scores every authority with a model that has not seen its outcomes. Decided before any result. | ADR-0027 |
| The test run's code was tried on the real 2023, twice, and not on invented data alone. | ADR-0028 |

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
| DfT has published a new release, or 2024 fails a data contract | Nothing is scored, and you decide. |
| The scoring is cut short | The run is used up. It is never repeated, and you decide what to report. |
| A metric fails or proves wrong later | It is computed again from the saved predictions. No model is asked again. |

### What has been tried, and what has not

| Checked | How |
|---|---|
| Features and scores | Two rehearsals on the real 2023, on 2026-12-26, on all 82,468 collisions. The features, the baselines' scores and the five seeds' scores were equal to the pipeline's, value by value. |
| Borderline model and S3 | The same rehearsals, through their published metrics, because the pipeline did not save their scores. |
| Calibrated risks | The second rehearsal, through the frozen cut-offs, to the last digit. Not collision by collision. |
| The approval, the typed sentence, the log, the download, the metrics and the publication | Tests on invented data only, once in real processes with a local server. |
| S4a and S4b | Tests on invented data only. The protocol forbids trying S4b on real data before the run. |

So the first real download of 2024 and the first real computation of its metrics happen in the run itself.
The predictions are saved before any metric is computed, so a fault in the metrics can be repaired without
asking a model again.

## 5. The files to approve

These are the 16 files that the command checks, with their SHA-256, as printed by its own list on
2026-12-29 at `e4ba3b8`, on the owner's computer, and confirmed by a second program. Python is 3.12.7. Each
file written by the pipeline has the MD5 that `dvc.lock` records.

The approval names a later commit: the one that `main` has after decisions 2 and 3. The list is printed
again there. Only a change you have decided may alter it: the protocol's hash if you choose the note, and
`uv.lock`, `dvc.lock` and possibly others if you choose to update DVC now.

| File | SHA-256 |
|---|---|
| `models/baselines.pkl` | `d02afcf4ae9a722d83b87e5a2c62435586132b4a4157b1b181751dc6a42ed36b` |
| `models/lightgbm_frozen.pkl` | `41891e663e223fcfaae02a9ec5cc1cd7c593c68023bce7f607e551e3f39f8885` |
| `models/lightgbm_borderline_frozen.pkl` | `1eeacdef0ab872787db994cf8b9d7f3eb5af1fcc7ea856f528fa3b6c23439211` |
| `models/lightgbm_no_regime_frozen.pkl` | `98e81607d760e12c726f4e93d96bb41c80a1793a58928b4d6205eb984fdd677c` |
| `models/lightgbm_flag_months_frozen.pkl` | `551bb943c29d41057d9a021a5da9cf909c2db96f770211703abde451ab8b485d` |
| `reports/metrics/baselines_thresholds.json` | `49392759226cc719e1acedfbdc3793ccf45a101fae3fb3c8f67d0c03eddd621a` |
| `docs/EVALUATION_PROTOCOL.md` | `d11de03271bc10504ff6d45adcb1c3567008f58d77a6228c02eab08c08575645` |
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
  the 43 stages on GitHub's Linux machine in 77 minutes and reproduced every committed output, within the
  tolerance of ADR-0015 (1e-9) and to the pixel for the figures. The files of the pipeline have not changed
  since.
- **Still to do, on the exact commit to approve.** ADR-0028 and ADR-0029 ask for a full run started by hand
  on `main`. A report cannot name the run of the commit that contains it, so it starts after this report and
  decisions 2 and 3 are merged. Its result comes with the request for STOP 1, and goes into STATUS.
- **What that run can and cannot show.** It shows that the code and the data give the committed results on
  another machine. It does not make the model files of §5: those are the ones made on the owner's computer,
  because the last digits differ between machines. Their hashes tie them to `dvc.lock`.
- **2024 cannot be checked by CI,** because a second evaluation is what the protocol forbids. Instead the
  metrics are computed twice and compared, and a separate program computes the estimates again.

## 7. Has 2024 been seen?

- **No model has seen 2024, and no result on it exists.** No collision, vehicle or casualty record of 2024
  was ever stored, analysed or evaluated.
- **It has been accessed in passing,** by your ruling of 2026-12-28 that streaming and discarding counts.
  DfT's only files with 2019 and 2020 also hold 2024, and its rows went through the download and were
  dropped. DfT's table of national totals was stored with its 2024 row until 2026-12-08. The code never
  printed or used that row. [STATUS](../STATUS.md) has the full log ("Test-set evaluation log").
- **Since 2026-12-28 no rerun can download DfT's files** (ADR-0030, #177). A full run uses the raw data that
  CI saved, which hold no 2024 row.

**The protocol's wording (decision 3).** Two sentences no longer match what is recorded elsewhere:
- §2 says of 2024: "nothing", under the data already seen. It says itself that the rows passed through the
  download, but not that this counts as access.
- §3 says that S2's labels come from a model updated with 2024 data. ADR-0006 and every S2 result say 2024
  and 2025.

A dated note would point to the log and add 2025. It changes no rule, no parameter and no analysis.

## 8. Security, reassessed on 2026-12-29

Issue #68 and SECURITY.md ask for this at every milestone STOP. `pip-audit` passed on `main` the same day.

| Advisory | What changed | Position |
|---|---|---|
| `diskcache`, CVE-2025-69872 (alert #1) | **A real fix exists, but not where the scanners look.** `diskcache` 5.6.4 (2026-12-15) changes no library code but its version number, so it only silences the alert. The fix is in `dvc-data` 3.18.5 (2026-12-25), which refuses to load anything but plain data. | Decision 2 |
| DVC, GHSA-q99v-x3gx-qh5f | **New (2026-12-25), medium.** `dvc pull` from a tampered remote can write files outside the project. Fixed in DVC 3.68.0. Not yet in the databases that `pip-audit` reads. | Decision 2 |
| `orjson`, replaced by `meteorjson` (ADR-0017) | `dvc-data` 3.18.4 and `sqltrie` 0.13.0 no longer need `orjson`. Updating DVC therefore opens the exit that ADR-0017 planned. | With decision 2 |
| LightGBM, CVE-2026-92786 (alert #2) | No fixed release. The proposed fix is still open. The project loads only models that it trained, after checking their hash; the test run checks MD5 and SHA-256. | Unchanged |
| Pillow, CVE-2026-137940 (alert #3) | No fixed release yet. The search for `ImageMath` was repeated: of 13,652 installed Python files, only Pillow's own module names it, and none of the project's does. | Unchanged, as you decided |

**Decision 2, in detail.** Neither DVC flaw can be reached today. The first needs someone else who can
write to DVC's cache folder: `make repro` keeps it inside the project, your computer has one user, and
each CI machine is used once. The second needs a DVC remote, and none is configured. The test run does
not use DVC at all.

| | Before the test run | After STOP 2 (recommended) |
|---|---|---|
| Work | `uv.lock` is an input of 35 of the 43 stages. They are rerun on your computer (the last time took 2 h 49 min), and every output must be byte for byte identical. Then a pull request with its full CI run. | The same rerun, which M4 needs anyway, because the API adds packages to the same file. |
| Benefit | Both flaws are gone before the run. | No new version in the environment just before an evaluation that cannot be repeated. |
| Risk | If an output differs, work stops just before STOP 1. | If the second flaw enters the databases between STOP 1 and the run, `pip-audit` blocks the pull request that records your approval. Handling it changes `main`, so STOP 1 has to be given again. The window is short, and nothing is lost but time. |

Whichever you choose, no DVC remote (#67) should be set up before the update.

## 9. Limits and risks to accept with STOP 1

- **DfT may have published a new release.** Nobody has looked, because asking DfT is part of the run. If it
  has, the run stops before anything is scored.
- **2024 was recorded under a new specification.** 2023 cannot show problems that this causes (protocol §4).
- **The share of KSI has risen every year,** so calibration fitted on 2023 may be off on 2024. This is
  reported, and nothing is recalibrated.
- **Five forces change their recording system in 2024,** to systems the models never saw in training. S4b
  and the group "Other" describe this; they do not correct it.
- **The safeguards stop accidents,** not someone who sets out to go round them. DfT's data is public.
- **CI's saved raw data** may be deleted after 7 days without use (ADR-0030). The weekly run renews them.

## 10. What happens after a "go"

1. You say "go" at STOP 1, in your own words. They are quoted in the approval, with the date.
2. A pull request adds one file, `docs/milestones/M3-stop1-approval.yaml`, and nothing else: the run's name
   (proposed: `test-2024-run-1`), your words, the commit, Python's version and the hashes. You approve its
   merge.
3. Nothing else is merged until the run is over.
4. You start the run in PowerShell, from the project's folder and on `main`, and type the sentence it shows:

   ```powershell
   .venv\Scripts\python.exe -m goldenhour.test_run run
   ```

   Keep the computer awake and online. The download should take about an hour. Computing the metrics twice
   should take about four hours; that is an estimate from invented data.
5. You make a private backup of `data/test_run`, which holds the predictions. It is never published.
6. The results go into a pull request, and I present them at STOP 2, with every number generated.
