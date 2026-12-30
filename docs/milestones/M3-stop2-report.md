# M3 (Model & analysis): report for STOP 2, the results of the test year

_Date: 2026-12-30 · Milestone: M3 · Status: **approved by the owner on 2026-12-30.**_

## The owner's decision

On 2026-12-30, in answer to this report, the owner wrote:

> Go at STOP 2.
> I accept the 2024 evaluation results as the final results of M3, with all documented protocol deviations,
> limitations and unfavourable findings retained transparently.

And on the two other decisions of §1:

> * Model registry: I approve adding the final test results.
> * DfT downloads: I approve allowing future pipeline downloads, including releases containing 2024, provided
>   the sealed-test protections and existing approval controls remain intact.

Neither of these two is carried out yet: each comes in a pull request of its own (§7). The text below is the
report as it was put to the owner, unchanged.

## The report

The one evaluation on 2024 is done. By the rule fixed in advance, the model beats the rule heuristic. This
report gives the evidence for deciding whether these are the final results of M3.

**Words used.** KSI: killed or seriously injured. Recall at 20%: the share of the KSI collisions that are
among the 20% flagged. PR-AUC and ROC-AUC: how well the model ranks the collisions; higher is better. ECE: the
mean gap between predicted risks and observed rates. Calibration intercept: above 0, the risks are too low.
Calibration slope: below 1, they are too spread out. Net benefit: the KSI collisions found, less a penalty for
false alerts that grows with the threshold. The rule heuristic: a score from 0 to 3 for a pedestrian or
motorcycle involved, a speed limit of at least 60 mph, and unlit darkness.

**Where the numbers come from.** Only from files that are already public:
[`results.md`](../../reports/test_run/results.md), which the test run generated, and the 2023 tables in
[`reports/tables/`](../../reports/tables/). Nothing on 2024 was computed for this report.
`tests/test_milestone_reports.py` fails if a table of §2 differs from its source, or if a number in the table
of §3 is not in the part of `results.md` that its row names. It does not check what a number describes, or
which of two named years it belongs to. The rest of the text is not tested.

## 1. What you are asked to decide

### Decision 1, STOP 2: do you accept these as the final results of M3?

**My recommendation: yes.** The run followed the approved plan, with one deviation from the protocol that you
approved (§4). All its checks passed, and the model still beats the rule on 2025. Accepting does not mean that
the model is ready for use: §3 says what speaks against that.

- **A "go"** accepts the results. I then open a pull request with this report, and merge it only with your
  approval. It authorises none of the other steps of §7.
- **A "no"** can ask for another check, a recomputation or different wording. It cannot change a model or
  repeat the evaluation: 2024 is used up.

**If you doubt a number, please say so now.** The metrics can be computed again from the saved predictions,
but only while, among other conditions, `params.yaml` stays as approved and `data/test_run` exists. That
folder is on your computer only, so please make a private backup before the next step (ADR-0028).

### Decision 2, which can wait: the model registry

ADR-0020 says that the test evaluation fills the test metrics in `models/registry.json` and adds the status
`evaluated`. The entries still say `null` and `frozen`.

| Option | For | Against |
|---|---|---|
| Fill them in (recommended) | The registry then holds what the spec (§4) and ADR-0020 promise. The metrics are copied by code from the published file, and no model file changes. | The registry's own check lets a merged entry change its status only, so that code and its tests must change too. The full pipeline runs. |
| Leave them empty | Almost no work: ADR-0020 is amended to point to `reports/test_run/`. | It departs from the spec, and a reader of the registry has to look elsewhere. |

### Decision 3, which can wait: may the pipeline download DfT's files again?

ADR-0030 stopped every automatic download until STOP 2, and plans to restore the one of the collision, vehicle
and casualty files afterwards. These files also hold 2024, whose rows are dropped on the way. You ruled on
2026-12-28 that this counts as access, so it needs your word.

| Option | For | Against |
|---|---|---|
| Restore it (recommended) | A fresh clone can rebuild everything, as the spec (§10) asks. CI no longer stops if its saved copy of the data is lost. | CI then downloads by itself whenever that copy is missing, and 2024's rows pass through each time. |
| Keep it frozen | Nothing of 2024 is downloaded again. | A fresh clone needs a download by hand, and a lost copy stops CI until you decide. |

In both cases the two small DfT tables stay in git, and their stages stay frozen.

## 2. The results

**The primary comparison (protocol §7).** On 2024, when each flags the top 20% of the collisions, LightGBM's KSI recall minus the rule heuristic's is 0.0771 (0.0727 to 0.0817). This interval is entirely above 0, so by the protocol's rule **the model beats the heuristic**. Every other comparison below is descriptive.

### Three years side by side

The model was trained on 2019 to 2022. 2023 chose its class weighting, its calibration and its thresholds, so
that column is slightly flattering. 2024 decides. 2025 played no part in fitting or choosing a model.

| Measure | 2023, validation | 2024, the test | 2025, robustness check |
|---|---|---|---|
| KSI rate | 27.8% | 28.8% | 30.4% |
| Recall at 20%: LightGBM | 0.355 (0.351 to 0.360) | 0.343 (0.339 to 0.348) | 0.335 (0.330 to 0.340) |
| Recall at 20%: rule heuristic | 0.271 (0.268 to 0.274) | 0.266 (0.263 to 0.270) | 0.264 (0.261 to 0.267) |
| **LightGBM minus the rule** | 0.0846 (0.0801 to 0.0892) | 0.0771 (0.0727 to 0.0817) | 0.0709 (0.0664 to 0.0755) |
| The same, injury-based reporting only | 0.0820 (0.0769 to 0.0869) | 0.0708 (0.0661 to 0.0759) | 0.0689 (0.0644 to 0.0736) |
| LightGBM minus the logistic regression | 0.016 (0.012 to 0.020) | 0.0206 (0.0171 to 0.0244) | 0.0163 (0.0127 to 0.0203) |
| PR-AUC | 0.471 (0.465 to 0.478) | 0.464 (0.457 to 0.471) | 0.475 (0.469 to 0.482) |
| ROC-AUC | 0.690 (0.686 to 0.694) | 0.675 (0.670 to 0.678) | 0.668 (0.664 to 0.672) |
| ECE | 0.005 (0.004 to 0.009) | 0.013 (0.011 to 0.016) | 0.019 (0.016 to 0.022) |

Two things differ between the columns. The ranking uses the uncalibrated score in 2023 and the calibrated risk
afterwards; the calibration keeps the order, so this does not change the ranking (ADR-0014). ECE in 2023 comes
from cross-fitting on that same year, so some rise afterwards was to be expected.

### Every model on 2024

Copied unchanged from `results.md`, which has the same table for 2025.

| Metric | Prior rate | Rule heuristic | Logistic regression | LightGBM (first seed) | LightGBM, 5 seeds, mean ± sd |
|---|---|---|---|---|---|
| PR-AUC | 0.288 (0.285 to 0.291) | 0.369 (0.363 to 0.374) | 0.429 (0.422 to 0.436) | 0.464 (0.457 to 0.471) | 0.463 ± 0.0003 |
| ROC-AUC | 0.500 (0.500 to 0.500) | 0.595 (0.591 to 0.599) | 0.653 (0.649 to 0.657) | 0.675 (0.670 to 0.678) | 0.674 ± 0.0002 |
| Recall at 10% | 0.100 (0.100 to 0.100) | 0.150 (0.147 to 0.154) | 0.181 (0.177 to 0.185) | 0.198 (0.194 to 0.202) | 0.198 ± 0.0003 |
| Recall at 20% | 0.200 (0.200 to 0.200) | 0.266 (0.263 to 0.270) | 0.323 (0.318 to 0.328) | 0.343 (0.339 to 0.348) | 0.343 ± 0.0007 |
| Recall at 30% | 0.300 (0.300 to 0.300) | 0.382 (0.379 to 0.386) | 0.444 (0.439 to 0.450) | 0.464 (0.459 to 0.470) | 0.463 ± 0.0006 |
| Precision at 10% | 0.288 (0.285 to 0.291) | 0.433 (0.423 to 0.443) | 0.522 (0.511 to 0.532) | 0.571 (0.559 to 0.583) | 0.570 ± 0.0010 |
| Precision at 20% | 0.288 (0.285 to 0.291) | 0.383 (0.378 to 0.389) | 0.465 (0.457 to 0.473) | 0.494 (0.486 to 0.503) | 0.493 ± 0.0010 |
| Precision at 30% | 0.288 (0.285 to 0.291) | 0.367 (0.362 to 0.372) | 0.426 (0.420 to 0.433) | 0.445 (0.440 to 0.452) | 0.445 ± 0.0006 |
| Brier score | 0.205 (0.204 to 0.206) | not a probability | 0.193 (0.191 to 0.194) | 0.188 (0.187 to 0.189) | 0.188 ± 0.0000 |
| Log loss | 0.600 (0.598 to 0.603) | not a probability | 0.571 (0.567 to 0.574) | 0.559 (0.556 to 0.563) | 0.559 ± 0.0001 |
| Calibration intercept | 0.046 (0.032 to 0.062) | not a probability | 0.112 (0.097 to 0.129) | 0.064 (0.049 to 0.081) | 0.065 ± 0.0012 |
| Calibration slope | undefined | not a probability | 0.901 (0.875 to 0.927) | 0.923 (0.899 to 0.946) | 0.922 ± 0.0019 |
| ECE | undefined | not a probability | 0.021 (0.018 to 0.024) | 0.013 (0.011 to 0.016) | 0.014 ± 0.0005 |

## 3. What the planned analyses show

The protocol fixed these analyses before the test. The questions below, and which numbers to show, were chosen
after the results were known; `results.md` has them all. They are descriptive, and none changes the model.

| Question | Finding | Part of `results.md` |
|---|---|---|
| Does it work at a threshold fixed in advance, as a live service would need? | In 2024, LightGBM's 20% threshold flags 0.196 (0.193 to 0.199) of the collisions and finds 0.339 (0.333 to 0.346) of the KSI ones. The rule's flags 0.206 (0.204 to 0.208) and finds 0.273 (0.269 to 0.277). In 2025, LightGBM's flags 0.212 (0.209 to 0.215), so the number of alerts drifts. | 2024, 2025: "At the thresholds frozen on the validation year" |
| Can the risks be read as probabilities? | Roughly. In 2024 they are slightly too low, with an intercept of 0.064 (0.049 to 0.081), and slightly too spread out, with a slope of 0.923 (0.899 to 0.946). ECE is 0.013 (0.011 to 0.016), against 0.021 (0.018 to 0.024) for the logistic regression. In 2025 that advantage is gone: 0.019 (0.016 to 0.022) against 0.018 (0.015 to 0.021). | 2024, 2025: "Every model" |
| Is it better than prioritising every collision, or none? | Mostly. In 2024, LightGBM has the highest net benefit of the four strategies at every threshold shown from 10%, by very little at 10% itself: 0.2091 against 0.2087. At 5% it has not: 0.2503 against 0.2504. In 2025, prioritising every collision is best at 10%: 0.2271 against 0.2262. The curve has no interval, and it ignores that ambulances are limited. | 2024, 2025: "Decision curve" |
| Does the gain come only from telling the two kinds of recording system apart? | No. When each flags 20% of the collisions under injury-based reporting alone, the gain is 0.0708 (0.0661 to 0.0759) in 2024 and 0.0689 (0.0644 to 0.0736) in 2025. This does not show that the gain is all about severity: forces with the same kind of system may still record differently, and the model knows the force. | 2024, 2025: "Key secondary analysis: collisions under injury-based reporting only" |
| Does it treat both kinds of recording system alike? | No. In 2024, forces with an injury-based system get an alert for 0.212 (0.210 to 0.213) of their collisions, the others for 0.160 (0.155 to 0.165). Recorded KSI rates are 30.1% and 24.4%. Part of the gap can come from how forces record severity, not from how severe their collisions are. So areas whose force has no injury-based system may get fewer alerts for collisions that are just as severe. | 2024: "Subgroups of LightGBM" |
| Does it rank equally well for every road user? | No. In 2024, ROC-AUC is 0.617 (0.608 to 0.627) with a pedestrian and 0.624 (0.612 to 0.636) with a cyclist, against 0.666 (0.657 to 0.676) with a motorcycle and 0.646 (0.641 to 0.653) with none of them. Collisions with a cyclist are KSI in 30.9% of cases, more than the year's average, but get an alert in 0.185 (0.177 to 0.192). | 2024: "Subgroups of LightGBM" |
| Does it rank equally well by area and light? | Nearly. In 2024, ROC-AUC is 0.666 (0.660 to 0.671) in urban and 0.682 (0.675 to 0.689) in rural areas, 0.677 (0.672 to 0.681) in daylight and 0.665 (0.657 to 0.672) in darkness. | 2024: "Subgroups of LightGBM" |
| Are alerts spread evenly? | No. In 2024, 0.570 (0.555 to 0.584) of Scotland's collisions get one and 0.178 (0.176 to 0.179) of England's, but only 0.059 (0.057 to 0.061) of those without a pedestrian, cyclist or motorcycle. Their KSI rates differ too: 44.5%, 27.7% and 22.2%. | 2024: "Subgroups of LightGBM" |
| Where is the calibration worst? | In 2024, in Wales: ECE is 0.049 (0.038 to 0.067), and the risks are too low, with an intercept of 0.208 (0.123 to 0.290). ECE runs high in small groups, and Wales has 2,903 collisions, but the intercept points the same way. In 2025, for recording systems that no training year holds: ECE is 0.060 (0.053 to 0.069), the intercept 0.321 (0.274 to 0.366) and the slope 0.664 (0.606 to 0.719). These systems grew from 3,166 collisions in 2024 to 9,993 in 2025. | 2024, 2025: "Subgroups of LightGBM" |
| Does the random seed matter? | Hardly: over the five seeds, recall at 20% is 0.343 ± 0.0007 in 2024 and 0.336 ± 0.0005 in 2025. | 2024, 2025: "Every model" |
| What would more information on the call bring? | With the borderline features, recall at 20% rises by 0.0309 (0.0268 to 0.0350) in 2024. They are not reliably known at the first call, so this is a comparison only. | 2024: "Sensitivity models" |
| S3: does the model need to know the recording regime? | Hardly. Without it, recall at 20% changes by 0.0000 (-0.0020 to 0.0016) in 2024, and PR-AUC by -0.0021 (-0.0028 to -0.0013). The police force stays among the features, so S3 does not remove recording practice. | 2024: "Sensitivity models" |
| S4a: do flag-derived switch months change it? | PR-AUC changes by 0.0002 (-0.0001 to 0.0005) in 2024. | 2024: "Sensitivity models" |
| S4b: do the uncertain dates of the five forces that switch in 2024 matter? | Little for the ranking: moving them changes recall at 20% by at most 0.0003 over the year, and by at most 0.0040 among these forces' 5,291 collisions. Every interval of these changes contains 0. More at the 20% threshold fixed in advance: these forces' recall goes from 0.305 down to 0.289 (-0.0166) at the latest dates. | 2024: "S4b: other adoption dates for the forces that switch in 2024" |

S4a's months are flag-derived switch months, never verified adoption dates. A roll-out can be gradual and
records can be entered late; the majority threshold behind the months is a convention; they are exact to a
month at best; only four forces are corrected; and all four months precede 2024, so S4a shows only what
training with them changes (protocol §3).

### How to read the results

- **The gain is clear but modest.** At this budget the model finds about a third of the KSI collisions, so it
  misses about two thirds. About half of its alerts are for collisions recorded as slight.
- **When each model flags the same 20%, a simpler one gives most of the gain.** In 2024 the rule finds 0.266,
  the logistic regression 0.323 and LightGBM 0.343. At the thresholds fixed on 2023 this does not hold in
  2024: the regression then raises fewer alerts and finds 0.290, against 0.273 for the rule and 0.339 for
  LightGBM.
- **The gain over the rule is smaller in each later year.** 2023 flatters the model, DfT changed its form in
  2024, and recording systems and KSI rates moved. Each may contribute, and so may chance: the change from
  year to year has no interval.
- **Recorded KSI is not injury severity alone.** It also reflects how each police force records severity
  (protocol §3). A better score is not automatically a better identification of severe injuries.
- **New recording systems are the clearest warning.** Risks are too low for them in 2025, and more forces are
  moving to such systems. The effect of their uncertain adoption dates in 2025 is not measured. A live service
  would need monitoring and probably recalibration.
- **It was not tested on real calls.** The inputs come from police records completed after the collision. The
  model was not compared with how ambulance services prioritise today, and nothing here shows that using it
  would help patients.
- **The intervals are probably too narrow.** They ignore clustering by police force and over time.

## 4. How the evaluation went

| When (UTC) | What happened |
|---|---|
| 2026-12-29, 15:02 | `test-2024-run-1` starts, after your "Go at STOP 1". It downloads 2024. |
| 2026-12-29, 16:51 | It stops at a data contract. No model has seen 2024, so the evaluation is not used up. |
| 2026-12-30, 00:11 | `test-2024-run-2` starts, after ADR-0031 (#183) and your "Go for run 2" (#184). It uses the stored copy. |
| 2026-12-30, 00:12 | Scoring begins. The evaluation is used up from here. |
| 2026-12-30, 02:14 | The metrics are recorded. The results are merged the same day (#185). |

**The deviation.** Protocol §10 asks 2024 to pass the same data contracts as the training years. In 26 vehicle
rows of the 2024 data, the vehicle's age is given as 2023, which is impossible. The rows belong to collisions
of 2024. ADR-0031 accepts exactly that value, in that column, for 2024 only. So one contract was changed after
2024 had been fetched, and one private file of 2024 values was opened to find the cause, with your permission.
No model, label or exclusion rule reads the column.

**What was checked.** In the run: every other contract, DfT's totals for the year, the hashes of the 16
approved files, and the metrics, which were computed twice with the same result. By the command's own output,
separate code agreed on the estimates, the sizes and the interval of the primary comparison. After it: the
published metrics file has the hash in the run's log, and a test makes the tables from it again.

**What was not.** The other intervals have no second implementation. The separate code starts from the same
loaded files, so a mistake in loading would not show. CI cannot repeat the evaluation. With the results in
place it reran 34 of the pipeline's 43 stages and reproduced their outputs ([run
52719601287](https://github.com/ibrahimayadi/goldenhour/actions/runs/52719601287)). The three downloads, the
two hyperparameter searches and four reports were not rerun.

### Was everything planned done?

These are the main criteria of protocol §10 and issue #21, not all of them.

| Asked | Done |
|---|---|
| Before STOP 1, the command is tried on synthetic data only, and nothing of 2024 is downloaded or read | **Not as written.** With your approval, the command was also rehearsed twice on the real 2023 (ADR-0028). And by your ruling of 28 December, 2024 had been accessed in passing: its rows were streamed and dropped, and its national totals were stored until 8 December and downloaded by CI until the 28th. No model saw any of it ([STATUS](../STATUS.md), "Test-set evaluation log"). |
| Same DfT release as the training data, checked first | Yes: the files' hashes are the same |
| Same data contracts, passed before scoring | **Not exactly.** One was changed for 2024, as said above. Every other one passed unchanged. |
| 2024 evaluated once, with 2025 in the same run | Yes: the log shows one scoring |
| Three baselines, five seeds, the borderline model and S3 on both years; S4a and S4b on 2024 only | Yes |
| S2, the model without 2020, the tuning models and the fatal-only model never scored | Yes: the run loads five model files, and none of these is among them |
| Nothing recalibrated or refitted on the test year | Yes |
| Logged with the commit, the hashes, the date and the metrics | Yes: [STATUS](../STATUS.md), "Test-set evaluation log", and [`metrics.json`](../../reports/test_run/metrics.json) |
| The README says whether and by how much the model beats the rule | Yes, with the limits |

The boxes of issue #21 are still unticked. They are yours to tick, or I can do it if you say so. The first one
cannot be ticked as written.

## 5. Security, reassessed on 2026-12-30

Issue #68 and SECURITY.md ask for this at every milestone STOP. `pip-audit` passed on `main` the same day, and
nothing has changed since STOP 1.

| Advisory | State | Position |
|---|---|---|
| `diskcache`, CVE-2025-69872 (alert #1) | Still no fixed version in the advisory. The real fix is in `dvc-data` 3.18.5, which DVC 3.68.0 requires. | Update DVC now that the test is over, as you decided. That should also close the alert |
| DVC, GHSA-q99v-x3gx-qh5f | Fixed in DVC 3.68.0. Still not in GitHub's advisory database, nor in PyPI's data for the locked version. | The same update. No DVC remote before it |
| `orjson`, replaced by `meteorjson` (ADR-0017) | Both 3.13.0 releases are still the latest. The DVC update lets the project drop the import hook. | With the same update. `meteorjson` stays, as a part of DVC, so the decision due by 2027-05-01 remains |
| LightGBM, CVE-2026-92786 (alert #2) | No fixed release. The proposed fix is still open. | Unchanged. Reassess before the M4 API loads a model |
| Pillow, CVE-2026-137940 (alert #3) | No fixed release. `ImageMath` is still named by Pillow's own module only, among 13,652 installed Python files, and by none of the project's. | Unchanged, as you decided |

## 6. What stays true afterwards

- **Nothing about a model may change because of these results** (protocol §10). The borderline model scores
  higher and S3 is simpler, but neither replaces the primary model now.
- **Any further analysis of 2024 is post hoc,** and must be labelled so.
- **Neither 2024 nor 2025 is unseen any more.** A future model, for example one retrained in M6, needs a year
  after 2025 as its test.
- **`data/test_run` stays private.** It holds the only saved predictions.

## 7. What happens after a "go"

Each change is a separate pull request, and none is merged without your approval.

1. This report is published with your words and the date. STATUS and SECURITY.md are updated. Issue #21 can
   then be closed.
2. The registry, by your choice in decision 2.
3. The DVC update, which you decided on 2026-12-29, in a pull request of its own and not by merging
   Dependabot's #174, which also updates other tools. `uv.lock` is an input of most stages, so they are rerun
   and every output must be byte for byte identical. If one differs, I stop and report. Issue #68 is closed if
   the alert closes; otherwise it moves to M4.
4. The downloads, by your choice in decision 3.
5. The M3 milestone is closed. I then propose a plan for M4, the API.

**Not included:** the release. Its preparation stays paused. Before a first release you still have to decide
whether single collisions' scores for 2023 are published, and the release build needs more than its 60 minutes
(STATUS, "With the owner").
