---
status: accepted
date: 2026-12-24
decision-makers: project owner (the plan for #19 and its six choices, approved as recommended on 2026-12-24); Claude Code (proposed in #19; the details under "Set in #19" below)
---

# The fatal-only secondary model, on 2023

## Context and Problem Statement

The specification (§4) asks for a secondary model whose target is fatal collisions only. Protocol §3
says it is "evaluated in the same way, with the same budgets and subgroup minimums, and with the
same caveats about its rarity". Issue #19 implements it on the validation year (2023), and asks for an
honest statement if the model is not useful.

Fatal collisions are rare: 6,109 of the population's 363,917 collisions in 2019–2022 (1.7%), and
1,513 of 82,468 in 2023 (1.8%). KSI collisions are about 15 times more common.

The question is whether a model trained on fatal collisions finds more of them than the primary
model, which is trained on KSI. The protocol fixes the population, the features, the years, the
metrics, the alert budgets and the seeds. It leaves open:

* which hyperparameters the model uses;
* what it is compared with, beside the baselines;
* what "useful" means;
* whether the single test run scores it;
* what to do with the decision curve, whose range §6 fixes from the KSI rate;
* how the longer pipeline fits CI's time limit.

## Decision Drivers

* A fair answer, whichever way it goes, by a rule set before any fatal-only result on 2023.
* No influence on the primary model, and 2024 sealed (protocol §3, §4 and §10).
* The leakage gate covers every fit and every prediction (ADR-0007).
* No rerun of finished stages without a reason.

## Considered Options

1. **Hyperparameters:** (a) **the model's own search, with the primary's method**; (b) the primary's
   configuration, as in #17 and #61.
2. **Comparison:** (a) **the baselines and the primary KSI model, each ranked on fatal collisions**;
   (b) the baselines only.
3. **"Useful":** (a) **a rule on the comparison with the KSI model, set here**; (b) a judgement made
   after the results.
4. **The test run:** (a) **not scored on 2024 or 2025, and not kept**; (b) added to §10's list by a new
   protocol version.
5. **The decision curve:** (a) **risks from 0.3% to 3.5%**; (b) §6's 5% to 50%; (c) none.
6. **CI's limit:** (a) **90 to 120 minutes**; (b) fewer subgroup intervals.

## Decision Outcome

Chosen: (a) for each, approved by the owner on 2026-12-24.

1. **Its own search.** The primary's hyperparameters were chosen for a class about 15 times more
   common. With them, a poor result could come from the settings and not from the question. The
   search is the primary's (ADR-0018): 100 trials, the same search space, seed and early stopping,
   fitted on 2019–2021 and scored by PR-AUC on 2022. Only the label changes.
2. **The KSI model is a comparator.** The protocol does not list this comparison, but without it the
   question has no answer: a dispatcher would already have the KSI model.
3. **The rule.** On 2023, at the primary budget (20%, matched), take the fatal-only model's recall of
   fatal collisions minus the KSI model's, with its paired bootstrap 95% interval.
   * Entirely above 0: the fatal-only model "finds more fatal collisions on 2023 than the KSI model".
     The KSI collisions it loses at the same budget are given in the same sentence.
   * Otherwise: it is "not shown to be useful". If the interval is entirely below 0, the text also
     says that it finds fewer.

   The rule fixes the wording. It is not a significance claim (protocol §7), and neither outcome
   changes the primary model.
4. **Not scored on 2024 or 2025.** §10's list of what the test run scores does not include it. The
   model is not saved or registered, and every write-up says that it is untested on 2024. The owner
   can change this until STOP 1, with a new version of the protocol.
5. **The decision curve covers risks from 0.3% to 3.5%, in steps of 0.1%.** This is a **deviation**
   from §6, for this target only, and is reported as one. §6 fixes 5% to 50%, from a fifth to twice
   the KSI rate (about 25%), and would start at nearly three times the fatal rate. The same rule
   applied to the fatal rate (1.7% in 2019–2023, `eda.json`) gives 0.34% to 3.4%, rounded outwards
   here. The values go in a new file, `ml/configs/fatal.yaml`: `params.py` is an input of both
   searches, so a new parameter there would rerun them.
6. **`ml-pipeline.yml`'s limit goes from 90 to 120 minutes** in the pull request that adds the
   evaluation. The evaluation should add 23 to 26 minutes, most of it for the subgroups: that is what
   the KSI model's same four stages took in the last three runs. Those runs took 52, 53 and 66
   minutes in all, so a slow machine could pass 90.

**#19 comes in two pull requests:** the search, with this ADR; then the evaluation on 2023. As in #17,
#18 and #61, each analysis runs on the real data once, after its tests pass on synthetic data and the
reviewer subagent has read the code. The search is then repeated once, and must give the same file
byte for byte, because CI does not rerun a search (the owner's option C, 2026-12-15, ADR-0015).

### Set in #19

Claude Code set these details on 2026-12-24, before the search and before any fatal-only model
existed. These results on 2023 were already known:

* **the KSI model's half of the comparison:** at the 20% budget it misses 48.8% of 2023's fatal
  collisions (46.4 to 51.3; `lightgbm_missed_ksi.json`), so it finds 51.2%;
* the fatal rate by year, police force, reporting regime, speed limit, light, area, road type, road
  surface and weather (`eda.json`). It is higher at high speed limits and in unlit darkness, two of
  the rule heuristic's three criteria;
* 2025's national number of fatal collisions, which the data contracts publish (protocol §2). It
  informs nothing here;
* every published result of the KSI model and of the baselines against KSI.

Not known: any result of the baselines against the fatal label, and any fatal-only model.

**The label.** 1 for a collision recorded as fatal, 0 for every other one, serious ones included. The
fitting code reads its label from one column. The rows are given `fatal` in that column, and no other
label, so the primary's own functions fit both targets through the same gate. No model call is added,
and no existing module changes.

**The models**, all fitted on 2019–2022 and evaluated on 2023:

* **the fatal-only LightGBM:** the search's best trial, refitted with and without class weighting.
  Weighting is kept only if it gives a higher 2023 PR-AUC, the primary's rule (§5, ADR-0019). It is the
  only treatment of rarity tried: no resampling and no synthetic collision. The weight is the ratio of
  negatives to positives in the training years, about 59. The model is then fitted with the five
  seeds; the first seed's has the intervals, and the mean and standard deviation across seeds are
  shown beside it (§7);
* **the baselines of §5:** the prior rate and the logistic regression, both fitted on the fatal label,
  and the rule heuristic, which has no label to learn from;
* **the KSI model:** the frozen primary model's saved scores for 2023, first seed. It is neither
  refitted nor recalibrated. Its probabilities are of KSI, so only its ranking is compared.

**The search is not revised.** Neither its space nor its number of trials changes after the run,
whatever the best trial or the result on 2023. The primary's search ended with its best trials at the
edges of the space, and it was not widened either (ADR-0018).

**The metrics** are §6's, on the fatal label: PR-AUC, ROC-AUC, recall and precision at 10, 20 and 30%,
Brier score, log loss, calibration intercept, slope, curve and ECE.
* Calibrators are chosen and cross-fitted on 2023 as for every model (ADR-0013, ADR-0014).
* Every number of the fatal-only model (first seed) and of the baselines has a bootstrap interval, as
  the primary's have. The KSI model has them for its ranking metrics. The two curves and the spread
  across seeds have none, as for the primary.
* §6's fixed-threshold form is not reported. It applies 2023's cut-off to other years, and this model
  is scored on no other year.
* The decision curve shows what §6 lists: the model, the rule heuristic, treat-all and treat-none.

**The paired differences:** the fatal-only model minus the rule heuristic, minus the logistic
regression, and minus the KSI model, in PR-AUC, ROC-AUC and fatal recall at each budget. For the
fatal-only model against the KSI model, KSI recall at each budget is given too.

**The wording of the conclusion.** The rule in decision 3 decides between its two sentences. Whichever
it is, the same paragraph gives:
* the KSI recall lost or gained at the 20% budget against the KSI model, with its interval;
* the differences in fatal recall at the 20% budget from the rule heuristic and from the logistic
  regression, with their intervals. Where an interval is not entirely above 0, the text says that the
  model is not shown to find more fatal collisions than that baseline.

**The subgroups** are §8's groups with §8's metrics for the fatal-only model. A group is reported with
at least 500 collisions and 50 **fatal** collisions.

**The caveats about rarity**, stated with every result:

* precision is low by construction: at a 20% budget at most 9.2% of the alerts can be fatal
  collisions on 2023, against 100% for KSI;
* Brier score, log loss and ECE are small for any model of a rare event, so the first two are read
  against the prior rate's (ECE is undefined for a constant model, ADR-0013);
* a tenth of 2023 holds about 151 fatal collisions on average, and the lowest-risk tenths far fewer,
  so the calibration curve is noisy;
* a search scored on 2022's 1,594 fatal collisions can pick settings that suit them by chance.

**Other limits:**

* **Selection on 2023.** The fatal-only model's weighting is chosen on the year it is evaluated on,
  as the KSI model's was. Its results are slightly optimistic, and there is no test-year result to
  correct them.
* **The weighting comparison leans towards no weighting**, because the search tunes without it
  (ADR-0019). With a weight of about 59, against the KSI model's smaller one, this may matter more
  here.
* **The label.** DfT does not adjust fatal collisions, so the difference between the two kinds of
  recording system is not expected to affect this label as it affects KSI (ADR-0006). The recorded
  fatal rate is still lower in injury-based periods in every year (1.34% against 1.89% in 2019, 1.75%
  against 2.04% in 2023; `eda.json`). The two groups hold different forces, and this
  analysis does not separate the causes. DfT counts a
  casualty as killed if the injuries caused death less than 30 days after the collision, confirmed
  suicides excluded, so the label is often settled only after the call. The KSI recalls beside it keep
  protocol §3's caveat.
* **Not a proposal.** A dispatcher would need both risks weighed against each other. This analysis does
  not do that.

### Consequences

* Good, because a negative answer would be about the question and not about borrowed settings.
* Good, because the wording of the conclusion is fixed before the result.
* Good, because no finished stage reruns and the leakage gate's exemptions stay as they are.
* Bad, because the search took 28 and 30 minutes on the development machine, and CI does not repeat
  it. CI checks that its inputs reproduce exactly. Any change of `uv.lock` reruns this search, as it
  does the primary's: adding H3 for part 2 of issue #20 did, and every output kept its bytes. (Until
  2026-12-28 this named the Pillow upgrade of issue #154, which the owner took out of M3.)
* Bad, because the fatal-only model has no result on 2024.
* Bad, because the pipeline's CI run gets longer. Release builds run the same pipeline with a limit of
  60 minutes, which the owner still has to decide on before the first release.

### Result on 2023

By the rule of decision 3, the model counts as useful on 2023. The generated report has every
number: `reports/tables/lightgbm_fatal.md`. At the 20% budget, with 95% intervals:

* it finds 0.613 (0.587 to 0.637) of the fatal collisions, against 0.512 (0.487 to 0.536) for the
  KSI model: a difference of 0.1005 (0.0732 to 0.1278);
* its KSI recall is 0.0531 lower (0.0486 to 0.0580), or about 1,219 fewer of the year's 22,964 KSI
  collisions;
* it finds more fatal collisions than the logistic regression, by 0.0284 (0.0089 to 0.0460), and
  than the rule heuristic, by 0.2157 (0.1912 to 0.2383). At the 10% budget, it is not shown to find
  more than the logistic regression: 0.0172 (-0.0014 to 0.0366).

The logistic regression on the fatal label finds 0.584, also above the KSI model's 0.512. That
suggests that most of the gain comes from the label rather than from LightGBM. No interval was
planned for that pair, so it stays a suggestion.

The first seed was fixed in advance. It has the highest fatal recall at 20% of the five, which
range from 0.605 to 0.613 with a mean of 0.609. The difference above uses the first seed, so it may be
slightly flattering. Class weighting was not kept (PR-AUC 0.0906 with it, 0.0998 without).

This is not a significance claim. The model is untested on 2024 and stays so by decision 4. The
primary model does not change.

### Confirmation

* `ml/tests/test_fatal_tuning.py`, on synthetic data:
  * the rows carry the fatal label, and no other;
  * the search finds the same trials as the primary's own stage run on a table whose KSI label is the
    fatal one, and other trials on the real KSI label;
  * the stage reads only the inner split's years;
  * two runs write the same bytes;
  * no stage and no module but the evaluation reads the search's record.
* `ml/tests/test_fatal_model.py`, on synthetic data, for the evaluation:
  * the refit, every seed, the baselines, their comparisons and the subgroups equal, number for
    number, the primary's own pipeline run on a table whose KSI label is the fatal one;
  * the KSI model ranks fatal collisions with its saved scores, and its KSI recall must be the
    published one, or the stage stops;
  * the differences are paired, and KSI recall uses the true KSI label;
  * the conclusion follows the rule and the wording above, at and on each side of their limits;
  * the stage reads the training and validation years only, and saves no model and no prediction;
  * no other stage or module reads its results, apart from its own report.

## Pros and Cons of the Options

### 1 (b), the primary's configuration

* Good, because it needs no search, and every other variant used it.
* Bad, because #17's and #61's variants keep the target, and this one does not. The leaf size, the
  number of rounds and the regularisation all depend on how many positives there are.

### 2 (b), the baselines only

* Good, because it adds nothing to the protocol's list.
* Bad, because beating a rule does not show that a second model is needed.

### 3 (b), a judgement after the results

* Bad, because the definition could follow the result, even without intent.

### 4 (b), in the test run

* Good, because the secondary target would have an unbiased result.
* Bad, because it adds a model, its frozen files and a protocol version to a run that is kept small on
  purpose. The primary comparison does not depend on it.

### 5 (b) and (c), another range or no curve

* (b) is bad, because the curve would start at nearly three times the fatal rate, and miss the range
  in which a decision about a rare event is made.
* (c) is bad, because §6 asks for the curve, and "in the same way" includes it.

### 6 (b), fewer intervals

* Good, because the pipeline stays shorter.
* Bad, because §8 asks for an interval on each subgroup metric, and small numbers of fatal collisions
  need them most.

## More Information

* `docs/EVALUATION_PROTOCOL.md` §3 to §8 and §10; `docs/PROJECT_SPEC.md` §4.
* ADR-0006 (labels), ADR-0007 (the gate), ADR-0014 (metrics and calibration), ADR-0015 (reproduction),
  ADR-0013 (calibration), ADR-0018 (the search), ADR-0019 (class weighting), ADR-0024 (subgroups and
  missed KSI).
* DfT, *Reported road casualties in Great Britain: notes, definitions, symbols and conventions*, the
  definition of "killed" (GOV.UK, read on 2026-12-24).
* Issue #19; issue #21 (the test run).

## History

* 2026-12-24: written and accepted. After the reviewer subagent's reading, and still before the search's
  first run, these were added: the wording against the baselines, the rule that the search is not
  revised, which numbers have intervals, the name "deviation" for the decision curve's range, and more
  of what was already known. The owner's six choices are unchanged.
* 2026-12-24: the search ran. Its best trial is number 94 (188 rounds, PR-AUC 0.1149 on 2022). The ten
  best sit near edges of the space, with learning rates of 0.020 to 0.042 and `cat_smooth` of 66 to 94.
  As decided above, the space is not widened. Repeated once, the search wrote a byte-identical record.
* 2026-12-24: after the reviewer subagent read the evaluation's code, and before its run, one caveat
  was corrected: ECE cannot be read against the prior rate's, which has none. No rule changed.
* 2026-12-24: the evaluation ran once, and its result was added. No rule and no wording of the report
  changed after it.
* 2026-12-28: the consequence about `uv.lock` no longer names the Pillow upgrade, which the owner took out
  of M3. No decision changed.
