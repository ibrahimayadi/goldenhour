---
status: accepted
date: 2026-12-25
decision-makers: project owner (the plan for #20 and its seven choices, approved as recommended on 2026-12-25; decision 2 changed and the trunk road flag left out, approved the same day, after the review and before any result); Claude Code (proposed in #20; the details under "Set in #20" below)
---

# Where collisions are more severe than expected: the spatial layer

## Context and Problem Statement

RQ4 asks where in Great Britain collisions are systematically more severe than the model expects,
given their conditions. Protocol §9 fixes the frame:

* expected KSI comes from an expected-risk model without the `location` feature group, which keeps
  `reporting_regime` (ADR-0006, ADR-0007);
* observed and expected counts are aggregated to H3 hexagons and to local authorities;
* the excess is shown with empirical-Bayes shrinkage, a minimum count and a funnel plot;
* a map of the reporting regime is shown beside the excess map.

It leaves open:

* which years are mapped;
* how a collision gets an expected risk from a model that was not trained on it;
* the hexagon size and the minimum count;
* what is shrunk, and how;
* what "more severe than expected" means;
* in which order the work is done.

## Decision Drivers

* Every rule is set before any excess, and any severity by authority or by hexagon, is computed.
* An excess must not be hidden by the model having learned the place's own outcomes.
* Small places must not look extreme by chance.
* The recording system must not be mistaken for danger (ADR-0006).
* The method can be explained in a few sentences.
* 2024 stays sealed, and 2025 is not scored (protocol §4 and §10).

## Considered Options

1. **Years mapped:** (a) **2019–2023**; (b) 2023 only.
2. **Expected risk:** (a) **every year cross-fitted by authority**; (b) 2019–2022 cross-fitted by
   authority, and 2023 from a model trained on all of 2019–2022; (c) one model that also scores the
   years it was trained on.
3. **Hexagons:** (a) **H3 resolution 6, about 36 km²**; (b) resolution 5, about 253 km².
4. **Minimum count:** (a) **30 collisions**; (b) 50.
5. **What is shrunk:** (a) **the difference in KSI rate, observed minus expected**; (b) the ratio of
   observed to expected.
6. **"More severe than expected":** (a) **the shrunk 95% interval is entirely above 0**; (b) a judgement
   made on the map.
7. **Order:** (a) **authorities first, then hexagons together with the Pillow upgrade (#154)**; (b)
   everything at once.

## Decision Outcome

Chosen: (a) for each, approved by the owner on 2026-12-25. For decision 2 the plan first had (b). The
reviewer subagent showed its weakness before any result existed, and the owner approved (a) instead.

1. **2019–2023.** A typical authority has about 1,560 collisions in the five years and about 280 in
   2023 alone. These are the training and validation years. The code takes them from the splits in
   `params.yaml`, which a test pins, and the layer's own configuration has no years.
2. **Cross-fitted by authority.** A model that has seen a place's outcomes expects some of its excess,
   even without the place's name, because its roads and conditions identify it in part.
   * The authorities are divided into five folds. Each fold's collisions, of all five years, are
     scored by a model trained on the other folds' collisions of 2019–2022. No authority is scored by
     a model that saw it.
   * With option (b), 2023's model would have seen each authority's outcomes of 2019–2022. That could
     hide part of the excess of 18% of the collisions, and the years would not be comparable.
   * **Totals are matched year by year,** so that the excess is relative to that year's national
     level. Recorded KSI rose from 22.4% to 27.8% between 2019 and 2023 (protocol §4). Without
     matching, that rise would look like an excess wherever 2023 weighs more.

   Every fit uses 2019–2022 only, as protocol §4 requires. 2023's outcomes enter only by that year's
   matching constant, and by the earlier choice of no class weighting (below).
3. **Resolution 6**, for the second pull request. Hexagons with at least 30 collisions should hold about
   92% of the collisions, against about 99% at resolution 5, whose hexagons are seven times larger.
   Both shares are estimated from squares of the same area, by counting collisions only.
4. **30 collisions,** for hexagons and authorities alike. A smaller place is listed as "too small",
   without a rate.
5. **The difference in KSI rate.** KSI is common (about 25%), so a difference in percentage points is
   stable and easy to read. A ratio suits rare outcomes better.
6. **The rule and its wording.** A place is "more severe than expected" if its shrunk 95% interval is
   entirely above 0. In full: "its recorded collisions of 2019 to 2023 were more severe than expected
   given their conditions". Any other place is "not shown to be more severe than expected".
   **No place is ranked:** tables are ordered by area code. A place whose interval is entirely below 0
   is marked too, without a conclusion: it can have less severe collisions or record them as less
   severe.
7. **Two pull requests.** The first covers the local authorities and needs no new library. The second
   adds the hexagons and the regime map. It needs the H3 library, which changes `uv.lock`, an input of
   30 of the pipeline's 37 stages, both searches included. #154 forces nearly the same rerun, so the
   two changes are made together.
   *Amended on 2026-12-28:* the second pull request no longer includes the Pillow upgrade, and does not
   wait for it. The owner keeps Pillow 13.0.0 until a technical requirement exists (SECURITY.md,
   CVE-2026-137940). The two were paired only to share one rerun: H3 4.5.1 does not depend on Pillow.
   H3 still changed `uv.lock`, by then an input of 33 of the 41 stages, so both searches were rerun once
   for it. If Pillow is upgraded later, they rerun again.

### Set in #20

Claude Code set these details on 2026-12-25, before any severity by authority or by hexagon had been
computed. Already known: collision counts by place; KSI rates by year, by reporting regime, by group
of adoption dates and **by police force and year** (`eda.json`); the KSI model's results by country and
by regime (ADR-0024); and that leaving out the `location` group lowers 2023's PR-AUC by 0.010
(ADR-0023).

**The expected-risk model** is the KSI model's frozen configuration (trial, rounds, weighting and first
seed; ADR-0021) without the `location` group. Nothing is tuned. That configuration was chosen with
the location in the model: its hyperparameters on 2019–2022, and no class weighting on 2023's PR-AUC
(ADR-0019). That is a limit of this analysis, not a use of a sealed year. Every fit and every score
goes through the leakage gate. The models are not saved: they exist only for this layer.

**The trunk road flag is left out too,** with the owner's approval. ADR-0007 required RQ4 to recode
or report it. Its value is missing for all 38,338 collisions of Scotland and Wales in 2019–2023 and
for one of England's, so it gives the country away. The model could then learn what the Scottish and
Welsh authorities have in common, and count it as expected. Recoding "missing" as "not a trunk road"
would state something false about their trunk roads. The model keeps the road's class. The flag is
taken off the allowlist that this model's gate uses, so the gate refuses it.

A one-off check (not committed), on inputs only and without any severity, asked a model to tell Scotland and Wales
from England for authorities it had not seen. On a sample of 150,000 collisions, its ROC-AUC is 1.00
with the flag and 0.67 without it. The rest comes from the reporting regime, kept on purpose, and
from real conditions such as the speed limit and the road's class. So the country is no longer given
away, but it can still be guessed in part.

**The folds.** Authorities are taken from the largest number of collisions in 2019–2023 to the smallest,
with ties in the order of their codes. Each goes to the fold that holds the fewest collisions so far,
the first such fold if several do. No random number is used. The collisions without an authority (90 of
446,385) form one group of their own: they are scored and count in the national totals, but are not
mapped.

**The matching.** For each year, one constant is added to the logit of every expected risk, so that the
year's expected KSI equals its recorded KSI. It is the maximum-likelihood intercept, the same function
as protocol §6's calibration in the large. It moves the national level only: no place, no regime and no
condition gets a constant of its own. It is not a calibrator of any deployed model.

**An authority** is the current highway authority (`local_authority`, ADR-0011): counties, unitary
authorities, metropolitan districts, London boroughs, Scottish council areas and Welsh unitary
authorities. There are 207 in the data, and all but one have at least 30 collisions.

**The statistics.** For a place with *n* collisions, *O* recorded KSI and matched expected risks *p*:

* the observed rate is *O*/*n*, the expected rate is the mean of *p*, and the excess *d* is their
  difference;
* its sampling variance is *s*² = Σ*p*(1 − *p*)/*n*², the variance if the expected risks were right. It
  does not use the observed rate, so a place cannot look more certain because of its own outcomes;
* **the funnel:** *z* = *d*/*s*. Limits at 95% and 99.8%, the usual pair (Spiegelhalter, 2005). The
  horizontal axis is the place's **effective number of collisions**: the number that would give the
  same *s* at the average variance per collision of the places shown. On that axis one curve is
  exact for every place;
* **the shrinkage:** the true excess of the places shown is taken as normal around 0 with variance *τ*²
  (Morris, 1983). The mean 0 is the national level, chosen as what small places are pulled towards. It
  is not estimated: matching makes the average over collisions 0, not the average over places. *τ*² is
  the value at which the mean of *d*²/(*s*² + *τ*²) over those places is 1, and 0 if no positive value
  does it: Paule and Mandel's (1982) rule, with the known mean 0 in place of an estimated one;
* the shrunk excess is *B*·*d* with *B* = *τ*²/(*τ*² + *s*²), and its 95% interval is
  *B*·*d* ± 1.96·√(*B*·*s*²).

**What is published.** `reports/metrics/lightgbm_expected_risk.json` (the folds, the matching and checks
of the expected risks per year), `reports/metrics/excess_by_authority.json`, a table and the funnel
plot. The table gives each authority's share of collisions under injury-based reporting, so that the
regime is visible beside the excess. The observed and expected totals per regime are given too, and
per fold as a check. An excess in one regime can come from the recording or from the places that use
it, and these data cannot tell which: no conclusion is drawn from it, whatever its size.

Each collision's expected risk stays in `data/predictions/`, which is not committed. No release
publishes it either, and `dvc push` leaves it out: whether to publish scores per collision is a
separate decision of the owner's, still open for the KSI model's own predictions too.

**The hexagons,** fixed now because the authorities' results will be known before the second pull
request:

* they use the same expected risk per collision, minimum, statistics, rule and wording, with their own
  *τ*²;
* a collision belongs to the hexagon that contains its coordinates. The 90 without coordinates are not
  mapped;
* a hexagon can cross an authority's border, so part of it may have trained the model that scores the
  rest. This can hide some of its excess, and the write-up says so;
* the map colours the shrunk excess and marks the hexagons that meet the rule;
* the write-up shows the authorities' police-force pattern beside the map (added after the authorities'
  result; it changes no rule);
* the rerun that the new library forces must reproduce the authorities' results byte for byte
  (ADR-0021's rule). If one output differs, work stops for the owner.

**Codes, not names.** The data has no authority names. Adding them needs a lookup from the Office for
National Statistics, which the owner is asked about first.

**One run.** The stages run once on the real data, after their tests pass on synthetic data with a known
excess and the reviewer subagent has read the code. Whatever the result, no rule above changes.

### Result for the local authorities (2026-12-25)

The three stages ran once, at `95e1ebe`, in 2 min 55 s. No rule and no wording changed afterwards.

* **87 of the 206 authorities shown are more severe than expected** by the rule. The other 119 are not
  shown to be: 46 have an interval that contains 0, and 73 one entirely below it. One authority is
  too small (6 collisions).
* **Chance does not explain the spread.** 160 authorities are outside the funnel's 95% limits, where
  chance alone would put about 10, and 129 are outside the 99.8% limits, where it would put less
  than one. The true excess has an estimated standard deviation of 6.6 percentage points.
* The regimes' own excesses are small: +0.09 points with an injury-based system and −0.19 without.
  The regime is one of the model's inputs, so this was to be expected.
* **Scotland stands out.** 30 of the 87 are among its 32 authorities, whose average excess is +12.6
  points. It is −0.3 over England's 152 and +2.4 over Wales's 22.
  * This is mostly one difference between countries, recorded or real, and not 30 local findings.
  * It depends on a choice: without the trunk road flag, a difference shared by a whole country can
    show. On synthetic data, the model hid such a difference when it kept the flag. The flag was left
    out before any excess was computed, but Scotland's higher KSI rate was already known (44.2% in
    2023, against 26.9% in England; ADR-0024).
* The average excess over all authorities is +2.0 points, not 0. Almost all of that is Scotland:
  without it, the average is +0.1. Outside Scotland, the 44 authorities with fewer than 1,000
  collisions average +3.0, so small places are pulled towards a level that does not suit them, a
  limit stated below.

**Seen after the result, and not planned:** the differences largely follow the areas of police forces.
36 forces have two or more of the authorities shown:

* in 9, every authority is more severe than expected; in 7, every one has an interval entirely below 0;
* in 16, some are on one side of 0 and the rest are not shown to differ; in 3, none is shown to differ;
* in only 1 are some above 0 and others below it.

Gwent and South Wales are neighbours: the 5 authorities of the first are all above 0, and the 7 of the
second all below. (An authority is counted in the force that recorded most of its collisions, at least
99.6% of them. These counts were made once, outside the pipeline.)

What the authorities of a force share is how it records severity, and also their region, its roads and
its emergency care. These data cannot tell which of these explains the pattern. **So an authority's
result must not be read as local danger,** and the 87 are not 87 separate findings. This changes no
rule. Comparing the authorities within each force would be a new analysis, with its own rules set
first, and is the owner's decision.

A separate script, with none of the project's code, assigned the folds, refitted the models and
recomputed every statistic from the feature table: 21 checks, all in agreement.

### Set for the hexagons (2026-12-28)

Claude Code proposes these details while building the second part on invented data, before any
severity by hexagon has been computed. They change no rule above. The owner approves them with the
second pull request. The authorities' results were already known, their spread of 6.6 points and
Scotland's average of +12.6 included.

* **The regime map** shows, for each hexagon, the share of its collisions in 2019–2023 under
  injury-based reporting. It is the model's `reporting_regime`, so it follows DfT's adoption dates and
  not the records' own flag. The two disagree for the Metropolitan Police, and four forces' dates are
  off by a month or more (ADR-0006). The project has no authority or force boundaries, and the
  hexagons need none. A share between none and all can mean that a force changed system during these
  years, or that more than one force recorded collisions there.
* **The collisions counted** are the modelling population's (ADR-0008). A hexagon with no other
  collision than those reported later by the public is left white, and the legend says "no collision
  analysed".
* **Both maps are one figure,** so that neither is shown without the other. They draw the same hexagons
  at the same scale, in an equal-area projection. Hexagons below the minimum are pale grey on both.
* **The classes** are fixed and the same on both sides of 0: within 2 percentage points of 0, 2 to 5,
  5 to 10, and more than 10. They are round numbers, not fitted to the authorities' results. The
  share's classes are none, four quarters, and all.
* **The mark** of a hexagon that is more severe than expected is a dot, so that its class stays visible.
  The legend says what no dot means: not shown to be more severe than expected, whatever the colour.
  Hexagons whose interval is entirely below 0 are marked on the funnel plot only.
* **The file** `reports/metrics/excess_by_hexagon.json` is also the website's map layer. It gives the
  counts, the expected KSI and the shrunk excess of each hexagon shown, and only the number of
  collisions of the others. H3's code determines a hexagon's corners, so they are not repeated. The
  stage fails if the file exceeds the spec's 2 MB with gzip. The hexagons' values are rounded
  to 10 decimals, a tenth of what the reproduction check tolerates (ADR-0015), so rounding cannot fail
  a rerun.
* **The police-force pattern** is counted by the pipeline, from the authorities' published results and
  each collision's force. The counts under "Seen after the result" were made outside it, so the real
  run will check them.
* **The H3 library** (4.5.1) is reached through three functions: the hexagon that contains a point, a
  hexagon's corners, and its area. Most tests use an invented grid, whose hexagons can be checked by
  hand. The library's own grid is checked against two examples that H3 publishes.
* **The hexagons' area is measured,** not quoted. H3's average at resolution 6 is 36.1 km² over the
  whole world, but its hexagons are not all of one size. In Great Britain they take about 28 to
  35 km², so the write-up states the smallest and the largest of the hexagons used.

### Result for the hexagons (2026-12-29)

The two stages ran once each, at `dc6d0e1`, in 35 seconds together. No rule and no wording changed
afterwards. The rerun that H3 forced came first: all 79 recorded outputs of the 41 existing stages, the
authorities' results included, kept their bytes.

The maps were redrawn afterwards, from the same numbers. The reviewer subagent had found that one unit in
the last digit of a hexagon's corner, as another machine can give, changed the shade of some letters'
edges in the titles and legends, by at most 4 of 255 levels. The reproduction check allows no difference
(ADR-0015). The corners are now rounded to 9 decimals of a degree, about 0.1 mm. No pixel of the maps
themselves changed, and neither did the funnel plot or the write-up.

* **173 of the 2,271 hexagons shown are more severe than expected** by the rule. The other 2,098 are not
  shown to be: 1,966 have an interval that contains 0, and 132 one entirely below it. The hexagons shown
  hold 91.4% of the collisions mapped, close to the 92% estimated beforehand. The other 3,852 are too
  small.
* **Chance does not explain the spread.** 526 hexagons are outside the funnel's 95% limits, where chance
  alone would put about 114, and 172 are outside the 99.8% limits, where it would put about 5. The true
  excess has an estimated standard deviation of 4.9 percentage points, against 6.6 for the authorities.
  Scotland explains most of the gap: it has 32 of the 206 authorities shown, but only 121 of the 2,271
  hexagons. Without it, the two are 4.6 for the authorities and 4.3 for the hexagons.
* **The police-force pattern is the one counted by hand** after the authorities' result: 9, 7, 16, 3 and 1
  of the 36 forces, with Gwent's 5 authorities all above 0 and South Wales's 7 all below. A test had
  fixed these numbers before the run.
* **The map layer** is 313,858 bytes, about 100 KB with gzip, against the spec's limit of 2 MB.

A separate script, with none of the project's code, put each collision in its hexagon and recomputed
every hexagon's values and every count above. All agree, to within the file's rounding.

**Seen after the result, and not planned** (counted once by that script, outside the pipeline, as are the
figures by country above): 40 of the 173 are in Scotland, which has 121 of the hexagons shown. England has
120 of its 2,020, and Wales 13 of its 130. (A hexagon is counted in the country of most of its collisions.)
So the hexagons repeat what the authorities showed: part of the excess is shared by a whole country or
force, whether recorded or real.
**The 173 are not 173 separate findings, and none is to be read as local danger.** This changes no rule.

### Consequences

* Good, because every rule precedes the first result, and an authority's own outcomes never train the
  model that scores it.
* Good, because the shrinkage and the funnel plot use the same excess and the same variance.
* Bad, because the layer measures **recorded severity once a collision has happened**. It has no traffic
  data, so it says nothing about how likely a collision is.
* Bad, because an excess is not a cause. It can come from the road, from the people and vehicles on it,
  from how far help is, or from how a police force records severity beyond the regime. A place is a
  candidate for review, not a finding against it.
* Bad, because the reporting regime tells apart the forces without an injury-based system. It therefore
  also absorbs any genuine place effect that those forces share (ADR-0011, accepted at the M2 STOP).
* Bad, because an excess shared by many authorities, such as a whole force's, can still be learned
  from the others and counted as expected.
* Bad, because the shrinkage takes the places' true excesses as independent. The result shows that they
  cluster by police force.
* Bad, because small places are pulled towards the national level even if small places as a group
  differ from it. Their excess would then be pulled too far.
* Neutral: "local highway authority" means the area. It includes motorways and trunk roads that the
  authority does not manage.
* Bad, because without the trunk road flag the model adjusts for trunk roads in England (7.5% of its
  collisions) only through the road's class, the speed limit and similar conditions. An English
  authority with many trunk roads can look more severe partly for that reason.
* Bad, because the intervals take the expected risks and *τ*² as known, so they are somewhat too
  narrow. With about 206 places, *τ*² is estimated fairly well; the uncertainty of the expected-risk
  model is not quantified.
* Bad, because about 200 intervals are read at once. Shrinkage reduces chance findings; it does not
  remove them.
* Bad, because 2023 is scored by models of earlier years, and each fold by another model. A fold with
  more severe collisions than the others can be expected slightly too low, or the reverse.
* Bad, because the normal approximation is rough near 30 collisions.
* Neutral: it changes nothing in the KSI model. A test checks that no stage of the model's
  development, validation or analyses reads this layer's outputs.

### Confirmation

`ml/tests/test_expected_risk.py` and `ml/tests/test_excess.py`, on synthetic data:

* no authority is scored by a model that saw it, in any year, and no fit sees 2023;
* no `location` feature and no trunk road flag reaches the model, and the regime does;
* each year's expected KSI equals its recorded KSI;
* no 2024 or 2025 row is read;
* a known excess is recovered. Without any excess, the funnel flags about the share of places that
  chance does, and the rule almost none;
* the statistics agree with a direct calculation, and the rule's wording follows the interval;
* nothing outside this layer depends on its outputs.

`ml/tests/test_hexagons.py`, on invented collisions and an invented grid:

* each collision counts in the hexagon of its coordinates, and those without coordinates in none;
* the statistics are the authorities' functions, and a hexagon below the minimum has no rate;
* a file of another year, risks that do not match the recorded KSI, or inputs of different collisions
  are refused;
* north is up, east is right, and read from the pixels, each hexagon has its place and its class's
  colour on both maps; only the hexagons that meet the rule have a dot;
* the legends give each class its own colour and count;
* the conclusion has the authorities' wording, and the write-up's sentences give the right counts.

`ml/tests/test_hexagon_grid.py`, on H3's own grid:

* the codes are those that H3 publishes for two points;
* over all of Great Britain, a point is inside the hexagon that holds it;
* the maps give a hexagon the area that H3 gives it.

## References

* Morris CN. Parametric empirical Bayes inference: theory and applications. *Journal of the American
  Statistical Association* 1983;78(381):47–55. doi:10.1080/01621459.1983.10477920
* Paule RC, Mandel J. Consensus values and weighting factors. *Journal of Research of the National
  Bureau of Standards* 1982;87(5):377–385. doi:10.6028/jres.087.022
* Spiegelhalter DJ. Funnel plots for comparing institutional performance. *Statistics in Medicine*
  2005;24(8):1185–1202. doi:10.1002/sim.1970

## History

* **2026-12-25 (#20).** First version, before any excess, and any severity by authority or by hexagon,
  was computed.
  Changed the same day, with the owner's approval, after the reviewer subagent's first reading and
  still before any result: decision 2 from (b) to (a), and the trunk road flag left out.
* **2026-12-28.** Decision 7 amended by the owner: the hexagons no longer come with the Pillow upgrade.
* **2026-12-28 (#20).** "Set for the hexagons" added while the second part was built on invented data,
  before any severity by hexagon was computed. H3 4.5.1 was then added to `uv.lock` with Pillow kept
  at 13.0.0, as the owner decided that day. The reviewer subagent read the code again before the run on
  the real data.
* **2026-12-29 (#20).** The hexagon stages ran once, and their result was added. No rule changed. The maps
  were redrawn with rounded corners after the reviewer subagent read the result.
