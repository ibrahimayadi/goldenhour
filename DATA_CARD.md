# Data card: GoldenHour's STATS19 extract

_Draft, M1 (2026-12-03). Release: DfT final data, 2025 edition (`data/manifest.json`)._

The structure follows the questions of *Datasheets for Datasets* (Gebru et al., 2021). The
numbers quoted here are copied from files the pipeline generates. Those files are the source of
truth:
* `reports/data_quality/contracts.json`: row counts, contract results, reconciliation with DfT;
* `reports/metrics/eda.json`: rates in the development years.

## Motivation

* **Purpose.** GoldenHour estimates, at the first emergency call about a road collision in
  Great Britain, the probability that the collision is fatal or serious (KSI). Its aim is to
  support research into ambulance dispatch prioritisation. It is a research prototype, not a
  dispatch system.
* **Who created the underlying data.** The UK Department for Transport (DfT) compiles STATS19 from
  reports by the police forces of Great Britain. GoldenHour does not collect data. It selects,
  validates and joins DfT's published open data.
* **Funding.** None. Personal research project.

## Composition

* **Instances.** Reported road collisions involving personal injury, with their vehicles and
  casualties. Three tables join on `collision_index`.
* **Years held.**
  * 2019–2023: development years. The recommended split (`docs/EVALUATION_PROTOCOL.md`) trains
    on 2019–2022 and validates on 2023;
  * 2025: an out-of-time drift check;
  * **2024 is the test year, and is not part of this extract** (ADR-0005). The first test run
    fetched it separately on 2026-12-29 and stopped before scoring. The second scored that copy once, on
    2026-12-30. Its rows and predictions are not published (ADR-0028). Of DfT's national totals (RAS0101), which check the extract, only
    the rows of this extract's years are stored (#65).
* **Is it self-contained?** No. The pipeline rebuilds it from DfT's published files, pinned by
  hash; the raw data is not redistributed here.
* **Counts.** See `contracts.json` → `years.<year>.rows` and `population`.

  | Year | Collisions | Vehicles | Casualties | Self-completion reports | Other self-reported codes | Population |
  |---|---|---|---|---|---|---|
  | 2019 | 117,536 | 216,381 | 153,158 | 9,942 | 469 | 107,125 |
  | 2020 | 91,199 | 167,375 | 115,584 | 9,118 | 17 | 82,064 |
  | 2021 | 101,087 | 186,443 | 128,209 | 14,364 | 25 | 86,698 |
  | 2022 | 106,004 | 193,545 | 135,480 | 17,944 | 30 | 88,030 |
  | 2023 | 104,258 | 189,815 | 132,977 | 21,233 | 557 | 82,468 |
  | 2025 | 101,525 | 183,948 | 127,883 | 23,013 | 369 | 78,143 |

  Collisions, fatal collisions and KSI collisions equal DfT's published table RAS0101 exactly for
  every year. The severity-adjusted KSI totals agree to floating-point precision (the contract
  allows 0.01).
* **Label.** `collision_severity` as recorded by police (fatal, serious, slight). DfT's
  severity-adjustment probabilities are also kept (ADR-0006).
  * In the population, recorded KSI rose from 22.4% of collisions (2019) to 27.8% (2023). The
    DfT-adjusted rate rose from 24.6% to 29.2% (`eda.json`).
  * Fatal collisions are 1.5–1.8% of the population.
* **Is it a sample?** It is the census of *police-reported* injury collisions. It is not a
  census of all injury collisions: many slight, and some serious, injuries are never reported to
  the police (DfT documents this undercount).
* **Missing data.** STATS19 codes missing values as −1. Coordinates can be empty. The 2024 STATS19
  specification added fields that earlier years carry only through DfT's conversion
  (`eda.json` → `new_format_missing_share`, split by population membership).
  * In the population, the converted columns are at most 0.3% missing per year in 2019–2022 and
    2.6% in 2023.
  * `junction_detail` −1 occurs in only 3 population collisions in 2019–2023 (1 in 2019, 2 in
    2021), against 10–17% of the excluded records (`eda.json` → `new_format_missing_rows`). It
    occurs almost only in excluded records, so its share in 2025 is a drift signal for the
    drift check, not a feature value to trust.
* **Population used for modelling (ADR-0008).** Two exclusions, the same in every split:
  * self-completion reports, which members of the public file later on a form. They are not
    emergency calls. They grew from 8.5% of collisions (2019) to 22.7% (2025), with a KSI rate of
    5.9–9.0% (2019–2023);
  * any other collision carrying a code the data guide labels as self-reported, in any table.
    Such codes would leak police attendance. There are 17–30 a year in 2020–2022, 469 in 2019
    (mostly `vehicle_direction_from/to`), 557 in 2023 (six collision-table columns each carry
    one for 492–493 of them; the PR #52 review found them to be the same collisions) and 369 in
    2025. In 2019–2023 that is 1,098 of the 447,483 collisions that are not self-completion
    reports (0.25%; `population.not_self_completion_reports`), and in 2025, 369 of 78,512
    (0.47%). The owner accepted these counts as final on 2026-12-10, with the rule unchanged.

  The build fails if any self-reported code is left in the population.
* **Sensitive information.** The open data holds no names or addresses. It includes the age and
  sex of drivers and casualties and small-area home-location codes (LSOA, deprivation decile).
  GoldenHour excludes all of these from its features (ADR-0007).

## Collection process

* Police officers complete STATS19 reports, during or after attending, or the public completes
  self-completion forms. Reports pass through Local Processing Authorities to DfT, which validates
  them and publishes final annual data each July.
* **Reporting systems.** Forces moved at different times from officer-judged severity to
  injury-based systems (CRASH, COPA and others). That raises the recorded share of serious
  injuries for the same injuries, so DfT publishes a severity adjustment.
  * Each collision's regime follows DfT's published adoption date for its force (Table 2 of
    DfT's severity-adjustment guide, read by code and pinned: `ml/configs/reporting_systems.yaml`,
    ADR-0010). The whole adoption month counts as injury-based. DfT calls the dates indicative.
  * Over 2019–2023, 22 of the 44 forces were injury-based throughout, 16 severity-based
    throughout, and 6 switched (Sussex and Police Scotland in 2019; Greater Manchester,
    Nottinghamshire and West Yorkshire in 2021; Dyfed-Powys in 2023).
  * The severity-based share of the population fell from 38.0% (2019) to 27.8% (2023).
  * **Switching forces show the effect on the recorded label directly.** Recorded KSI went
    19.2% → 30.8% → 38.4% in Greater Manchester (2020–2022), 21.2% → 26.6% → 28.9% in West
    Yorkshire (2020–2022), and 20.5% → 27.4% in Nottinghamshire (2021–2022). Comparing regimes
    across forces is confounded with region; for what it is worth, in 2023 recorded KSI was
    29.2% under injury-based reporting against 24.3% under severity-based reporting.
  * **Checks of DfT's dates**, both from DfT's own data: the record-level flag
    `collision_injury_based`, and the share of records DfT adjusts.
    * At the year level, outside switch years, the dates agree with both checks, except for the
      Metropolitan Police. It is injury-based by DfT's date (COPA) and DfT never adjusts its
      records, yet its flag is almost always 0.
    * At the month level (`eda.json` → `switch_months`, `switch_month_mismatches`), the date
      is off by at least a month for 4 of the 6 switchers: Sussex (April–May 2019), Police
      Scotland (June 2019), Nottinghamshire (February–December 2021: in effect it switched in
      January 2022) and Dyfed-Powys (May 2023, a month early). In those months the flag and
      DfT's adjustments agree with each other, against the date. 2,886 population collisions
      fall in them.
    * DfT adjusts 66–72% of records in severity-based periods by date. The 0.0–2.3% it adjusts
      in injury-based periods are mostly these mis-dated months.
  * Scotland is recorded under eight legacy force codes in 2019 and as Police Scotland from 2020.
    DfT groups them as Police Scotland, and so does the EDA.
* DfT revises the severity adjustments for the whole back series each time new data is added
  (its severity adjustment guidance), and corrects other fields occasionally (ADR-0005).

## Preprocessing, cleaning and labelling

* **Download** (`goldenhour.data.download`). DfT's complete files are streamed. Only unsealed
  years are kept, and every upstream byte and every kept shard is hashed into
  `data/manifest.json`.
* **Contracts** (`goldenhour.data.contracts`, pandera). The checks cover:
  * the exact header;
  * codes from DfT's data guide;
  * value ranges, unique keys, dates and years;
  * referential integrity.

  Cross-table invariants are enforced too: declared counts equal the joined rows, and the
  collision's severity is its worst casualty's.

  Two kinds of value in this extract are accepted after review, each listed with its reason and counted per
  year: codes the guide omits (`casualty_type` 33, a PPT rider, which must belong to a PPT
  vehicle) and seven newer ONS area codes (`ml/configs/contracts.yaml`). Counts are reconciled
  with DfT's published table RAS0101. A third exception concerns the test year only. In 26
  vehicle rows of the 2024 data, the vehicle's age is given as 2023, which is impossible; the rows belong to
  collisions of 2024. The value is accepted because no model, label or exclusion rule reads that column
  (ADR-0031).
* **Codebook** (`goldenhour.data.codebook`). Every code is decoded from DfT's data guide. Its
  known defects are listed and handled explicitly (ADR-0009).
* **Join** (`goldenhour.data.build`). One row per collision, with vehicle and casualty
  aggregates, the labels and the population flags (`self_completion_report`,
  `self_report_coded`, `in_population`).

## Uses

* **Intended.** Research into call-time severity prediction, and into where collisions are more
  severe than expected.
* **Not intended.** Real-time dispatch, judgements about individual drivers, insurance pricing,
  or targeting enforcement at individuals.
* **Known biases.**
  * Police-reported data undercounts injuries.
  * Reporting systems differ by force and year.
  * There is no traffic-exposure data, so rates are per collision, not per distance travelled.
  * Collisions reported only by self-completion are outside the modelled population.
  * Reporting regimes are confounded with region: in 2019–2022 every Welsh force, and several
    English regions, were severity-based.
  * The base rate drifts upward over time, even for forces whose regime never changed: from
    21.9% (2019) to 27.3% (2023) for the 22 forces injury-based throughout, and from 21.4% to
    24.2% for the 16 severity-based throughout (`eda.json` → `rates_by_adoption_group`).

## Distribution

* **Licence.** STATS19 is published by DfT under the Open Government Licence v3.0. It "contains
  public sector information licensed under the Open Government Licence v3.0" (see
  `DATA_LICENSE.md`).
* Raw data is never committed. The pipeline's `download` stage fetches it if it is missing, and its
  hashes are pinned. DfT's files also hold 2024, whose rows are dropped while they stream (ADR-0005,
  ADR-0030). Two of DfT's published summaries are in git, in `data/reference/`: the national totals of
  the unsealed years, and the police forces' adoption dates.
* From v0.2.0, `release-assets.yml` attaches to each milestone release the processed and feature
  tables, the model, the validation predictions, the metrics, the results table and the data-quality
  reports (ADR-0016); no release has run it yet. They all come from one build of the tag on
  GitHub's runner, which first reproduced the committed outputs (ADR-0015). That build's
  `dvc.lock`, also attached, records their hashes, and `SHA256SUMS` lists every asset.
* **No v0.1.0 (the owner's decision, 2026-12-10).** The owner had decided that the M1
  release, v0.1.0, would ship without assets (2026-12-07). It was never cut. The first release
  is v0.2.0, which covers M0–M2 and gets its assets like every later release (#100). No
  release is planned without its assets (spec §2).

## Maintenance

* The owner maintains the extract. DfT publishes final data each July and provisional half-year
  data each November.
* A new release changes the upstream hashes. The download then stops until the change is
  reviewed and accepted (`--allow-new-release`).

## Reference

Gebru T, Morgenstern J, Vecchione B, Vaughan JW, Wallach H, Daumé III H, Crawford K. Datasheets for
datasets. *Communications of the ACM* 2021;64(12):86–92. doi:10.1145/3458723
