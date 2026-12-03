# Data card: GoldenHour's STATS19 extract

_Draft, M1 (2026-12-03). Release: DfT final data, 2025 edition (`data/manifest.json`)._ The structure follows the questions of *Datasheets for Datasets*
(Gebru et al., 2021). The numbers quoted here are copied from files the pipeline generates.
Those files are the source of truth:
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
  * 2019–2023: development years, used for training and validation;
  * 2025: an out-of-time drift check;
  * **2024 is the sealed test year and is not part of this extract until the final M3
    evaluation** (ADR-0005).
* **Counts.** See `contracts.json` → `years.<year>.rows` and `population`.

  | Year | Collisions | Vehicles | Casualties | Self-completion reports | Population |
  |---|---|---|---|---|---|
  | 2019 | 117,536 | 216,381 | 153,158 | 9,942 | 107,594 |
  | 2020 | 91,199 | 167,375 | 115,584 | 9,118 | 82,081 |
  | 2021 | 101,087 | 186,443 | 128,209 | 14,364 | 86,723 |
  | 2022 | 106,004 | 193,545 | 135,480 | 17,944 | 88,060 |
  | 2023 | 104,258 | 189,815 | 132,977 | 21,233 | 83,025 |
  | 2025 | 101,525 | 183,948 | 127,883 | 23,013 | 78,512 |

  Collisions, fatal collisions and KSI collisions equal DfT's published table RAS0101 exactly for
  every year, and the severity-adjusted KSI totals match it to two decimals.
* **Label.** `collision_severity` as recorded by police (fatal, serious, slight). DfT's
  severity-adjustment probabilities are also kept (ADR-0006).
  * In the population, recorded KSI rose from 22.4% of collisions (2019) to 27.8% (2023). The
    DfT-adjusted rate rose from 24.6% to 29.1% (`eda.json`).
  * Fatal collisions are 1.5–1.8% of the population.
* **Is it a sample?** It is the census of *police-reported* injury collisions. It is not a
  census of all injury collisions: many slight, and some serious, injuries are never reported to
  the police (DfT documents this undercount).
* **Missing data.** STATS19 codes missing values as −1. Coordinates can be empty. The 2024 STATS19
  specification added fields that earlier years carry only through DfT's conversion. That
  conversion covers 2019–2023 well: 0–3% missing per year in the new-format columns
  (`eda.json` → `new_format_missing_share`).
* **Population used for modelling (ADR-0008).** Self-completion reports, which members of the
  public file later on a form, are excluded. They are not emergency calls, and their codes would
  leak police attendance.
  * Self-completion reports grew from 8.5% of collisions (2019) to 22.7% (2025), with a KSI rate
    of 6–9% (2019–2023).
  * A few population records still carry codes the guide labels as self-reported. They are
    counted per year in `contracts.json` and masked in M2.
* **Sensitive information.** The open data holds no names or addresses. It includes the age and
  sex of drivers and casualties and small-area home-location codes (LSOA, deprivation decile).
  GoldenHour excludes all of these from its features (ADR-0007).

## Collection process

* Police officers complete STATS19 reports, during or after attending, or the public completes
  self-completion forms. Reports pass through Local Processing Authorities to DfT, which validates
  them and publishes final annual data each July.
* **Reporting systems.** Forces moved at different times from officer-judged severity to
  injury-based systems (CRaSH, COPA). That raises the recorded share of serious injuries for the
  same injuries, so DfT publishes a severity adjustment.
  * In 2019–2023, 26 forces were injury-based in every year, 22 in none, and 4 switched.
  * Severity-based force-years hold 47.8% of the population, including the Metropolitan Police
    and every Welsh force.
  * In 2023, recorded KSI was 30.8% in injury-based force-years against 23.7% in severity-based
    ones (adjusted: 26.9%).
  * The Met's injury-based flag is 0, yet DfT applies no adjustment to its records.
  * Scotland is recorded under eight legacy force codes in 2019 and as Police Scotland from 2020.
* DfT revises the severity adjustments for the whole back series at each release, and corrects
  other fields occasionally (ADR-0005).

## Preprocessing, cleaning and labelling

* **Download** (`goldenhour.data.download`). DfT's complete files are streamed. Only unsealed
  years are kept, and every upstream byte and every kept shard is hashed into
  `data/manifest.json`.
* **Contracts** (`goldenhour.data.contracts`, pandera). The checks cover:
  * the exact header;
  * codes from DfT's data guide;
  * value ranges, unique keys, dates and years;
  * referential integrity.

  Two kinds of value are accepted after review: codes the guide omits (`casualty_type` 33) and
  newer ONS area codes (`ml/configs/contracts.yaml`). Counts are reconciled with DfT's
  published table RAS0101.
* **Codebook** (`goldenhour.data.codebook`). Every code is decoded from DfT's data guide. Its
  known defects are listed and handled explicitly (ADR-0009).
* **Join** (`goldenhour.data.build`). One row per collision, with vehicle and casualty
  aggregates, labels and the population flag.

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
  * Reporting regimes are confounded with region (London and Wales are severity-based), and
    the base rate drifts upward over time.

## Distribution

* **Licence.** STATS19 is published by DfT under the Open Government Licence v3.0. It "contains
  public sector information licensed under the Open Government Licence v3.0" (see
  `DATA_LICENSE.md`).
* Raw data is never committed. It is downloaded by the pipeline and pinned by hash. Processed
  tables are published as GitHub Release assets at milestone releases.

## Maintenance

* The owner maintains the extract. DfT publishes final data each July and provisional half-year
  data each November.
* A new release changes the upstream hashes. The download then stops until the change is
  reviewed and accepted (`--allow-new-release`).

## Reference

Gebru T, Morgenstern J, Vecchione B, Vaughan JW, Wallach H, Daumé III H, Crawford K. Datasheets for
datasets. *Communications of the ACM* 2021;64(12):86–92. doi:10.1145/3458723
