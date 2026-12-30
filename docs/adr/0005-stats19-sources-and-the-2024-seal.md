---
status: accepted
date: 2026-12-02
decision-makers: project owner (Ibrahim Ayadi), Claude Code
---

# Take every year from DfT's complete files and filter while streaming, so 2024 never reaches disk

## Context and Problem Statement

The spec (§2) says to use 2019–2024 final data and 2025 provisional data, with URLs found on the
gov.uk page rather than guessed. The 2024 test year is sealed until the M3 test STOP (CLAUDE.md
rule 2). The owner also asked that it never be accessed in M1.

The live "Road safety open data" page
(<https://www.gov.uk/government/statistical-data-sets/road-safety-open-data>, last updated
26 November 2026) differs from the spec in four ways. Each was checked on 2026-12-02:

1. **2025 is final, not provisional.** It was added on 30 July 2026. Provisional data now exists
   for January–June 2026 (added 26 November 2026).
2. **Per-year files exist only for 2021–2025.** The 2019 and 2020 per-year URLs return HTTP 404,
   under both the current `collision` names and the former `accident` names.
3. **The only official files that contain 2019 and 2020** are the "1979 – latest published
   year" files: collision 1.53 GB, vehicle 1.78 GB and casualty 0.99 GB. **They also contain
   the sealed 2024 rows.**
4. **The data guide is the 2025 edition**, on assets.publishing.service.gov.uk; data.gov.uk still
   links the 2024 edition. Every file, per-year or complete, has the same header, in the 2024
   STATS19 specification. That header includes the `*_historic` columns (2011 coding) and DfT's
   severity-adjustment columns.

DfT also revises its back series. The severity adjustments are recomputed for every year at each
release, and other fields are corrected now and then. For example, `age_of_vehicle` for 2025 was
fixed in November 2026.

How do we obtain 2019–2023 and 2025 from one consistent release without the 2024 rows ever being
stored?

## Decision Drivers

* The 2024 seal: no 2024 row may be stored, counted, analysed or logged before the M3 test STOP.
* Every training, validation and drift year should come from one DfT release, because
  adjustments and corrections differ between releases.
* Keep the protocol in spec §3 (train 2019–2022, inner split 2019–2021 → 2022).
* The provenance of every byte is recorded (SHA-256), and raw data is never committed.

## Considered Options

* **Filter while streaming:** stream the complete files and write only unsealed years to disk.
* **Store the complete files and seal in code:** download them in full and have the only loader
  refuse 2024 unless an explicit unseal flag is set.
* **Drop 2019–2020:** train on 2021–2022 from per-year files only.
* **Archived copies** of the old 2019/2020 per-year files (for example from a web archive).

## Decision Outcome

Chosen option: **filter while streaming**. The owner chose it on 2026-12-02. It keeps the
protocol and takes every year from one release. It writes no 2024 row: the filter fails closed
on any malformed record (see below), so a parsing error cannot carry 2024 rows into a kept file.

How it works (`goldenhour.data.download`, DVC stage `download`):

* The URLs live in `ml/configs/data_sources.yaml`, with the date they were verified.
* The kept years are computed from `params.yaml` as train ∪ validation ∪ drift. A second check,
  beyond the `Splits` validator, refuses to proceed if a test year is in that set.
* Each complete file is streamed once. Every record is parsed as CSV and checked:
  * exactly the header's number of fields;
  * no line break inside a field;
  * a four-digit year.

  Anything else stops the run, without quoting the record. A stray quote could otherwise merge
  later records, possibly from 2024, into a kept one (found in review).
* Rows of kept years, by their `collision_year`, are written to `data/raw/<table>/<year>.csv`.
  All other rows, including 2024, are parsed and discarded; they are never stored, counted or
  logged. A kept year with no rows stops the run.
* `data/manifest.json` (committed) records, for each upstream file: the URL, retrieval time,
  byte count and SHA-256 of **every upstream byte**. It also records each kept shard's year, row
  count and SHA-256. Only the 2024 bytes' contribution to that hash and byte count reflects
  them.
* **Release pinning.** The expected SHA-256 of each upstream file is pinned in
  `data_sources.yaml`, a committed and reviewed file. A file whose hash differs stops the run. To
  accept a revised release:
  1. read DfT's revision notes;
  2. run the module directly with `--allow-new-release`;
  3. pin the new hash in the config;
  4. record the outputs with `dvc commit download`.

  The pin lives in the config, not in the previous manifest, because DVC deletes a stage's
  outputs before running it. The stage's outputs are also `persist: true`.
* **Atomic swap.** The old `data/raw` is renamed aside before the new one moves in, and is
  deleted only afterwards. The manifest is written atomically. Leftovers of a killed run hold
  only unsealed years and are removed at the next start.
* **Offline check.** `--verify-only` re-checks the kept shards offline and reports any file the
  manifest does not list, including any `2024.csv`.

Related decisions:

* **Drift year:** 2025 *final* data replaces the spec's "2025 provisional". The 2026
  January–June provisional data is not used. Adding it as a second drift check would be an owner
  decision.
* **Data guide:** the 2025 edition, downloaded unchanged and hashed (issue #4 decodes from it).

### Consequences

* Good, because no 2024 row is ever stored. A test checks that no `2024.csv` is written and that
  no kept file contains a 2024 row.
* Good, because all years share one release, so the severity adjustments and corrections are
  consistent across the training, validation and drift years.
* Good, because the manifest pins the exact upstream release.
* Bad, because 2024 bytes pass through the download process: they are decoded and parsed as CSV,
  checked for well-formedness, judged by their year field, and discarded. The owner accepted
  this as not "accessing" the test set. Nothing about those rows is kept, counted or logged, and
  error messages never quote records.
* Bad, because each download streams about 4.3 GB (about an hour at the ~1 MB/s observed on
  2026-12-02). CI therefore checks only that the pipeline graph resolves (`dvc dag`) and that
  the entry points start. A real run also needs the machine awake: on 2026-12-02 a run stalled
  overnight, and retries now wait between tries.
* Bad, because the complete files are not stored, and DfT does not keep old releases online.
  Once DfT publishes a new release, the exact raw data cannot be downloaded again. The kept shards
  exist only in the local DVC cache: there is no DVC remote. The processed Parquet files
  published as release assets (spec §2) are the only copies that outlive this machine.
* Bad, because the M3 test evaluation must take 2024 from the **same** release as the training
  data. If DfT has published a newer release by then, the 2024 rows will come from a different
  release. The manifest hash check detects this, and the M3 STOP must decide how to handle it.

### Confirmation

* Tests in `ml/tests/test_download.py`:
  * the sealed year is never written;
  * a sealed year in the kept set is refused even if `Splits` validation is bypassed;
  * the repository's `params.yaml` never unseals the test year;
  * the upstream hash covers every byte;
  * a stray quote cannot merge 2024 records into a kept one;
  * malformed records stop the run;
  * a pinned hash must match;
  * the DVC outputs persist;
  * a failed download, or a failed swap, keeps the previous data;
  * the logs never mention the sealed year.
* After a real download: `data/manifest.json` lists `kept_years` without 2024, and
  `--verify-only` reports no file outside the manifest.
* Note (2026-12-07, #65). DfT's reference table RAS0101 also holds 2024's national totals.
  Until #65 it was stored as published, and the code dropped the 2024 row on reading. Since #65
  the `reference` stage checks it in memory and writes only the unsealed years' rows, with the
  same second check where data is written (`ml/tests/test_build.py`).

### Amendment (2026-12-28): the download is frozen until STOP 2

On 2026-12-28 the owner ruled that streaming and discarding 2024's rows also counts as access, which
replaces the acceptance quoted under "Consequences". Until STOP 2 no rerun runs this download: the
stage is frozen, and CI stops if it has no saved raw data (ADR-0030). The shards already kept, their
hashes and the filter do not change.

### Amendment (2026-12-30): the download is allowed again

At STOP 2 the owner allowed future pipeline downloads, on conditions (ADR-0030, amended). The stage is no
longer frozen. It still drops 2024's rows while they stream, and writes, counts and logs none of them.

## Pros and Cons of the Options

### Filter while streaming

* Good, because it meets every driver.
* Bad, because of the download size and the in-memory pass described above.

### Store the complete files and seal in code

* Good, because it is simpler, and the complete files would allow offline re-verification.
* Bad, because 2024 rows would sit on disk, where any ad-hoc script could read them.

### Drop 2019–2020

* Good, because no file containing 2024 is ever downloaded.
* Bad, because it changes the protocol in spec §3, halves the training data, leaves a one-year
  inner tuning split, and removes the 2020 COVID comparison.

### Archived copies

* Bad, because they are not DfT's current official data. Their adjustments come from an older
  model, and they cannot be verified as genuine.

## More Information

* Issue #3. Spec §2 and §3; CLAUDE.md rules 2 and 4.
* DfT, "Road safety open data" (gov.uk), including its "Changes and revisions" section. DfT,
  "Road safety open data – severity adjustment guidance" (docx): adjustments are revised for the
  whole back series at each publication.
