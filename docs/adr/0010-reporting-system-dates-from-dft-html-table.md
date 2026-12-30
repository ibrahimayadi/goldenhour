---
status: accepted
date: 2026-12-07
decision-makers: project owner (accepted at the M1 STOP, 2026-12-07, with the deviation from the spec documented); Claude Code (proposed 2026-12-03)
---

# Read DfT's adoption dates of injury-based reporting from its HTML guide, pinned by content

## Context and Problem Statement

Each collision needs its reporting regime (ADR-0006, #53): whether its force recorded severity
with an injury-based system on that date. DfT publishes when each force adopted such a system in
one place only: Table 2 of the HTML page "Guide to severity adjustments for reported road
casualties, Great Britain" on gov.uk. The downloadable "severity adjustment figure guidance"
(docx) has no table (checked on 2026-12-03), and no CSV or spreadsheet carries the dates.

The specification lists "No scraping" among its non-goals (§11). Every earlier source is a file
download pinned by its SHA-256. The page's HTML changes on every request (a per-request token),
so its bytes cannot be pinned.

How should the pipeline get the dates?

## Decision Drivers

* The dates must come from DfT, not from our own inference.
* No hand-typed tables (the spirit of spec §2's codebook rule): a transcription error must not
  be possible.
* Every external input must be pinned, and a change must stop the pipeline for review.
* The spec's non-goal: no scraping.

## Considered Options

* **Parse Table 2 from the one page, and pin the parsed table's content.**
* Copy the 39 rows into `ml/configs/reporting_systems.yaml` by hand, keeping a parser only as a
  verification test.
* Infer the dates from the data (the record flag, or the records DfT adjusts).

## Decision Outcome

Chosen option: **parse Table 2 from the one page, pinned by content**
(`goldenhour.data.reporting_systems`, DVC stage `reporting_systems`). Proposed on 2026-12-03,
accepted by the owner at the M1 STOP on 2026-12-07.

* One URL, fetched once per pipeline run with the project's HTTP settings (HTTPS only, the
  generic user agent). No crawling, no following links, no other page.
* The parser finds the single table whose header is exactly "Police Force", "System Used",
  "Adoption Date", and fails closed otherwise (malformed rows, unreadable dates, duplicates).
* The table is written as a canonical CSV. Its SHA-256 is pinned in `reporting_systems.yaml`, so
  any change DfT makes to the table stops the stage until it is reviewed. The saved CSV is
  checked against the pin whenever it is read, so a hand edit is refused.
* Name aliases, merged Scottish forces and the five forces without a date are reviewed config
  entries. Every `police_force` code of the data guide must be accounted for.

This reads one published government table as a document, the way the pipeline downloads DfT's
CSV and ODS files. The page's footer puts its content under the Open Government Licence v3.0.
This ADR first argued that the spec's "no scraping" non-goal guards only against harvesting data
from many pages or from sites without an open licence. The owner accepted the stage as a
deviation instead (below).

### Deviation from the specification (accepted by the owner, 2026-12-07)

* **What the spec says.** §11 lists "No scraping" among the non-goals.
* **What the pipeline does.** It fetches one gov.uk HTML page and parses one table from it.
  That is scraping in the literal sense, so this is a deviation, not an interpretation.
* **Why.** DfT publishes the adoption dates nowhere else (no file, and the docx guidance has no
  table), and the alternative, typing 39 rows by hand, risks transcription errors that nothing
  would catch.
* **Its limits.** One URL, one request per pipeline run, no crawling or link-following, OGL
  content, and a content pin that stops the pipeline on any change. Any further scraping needs a
  new ADR.
* **The owner's decision.** Accepted, with this deviation documented.

### Use of the dates (the owner's decision J, 2026-12-07)

DfT's dates are used **as published**. No date is overridden on the evidence of the
record-level flag, even for the four switchers whose dates the EDA found to be off by at least a
month in 2019–2023. The primary regime feature, the S1 groups and the key secondary analysis all
use Table 2 unchanged. The effect of the dates' errors is measured by the sensitivity analysis
S4 instead (`docs/EVALUATION_PROTOCOL.md` §3, version 1.2), whose S4a uses the flag's evidence
only inside that analysis.

### Consequences

* Good, because the dates are DfT's, reproducible, and pinned by content.
* Good, because no table is typed by hand.
* Bad, because a layout change on gov.uk (for example a renamed header) stops the stage until
  the parser or the config is updated.
* Bad, because DfT calls the dates indicative. The EDA checks them month by month against the
  record flag and the records DfT adjusts: 4 of the 6 switchers in 2019–2023 are off by at least
  a month (`reports/metrics/eda.json`). The owner decided not to override them (decision J
  above); S4 measures the effect.

### Confirmation

* `ml/tests/test_reporting_systems.py`: parsing, fail-closed cases, the pin, reading only a
  pinned table, the force mapping, and a real-data test over all 44 forces.
* The owner accepted this ADR at the M1 STOP (2026-12-07), rather than the hand-copied option.

### Amendment (2026-12-28): the table is kept in git

Until STOP 2 no rerun reads the page (ADR-0030). The stage is frozen, and git holds the table that it
wrote, whose SHA-256 is the pinned one. *Added on 2026-12-30:* this stays so after STOP 2.

## Pros and Cons of the Options

### Copy the rows by hand

* Good, because the pipeline then fetches no HTML at all.
* Bad, because 39 rows typed by hand can carry transcription errors, and a later DfT change
  would go unnoticed unless the verification test fetched the page anyway.

### Infer the dates from the data

* Good, because it needs no external source.
* Bad, because the record flag is wrong for the Metropolitan Police, and DfT's adjustments are
  another model's outputs, revised with every release (ADR-0006). The data serves better as a
  check on the dates than as their source.

## More Information

* Spec §11 (non-goals). ADR-0005 (sources, pinning), ADR-0006 (label and regime), #53.
* DfT, "Guide to severity adjustments for reported road casualties, Great Britain" (gov.uk),
  Table 2, checked 2026-12-03.
