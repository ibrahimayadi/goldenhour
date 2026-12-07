# Project status

_Last updated: 2026-12-07_

## Current milestone: M1 (Data & evaluation protocol): **STOP, awaiting the owner's review**

M1 is complete from the implementation side: [`docs/milestones/M1-report.md`](milestones/M1-report.md)
gives the evidence, findings, limitations and the decisions the owner needs to make.
**M2 does not start** without the owner's explicit "go".

M0 is closed: [`docs/milestones/M0-report.md`](milestones/M0-report.md), with an addendum on the
owner's post-review decisions.

### Done

- M0 (Bootstrap): repository, CI, security workflows, board, labels, milestones and backlog
  (#1, #2, #39, #41–#44).
- Owner's post-M0 repository decisions (#45, [ADR-0004](adr/0004-repository-settings-after-m0-review.md)):
  - up-to-date branches required;
  - SHA pinning enforced for all actions;
  - "Allow auto-merge" kept on;
  - public board with built-in automation;
  - topics;
  - M0 milestone closed;
  - coverage badge computed by CI;
  - uv pinned in CI.
- CI on `main` at `6f3113b`: the first run was cancelled by a timeout during GitHub's Actions
  outage; the re-run passed.
- M1, merged:
  - #47: decoding from DfT's data guide, with every known guide defect listed (ADR-0009);
  - #48: the call-time feature allowlist and its gate (ADR-0007);
  - #51: download with SHA-256 manifest and pinned upstream hashes; 2019–2023 and 2025 kept,
    2024 never stored (ADR-0005);
  - #52: data contracts, one row per collision, labels, the population (ADR-0008, amended by
    the owner on 2026-12-03) and exact reconciliation with DfT's RAS0101;
  - #55: the EDA, with each collision's reporting regime from DfT's published adoption dates
    (ADR-0010) checked month by month, and the `DATA_CARD.md` draft;
  - #54: `EVALUATION_PROTOCOL.md` and the label ADR-0006, before any model code;
  - #57: the first release is v0.1.0, not v1.0.0.

### Accepted at the M1 STOP

- ADR-0006, option (c), accepted by the owner on 2026-12-07 with conditions: recorded KSI as the
  primary target; the regime feature from DfT's dates and the police force; the required
  sensitivity analyses S1–S4 (#61); the interpretation statement; explicit test-set protection.
  The protocol is at version 1.1.

### Waiting for the owner's explicit confirmation (M1 STOP)

The M1 report, §5, prepares each item with the owner's stated position and a recommendation:
- A. ADR-0007 (allowlist);
- B. ADR-0008 counts (the owner's stated position: keep the rule as implemented);
- C. ADR-0009 (guide defects);
- D. ADR-0010 (DfT's dates from its HTML page);
- E. RAS0101: keep only the unsealed years (the owner's stated position);
- F. the design of S4 (adoption-date sensitivity); the protocol becomes version 1.2;
- G. release v0.1.0: exact steps prepared; no workflow approval or release action without the
  owner's approval;
- H. DVC backup: options, costs and accounts;
- I. Dependabot alert #1: kept open, reassessed at each milestone STOP.

Then the owner's explicit "go" for M2.

### Blockers and open items

- **Dependabot alert #1 (owner decision):** GHSA-w8v5-vhqr-4h9v / CVE-2025-69872 (the same
  advisory as SECURITY.md's PYSEC-2026-2447):
  - package: `diskcache` ≤ 5.6.3, transitive via DVC;
  - severity: medium (CVSS v4 5.2);
  - no patched version;
  - it stays open until the owner decides.
- **Accepted risk:** PYSEC-2026-2447, documented in SECURITY.md. Use `make repro` (or set
  `DVC_SITE_CACHE_DIR`).
- **Unconfirmed until later:**
  - release-please end to end (ADR-0003). Checked on #50 (`b3595ea`): the dispatched CI
    passed and its `CI OK` check is attached to the head commit; the PR stays blocked while
    GitHub's `pull_request` runs for the bot's PR await a maintainer's approval. The first
    release merge is still to come.
    Release PRs will usually need "Update branch" before merging (ADR-0004);
  - SHA-pinning enforcement on Dependabot's own workflows (Release and Scorecard ran with it);
  - the full dev container in a Codespace.
- **For the owner at the M1 STOP:** the counts quoted when the population was amended were
  feature-column counts; the rule as decided (any column) excludes 469, 17, 25, 30, 557 and 369
  police-reported collisions in 2019–2023 and 2025 (ADR-0008).
- **Owner decision, optional:** protect the `badges` branch with a ruleset (no deletion, no
  force push). See ADR-0004, Consequences.
- **Local tooling:**
  - `pnpm` is not installed (the npm registry is unreachable from the Claude Code sandbox; it
    is needed from M5);
  - no `make` on Windows.

### Decisions

- ADR-0001: MADR for decisions.
- ADR-0002: M0 scope and deviations from the spec.
- ADR-0003: release-please with `GITHUB_TOKEN` and dispatched CI.
- ADR-0004: repository settings after the M0 review.
- ADR-0005: STATS19 sources, filtered while streaming; the 2024 seal.
- ADR-0006: the label is KSI as recorded, with the reporting regime as a feature (owner, with
  conditions).
- ADR-0007 (proposed): the call-time feature allowlist.
- ADR-0008: the population excludes self-completion reports and self-reported codes (owner).
- ADR-0009 (proposed): the data guide's defects, listed and handled explicitly.
- ADR-0010 (proposed): DfT's adoption dates read from its HTML guide, pinned by content.

## Test-set evaluation log

No 2024 collision, vehicle or casualty record has been stored, analysed or evaluated. Its rows pass
through the download stream (DfT's only files with 2019-2020 also contain 2024) and are discarded
unstored, uncounted and unlogged (ADR-0005). One exception awaits the owner's decision: DfT's
RAS0101 table, stored as published in `data/reference/ras0101.ods`, includes 2024's national
totals; the code drops that row on reading and has never printed or used it.

The test set is evaluated exactly once, at the M3 final evaluation STOP, and that run is
logged here.
