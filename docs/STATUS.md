# Project status

_Last updated: 2026-12-03_

## Current milestone: M1 (Data & evaluation protocol): in progress

The owner gave the explicit "go" for M1 on 2026-12-02. **M2 does not start** without another
explicit approval after the M1 STOP.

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
    the owner on 2026-12-03) and exact reconciliation with DfT's RAS0101.

### In progress (M1)

- PR #55 (#6, #10): the EDA on the amended population, with each collision's reporting regime
  from DfT's published adoption dates (ADR-0010) checked month by month, and the
  `DATA_CARD.md` draft. Review findings fixed.
- PR #54 (#9, #7): `EVALUATION_PROTOCOL.md` and the label ADR-0006, review findings fixed; it
  merges after #55.
- Then the M1 report and the M1 STOP.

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
  - release-please end to end (ADR-0003). Release PRs will usually need "Update branch" before
    merging (ADR-0004);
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
- ADR-0007 (proposed): the call-time feature allowlist.
- ADR-0008: the population excludes self-completion reports and self-reported codes (owner).
- ADR-0009 (proposed): the data guide's defects, listed and handled explicitly.
- ADR-0010 (proposed): DfT's adoption dates read from its HTML guide, pinned by content.

## Test-set evaluation log

The 2024 test set has **not** been stored, analysed or evaluated. Its rows pass through the download
stream (DfT's only files with 2019-2020 also contain 2024) and are discarded unstored, uncounted and
unlogged (ADR-0005). It is evaluated exactly once, at the M3 final evaluation STOP, and that run is
logged here.
