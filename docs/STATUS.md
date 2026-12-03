# Project status

_Last updated: 2026-12-02_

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

### In progress (M1)

Work order, per the spec (§2, §3, §9) and the backlog (#3–#10):

1. Verify the current DfT STATS19 URLs and the data guide.
2. Download with a SHA-256 manifest.
3. Decode, join and validate with pandera contracts.
4. DVC stages.
5. EDA, including the reporting-system finding.
6. Label-handling ADR.
7. Feature allowlist and leakage test.
8. `EVALUATION_PROTOCOL.md`.
9. `DATA_CARD.md` draft.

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
  - the coverage badge's first publish (ADR-0004);
  - SHA-pinning enforcement on the Release, Scorecard and Dependabot workflows, which have not
    run since it was enabled;
  - the full dev container in a Codespace.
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

## Test-set evaluation log

The 2024 test set has **not** been stored, analysed or evaluated. Its rows pass through the download
stream (DfT's only files with 2019-2020 also contain 2024) and are discarded unstored, uncounted and
unlogged (ADR-0005). It is evaluated exactly once, at the M3 final evaluation STOP, and that run is
logged here.
