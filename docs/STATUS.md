# Project status

_Last updated: 2026-12-02_

## Current milestone: M0 (Bootstrap): complete, awaiting the owner's review

**M1 has not started.** It starts only on the owner's explicit "go" (spec §9 STOP).

Full report with evidence: [`docs/milestones/M0-report.md`](milestones/M0-report.md).

### Done

- Public repository <https://github.com/ibrahimayadi/goldenhour> with labels, milestones
  M0–M7, backlog issues #3–#38 and the project board
  <https://github.com/users/ibrahimayadi/projects/1>.
- PR #39 (closes #1): the repository skeleton, with a validated parameters module that keeps
  the sealed 2024 test year apart.
- PR #42 (closes #41): the owner's M0 decisions and repository policy tests.
- #2: repository settings applied with the owner's approval.
  - Ruleset on `main`: PRs only (squash), `CI OK` required, no bypass.
  - Security features on; read-only default Actions token.
- Both PRs were squash-merged with green CI and a reviewer-subagent pass. All findings are
  fixed or answered on the PRs.
- On `main` at `47696bb`: CI, Security, Scorecard and Release pass. OpenSSF Scorecard scores
  6.6/10; the report explains each low score.

### Next

1. The owner reviews the repository and the M0 report, then gives an explicit "go" for M1.
2. M1, once approved: start with #9 (evaluation protocol, which must be merged before any
   model code) and #3 (download + manifest).
3. On the first release-please PR, after the first `feat`, `fix`, `perf`, `revert` or
   breaking commit:
   - confirm that the dispatched CI run satisfies `CI OK`;
   - record the result here (ADR-0003, Confirmation).

### Blockers and open items

- **Unconfirmed until later:**
  - release-please end to end (ADR-0003);
  - the full dev container with its features in a Codespace.
- **Owner decisions, optional:**
  - coverage badge service (needs an account and a token);
  - project board visibility (currently private) and its UI-only automation;
  - repository topics.
- **Accepted risk:** PYSEC-2026-2447 (`diskcache` ≤ 5.6.3, via DVC), documented in
  SECURITY.md. Use `make repro` (or set `DVC_SITE_CACHE_DIR`) so that DVC's state cache stays
  inside the project.
- **Local tooling:**
  - `pnpm` is not installed, because the npm registry is unreachable from the Claude Code
    sandbox (needed from M5);
  - no `make` on Windows;
  - board changes run in the owner's Terminal panel, because the sandbox's GitHub login has no
    `project` scope.

### Decisions

- ADR-0001: MADR for decisions.
- ADR-0002: M0 scope and deviations from the spec.
- ADR-0003: release-please with `GITHUB_TOKEN` and dispatched CI.

## Test-set evaluation log

The 2024 test set has **not** been evaluated. It is evaluated exactly once, at the M3 final
evaluation STOP, and that run is logged here.
