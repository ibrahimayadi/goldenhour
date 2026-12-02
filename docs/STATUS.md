# Project status

_Last updated: 2026-12-02_

## Current milestone: M0 (Bootstrap), closing

### Done

- **Repository:** <https://github.com/ibrahimayadi/goldenhour> (public). It has 14 labels,
  milestones M0–M7, and backlog issues #1–#38 with acceptance criteria.
- **Skeleton (#1, PR #39, squash-merged):**
  - a Python 3.12 uv workspace with the `goldenhour` package;
  - `goldenhour.params`, which rejects any split that lets the sealed 2024 test year touch
    the training, validation, tuning or drift years;
  - all root files from spec §7, with deferrals listed in ADR-0002;
  - CI, security, Scorecard and release workflows, with actions pinned to SHAs and
    least-privilege permissions;
  - a Docker image that CI builds and runs, and a dev container;
  - templates, Dependabot and CODEOWNERS;
  - the Claude Code reviewer, `/committee-review` and the format hook.
  - The reviewer subagent reported 12 findings; all are fixed or answered on the PR.
- **Repository settings (#2), applied on 2026-12-02 with the owner's approval:**
  - Ruleset `main`: no deletion, no force push, linear history, PRs only with squash merge,
    review threads resolved, required check `CI OK`, no bypass actors.
  - Merging: squash only; the commit title is the PR title; head branches are deleted after
    merge.
  - Security: secret scanning and push protection on; private vulnerability reporting on;
    Dependabot alerts and security updates on.
  - Actions: the default token permission is read-only. "Allow GitHub Actions to create and
    approve pull requests" is on, for release-please (ADR-0003).
- **Owner decisions (#41):**
  - Author: Ibrahim Ayadi (LICENSE, CITATION.cff).
  - Format hook: prefers `python3` and falls back to `python`, because `python3` does not exist
    on the owner's Windows machine. Verified three ways: fired by Claude Code itself on
    Windows (it reformatted a file), as a command string under bash, and in the dev container
    image.
  - release-please uses `GITHUB_TOKEN` and dispatches CI on its PRs (ADR-0003). The end-to-end
    behaviour is not yet confirmed: that is only possible on the first release PR.
  - pip-audit: the one accepted advisory (PYSEC-2026-2447, `diskcache` ≤ 5.6.3) is fully
    documented in SECURITY.md. The PR #42 review found that DVC keeps this cache in
    world-writable `/var/tmp` by default. The documentation now says so, and `make repro`, the
    Docker image and the dev container keep it inside the project (`DVC_SITE_CACHE_DIR`).
  - Policy tests run on every PR without a path filter. They fail on an undocumented ignore,
    a stale section, a locked-version mismatch, or pip-audit escape hatches.
  - Dependabot may no longer propose Python minor or major upgrades of the Docker base image
    (guarded by a test).

### Next

- M1 starts on the owner's "go", with #3 (download + manifest) and #9 (evaluation protocol,
  which must be merged before any model code).
- On the first release-please PR (after the first `feat`, `fix`, `perf`, `revert` or breaking
  commit), confirm that the dispatched CI run satisfies `CI OK`, and record the result here
  (ADR-0003, Confirmation).

### Blockers

- **Project board:** the owner's `gh` token still lacks the `project` scope. The board needs
  either `gh auth refresh -s project` (completed in the browser), or the owner creating it
  in the web UI. This is the only open item of #2.
- **Coverage badge:** a hosted coverage service (such as Codecov) needs an account and a token,
  which is the owner's decision under CLAUDE.md rule 5. Until then, CI enforces ≥ 85%
  coverage and uploads the report as an artifact.
- **Local tooling:** the npm registry is unreachable from the Claude Code sandbox, so `pnpm`
  is not installed locally. Nothing needs it before M5. `make` is not available on Windows;
  run the Makefile commands directly or use the dev container.

### Decisions

- ADR-0001 (MADR for decisions)
- ADR-0002 (M0 scope and deviations from the spec)
- ADR-0003 (release-please with `GITHUB_TOKEN`)

## Test-set evaluation log

The 2024 test set has **not** been evaluated. It is evaluated exactly once, at the M3 final
evaluation STOP, and that run is logged here.
