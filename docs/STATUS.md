# Project status

_Last updated: 2026-12-02_

## Current milestone: M0 (Bootstrap), in progress

### Done

- Local repository initialised (`main`), spec moved to `docs/PROJECT_SPEC.md`.
- Python 3.12 uv workspace with the `goldenhour` package (`ml/`). Its first module,
  `goldenhour.params`, loads and validates `params.yaml`. It refuses any split in which the
  sealed 2024 test year overlaps training, validation, tuning or drift years. 17 tests,
  100% branch coverage. ruff and `mypy --strict` are clean.
- DVC initialised (`dvc.yaml` has no stages yet; the stages arrive in M1).
- Root files: README, LICENSE (MIT + OGL v3 data notice), CITATION.cff, CONTRIBUTING,
  CODE_OF_CONDUCT, SECURITY, CHANGELOG, .editorconfig, .gitattributes, .gitignore, .env.example,
  .pre-commit-config.yaml, .devcontainer, Dockerfile, Makefile, params.yaml, release-please config.
- `.github/`: workflows (`ci.yml`, `security.yml`, `scorecard.yml`, `release.yml`). All
  third-party actions are pinned to commit SHAs, with least-privilege permissions,
  concurrency groups and timeouts. Also issue templates (bug, feature, experiment), a PR
  template and `dependabot.yml`.
- Claude Code config: `reviewer` subagent, `/committee-review` command, and a PostToolUse
  format hook (`.claude/hooks/format_file.py`).
- ADR-0001 (MADR for decisions), ADR-0002 (M0 scope and deviations from the spec).

- Public repository <https://github.com/ibrahimayadi/goldenhour>; 14 labels, milestones M0–M7
  and 38 issues with acceptance criteria (#1–#38).
- CODEOWNERS; README badges (CI, security, Scorecard, licence, Python, Codespaces).

- Reviewer pass on the skeleton PR (#39), with findings fixed:
  - Split years are now immutable tuples, with strict integers, no duplicates, and drift
    after test. The property test was vacuous and has been rewritten; a mutation check
    showed it now fails if the overlap rule is removed.
  - The package version is now dynamic (single source: `goldenhour/__init__.py`), so
    release-please bumps no longer make `uv.lock` stale.
  - The Docker image is pinned by digest, runs DVC without git, and is built and run in CI.
  - `.dockerignore` keeps data and credentials out of the image.
  - LICENSE is plain MIT; the data notice moved to `DATA_LICENSE.md`.
  - pip-audit: one advisory accepted with a written rationale (SECURITY.md).

### Next

- Merge the M0 skeleton PR (#39, closes #1) once CI is green.
- Owner applies the repository settings (#2), including the project board.
- Then M1 starts with #3 (download + manifest).

### Blockers

- **release-please cannot open its release PR yet.** "Allow GitHub Actions to create and
  approve pull requests" is off. Also, PRs opened with `GITHUB_TOKEN` do not trigger CI, so
  the required `CI OK` check would never report on them. Owner decision (#2): a GitHub App
  token or fine-grained PAT (recommended), or enabling the setting and closing and reopening
  each release PR by hand. This must be resolved before the v0.1.0 release at the end of M1.

- **Project board:** the `gh` token lacks the `project` scope. The owner either runs
  `gh auth refresh -s project` or creates the board in the web UI (#2).
- **Coverage badge:** a hosted coverage service (such as Codecov) needs an account and a token.
  That is the owner's decision under CLAUDE.md rule 5. For now, coverage is enforced in CI
  (≥ 85%) and uploaded as an artifact.
- **The npm registry is unreachable** from the Claude Code sandbox (connection reset), so
  `pnpm` is not installed locally. This does not block anything before M5.
- `make` is not installed on Windows. Run the commands from the Makefile directly, or use the
  dev container.

### Decisions

- ADR-0001, ADR-0002.

## Test-set evaluation log

The 2024 test set has **not** been evaluated. It is evaluated exactly once, at the M3 final
evaluation STOP, and that run is logged here.
