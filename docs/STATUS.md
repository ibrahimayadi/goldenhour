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

### Next

- Owner: install the GitHub CLI and run `gh auth login` (blocker, see below).
- Create the public GitHub repository and push `main`.
- Labels, milestones M0–M7, project board, issues for M1–M7 with acceptance criteria.
- Open the M0 skeleton PR, make CI green, and run the reviewer subagent.
- Add CODEOWNERS and README badges (they need the GitHub username and repository URL).
- Guide the owner through the repository settings (ruleset, squash-only, secret scanning and more).

### Blockers

- **`gh` is not installed or authenticated** on the owner's machine. Creating the repository,
  issues and labels needs it.
- **The npm registry is unreachable** from the Claude Code sandbox (connection reset), so
  `pnpm` is not installed locally. This does not block anything before M5.
- `make` is not installed on Windows. Run the commands from the Makefile directly, or use the
  dev container.

### Decisions

- ADR-0001, ADR-0002.

## Test-set evaluation log

The 2024 test set has **not** been evaluated. It is evaluated exactly once, at the M3 final
evaluation STOP, and that run is logged here.
