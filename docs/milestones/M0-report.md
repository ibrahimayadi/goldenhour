# M0 (Bootstrap): completion report

_Date: 2026-12-02 · Milestone: M0 · Status: **complete, awaiting the owner's review** ·
M1 has **not** started._

M0 delivers infrastructure only. There is no data, model or result in the repository, so this
report contains no ML metrics. Every number below comes from a tool output: CI, the GitHub API
or the OpenSSF Scorecard API.

## 1. Deliverables against the specification (§9, M0)

| Spec deliverable | Status | Where / evidence |
|---|---|---|
| `gh repo create` (public) | Done | <https://github.com/ibrahimayadi/goldenhour>. GitHub detects the licence as MIT. |
| Skeleton with all root files | Done | PR #39. Deliberate deferrals are listed in [ADR-0002](../adr/0002-m0-bootstrap-scope.md). |
| CI green on the skeleton | Done | CI, Security, Scorecard and Release all pass on `main` at `47696bb`. |
| Templates | Done | `.github/ISSUE_TEMPLATE/` (bug, feature, experiment), `.github/PULL_REQUEST_TEMPLATE.md` |
| pre-commit | Done | `.pre-commit-config.yaml`: ruff, gitleaks, end-of-file, large files and others |
| Dev container | Done, partly verified | See §3 |
| Claude Code config | Done | `.claude/agents/reviewer.md`, `.claude/commands/committee-review.md`, a PostToolUse format hook |
| Project board, labels, milestones | Done | Board <https://github.com/users/ibrahimayadi/projects/1>; 14 labels; milestones M0–M7 |
| Issues for M1–M7 with acceptance criteria | Done | #3–#38: M1 8, M2 4, M3 7, M4 4, M5 6, M6 3, M7 4 |
| Guide the owner through repository settings | Done | #2. Settings applied with the owner's explicit approval (§2). |

### What the code does at this point

* `goldenhour.params` loads `params.yaml` and **rejects any split configuration that would let
  the sealed 2024 test year overlap training, validation, tuning or drift years**. Year sets are
  immutable, ordered and duplicate-free. This is the first, cheap layer of leakage control.
* `tests/test_repository_policies.py` enforces repository policies on every PR:
  * no undocumented pip-audit exception;
  * no pip-audit escape hatches;
  * the accepted advisory still matches the lockfile;
  * Dependabot keeps the Docker base image on Python 3.12.

## 2. Repository settings (owner-approved, verified against the API)

| Setting | Value |
|---|---|
| Ruleset `main` | PRs only (squash), review threads resolved, required check `CI OK` (GitHub Actions), linear history, no force push, no deletion, **no bypass actors** |
| Merging | Squash only, commit title = PR title, head branches deleted after merge |
| Security | Secret scanning + push protection, private vulnerability reporting, Dependabot alerts + security updates |
| Actions | Read-only default token. "Allow GitHub Actions to create and approve pull requests" is on, for release-please ([ADR-0003](../adr/0003-release-please-with-github-token.md)). |

The ruleset has been exercised: GitHub reported PR #42 as `BLOCKED` until `CI OK` passed.

## 3. Evidence

**Pull requests** (each squash-merged with green CI and a reviewer-subagent pass):

| PR | Closes | Reviewer findings | Outcome |
|---|---|---|---|
| #39 bootstrap skeleton | #1 | 12 (4 major) | All fixed or answered on the PR |
| #42 owner decisions | #41 | 12 (2 major) | All fixed or answered on the PR |

Real defects the reviews caught and fixed before merge:
* the Docker image could not run its own command;
* a release would have broken the lockfile;
* a property test could never fail;
* the policy test was skipped by CI on exactly the changes it guards;
* the security justification described the wrong cache location.

**Checks on the last PR commit** (`2b080e6`), all passing:
* CI OK, Detect changed areas, Pre-commit hooks, Repository policy tests;
* Python lint, types and tests;
* Docker image builds and runs the pipeline;
* CodeQL (python), CodeQL (actions);
* Gitleaks, pip-audit;
* GitGuardian, a check run by a GitHub App installed on the account, not configured by this repo.

**Local verification** (Windows, Python 3.12.7):
* ruff and `mypy --strict` are clean;
* pytest: 28 passed, 100% branch coverage on `ml/src`;
* gitleaks found no leaks in the full history.

**Mutation checks:** each policy and property test was shown to fail when the rule it guards
is removed. The mutations were:
* the split overlap check;
* an undocumented ignore;
* an escape-hatch input;
* `continue-on-error`;
* a version mismatch;
* the Dependabot rule.

**Dev container:** tested in its base image, `mcr.microsoft.com/devcontainers/python:3.12-bookworm`:
* the post-create command (`pipx install uv==0.13.12 && make setup`) works;
* the format hook picks `python3`;
* `make lint` is clean and `make test` passes.

The container's features (Node, GitHub CLI) were not applied in that test, and no Codespace
has been opened yet.

**Format hook on Windows:** fired by Claude Code itself during a real `Write`. It fell back
to `python` and reformatted the file.

**OpenSSF Scorecard** (API, commit `47696bb`): **6.6 / 10**.

| Score | Checks |
|---|---|
| 10 | Pinned-Dependencies, Token-Permissions, Dangerous-Workflow, SAST, Security-Policy, License, Binary-Artifacts, Dependency-Update-Tool, CI-Tests |
| 9 | Vulnerabilities (the accepted advisory below) |
| 3 | Branch-Protection |
| 0 | Code-Review, Maintained, CII-Best-Practices, Fuzzing, Contributors |
| n/a | Packaging, Signed-Releases |

The low scores are explained honestly in §5.

## 4. Decisions recorded

| Decision | Record |
|---|---|
| Decisions are recorded as MADR files | [ADR-0001](../adr/0001-record-architecture-decisions.md) |
| M0 builds only what can be tested now; deviations from the spec | [ADR-0002](../adr/0002-m0-bootstrap-scope.md) |
| release-please uses `GITHUB_TOKEN` and dispatches CI on its PRs (owner's choice) | [ADR-0003](../adr/0003-release-please-with-github-token.md) |
| Author name: Ibrahim Ayadi (LICENSE, CITATION.cff) | Issue #41 |
| Format hook: `python3` with a `python` fallback | Issue #41 |
| Accept PYSEC-2026-2447 (`diskcache` ≤ 5.6.3, via DVC) temporarily, with mitigation | [SECURITY.md](../../SECURITY.md), issue #41 |

## 5. Remaining issues, open risks and deferred decisions

**Unconfirmed until a later event:**

1. **release-please end to end.** Whether the dispatched CI run satisfies `CI OK` on a release
   PR can only be shown on the first release PR. That PR comes after the first `feat`, `fix`,
   `perf`, `revert` or breaking commit, which is expected early in M1. ADR-0003 defines the
   check and a fallback.
2. **The full dev container** (with its features) has not been opened in a Codespace.

**Owner decisions still open:**

3. **Coverage badge.** A hosted service such as Codecov needs an account and a token
   (CLAUDE.md rule 5). Coverage ≥ 85% is enforced in CI either way.
4. **Project board visibility and automation.** The board is private (GitHub's default), and
   its built-in workflows can only be configured in the web UI.
5. **Repository topics** (optional).

**Accepted risk, documented:**

6. **PYSEC-2026-2447** in `diskcache`, which DVC pulls in. There is no fixed release.
   * DVC's state cache is kept inside the project by `make repro`, the Docker image and the
     dev container.
   * Running `uv run dvc …` directly without that variable falls back to DVC's default
     system-wide cache location.
   * This is acceptable on a single-user machine; see SECURITY.md for the conditions.

**Explained Scorecard gaps:**

7. **Branch-Protection 3 and Code-Review 0.** This is a single-maintainer project. Requiring
   an approving review would block every merge, because GitHub does not let an author approve
   their own PR. Reviews are done by the `reviewer` subagent and recorded as PR comments,
   which Scorecard does not count. This is a conscious trade-off, not an oversight.
8. **Maintained, Contributors and CII-Best-Practices: 0.** Maintained is 0 because the repo is
   less than 90 days old. Contributors and CII-Best-Practices are 0 because there is a single
   author and no OpenSSF badge application. **Fuzzing: 0** (none). Packaging and
   Signed-Releases do not apply yet.

**Moved to later milestones:**

9. Social preview image and website link → #30 (M5). Zenodo integration → #38 (M7).
10. `api/`, `web/`, and the ml-pipeline, e2e, retrain and uptime workflows arrive with their
    milestones (ADR-0002).

**Local tooling:**

11. The npm registry is unreachable from the Claude Code sandbox, so `pnpm` is not installed
    locally (needed from M5). `make` is not available on Windows.
12. Claude Code's sandbox uses its own GitHub login, which has no `project` scope. Board
    changes therefore run in the owner's Terminal panel, under the owner's own `gh` login.

## 6. STOP

M0 is complete from the implementation side. Per the specification, **M1 does not start until
the owner gives an explicit "go"** after reviewing the repository's final state.
