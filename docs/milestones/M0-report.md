# M0 (Bootstrap): completion report

_Date: 2026-12-02 · Milestone: M0 · Status: **complete, awaiting the owner's review** ·
M1 has **not** started._

M0 delivers infrastructure only. There is no data, model or result in the repository, so this
report contains no ML metrics.

Every number below comes from a recorded tool output:
* CI check runs;
* the GitHub API;
* the OpenSSF Scorecard API;
* the public PR comments;
* local test runs.

Observations that GitHub does not keep a history of are marked *observed in session*.

## 1. Deliverables against the specification (§9, M0)

| Spec deliverable | Status | Where / evidence |
|---|---|---|
| `gh repo create` (public) | Done | <https://github.com/ibrahimayadi/goldenhour>. GitHub detects the licence as MIT. |
| Skeleton with all root files | Done | PR #39. Deliberate deferrals are listed in [ADR-0002](../adr/0002-m0-bootstrap-scope.md) and §5. |
| CI green on the skeleton | Done | CI, Security, Scorecard and Release all pass on `main` at `47696bb`. |
| Templates | Done | `.github/ISSUE_TEMPLATE/` (bug, feature, experiment), `.github/PULL_REQUEST_TEMPLATE.md` |
| pre-commit | Done | `.pre-commit-config.yaml`: ruff, gitleaks, end-of-file, large files and others |
| Dev container | Done, partly verified | See §3 |
| Claude Code config | Done | `.claude/agents/reviewer.md`, `.claude/commands/committee-review.md`, a PostToolUse format hook |
| Project board, labels, milestones | Done | See below |
| Issues for M1–M7 with acceptance criteria | Done | #3–#38: M1 8, M2 4, M3 7, M4 4, M5 6, M6 3, M7 4 |
| Guide the owner through repository settings | Done | #2. Settings applied with the owner's explicit approval (§2). |

Project board, labels and milestones:
* Board: <https://github.com/users/ibrahimayadi/projects/1>. It is **private**, so the link
  returns 404 for anyone but the owner. Its statuses were synced by hand when M0 closed.
* 14 project labels (6 `type:*`, 5 `area:*`, 3 `priority:*`). The repository also has GitHub's
  and Dependabot's default labels.
* Milestones M0–M7.

### What the code does at this point

* `goldenhour.params` loads `params.yaml` and **rejects any split configuration in which the
  test years overlap training, validation, tuning or drift years**.
  * The splits must follow each other in time, and year sets are immutable and duplicate-free.
  * A test (`test_repository_params_file_is_valid`) pins the configured test year to 2024.
  * This is the first, cheap layer of leakage control. The feature allowlist and its
    enforcement test do **not** exist yet (§5).
* `tests/test_repository_policies.py` enforces repository policies on every PR:
  * no undocumented pip-audit exception;
  * no stale exception;
  * no empty field;
  * no pip-audit escape hatches;
  * the accepted advisory still matches the lockfile;
  * Dependabot keeps the Docker base image on Python 3.12.

## 2. Repository settings (owner-approved, verified against the API)

| Setting | Value |
|---|---|
| Ruleset `main` | PRs only (squash), review threads resolved, required check `CI OK` (GitHub Actions app), linear history, no force push, no deletion, **no bypass actors**. "Require branches to be up to date" is **off** (see §5). |
| Merging | Squash only, commit title = PR title, head branches deleted after merge |
| Security | Secret scanning + push protection, private vulnerability reporting, Dependabot alerts + security updates. Non-provider secret patterns and validity checks are off. |
| Actions | Read-only default token. "Allow GitHub Actions to create and approve pull requests" is on, for release-please ([ADR-0003](../adr/0003-release-please-with-github-token.md)). Any action is allowed; SHA pinning is not enforced by the repo (see §5). |

The ruleset was created after PR #39 merged, so #39's green CI was not enforced by it. It did
gate PR #42: GitHub reported #42 as `BLOCKED` until `CI OK` passed (*observed in session*).

## 3. Evidence

**Pull requests** (each squash-merged with green CI and a reviewer-subagent pass):

| PR | Closes | Reviewer findings (as recorded on the PR) | Outcome |
|---|---|---|---|
| #39 bootstrap skeleton | #1 | 12 findings, 6 nits, 1 question | All fixed or answered on the PR |
| #42 owner decisions | #41 | 12 findings (2 marked major) | All fixed or answered on the PR |

Real defects the reviews caught and fixed before merge:
* the Docker image could not run its own command;
* a release would have broken the lockfile;
* a property test could never fail;
* the policy test was skipped by CI on exactly the changes it guards;
* the security justification described the wrong cache location.

**Checks on the last #42 commit** (`2b080e6`): all 12 check runs succeeded:
* CI OK, Detect changed areas, Pre-commit hooks, Repository policy tests;
* Python lint, types and tests;
* Docker image builds and runs the pipeline;
* CodeQL, CodeQL (python), CodeQL (actions);
* Gitleaks, pip-audit;
* GitGuardian Security Checks. This one comes from the GitGuardian GitHub App; nothing in this
  repository configures it.

**Local verification** (Windows, Python 3.12.7):
* ruff and `mypy --strict` are clean;
* pytest: 28 passed, 100% branch coverage on `ml/src`;
* gitleaks found no leaks in the full history.

**Mutation checks:** each repository policy test and the split property test was shown to fail
when the rule it guards is removed. The mutations were:
* the split overlap check;
* an undocumented ignore;
* a stale SECURITY.md section;
* an empty field;
* an escape-hatch input;
* `continue-on-error`;
* a locked-version mismatch;
* the Dependabot rule.

**Dev container:** re-run on the final commit `088fd24` in its base image,
`mcr.microsoft.com/devcontainers/python:3.12-bookworm`:
* the post-create command (`pipx install uv==0.13.12 && make setup`) works, with `uv` on PATH;
* the format hook picks `python3`;
* with `DVC_SITE_CACHE_DIR` set as `containerEnv` would set it, DVC writes its `hashes` and
  `links` stores under `.dvc/tmp/site-cache`, and `/var/tmp/dvc` is never created;
* `make lint` is clean and `make test` passes 28 tests.

Not verified:
* the container's features (Node, GitHub CLI);
* the `containerEnv` mechanism itself. The variable was passed with `docker -e`, and no
  Codespace has been opened.

**Format hook on Windows:** fired by Claude Code itself during a real `Write`. It fell back
to `python` and reformatted the file.

**OpenSSF Scorecard** (API, commit `47696bb`, scorecard v5.7.0): **6.6 / 10**.

| Score | Checks |
|---|---|
| 10 | Pinned-Dependencies, Token-Permissions, Dangerous-Workflow, SAST, Security-Policy, License, Binary-Artifacts, Dependency-Update-Tool, CI-Tests |
| 9 | Vulnerabilities (the accepted advisory below) |
| 3 | Branch-Protection |
| 0 | Code-Review, Maintained, CII-Best-Practices, Fuzzing, Contributors |
| n/a | Packaging, Signed-Releases |

The low scores are explained in §5.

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

### Open security alert (owner decision needed)

1. **Dependabot alert #1** for GHSA-w8v5-vhqr-4h9v (`diskcache`, medium, transitive) has been
   **open** since 2026-12-02T15:39:45Z, with no patched version. It is the same advisory
   accepted in SECURITY.md as PYSEC-2026-2447. The owner decides whether to:
   * dismiss it as "tolerable risk", linking SECURITY.md; or
   * keep it open as a reminder.

   SECURITY.md's revisit trigger now names this alert: revisit when it shows a first patched
   version.
2. **The mitigation has a gap.** `make repro`, the Docker image and the dev container keep
   DVC's state cache inside the project. Running `uv run dvc …` directly without
   `DVC_SITE_CACHE_DIR` falls back to DVC's system-wide default, which is acceptable only on a
   single-user machine (SECURITY.md).

### Unconfirmed until a later event

3. **release-please end to end.** Whether the dispatched CI run satisfies `CI OK` on a release
   PR can only be shown on the first release PR. That PR comes after the first `feat`, `fix`,
   `perf`, `revert` or breaking commit, which is expected early in M1. ADR-0003 defines the
   check and a fallback.
4. **The full dev container** (features and `containerEnv`) has not been opened in a
   Codespace (§3).

### Owner decisions still open (all optional hardening or presentation)

5. **"Require branches to be up to date before merging"** is off. With it off, a PR can be
   merged on a CI result computed against an older `main`. Turning it on costs one rebase per
   PR whenever `main` moves.
6. **Enforce SHA pinning or restrict allowed actions** (repository Actions settings). Every
   workflow already pins actions by SHA; enforcement would make that a rule rather than a
   habit.
7. **Coverage badge.** A hosted service such as Codecov needs an account and a token
   (CLAUDE.md rule 5). Coverage ≥ 85% is enforced in CI either way.
8. **Project board visibility** (currently private) and its built-in automation, which can
   only be configured in the web UI. Until automation is configured, statuses are maintained
   by hand.
9. **Repository topics.**

### Explained Scorecard gaps

10. **Branch-Protection 3 and Code-Review 0.**
    * This is a single-maintainer project. Requiring an approving review would block every
      merge, because GitHub does not let an author approve their own PR.
    * Reviews are done by the `reviewer` subagent and recorded as PR comments, which Scorecard
      does not count.
    * Scorecard also flags up-to-date branches as off (item 5).
    * Related risk (ADR-0003): the Actions setting also lets workflows *approve* PRs. It grants
      nothing today, because no approvals are required, but it must be revisited if required
      approvals are ever added.
11. **Maintained 0:** the repo is less than 90 days old.
    **Contributors 0:** Scorecard counts contributing organisations, and there are none.
    **CII-Best-Practices 0:** no OpenSSF badge application.
    **Fuzzing 0:** none.
    **Packaging and Signed-Releases:** not applicable yet.

### Deferred to later milestones (ADR-0002 and the backlog)

12. **Leakage control:** `ml/configs/features_allowlist.yaml` and the test that enforces it
    (CLAUDE.md rule 3) do **not exist yet**. They are built with the feature code in M1 (#8).
13. Metrics-diff bot and `ml-pipeline.yml` → #13 (M2). Release artifacts → #14 (M2).
14. `api/` → M4. `web/` with the TypeScript CI job, CodeQL for JavaScript/TypeScript, the npm
    Dependabot entry and Prettier → M5. e2e → #31. Retrain and uptime workflows → M6.
15. Social preview image and website link → #30 (M5). Zenodo integration → #38 (M7).

### Local tooling

16. The npm registry is unreachable from the Claude Code sandbox, so `pnpm` is not installed
    locally (needed from M5). `make` is not available on Windows; use the Makefile's commands
    directly or the dev container.

## 6. STOP

M0 is complete from the implementation side. Per the specification, **M1 does not start until
the owner gives an explicit "go"** after reviewing the repository's final state.

## Addendum (2026-12-02, after the owner's review)

The report above is kept as written at the M0 STOP. The owner then reviewed it, decided the open
items and gave the "go" for M1. What changed:
* Items 5–9 of §5 are decided and applied: up-to-date branches required, SHA pinning enforced,
  a coverage badge computed by CI, a public board with built-in automation, and topics.
  "Allow auto-merge" stays on. Details and checks: [ADR-0004](../adr/0004-repository-settings-after-m0-review.md).
* Item 1: Dependabot alert #1 stays **open** until the owner decides on it.
* The M0 milestone is closed.
* CI on the merge commit `6f3113b` was first **cancelled**: the pre-commit job hit its 10-minute
  timeout while downloading uv during GitHub's Actions incident. The re-run passed. CI had not
  pinned uv ("Falling back to latest", which was 0.13.12); it now does (issue #45). Pinning removes
  version drift, but it would not have prevented this stall, since the pinned version is
  downloaded from the same place.
