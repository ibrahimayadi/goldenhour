---
status: accepted
date: 2026-12-02
decision-makers: project owner (Ibrahim Ayadi), Claude Code
---

# Repository settings after the M0 review: stricter merging, enforced pinning, CI-only coverage badge

## Context and Problem Statement

The M0 completion report (§5) left several repository settings as optional owner decisions. After
reviewing it, the owner decided each one (issue #45). This record says what was decided, how it
was applied, and how each setting can be checked. The coverage badge is the only decision that
needed a design choice: where does the number come from, and where is it published, without a
third-party account or a token (CLAUDE.md rule 5)?

## Decision Drivers

* The coverage number must come **only** from CI's own coverage run, never typed by hand.
* No new accounts, tokens or paid services.
* Least privilege: no write token on pull-request runs; `main` stays protected.
* Keep it simple: one more CI job, no new third-party action.

## Considered Options (coverage badge)

* A hosted coverage service (Codecov, Coveralls).
* A shields.io endpoint badge reading a JSON file that CI pushes to a separate `badges` branch.
* A badge SVG published through GitHub Pages.

## Decision Outcome

Chosen option: **shields.io endpoint + `badges` branch**. It needs no account, no token and no
new action, and its history doubles as a coverage log, one commit per measured `main` push.

How it works (`.github/workflows/ci.yml`):

1. The `python` job runs pytest with coverage, then reads the total with
   `coverage report --format=total` (the same total that `fail_under` checks) and exposes it as
   a job output.
2. The `coverage-badge` job runs **only on pushes to `main`, and only when the `python` job ran
   and succeeded**. It writes `coverage.json` (a shields.io endpoint file) and pushes it to the
   `badges` branch. The commit message names the source commit and the run ID.
3. On a push that changes no Python code, the `python` job is skipped by its path filter. The
   badge then keeps the last measured value, which is still the coverage of the current code.
4. The badge is green when the total meets `fail_under` (read from `pyproject.toml`) and red
   otherwise.

The `badges` branch was created with only a README. Until the first `main` run after this
change, the badge shows no value rather than a hand-written number.

### Other decisions, applied through the GitHub API or the web UI

| Decision | Applied as | Check |
|---|---|---|
| Keep "Allow auto-merge" on | Repository setting `allow_auto_merge: true` | `gh api repos/ibrahimayadi/goldenhour --jq .allow_auto_merge` |
| Require branches to be up to date before merging | Ruleset 28576708: `strict_required_status_checks_policy: true` | `gh api repos/ibrahimayadi/goldenhour/rulesets/28576708` |
| Enforce full SHA pinning for actions | Actions permissions: `sha_pinning_required: true`. All 23 `uses:` lines were already pinned to full SHAs, GitHub's own actions included | `gh api repos/ibrahimayadi/goldenhour/actions/permissions` |
| Pin the uv version in CI | Every `setup-uv` step sets `version`; a policy test keeps it equal to the Dockerfile and dev container | `tests/test_repository_policies.py` |
| Public project board | Project 1 visibility: public | `gh project view 1 --owner ibrahimayadi` |
| Board automation | Built-in workflows (web UI only, no API): see below | GraphQL `projectV2.workflows` |
| Repository topics | 13 topics describing the problem, data and tooling | `gh repo view --json repositoryTopics` |
| Close the M0 milestone | Milestone 1 closed (0 open, 7 closed) | `gh api repos/ibrahimayadi/goldenhour/milestones/1` |
| Keep Dependabot alert #1 open | No change; the owner decides after reviewing its details | Alert #1 state |

Board automation. The board tracks **issues**; pull requests reach it through their linked issue.

| Built-in workflow | Setting |
|---|---|
| Auto-add to project | Repository `goldenhour`, filter `is:issue is:open` |
| Item added to project | Issues → **Backlog** |
| Pull request linked to issue | Linked issue → **In review** |
| Item closed | → **Done** |
| Pull request merged | → **Done** (for PR items added by hand) |
| Item reopened | → **Backlog** |
| Auto-add sub-issues to project | On (GitHub's default) |
| Auto-close issue | **Off**: it would close an issue whenever its card is dragged to Done, even if the PR is not merged |

"In progress" is still set by hand when work on an issue starts. No built-in workflow covers it.

### Consequences

* Good, because the badge cannot show a number CI did not measure, and its history is auditable.
* Good, because up-to-date branches mean every merge was tested against the current `main`.
* Good, because SHA pinning is now a rule enforced by GitHub, not only a habit.
* Bad, because the `coverage-badge` job holds a `contents: write` token. It runs only on pushes
  to `main`, uses no third-party action, and the `main` ruleset still blocks direct pushes to
  `main`, so the token can only write other branches.
* Bad, because up-to-date branches cost one rebase per PR whenever `main` moves.
* Bad, because the badge depends on shields.io being reachable. The CI logs and the `badges`
  branch keep the numbers either way.

### Confirmation

* The `coverage-badge` job's first run on `main` after this change pushes `coverage.json`, with
  the run ID in the commit message.
* `test_uv_version_is_pinned_and_identical_everywhere` fails if any `setup-uv` step is unpinned
  or disagrees with the Dockerfile or dev container. It was mutation-checked by removing a pin
  and by changing the dev container's version.
* The settings in the table above were read back through the API after they were applied.

## Pros and Cons of the Options

### Hosted coverage service

* Good, because it adds per-line reports and PR comments.
* Bad, because it needs an account and, for uploads from `main`, a token: both require the
  owner's approval (CLAUDE.md rule 5) and add a third party.

### shields.io endpoint + `badges` branch

* Good, because there is no account and no token beyond the workflow's own `GITHUB_TOKEN`.
* Good, because each update is a commit linked to its source run.
* Bad, because it needs one job with `contents: write`.

### GitHub Pages

* Good, because the badge would be served from GitHub itself.
* Bad, because it needs `pages: write` and `id-token: write`, and it takes over the Pages site
  that the project might want later.

## More Information

* Issue #45; M0 report §5 (items 5–9), which this ADR resolves; ADR-0003 (release-please).
* Dependabot alert #1 is the same advisory as SECURITY.md's PYSEC-2026-2447.
