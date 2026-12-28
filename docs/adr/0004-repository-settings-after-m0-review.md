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
new action, and its history doubles as a coverage log: one commit each time the measured total
changes.

How it works (`.github/workflows/ci.yml`):

1. The `python` job runs pytest with coverage, then reads the total with
   `coverage report --format=total`. That is the total, at the same precision (two decimals),
   that `fail_under` checks. It is exposed as a job output.
2. The `coverage-badge` job runs **only on pushes to `main`, and only when the `python` job ran
   and succeeded**. It writes `coverage.json` (a shields.io endpoint file) and pushes it to the
   `badges` branch. The commit message names the source commit and the run ID.
3. Below `fail_under`, pytest fails, so the `python` job fails and the badge is **not** updated.
   The failure shows on the CI badge instead. A published coverage badge therefore always meets
   the threshold, and it has a single colour.
4. If `main` has moved on by the time the job runs (for example, a manual re-run of an older
   run), the job publishes nothing, so an old total never overwrites a newer one.
5. When a push changes no Python code or tests, the `python` job is skipped by its path filter
   and the badge keeps the last measured value. This is normally the coverage of the current
   code. The exception: when two pushes land while CI is queued, GitHub cancels the older
   pending run, and the newer run's path filter compares only against the older push. A Python
   change can then go unmeasured until the next push that touches Python.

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
| Board automation | Built-in workflows (web UI only, no API): see below | GraphQL `projectV2.workflows` shows only each workflow's name and on/off state; the target statuses and the filter were checked in the web UI. Issue #45 moved to In review when PR #46 was opened. |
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

The `main` ruleset also contains GitHub's default "Require an additional approval for unattributed
Copilot pull requests" (`require_extra_approval_for_unattributed_changes: true`). GitHub enables
it on every new ruleset; it was already set when the ruleset was created in M0. It applies only to
pull requests that Copilot opens without a human author, which this repository does not use. It
was left unchanged.

### Consequences

* Good, because the badge is written only by CI, from a total CI measured, and each update is a
  commit naming its source run.
* Good, because up-to-date branches mean every merge was tested against the current `main`.
* Good, because SHA pinning is now a rule enforced by GitHub, not only a habit.
* Bad, because the `badges` branch is not protected by a ruleset. The owner, or any job with
  `contents: write`, could overwrite or force-push it. A ruleset on `badges` (no deletion, no
  force push) would close this; it is left as an open owner decision.
* Bad, because the `coverage-badge` job holds a `contents: write` token. It runs only on pushes
  to `main` and uses no third-party action. The `main` ruleset blocks it from writing `main`, but
  the token could write any other branch, tags and releases.
* Bad, because a failed publish marks that `main` CI run as failed, so the CI badge turns red
  even though `CI OK` passed. It never blocks a PR.
* Bad, because up-to-date branches cost one rebase per PR whenever `main` moves. Two cases need
  care:
  * **release-please PRs.** release-please pushes to its branch only when the release notes
    change, and `docs`, `chore`, `ci`, `test` and `build` commits do not change them. So a release
    PR will usually be behind `main` when it is time to merge. Before merging, click "Update
    branch". That is a push by a person, so the normal `pull_request` CI runs. See ADR-0003,
    Confirmation.
  * **Dependabot PRs.** Comment `@dependabot rebase` rather than pushing to the branch, so that
    Dependabot keeps maintaining the PR.
* Bad, because uv is pinned in six places: the Dockerfile, the dev container, three CI steps
  plus one Security step. When Dependabot bumps the uv image in the Dockerfile, the policy test
  fails until the same PR updates the dev container and every `setup-uv` step (CONTRIBUTING.md,
  "Updating uv").
* Bad, because the badge depends on shields.io being reachable. The CI logs and the `badges`
  branch keep the numbers either way.

### Confirmation

* The `coverage-badge` job's first run on `main` after this change pushes `coverage.json`, with
  the run ID in the commit message.
* `test_uv_version_is_pinned_and_identical_everywhere` fails if any `setup-uv` step, in any
  workflow (`*.yml` or `*.yaml`) or local composite action, is unpinned or disagrees with the
  Dockerfile or dev container. It was mutation-checked with each of those cases.
* `test_coverage_badge_job_keeps_its_security_properties` fails if the badge job runs outside
  pushes to `main`, gains a permission, uses a non-`actions/` action, interpolates an expression
  into its script, or becomes a dependency of `CI OK`. Each case was mutation-checked.
* SHA-pinning enforcement has so far run only on CI and Security. **Unconfirmed** until they next
  run: Release, Scorecard (a Docker action whose image is referenced by tag inside the action)
  and Dependabot's own workflows.
* The settings in the table above were read back through the API after they were applied,
  except where the table says otherwise.

### Amendment (2026-12-10, #98): "Reproduce the pipeline" as a required check

The owner decided at the M2 STOP that `ml-pipeline.yml`'s check becomes required, subject to
verification. A workflow skipped by path filtering leaves a required check pending, which would
block every pull request that does not touch the pipeline. So the workflow runs on every pull
request, and its `repro` job is skipped only when a change-detection job succeeds and finds no
pipeline file. If the detection fails, the job runs. A job skipped by its `if:` reports success.

Observed before the ruleset change: the job ran on #102, which changes the pipeline. The
docs-only draft #103 skipped it (comment on #102), but #103 ran the first version of the condition
(`needs.changes.outputs.pipeline == 'true'`, at `a6c5bdd`), before the fail-safe clause was added.
The policy tests pin the condition and the detection's wiring to it. The ruleset change is the
owner's.

Observed since, under the fail-safe condition (#120):

* A docs-only pull request skips the job: #166, run 52022230879.
* A failed detection runs it: #167, run 52096979872. The filter was broken on purpose in one commit
  of the pull request, which the next commit took back. The detection failed, the job started, and
  that next commit cancelled it.

Since #120, the policy tests also forbid `continue-on-error` on every step of the job, those of the
shared action included, and on the release build in the same way. The owner had them pin what leads
to the verdict too (2026-12-27): the job's checkout, the report step's settings and the lines that
record the check's exit status. The last step fails the job only on a recorded failure, so a lost
verdict would pass. Some edits stay unnoticed, for example a step before the report that restores the
committed files, or an early `exit 0` in the report step or the last step. A reviewer has to see
those.

Since #172, a push to `main` can skip the job for a second reason: it is proven to repeat its pull
request's passed run (ADR-0029). Nothing changes for pull requests.

Not yet observed: a docs-only pull request merging with the check required, and a release-please
pull request, whose runs need a maintainer's approval (STATUS).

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
* Bad, because it takes over the Pages site that the project might want later, and it needs
  either a write token (to publish from a branch) or `pages: write` with `id-token: write`
  (to deploy with Actions).

## More Information

* Issue #45; M0 report §5 (items 5–9), which this ADR resolves; ADR-0003 (release-please).
* Dependabot alert #1 is the same advisory as SECURITY.md's PYSEC-2026-2447.
