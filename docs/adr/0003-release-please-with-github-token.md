---
status: accepted
date: 2026-12-02
decision-makers: project owner (Ibrahim Ayadi), Claude Code
---

# Run release-please with the built-in `GITHUB_TOKEN` and dispatch CI on its PRs

## Context and Problem Statement

release-please opens a release PR from Conventional Commits on `main`. The `main` ruleset
requires the `CI OK` check on every PR, and nobody can bypass it. Two GitHub rules get in the way
of the built-in `GITHUB_TOKEN`:

1. GitHub Actions cannot open pull requests unless the repository setting "Allow GitHub Actions
   to create and approve pull requests" is on.
2. Events caused by `GITHUB_TOKEN` do not start new workflow runs, with the exception of
   `workflow_dispatch` and `repository_dispatch`. A release PR opened with `GITHUB_TOKEN`
   therefore gets no `pull_request` CI run, `CI OK` never reports, and the PR cannot be merged.

Which credential should release-please use, and how does its PR get CI?

## Decision Drivers

* The owner asked for `GITHUB_TOKEN` with minimum permissions, and no personal access token
  without explicit approval.
* The release PR must pass the same required check as every other PR (no ruleset bypass).
* As little manual work per release as possible.

## Considered Options

* `GITHUB_TOKEN`, with the Actions PR setting on and a `workflow_dispatch` of `ci.yml` on the
  release branch
* `GITHUB_TOKEN`, with the Actions PR setting on and the owner closing and reopening each
  release PR (a human event triggers CI)
* A GitHub App installation token (`actions/create-github-app-token`)
* A fine-grained personal access token

## Decision Outcome

Chosen option: "`GITHUB_TOKEN` with a dispatch of `ci.yml`". The owner picked this exact
option, mechanism included, on 2026-12-02 (issue #41). It needs no new credential and no
manual step. It also stays within least privilege: only the small dispatch job has
`actions: write`. The job that writes contents and PRs cannot create `workflow_dispatch`
events; with `contents: write` it could create `repository_dispatch` events, but no workflow
listens for them.

Implementation: `.github/workflows/release.yml` has two jobs. The first runs release-please.
The second runs only when a real release PR was created or updated (PR number > 0), and calls
`gh workflow run ci.yml --ref <release branch>`. `ci.yml` accepts `workflow_dispatch`.

### Consequences

* Good, because there is no long-lived secret to rotate or leak.
* Good, because the release PR is gated by the same `CI OK` check as any other PR.
* Bad, because the repository setting also lets workflows *approve* PRs. The ruleset requires
  no approvals and every workflow job declares narrow permissions, so this grants no extra
  merge power today. It must be revisited if required approvals are ever added.
* Bad, because a `release: published` event created with `GITHUB_TOKEN` does not trigger other
  workflows. Release artifacts (#14) must therefore be built in `release.yml` itself, keyed on
  the `release_created` output, not in a separate workflow. (Superseded on this point by
  ADR-0016, which the owner accepted at the M2 STOP on 2026-12-10: `release.yml` dispatches a
  separate workflow, `release-assets.yml`, because `workflow_dispatch` is the documented exception
  this ADR already uses for the release PR's CI. The rest of this ADR stands.)
* Uncertain until the first release PR. GitHub attaches a dispatched run's check results to
  the head commit, which is what the required check reads, but this cannot be shown before
  release-please opens its first PR. That happens after the first releasable commit is merged
  in M1 (`feat`, `fix`, `perf`, `revert` or a breaking change).

### Confirmation

The first release is v0.2.0, not v0.1.0 (the owner's decision, 2026-12-10, #100); #66 lists its
steps. This ADR is amended after that release with what actually worked. The evidence so far
already departs from the Context above: on release PR #50 the bot's `pull_request` runs exist
and await a maintainer's approval, and the dispatched `CI OK` did not show on the PR (STATUS,
"Unconfirmed until later").

When release-please opens its first PR, check that the PR shows a `CI OK` check from the
dispatched run and can be merged. Record the result in `docs/STATUS.md`. If `CI OK` is
**missing**, fall back to closing and reopening the PR by hand, and propose a GitHub App to the
owner. A PAT is never used without the owner's approval.

Since ADR-0004, the ruleset also requires branches to be up to date. A release PR that is merely
**behind `main`** is a different case and not a failure of this mechanism. release-please updates
its branch only when the release notes change, so click "Update branch" before merging: that
push comes from a person, so the normal `pull_request` CI runs.

## More Information

* GitHub Docs, "Triggering a workflow from a workflow": events from `GITHUB_TOKEN` do not create
  new workflow runs, except `workflow_dispatch` and `repository_dispatch`.
* release-please-action README, "GitHub Credentials" and "Other Actions on Release Please PRs".
