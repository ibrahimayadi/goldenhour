---
status: accepted
date: 2026-12-02
decision-makers: project owner, Claude Code
---

# M0 bootstrap: what the skeleton contains, and where it differs from the spec

## Context and Problem Statement

Milestone M0 asks for a repository skeleton with all root files, CI green on the skeleton,
templates, pre-commit, a dev container and Claude Code configuration. Several items in the
specification describe components that do not exist yet (the API, the website, the DVC stages)
or that clash with current tooling. Should the skeleton contain placeholders for everything, or
only what can be built and tested now?

## Decision Drivers

* Project rule: "When in doubt, do less but do it properly." No dead code and no feature that
  cannot be tested.
* CI must be green on the skeleton and must not pass vacuously on fake jobs.
* "Reality beats the spec": deviations must be recorded.

## Considered Options

* Scaffold every component now (empty Next.js app, empty FastAPI app, stub workflows).
* Scaffold only what can be built and tested now, and add each component in its milestone.

## Decision Outcome

Chosen option: "scaffold only what can be built and tested now". Concretely:

1. **Python workspace only.** The uv workspace has one member, `ml/` (package `goldenhour`).
   `api/` joins the workspace in M4 and `web/` (pnpm) in M5. The `make api`, `make web` and
   `make e2e` targets exist but fail with a clear message until then.
2. **Workflows added with the component they test.** M0 ships `ci.yml`, `security.yml`,
   `scorecard.yml` and `release.yml`. `ml-pipeline.yml` arrives with the first DVC stage (M1/M2),
   `e2e.yml` with the website (M5), `retrain.yml` and `uptime.yml` with production (M6). The
   TypeScript CI job, the CodeQL `javascript-typescript` language and the npm Dependabot entry
   are added in M5.
3. **OpenSSF Scorecard in its own workflow** (`scorecard.yml`) rather than inside
   `security.yml`. Scorecard's publishing mode places restrictions on the workflow that runs
   it; keeping it separate avoids constraining the other security jobs.
4. **No Prettier pre-commit hook yet.** The `mirrors-prettier` pre-commit repository is archived;
   Prettier will run from `web/`'s own pinned `devDependencies` once that package exists (M5).
5. **`ml/configs/features_allowlist.yaml` and its enforcement test are M1 deliverables**, built
   together with the feature code, so the test checks real feature columns.
6. **Release artifacts.** `release.yml` runs release-please now; attaching model and metrics
   artifacts to releases is added when those artifacts exist (M2).

### Consequences

* Good, because every component in the repository is exercised by CI, including a Docker job
  that builds the image and runs its default command. The exception is the dev container,
  which CI does not build; it is checked by opening a Codespace whenever it changes.
* Good, because each later milestone's PR shows the component and its CI together.
* Bad, because the skeleton does not yet show the final directory layout; the README's
  "Project structure" section explains which milestone adds each directory.

### Confirmation

The M0 STOP summary in `docs/STATUS.md` lists these items; the issues for M1–M7 carry the
deferred work in their acceptance criteria.

## More Information

* `docs/PROJECT_SPEC.md` sections 7 and 9.
* OpenSSF Scorecard action: <https://github.com/ossf/scorecard-action>
