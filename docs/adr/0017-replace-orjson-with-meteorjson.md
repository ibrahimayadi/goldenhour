---
status: accepted
date: 2026-12-12
decision-makers: project owner (chose replacing orjson with meteorjson, and made pip-audit a required check, 2026-12-11; accepted, 2026-12-12); Claude Code (investigation and proposal, #109)
---

# Replace orjson with meteorjson, and audit exactly the locked dependencies as a required check

## Context and Problem Statement

`orjson` 3.13.0, the latest release, has four advisories with no fixed version:
PYSEC-2026-4403 to 4406. Two are heap overflows in `dumps`, one is a use-after-free in `loads`,
and one lets a colliding key take another key's name. A fifth CVE, CVE-2026-120505, is reserved
and unpublished. The maintainer's last reply to the reporters, on 26 August 2026, confirmed
nothing. Nothing in this project imports `orjson`, but four of its dependencies use it:
- DVC, through `dvc-data` and `sqltrie`;
- `mypy`;
- `jupyter_client`, when the EDA notebook runs.

The owner compared three options (#109; evidence in the git-ignored
`evidence/orjson-removal-2026-12-11/`). Excluding `orjson` alone breaks DVC: `sqltrie`'s fallback
to the standard `json` module cannot read DVC's persisted index, so `push`, `fetch`, `pull` and
`checkout` fail. The owner chose the replacement on 2026-12-11.

Replacing it raised a second problem: pip-audit no longer audited what the lock installs. The
pinned action (`pypa/gh-action-pip-audit` v1.1.0, its latest release) reinstalls the exported
list with pip, which resolves it again. Its `no-deps` input does not stop that in pip-audit
2.10. pip then puts back the excluded `orjson` and skips every package whose environment marker
does not match the Linux runner. That is three packages today, among them `pywin32`, which the
owner's Windows machine installs.

## Decision Drivers

* No package with a known vulnerability in the lock without a documented reason (SECURITY.md).
* DVC must keep working: CI and the release workflow run the pipeline through it.
* The audit must see exactly what the lock installs, on every platform.
* Renaming the package must not hide advisories against the code it inherits.
* A dependency on a fork must have an end date and a way out.

## Considered Options

* A. Keep `orjson` and accept the four advisories (#107, PR #108; closed as superseded on
  2026-12-12).
* B. Exclude `orjson` with nothing in its place.
* C. Exclude `orjson` and install `meteorjson[orjson]`, Trail of Bits' fork, through its import
  hook.
* D. Exclude `orjson` and patch `sqltrie`'s fallback ourselves.

For the audit:
* E1. Keep the action at v1.1.0.
* E2. Pin the action to a commit on its unreleased `main`, which has `disable-pip` and `locked`
  inputs.
* E3. Pass `--disable-pip` through v1.1.0's `internal-be-careful-extra-flags` input.
* E4. Run pip-audit directly, installed from `uv.lock`, on a `requirements.txt` export with
  `--disable-pip`.
* E5. Run pip-audit directly, installed from `uv.lock`, on a `pylock.toml` export with
  `--locked --strict`.

## Decision Outcome

Chosen options: C and E5.

C is the only option that removes the vulnerable code and keeps DVC working. Its fixes are
verified here, not taken from its changelog. For each of the four advisories:
- the code the advisory cites was compared between `orjson` 3.13.0 and `meteorjson` 3.13.0;
- a trigger was run against both libraries.

`orjson` 3.13.0 failed all four triggers:
- 4403: it returned `{'admin': True}`;
- 4404 and 4406: it crashed, with heap corruption or an access violation, in 5 of 5 runs each;
- 4405: it decoded a released `memoryview`.

`meteorjson` passed all four, in every run. The same holds for CERT/CC's NumPy float64 overflow,
which is probably the unpublished CVE.

E5 audits every package version the lock pins, without pip, re-resolution or marker evaluation.
pip-audit itself comes from `uv.lock`, so it is pinned and hash-checked. `--strict` fails the job
when a package cannot be audited, instead of skipping it.

A second step audits `orjson` at the fork's base version, against both PyPI's and OSV's advisory
data, because Dependabot no longer watches `orjson` either. It ignores only the IDs SECURITY.md
documents as verified fixed, so any new advisory against the inherited code fails the job.

The policy tests pin the audit's commands, and allow only the settings the job uses: a
workflow-level `defaults` or `env`, a step's `working-directory` or a checkout `ref` could
otherwise change what the commands audit without changing their text.

### pip-audit as a required check

This part has been in effect since 2026-12-11, before the rest was accepted. That day the owner had
`pip-audit` added to the required status checks of the `main` ruleset, beside "CI OK", both from
GitHub Actions: "The security benefit outweighs the operational inconvenience." Until then, a
failing audit blocked no merge. Nothing else in the ruleset changed: no actor can bypass it, and
a branch must be up to date with `main` to merge. Making it required changed no workflow file.
The check is named after the job, `pip-audit`, and the policy test pins that name, so a rename
fails the test instead of leaving a required check that never reports.

A result belongs to the commit it ran on and does not change when an advisory is published
later. A pull request that passed before then still shows a pass, and only a move of `main`
forces it to update. So before merging a pull request whose audit ran on an earlier day, rerun
its Security run (`gh run rerun <run-id>`). The push and weekly runs on `main` find what slips
through, after it has merged.

A pull request whose own audit fails cannot merge until the cause is handled:

1. **A fixed version exists.** Update the package in `uv.lock`, in a pull request of its own if
   the failing one is unrelated. If another package's bounds keep the fix out of the lock, it is
   item 2.
   *One exception, decided by the owner on 2026-12-28:* Pillow stays at 13.0.0 even once the version
   that fixes CVE-2026-137940 is released. The advisory stays accepted as in item 2, and its section
   in SECURITY.md gives the reason and the conditions for coming back to it. This is no general rule:
   any other case is a new decision of the owner.
2. **No fix in the lock.** The owner decides whether to accept the advisory.
   - If accepted, one pull request adds the ID to `ACCEPTED_ADVISORIES` in `security.yml` and a
     section to SECURITY.md's "Accepted advisories", every field filled in, the revisit condition
     included. The policy tests check both. That pull request passes the audit itself, and the
     others pass once updated from `main`. Rerunning their old runs does not help: a rerun
     reuses its original merge commit, with the old list.
   - If not accepted, the package is removed or replaced first.
3. **A new advisory against `orjson`** (the fork-base step). Assess it for `meteorjson`.
   - If it is verified as fixed, add a section under SECURITY.md's "Advisories inherited from
     orjson" ("Yes, verified.") and add the ID to `ASSESSED_ADVISORIES`.
   - If not, it is an unfixed vulnerability in the lock, and the owner decides, using the exits
     below. `ACCEPTED_ADVISORIES` cannot carry it, since the main audit never sees `orjson` IDs.
     Accepting it for a time would put the ID in `ASSESSED_ADVISORIES`, with a section saying it
     is not fixed, and change the policy test that requires "Yes, verified." in the same pull
     request.
4. **A package that cannot be audited.** `--strict` fails on a package or version that PyPI does
   not know, such as a git or URL dependency. This is neither an advisory nor an outage: fix the
   lock. `--strict` is not relaxed without an ADR.
5. **An outage** of PyPI (advisory data or package downloads), of OSV, of GitHub Actions, or of
   the download of uv (Astral's mirror, with GitHub Releases as fallback). The check fails or
   never reports. This is not an advisory, and nothing is
   accepted.
   - Once the service is back, rerun the failed job (`gh run rerun <run-id> --failed`). If no run
     exists, start one with a new `pull_request` event: "Update branch", a new push, or closing
     and reopening the pull request. Only a passing run satisfies the rule.
   - During a GitHub Actions outage, wait: "CI OK" cannot report either.
   - During a PyPI or OSV outage, if a merge cannot wait, only the owner, or someone acting on
     their explicit authorisation, may lift the requirement from the ruleset. STATUS records it,
     with the dates and the pull requests merged meanwhile. The requirement is restored
     afterwards, and the Security workflow is dispatched on `main` to audit what merged.

The job stops at its first failing step, so a failing audit of the locked set hides the fork-base
step's result, and fixing one advisory can reveal another. Every pull request meant to unblock
the others must pass the whole job, so advisories found together are handled in one pull request.

Release pull requests (ADR-0003) need a passing `pip-audit` too. ADR-0003 dispatches only
`ci.yml` for them because "CI OK" was then the only required check. Their `pull_request` runs
wait for a maintainer's approval (observed on #50, whose runs are `action_required`; #66). So the
Security workflow's run on the release pull request is approved, or the workflow is dispatched on
the release branch (`gh workflow run security.yml --ref <branch>`). Whether a dispatched run
satisfies the pull request's required check is the open question #66 already tracks for
"CI OK"; since 2026-12-12, #66's steps 1, 5 and 7 include `pip-audit`.

### Consequences

* Good, because no package in the lock has a known, unassessed vulnerability: `orjson` is gone,
  and the audit, run as committed, passes.
* Good, because the audit now covers all 184 third-party packages in the lock, including the
  three platform-specific ones the old audit skipped on Linux. Eight deliberately weakened or
  injected variants all fail, for example a vulnerable Linux-only package, `orjson` put back, a
  version PyPI lacks, or the fork base's OSV query with an assessed ID dropped.
* Good, because the failure mode is safe, though not loud. If the hook does not load
  (`python -S`, or a tool that imports `orjson` before `site` runs), no vulnerable copy is
  installed to fall back to. `import orjson` fails, and each of the four users silently uses the
  standard `json` module instead; for DVC, transfers then fail (`AttributeError` in `sqltrie`).
  `test_every_orjson_user_gets_meteorjson` catches a hook that does not load.
* Bad, because the project now depends on a fork that Trail of Bits maintains only until
  2027-05-31, with no promised hand-over.
* Bad, because the hook runs in every Python process of the environment. Another import hook
  could interfere with it, and a dependency could rely on an `orjson` API that `meteorjson` 3.13
  lacks. The four users work today; the tests check them.
* Bad, because neither the main audit nor Dependabot can see `orjson` advisories, since advisory
  databases file them under `orjson`. The fork-base step covers this, but only for advisories that
  name the fork's base version.
* Good, because a pull request whose own audit fails cannot merge: `pip-audit` is a required
  check.
* Bad, for the same reason: a new advisory with no fix, or an outage, holds back each pull request
  whose audit meets it, until it is handled as above.
* Bad, because a pass is not re-checked when an advisory is published later. The rerun before
  merging and the runs on `main` cover this only in part.
* Neutral: the pip-audit job no longer writes a summary table to the run page; its log shows the
  result.

### Confirmation

* `tests/test_orjson_replacement.py`:
  - `orjson` is not installed;
  - `import orjson` gives `meteorjson` in new processes, isolated ones included;
  - each of the four users gets `meteorjson`;
  - DVC's index round-trips;
  - `push`, `fetch`, `checkout` and `pull` work through a local remote;
  - the triggers for 4403, 4404, 4405, 4406 and the NumPy flaw give correct results.

  With `orjson` 3.13.0 installed, 12 of its 14 tests fail. With `orjson` excluded and
  nothing in its place, 13 fail, the DVC tests among them.
* `tests/test_repository_policies.py` fails if:
  - `uv.lock` contains `orjson` or loses the exclusion;
  - the audit's steps, commands or settings differ from the reviewed ones, or the workflow stops
    running on every pull request;
  - an ignored ID has no section in SECURITY.md, or a section has no ignore;
  - an inherited flaw is not "Yes, verified." as fixed;
  - the documented versions differ from the lock and the workflow, or `meteorjson`'s version
    stops matching its fork base.

  Twenty-eight deliberate weakenings of the workflow, SECURITY.md and `uv.lock` were tried, each
  bypass found in review among them (workflow `defaults` and `env`, a step's `working-directory`,
  a checkout `ref`, a container); all 28 fail a test. An earlier round showed that the fork-base
  audit could ignore a flaw `meteorjson` does not fix, which is why an inherited flaw must be
  "Yes, verified." as fixed.
* The ruleset requires `pip-audit`. On 2026-12-11, after the change, the branch's effective rules
  listed "CI OK" and `pip-audit`, and GitHub marked both as required on pull requests. To check:
  `gh api repos/ibrahimayadi/goldenhour/rulesets/28576708 --jq '.rules[] | select(.type ==
  "required_status_checks")'`.

### Reassessment and exit

Reassess at every milestone STOP, and whenever:
- either pip-audit step fails;
- `orjson` publishes a release after 3.13.0;
- `meteorjson` publishes a release;
- `dvc-data` or `sqltrie` drop `orjson` (treeverse/dvc-data#688, treeverse/sqltrie#103);
- CVE-2026-120505 is published.

The last date to decide is 2027-05-01, a month before maintenance ends.

Exits, in order of preference:
1. A fixed `orjson` release:
   - remove the exclusion, `meteorjson` and the fork-base step;
   - keep the audit procedure;
   - check the new release against the four advisories and the NumPy flaw first.
2. `dvc-data` and `sqltrie` no longer need `orjson`: remove `meteorjson`, and keep the exclusion
   while `orjson` is unfixed. `mypy` and `jupyter_client` fall back to the standard library;
   both were checked to work without `orjson`.
3. Neither by 2027-05-01: choose among
   - a fixed `sqltrie` fallback, contributed upstream or carried as a patch (option D);
   - Trail of Bits extending maintenance;
   - another maintained library, if DVC adopts one.

   Trail of Bits recommends migrating to the standard `json` module or to `jiter`. It named
   `jiter` in place of `pydantic_core` in an update of 2026-12-11.

### Amendment (2026-12-30, issue #68): the import hook is gone

`dvc-data` (since 3.18.4) and `sqltrie` (since 0.13.0) import `meteorjson` themselves, and DVC 3.68.0
requires such versions. With the update to it, `meteorjson-orjson` left the lock. This is half of exit 2:

* No import hook runs in the environment any more, so the second "Bad" consequence above no longer
  applies. `import orjson` fails. `mypy` and `jupyter_client` use Python's own `json`.
* `orjson` stays excluded while it is unfixed, and the audit of the fork's base stays.
* `meteorjson` stays, now as a dependency of DVC, not of this project. So the date to decide,
  2027-05-01, stays too. The choice is easier: `sqltrie`'s fallback to Python's `json` no longer calls
  `json.load` on a string, the cause of the failures under option B. Tried once by hand on 2026-12-30:
  with `meteorjson` made impossible to import, `push`, `fetch`, `checkout` and `pull` worked through a
  local remote.
* `tests/test_orjson_replacement.py` now checks that `orjson` cannot be imported, that DVC's two packages
  use `meteorjson`, and that the two others do without. The transfer tests are unchanged. The tests of the
  five flaws use the same inputs, and call `meteorjson` by its own name.

So these statements above describe the time before the update: `test_every_orjson_user_gets_meteorjson` and
the counts of failing tests under "Confirmation", and the reassessment when DVC's packages drop `orjson`. That
happened. The condition is now that they drop `meteorjson` (SECURITY.md, which holds the current list).

## Pros and Cons of the Options

### A. Keep `orjson` and accept the advisories

* Good, because nothing changes; DVC is unaffected.
* Bad, because the vulnerable code stays installed, with no end date: its maintainer does not
  respond.

### B. Exclude `orjson` with nothing in its place

* Good, because no third-party fork is needed; `dvc-data`, `mypy` and `jupyter_client` fall back
  to the standard library.
* Bad, because `sqltrie`'s fallback calls `json.load` on a string, so DVC's `push`, `fetch`,
  `pull` and `checkout` fail. The project's tests did not notice, because none transfers DVC
  data; that test now exists. Homebrew's DVC formula did this on 2026-12-11.

### C. Exclude `orjson`, install `meteorjson[orjson]`

* Good, because the four advisories and the NumPy flaw are fixed (verified), and every user
  works unchanged.
* Good, because the packages are published by trusted publishing from `trailofbits/meteorjson`.
  The fork's licence (MPL-2.0 AND (Apache-2.0 OR MIT)) is orjson's.
* Bad, because the fork is young (first release 2026-12-09) and time-boxed. The import hook is
  global to the environment.

### D. Exclude `orjson` and patch `sqltrie`

* Good, because no JSON library is replaced and all four users would use the standard library.
* Bad, because the project would carry a patch to a dependency's internals until upstream fixes
  it, and that path was not tested. It stays the fallback for exit 3.

### E1. The action at v1.1.0

* Bad, because it re-resolves with pip: `orjson` comes back and the audit fails on it, while
  packages for other platforms are never audited.

### E2. The action pinned to an unreleased commit

* Good, because its `main` has `disable-pip` and `locked` inputs.
* Bad, because that code has not been released since v1.1.0 (2024-08-08). It still installs
  pip-audit unpinned at run time (`pip-audit ~= 2.0, >= 2.5.6`). Dependabot cannot propose
  updates for an untagged commit.

### E3. `internal-be-careful-extra-flags`

* Bad, because the action marks the input internal, and the policy tests forbid it for that
  reason.

### E4. `requirements.txt` with `--disable-pip`

* Good, because no pip resolution is involved.
* Bad, because pip-audit evaluates environment markers and silently skips what does not match the
  runner. A vulnerable package injected with a Linux-only marker passed unnoticed on Windows.

### E5. `pylock.toml` with `--locked --strict` (chosen)

* Good, because pip-audit audits every listed version as written, with no pip and no markers.
  Its own version and dependencies are locked and audited, and Dependabot updates them.
* Bad, because the policy test pins shell commands, which is stricter and more verbose than
  pinning action inputs.

## More Information

* Issue #109; the alternative was #107 and PR #108, closed as superseded on 2026-12-12 (#108's
  branch is kept).
* SECURITY.md, "Advisories inherited from orjson": each flaw, the evidence, the unpublished CVE
  and what remains unknown.
* Trail of Bits' disclosure:
  <https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/>.
* CERT/CC VU#691395: <https://kb.cert.org/vuls/id/691395>.
* Evidence, git-ignored and kept by the owner, in `evidence/meteorjson-pr-2026-12-11/`:
  - the source diffs;
  - the trigger scripts and their output;
  - the audit's negative checks;
  - the policy mutations;
  - the regression tests run in three environments.
