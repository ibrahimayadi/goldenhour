# Security policy

## Supported versions

Only the latest release and the `main` branch receive fixes.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's private
vulnerability reporting instead: open the repository's **Security** tab and choose
**Report a vulnerability**. You should receive a first answer within 7 days.

## Accepted advisories

`pip-audit` runs on every pull request and weekly (`.github/workflows/security.yml`). It
fails on **any** known vulnerability except the IDs listed in that workflow's `ignore-vulns`.
Each ignored ID must have its own section below with every field filled in. A test
(`tests/test_repository_policies.py`) fails if `ignore-vulns` contains an ID without one, so
an advisory cannot be suppressed silently. Accepted advisories are temporary: each one is
removed as soon as its revisit condition is met.

### PYSEC-2026-2447

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-2447](https://osv.dev/vulnerability/PYSEC-2026-2447) (aliases CVE-2025-69872, GHSA-w8v5-vhqr-4h9v) |
| Package | `diskcache` (PyPI) |
| Affected versions | All releases up to and including 5.6.3 (OSV range: introduced 0, last affected 5.6.3) |
| Version in `uv.lock` | 5.6.3, the latest release on PyPI on 2026-12-02; no fixed version exists |
| Dependency path | `dvc` → `dvc-data` → `diskcache`. `dvc` is in the `dev` dependency group: pipeline tooling, not shipped in any runtime |
| Issue | DiskCache serialises with Python `pickle` by default. An attacker with write access to the cache directory can achieve code execution when the cache is read. |
| Why it is accepted | The cache is DVC's local cache inside the project's working copy. Anyone who can write there can already change the code that runs, so the advisory adds no new attack path. `diskcache` will not be a runtime dependency of the API: M4 limits the API's runtime dependencies to fastapi, pydantic, numpy and lightgbm. |
| Accepted | 2026-12-02 by the owner (issue #41), temporarily |
| Revisit when | A fixed `diskcache` release exists, `dvc` stops depending on it, or the API ever depends on it. Dependabot proposes the version update. |

## Scope

GoldenHour is a research prototype. It has no user accounts and stores no personal data. In
scope: the API (`api/`), the website (`web/`), the CI/CD workflows and the dependency tree.
Out of scope: the accuracy of predictions. GoldenHour is **not** an operational dispatch
system and must not be used as one.
