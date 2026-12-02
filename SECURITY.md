# Security policy

## Supported versions

Only the latest release and the `main` branch receive fixes.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's private
vulnerability reporting instead: open the repository's **Security** tab and choose
**Report a vulnerability**. You should receive a first answer within 7 days.

## Accepted advisories

`pip-audit` runs on pull requests, on every push to `main` and weekly
(`.github/workflows/security.yml`). It fails on **any** known vulnerability except the IDs
listed in that workflow's `ignore-vulns`. Each ignored ID must have its own section below,
with every field filled in.

The repository policy tests (`tests/test_repository_policies.py`) run on every PR, with no
path filter, and fail if:
- `ignore-vulns` lists an ID without a section here;
- a section here has no matching ignore;
- a field is empty;
- the locked version differs from the one documented;
- pip-audit is weakened by other means (`internal-be-careful-*` inputs or `continue-on-error`).

Accepted advisories are temporary: each one is removed as soon as its revisit condition is
met.

### PYSEC-2026-2447

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-2447](https://osv.dev/vulnerability/PYSEC-2026-2447) (aliases CVE-2025-69872, GHSA-w8v5-vhqr-4h9v) |
| Package | `diskcache` (PyPI) |
| Affected versions | All releases up to and including 5.6.3 (OSV range: introduced 0, last affected 5.6.3) |
| Version in `uv.lock` | 5.6.3 (the latest release on PyPI on 2026-12-02; no fixed version exists) |
| Dependency path | `dvc` → `dvc-data` → `diskcache`. `dvc` is in the `dev` dependency group. It is installed in development environments, CI and the Docker image (whose default command is `dvc repro`), but not in the API (M4 limits the API's runtime dependencies to fastapi, pydantic, numpy and lightgbm). |
| Issue | DiskCache serialises with Python `pickle` by default. An attacker with write access to the cache directory can achieve code execution when the cache is read. |
| Where the cache lives | DVC keeps its per-repository state (`hashes`, `links`) in diskcache stores under its *site cache directory*, **outside** the working copy by default. On Linux that is `/var/tmp/dvc/repo/<token>`; DVC creates the `repo` parent world-writable (mode 0777, no sticky bit), and the token is predictable. On Windows it is `C:\ProgramData\iterative\dvc\Cache\repo\<token>`. On a shared multi-user host, another local user could plant a pickle payload there that runs when the victim next runs `dvc`. |
| Mitigation in this repo | `make repro`, the Docker image and the dev container set `DVC_SITE_CACHE_DIR` to `.dvc/tmp/site-cache` inside the working copy (gitignored). Only someone who can already modify the project's code can then write the cache. |
| Why it is accepted | DVC runs for this project only in single-user or ephemeral environments: the owner's single-user workstation, GitHub-hosted runners, the single-user Docker container and Codespaces. In those, the remaining attack needs write access the attacker would not otherwise have. Do **not** run DVC for this project on a shared multi-user host without the mitigation above. |
| Accepted | 2026-12-02 by the owner (issue #41), temporarily |
| Revisit when | A patched `diskcache` exists. Signals: Dependabot alert #1 (GHSA-w8v5-vhqr-4h9v, open since 2026-12-02 with no patched version) shows a first patched version; Dependabot opens a security-update PR; or the locked-version policy test fails because `uv.lock` moved. Also revisit if `dvc` stops depending on `diskcache`, if the project needs to run on a shared host, or if the API ever depends on it. |

## Scope

GoldenHour is a research prototype. It has no user accounts and stores no personal data. In
scope: the API (`api/`), the website (`web/`), the CI/CD workflows and the dependency tree.
Out of scope: the accuracy of predictions. GoldenHour is **not** an operational dispatch
system and must not be used as one.
