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

**The locked dependency tree has known vulnerabilities that are not fixed.** These are accepted,
each reassessed at every milestone STOP:

| Package | Locked version | Advisories | Patched release | Accepted |
|---|---|---|---|---|
| `diskcache` | 5.6.3 | PYSEC-2026-2447 | none | 2026-12-02 (#41) |
| `orjson` | 3.13.0 | PYSEC-2026-4403, PYSEC-2026-4404, PYSEC-2026-4405, PYSEC-2026-4406 | none | 2026-12-11 (#107) |

Both reach the project only through DVC, which the API does not use.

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

### PYSEC-2026-4403

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4403](https://osv.dev/vulnerability/PYSEC-2026-4403) (aliases CVE-2026-111182, GHSA-8w9h-qcf8-jg86) |
| Package | `orjson` (PyPI) |
| Affected versions | 2.0.10 up to and including 3.13.0 (OSV range: introduced 2.0.10, last affected 3.13.0) |
| Version in `uv.lock` | 3.13.0 (the latest release on PyPI on 2026-12-11; no fixed version exists) |
| Dependency path | `dvc` → `dvc-data` → `orjson`, and `dvc` → `dvc-data` → `sqltrie` → `orjson`, both only on CPython (`uv tree --invert --package orjson`). `dvc` is in the `dev` dependency group. It is installed in development environments, CI and the Docker image, but not in the API (M4 limits the API's runtime dependencies to fastapi, pydantic, numpy and lightgbm). No project code imports `orjson`. |
| Used by | DVC internals only. `dvc-data` stores its file-hash state with it (`dvc_data/hashfile/state.py`, through `dvc_data/json_compat.py`), and `sqltrie` stores DVC's data index with it (`sqltrie/serialized.py`). Both fall back to the standard library's `json` when `orjson` is not installed (read in dvc-data 3.18.3 and sqltrie 0.12.0). |
| Issue | `orjson.loads()` caches object keys by a 64-bit hash and, on a collision, reuses the cached key without comparing the strings. A crafted key can make the decoder assign a value to the wrong field, in the same document or in a later one decoded by the same process. |
| Upstream status | Disclosed on 2026-12-10 by Trail of Bits and OpenAI ([post](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/)). There is no patched release, and the disclosure says the maintainer has not fixed the reports and recommends migrating away from `orjson`. OSV gives no severity score; the disclosure calls the vulnerabilities critical. It also warns that older versions may be affected, so downgrading is not a fix. |
| Exposure in this project | What reaches `orjson` is DVC's own metadata about the project's files (paths, sizes, modification times, hashes), from the working copy, the DVC cache and a DVC remote. No remote is configured yet; the planned DagsHub remote can be changed only by that repository's writers (#67). To control that metadata, an attacker needs write access to the project, its cache or its remote, which already allows running code through the commands in `dvc.yaml`. DVC runs for this project only in single-user or ephemeral environments (the same list as PYSEC-2026-2447). The API does not use DVC. Here a collision could only make DVC misread its own cached metadata. Nothing in the project uses JSON for an access decision. |
| Why it is accepted | No fixed release exists. The alternatives are leaving pip-audit red, which blocks every merge, or removing `orjson` from the environment (not yet evaluated; a separate decision for the owner). The exposure above is limited to people who can already change the project. |
| Accepted | 2026-12-11 by the owner (issue #107), temporarily |
| Revisit when | At every milestone STOP (STATUS records the result) and as soon as any of these happens: a patched `orjson` release exists (check PyPI and the advisory's OSV entry; GitHub had opened no Dependabot alert for its GHSA alias on 2026-12-11); the locked-version policy test fails because `uv.lock` moved `orjson`; `dvc-data` or `sqltrie` stop requiring it; `orjson` is removed from the environment; or anything other than DVC starts using it. Remove this exception, restoring normal auditing, once a fixed version is locked and verified and pip-audit passes without the ignore. |

### PYSEC-2026-4404

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4404](https://osv.dev/vulnerability/PYSEC-2026-4404) (aliases CVE-2026-111186, GHSA-gxwc-9pfr-x84p) |
| Package | `orjson` (PyPI) |
| Affected versions | 3.12.0 and 3.13.0 (OSV lists these versions and no range) |
| Version in `uv.lock` | 3.13.0 (the latest release on PyPI on 2026-12-11; no fixed version exists) |
| Dependency path | `dvc` → `dvc-data` → `orjson`, and `dvc` → `dvc-data` → `sqltrie` → `orjson`, both only on CPython (`uv tree --invert --package orjson`). `dvc` is in the `dev` dependency group. It is installed in development environments, CI and the Docker image, but not in the API (M4 limits the API's runtime dependencies to fastapi, pydantic, numpy and lightgbm). No project code imports `orjson`. |
| Used by | DVC internals only. `dvc-data` stores its file-hash state with it (`dvc_data/hashfile/state.py`, through `dvc_data/json_compat.py`), and `sqltrie` stores DVC's data index with it (`sqltrie/serialized.py`). Both fall back to the standard library's `json` when `orjson` is not installed (read in dvc-data 3.18.3 and sqltrie 0.12.0). |
| Issue | `orjson.dumps()`, serialising a list or tuple in its default compact format, can write numbers past the end of its output buffer when strings use up the space reserved for them. An attacker who controls the list's contents can crash the process, leak memory from an earlier request into the output, and possibly execute code. |
| Upstream status | Disclosed on 2026-12-10 by Trail of Bits and OpenAI ([post](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/)). There is no patched release, and the disclosure says the maintainer has not fixed the reports and recommends migrating away from `orjson`. OSV gives no severity score; the disclosure calls the vulnerabilities critical. It also warns that older versions may be affected, so downgrading is not a fix. |
| Exposure in this project | What reaches `orjson` is DVC's own metadata about the project's files (paths, sizes, modification times, hashes), from the working copy, the DVC cache and a DVC remote. No remote is configured yet; the planned DagsHub remote can be changed only by that repository's writers (#67). To control that metadata, an attacker needs write access to the project, its cache or its remote, which already allows running code through the commands in `dvc.yaml`. DVC runs for this project only in single-user or ephemeral environments (the same list as PYSEC-2026-2447). The API does not use DVC. |
| Why it is accepted | No fixed release exists. The alternatives are leaving pip-audit red, which blocks every merge, or removing `orjson` from the environment (not yet evaluated; a separate decision for the owner). The exposure above is limited to people who can already change the project. |
| Accepted | 2026-12-11 by the owner (issue #107), temporarily |
| Revisit when | At every milestone STOP (STATUS records the result) and as soon as any of these happens: a patched `orjson` release exists (check PyPI and the advisory's OSV entry; GitHub had opened no Dependabot alert for its GHSA alias on 2026-12-11); the locked-version policy test fails because `uv.lock` moved `orjson`; `dvc-data` or `sqltrie` stop requiring it; `orjson` is removed from the environment; or anything other than DVC starts using it. Remove this exception, restoring normal auditing, once a fixed version is locked and verified and pip-audit passes without the ignore. |

### PYSEC-2026-4405

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4405](https://osv.dev/vulnerability/PYSEC-2026-4405) (aliases CVE-2026-111189, GHSA-xx49-6mph-j9xm) |
| Package | `orjson` (PyPI) |
| Affected versions | 3.5.0 up to and including 3.13.0 (OSV range: introduced 3.5.0, last affected 3.13.0) |
| Version in `uv.lock` | 3.13.0 (the latest release on PyPI on 2026-12-11; no fixed version exists) |
| Dependency path | `dvc` → `dvc-data` → `orjson`, and `dvc` → `dvc-data` → `sqltrie` → `orjson`, both only on CPython (`uv tree --invert --package orjson`). `dvc` is in the `dev` dependency group. It is installed in development environments, CI and the Docker image, but not in the API (M4 limits the API's runtime dependencies to fastapi, pydantic, numpy and lightgbm). No project code imports `orjson`. |
| Used by | DVC internals only. `dvc-data` stores its file-hash state with it (`dvc_data/hashfile/state.py`, through `dvc_data/json_compat.py`), and `sqltrie` stores DVC's data index with it (`sqltrie/serialized.py`). Both fall back to the standard library's `json` when `orjson` is not installed (read in dvc-data 3.18.3 and sqltrie 0.12.0). |
| Issue | `orjson.loads()` reads a C-contiguous `memoryview` without checking that it has not been released. Passing a released view reads freed memory: a crash, or data from another request. |
| Upstream status | Disclosed on 2026-12-10 by Trail of Bits and OpenAI ([post](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/)). There is no patched release, and the disclosure says the maintainer has not fixed the reports and recommends migrating away from `orjson`. OSV gives no severity score; the disclosure calls the vulnerabilities critical. It also warns that older versions may be affected, so downgrading is not a fix. |
| Exposure in this project | What reaches `orjson` is DVC's own metadata about the project's files (paths, sizes, modification times, hashes), from the working copy, the DVC cache and a DVC remote. No remote is configured yet; the planned DagsHub remote can be changed only by that repository's writers (#67). To control that metadata, an attacker needs write access to the project, its cache or its remote, which already allows running code through the commands in `dvc.yaml`. DVC runs for this project only in single-user or ephemeral environments (the same list as PYSEC-2026-2447). The API does not use DVC. The callers above pass `str` (dvc-data, from its state store) or `bytes` (sqltrie, from SQLite), never a `memoryview`, so this path is not reached as DVC uses `orjson` today. |
| Why it is accepted | No fixed release exists. The alternatives are leaving pip-audit red, which blocks every merge, or removing `orjson` from the environment (not yet evaluated; a separate decision for the owner). The exposure above is limited to people who can already change the project. |
| Accepted | 2026-12-11 by the owner (issue #107), temporarily |
| Revisit when | At every milestone STOP (STATUS records the result) and as soon as any of these happens: a patched `orjson` release exists (check PyPI and the advisory's OSV entry; GitHub had opened no Dependabot alert for its GHSA alias on 2026-12-11); the locked-version policy test fails because `uv.lock` moved `orjson`; `dvc-data` or `sqltrie` stop requiring it; `orjson` is removed from the environment; or anything other than DVC starts using it. Remove this exception, restoring normal auditing, once a fixed version is locked and verified and pip-audit passes without the ignore. |

### PYSEC-2026-4406

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4406](https://osv.dev/vulnerability/PYSEC-2026-4406) (aliases CVE-2026-120506, GHSA-x24x-6cph-g679) |
| Package | `orjson` (PyPI) |
| Affected versions | 3.10.6 up to and including 3.13.0, and some 3.8.4–3.8.9 wheels (OSV ranges: introduced 3.8.4, last affected 3.8.9; introduced 3.10.6, last affected 3.13.0) |
| Version in `uv.lock` | 3.13.0 (the latest release on PyPI on 2026-12-11; no fixed version exists) |
| Dependency path | `dvc` → `dvc-data` → `orjson`, and `dvc` → `dvc-data` → `sqltrie` → `orjson`, both only on CPython (`uv tree --invert --package orjson`). `dvc` is in the `dev` dependency group. It is installed in development environments, CI and the Docker image, but not in the API (M4 limits the API's runtime dependencies to fastapi, pydantic, numpy and lightgbm). No project code imports `orjson`. |
| Used by | DVC internals only. `dvc-data` stores its file-hash state with it (`dvc_data/hashfile/state.py`, through `dvc_data/json_compat.py`), and `sqltrie` stores DVC's data index with it (`sqltrie/serialized.py`). Both fall back to the standard library's `json` when `orjson` is not installed (read in dvc-data 3.18.3 and sqltrie 0.12.0). |
| Issue | `orjson.dumps()`, serialising nested arrays in its default compact format, can write `]` past the end of its output buffer and corrupt the heap. |
| Upstream status | Disclosed on 2026-12-10 by Trail of Bits and OpenAI ([post](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/)). There is no patched release, and the disclosure says the maintainer has not fixed the reports and recommends migrating away from `orjson`. OSV gives no severity score; the disclosure calls the vulnerabilities critical. It also warns that older versions may be affected, so downgrading is not a fix. |
| Exposure in this project | What reaches `orjson` is DVC's own metadata about the project's files (paths, sizes, modification times, hashes), from the working copy, the DVC cache and a DVC remote. No remote is configured yet; the planned DagsHub remote can be changed only by that repository's writers (#67). To control that metadata, an attacker needs write access to the project, its cache or its remote, which already allows running code through the commands in `dvc.yaml`. DVC runs for this project only in single-user or ephemeral environments (the same list as PYSEC-2026-2447). The API does not use DVC. |
| Why it is accepted | No fixed release exists. The alternatives are leaving pip-audit red, which blocks every merge, or removing `orjson` from the environment (not yet evaluated; a separate decision for the owner). The exposure above is limited to people who can already change the project. |
| Accepted | 2026-12-11 by the owner (issue #107), temporarily |
| Revisit when | At every milestone STOP (STATUS records the result) and as soon as any of these happens: a patched `orjson` release exists (check PyPI and the advisory's OSV entry; GitHub had opened no Dependabot alert for its GHSA alias on 2026-12-11); the locked-version policy test fails because `uv.lock` moved `orjson`; `dvc-data` or `sqltrie` stop requiring it; `orjson` is removed from the environment; or anything other than DVC starts using it. Remove this exception, restoring normal auditing, once a fixed version is locked and verified and pip-audit passes without the ignore. |

## Scope

GoldenHour is a research prototype. It has no user accounts and stores no personal data. In
scope: the API (`api/`), the website (`web/`), the CI/CD workflows and the dependency tree.
Out of scope: the accuracy of predictions. GoldenHour is **not** an operational dispatch
system and must not be used as one.
