# Security policy

## Supported versions

Only the latest release and the `main` branch receive fixes.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's private
vulnerability reporting instead: open the repository's **Security** tab and choose
**Report a vulnerability**. You should receive a first answer within 7 days.

## Accepted advisories

`pip-audit` runs on every pull request and weekly (`.github/workflows/security.yml`). An
advisory is ignored only when it is listed here with a justification and a review trigger.

| Advisory | Package (via) | Why it is accepted | Revisit when |
|---|---|---|---|
| [PYSEC-2026-2447](https://osv.dev/vulnerability/PYSEC-2026-2447) | `diskcache` 5.6.3 (via `dvc` → `dvc-data`; development and pipeline tooling only) | Exploitation needs write access to DVC's local cache directory inside the working copy. Anyone with that access can already edit the code that runs. `diskcache` is not a runtime dependency of the API (milestone M4 keeps API runtime dependencies to fastapi, pydantic, numpy and lightgbm). No fixed version existed when this was accepted (2026-12-02). | A fixed `diskcache` release, or `dvc` dropping it; Dependabot proposes the update. |

## Scope

GoldenHour is a research prototype. It has no user accounts and stores no personal data. In
scope: the API (`api/`), the website (`web/`), the CI/CD workflows and the dependency tree.
Out of scope: the accuracy of predictions. GoldenHour is **not** an operational dispatch
system and must not be used as one.
