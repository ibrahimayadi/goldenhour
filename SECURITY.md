# Security policy

## Supported versions

Only the latest release and the `main` branch receive fixes.

## Reporting a vulnerability

Please **do not open a public issue** for security problems. Use GitHub's private
vulnerability reporting instead: open the repository's **Security** tab and choose
**Report a vulnerability**. You should receive a first answer within 7 days.

## Accepted advisories

`pip-audit` runs on pull requests, on every push to `main` and weekly
(`.github/workflows/security.yml`). It audits every package version that `uv.lock` pins, on every
platform the lock covers, as listed in the lock rather than re-resolved (ADR-0017). It fails on
**any** known vulnerability except the IDs in its `ACCEPTED_ADVISORIES`, and on any package it
cannot audit. Each accepted ID must have its own section below, with every field filled in.

The repository policy tests (`tests/test_repository_policies.py`) run on every PR, with no
path filter, and fail if:
- `ACCEPTED_ADVISORIES` lists an ID without a section here;
- a section here has no matching ignore;
- a field is empty;
- the locked version differs from the one documented;
- the audit job's commands or settings differ from the reviewed ones, including any setting in
  `security.yml` that could skip a step, change what it audits or ignore its failure.

Accepted advisories are temporary: each one is removed as soon as its revisit condition is
met. There are two exceptions. For Pillow's, the owner decided on 2026-12-28 to keep the locked version even
once a fixed one is released, and a condition that is met brings the question back to the owner. The condition
of PYSEC-2026-2447 is met, and the owner is to decide whether to remove it (its "Revisit when").

### PYSEC-2026-2447

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-2447](https://osv.dev/vulnerability/PYSEC-2026-2447) (aliases CVE-2025-69872, GHSA-w8v5-vhqr-4h9v) |
| Package | `diskcache` (PyPI) |
| Affected versions | All releases up to and including 5.6.3 (OSV range: introduced 0, last affected 5.6.3) |
| Version in `uv.lock` | 5.6.4 (released on 2026-12-15). It is outside the advisory's range, but it changes no library code except the version number, so it is not a fix. The fix is in `dvc-data` ("Reassessed" below). |
| Dependency path | `dvc` → `dvc-data` → `diskcache`. `dvc` is in the `dev` dependency group. It is installed in development environments, CI and the Docker image (whose default command is `dvc repro`), but not in the API (M4 limits the API's runtime dependencies to fastapi, pydantic, numpy and lightgbm). |
| Issue | DiskCache serialises with Python `pickle` by default. An attacker with write access to the cache directory can achieve code execution when the cache is read. DVC no longer reads its caches that way ("Reassessed" below). |
| Where the cache lives | DVC keeps its per-repository state (`hashes`, `links`) in diskcache stores under its *site cache directory*, **outside** the working copy by default. On Linux that is `/var/tmp/dvc/repo/<token>`; DVC creates the `repo` parent world-writable (mode 0777, no sticky bit), and the token is predictable. On Windows it is `C:\ProgramData\iterative\dvc\Cache\repo\<token>`. On a shared multi-user host, another local user could plant a pickle payload there. Until the update of 2026-12-30, it would have run when the victim next ran `dvc`. |
| Mitigation in this repo | `make repro`, the Docker image and the dev container set `DVC_SITE_CACHE_DIR` to `.dvc/tmp/site-cache` inside the working copy (gitignored). Only someone who can already modify the project's code can then write the cache. |
| Why it is accepted | DVC runs for this project only in single-user or ephemeral environments: the owner's single-user workstation, GitHub-hosted runners, the single-user Docker container and Codespaces. In those, an attack needs write access the attacker would not otherwise have. Do **not** run DVC for this project on a shared multi-user host without the mitigation above. |
| Reassessed | 2026-12-30 (issue #68), with the update to DVC 3.68.0, which the owner had decided on 2026-12-29 to make after STOP 2. It brings `dvc-data` 3.18.5, which loads only plain data from these pickles ([treeverse/dvc-data#692](https://github.com/treeverse/dvc-data/pull/692)). `tests/test_dvc_cache_pickles.py` checks it with a harmless entry whose pickle names a function: `diskcache` alone loads it, `dvc-data` refuses it. The same releases fix a second flaw, [GHSA-q99v-x3gx-qh5f](https://github.com/treeverse/dvc/security/advisories/GHSA-q99v-x3gx-qh5f): `dvc pull` from a tampered remote could write files outside the project. This project has no DVC remote. The mitigation above stays: someone who can write to the cache folder could still leave false records there. The advisory itself still names no fixed version. |
| Accepted | 2026-12-02 by the owner (issue #41), temporarily |
| Revisit when | The condition set before the update, a `dvc-data` with the fix, is met: 3.18.5 is locked. The locked `diskcache` no longer matches the advisory, so the ignore in `security.yml` covers nothing today. Removing it, with this section, is put to the owner (issue #68). Without it, `pip-audit` would fail on every pull request if the advisory were extended to 5.6.4, which has the same code. With it, such a change would pass unnoticed. Until then: also revisit if the advisory's range or Dependabot alert #1 (GHSA-w8v5-vhqr-4h9v) changes, if the project needs to run on a shared host, or if the API ever depends on `diskcache`. |

### CVE-2026-92786

| Field | Value |
|---|---|
| Advisory | [CVE-2026-92786](https://osv.dev/vulnerability/CVE-2026-92786) (alias GHSA-fhjh-xqqj-cjf5) |
| Package | `lightgbm` (PyPI) |
| Affected versions | All releases up to and including 4.7.0 (OSV: last affected 4.7.0) |
| Version in `uv.lock` | 4.7.0 (the latest release on PyPI on 2026-12-23; no fixed version exists) |
| Dependency path | Direct dependency of `goldenhour` (`ml/pyproject.toml`): the project's main model. It is installed in development environments, CI and the Docker image. No API exists yet; the spec makes `lightgbm` one of its runtime dependencies (M4). |
| Issue | Rated high (CVSS v4 8.5). LightGBM's text-model parser does not check the node references it reads. A crafted model makes a SHAP prediction (`pred_contrib`) write a small number at a memory address the attacker chooses. The upstream report demonstrates a crash, not code execution, but does not rule that out. The report ([lightgbm-org/LightGBM#7357](https://github.com/lightgbm-org/LightGBM/issues/7357)) also describes an out-of-bounds read in ordinary prediction, so not using SHAP is not a protection. |
| Exposure in this repo | The attack needs a model file written by someone else. Until #18's part 3, the pipeline trained every LightGBM model it scored, in the same run, and no code in `ml/src` loaded one from a file. Unpickling a LightGBM model runs this parser, but an untrusted pickle can already run any code, so there the flaw adds no new way in. **That changes at M4:** the spec has the API load a text model, `model.txt`, and compute SHAP values on every triage request. A text model runs no code by itself, so there the flaw is a way in. The export is to verify checksums (#22), which covers only its own copy, so the API must also check the file's hash before loading it (#23). **Reassessed on 2026-12-23 (#18):** `Boosting.predict_contributions`, reached only through `gate.explain_risk`, now makes the SHAP prediction that the flaw concerns. **Reassessed again on 2026-12-23 (#18, part 3):** the stage `explain_lightgbm` is the first to load frozen LightGBM models from their files and to compute SHAP values with them. It loads only this project's own two files, through `goldenhour.models.frozen_files`, which compares each file's MD5 with the one `dvc.lock` records before it unpickles anything (ADR-0024). In part 4, `missed_ksi_lightgbm` loads the primary model's file in the same way, and in part 5, so does `explain_calls`. So no file written by someone else reaches the parser, and the exposure is unchanged. |
| Why it is accepted | No fixed release exists, and LightGBM cannot be removed: it is the model the project studies. The rule that keeps the flaw out of reach is to load only models this project trained, after checking their hash. **Never load a LightGBM model, as text or as a pickle, from anyone else.** |
| Accepted | 2026-12-22 by the owner (issue #141), temporarily |
| Revisit when | A release after 4.7.0 has the fix (proposed in [lightgbm-org/LightGBM#7366](https://github.com/lightgbm-org/LightGBM/pull/7366), not merged on 2026-12-30). Signals: Dependabot alert #2 shows a patched version, or the locked-version policy test fails because `uv.lock` moved. Dependabot may also open a security-update pull request. Also revisit before the API loads a model (M4: #22 and #23), and at every milestone STOP. |

### CVE-2026-137940

| Field | Value |
|---|---|
| Advisory | [CVE-2026-137940](https://nvd.nist.gov/vuln/detail/CVE-2026-137940) (alias [GHSA-rr9w-vmjp-9cg9](https://osv.dev/vulnerability/GHSA-rr9w-vmjp-9cg9)) |
| Package | `pillow` (PyPI) |
| Affected versions | All releases up to and including 13.0.0 (OSV range: introduced 0, last affected 13.0.0) |
| Version in `uv.lock` | 13.0.0 (the latest release on PyPI on 2026-12-28; no fixed version exists yet) |
| Dependency path | Direct dependency of `goldenhour` (`ml/pyproject.toml`), whose reproduction check compares figures pixel by pixel, and of `matplotlib`. It is installed in development environments, CI and the Docker image. |
| Issue | Rated medium (CVSS v4 5.7). `ImageMath`'s integer division and modulo do not guard against the smallest 32-bit integer divided by -1. On a crafted image, that crashes the process. It gives no access to data and runs no code. |
| Exposure in this repo | None found. On 2026-12-28, no Python file of the repository, and none of the 13,639 in the development environment's installed packages, named `ImageMath`, except Pillow's own module. (Searches on 2026-12-22 and, over 13,652 installed files, on 2026-12-29 and 2026-12-30 found the same, and none of the Python files of H3, added since, names it.) The flaw itself is real: calling `ImageMath` directly on 13.0.0, with the smallest 32-bit integer and -1, ended the process. What the project uses is PNG only: Matplotlib writes the figures through Pillow, and the reproduction check (`goldenhour.reproduction`) opens `.png` files and the PNG images embedded in notebooks, from the checked-out commit and from its own rerun. |
| Why it is accepted | The vulnerable function is not used, and the worst outcome is a crash of a development or CI process. Nothing else in the project needs a later Pillow: Matplotlib asks for 9 or later, the project for 11 or later, and H3 (part 2 of issue #20) does not depend on Pillow. An upgrade is not meant to change any result, but it changes `uv.lock`, an input of 35 of the pipeline's 43 stages, both model searches included, so it would force a long rerun. The owner therefore keeps 13.0.0 even once a fixed version is released, until a technical requirement exists. |
| Accepted | 2026-12-22 by the owner (issue #141), temporarily. Kept on 2026-12-28 by the owner, who took the upgrade (issue #154) out of M3 |
| Revisit when | One of these holds: (1) the project or a dependency starts to use `ImageMath`; (2) an advisory against 13.0.0 reaches what the project does with Pillow, which is to write and read PNG files; (3) a package the project needs requires a later Pillow; (4) the project is to open images that it did not make, to be checked before the M4 API in any case. Repeat the search for `ImageMath` at every milestone STOP. The release of 13.1.0 alone is not a reason: NVD's record names it as the first fixed version, and its milestone is due on 2027-01-02 (the fix was merged on 2026-11-27, [python-pillow/Pillow#10641](https://github.com/python-pillow/Pillow/pull/10641)). If Dependabot opens a pull request for it, it is left for the owner. Expect new advisories: within three weeks of each of the last three quarterly releases (12.2.0, 12.3.0 and 13.0.0), advisories against older versions were published. A new one that matches 13.0.0 fails `pip-audit` until the owner accepts it in a section of its own, or upgrades. |

## Advisories inherited from orjson

`orjson` 3.13.0, the latest release, has the memory-safety and key-substitution flaws below. No
release fixes them, and its maintainer has not confirmed them to the reporters. The lock therefore
excludes `orjson` (ADR-0017, issue #109). DVC used it through `dvc-data` and `sqltrie`. Since the
update to DVC 3.68.0 (issue #68), both use Trail of Bits' fork `meteorjson` by themselves. `mypy` and
`jupyter_client` use `orjson` only when it is installed, and Python's own `json` otherwise.

From 2026-12-12 until that update, the lock also held `meteorjson`'s import hook
(`meteorjson-orjson`), which made `import orjson` return `meteorjson` everywhere. Nothing needs it any
more, and it is gone. `meteorjson` stays, as a dependency of DVC, so the decision due by 2027-05-01
remains.

*Reassessed on 2026-12-29 and 2026-12-30:* `orjson` 3.13.0 and `meteorjson` 3.13.0 are still the latest releases.

| Field | Value |
|---|---|
| Replacement | `meteorjson` 3.13.0, a dependency of `dvc-data` and `sqltrie`, which `dvc` brings into the `dev` group |
| Forked from | `orjson` 3.13.0 |
| Where it runs | Development environments, CI and the Docker image, like DVC. No API exists yet (milestone M4). |
| Maintained until | 2027-05-31. Trail of Bits fixes confirmed security bugs until then and promises nothing after ([disclosure](https://blog.trailofbits.com/2026/12/10/unpatched-critical-vulnerabilities-in-orjson/)). |
| Exit | ADR-0017, amended on 2026-12-30: the hook is gone. `meteorjson` goes once `dvc-data` and `sqltrie` move to another library; otherwise a decision by 2027-05-01, a month before maintenance ends. |
| Revisit when | At every milestone STOP. When either pip-audit step fails. When `orjson` publishes a release after 3.13.0, `meteorjson` publishes a release, or `dvc-data` or `sqltrie` drop `meteorjson`. When CVE-2026-120505 is published. On 2027-05-01 at the latest. Look for new releases of both by hand at every STOP: `orjson` is not in the lock, and `meteorjson` is no longer a direct dependency, for which Dependabot may not propose an update (not tested). |

Advisories are filed under a package's name. Those against the code `meteorjson` inherits will
be filed under `orjson`, which is no longer in the lock, so neither the main audit nor
Dependabot reports them. The pip-audit job therefore also audits `orjson` at the fork's base
version, against both PyPI's and OSV's advisory data, and fails on any advisory not assessed
below. Each ID that audit ignores has its own section here. The policy tests fail if an ignored
ID has no section, a section has no matching ignore, a field is empty, the versions above differ
from the lock or the workflow, or `meteorjson`'s version stops matching its fork base (so that
any change of `meteorjson`'s locked version brings a reassessment).

Each flaw was checked on 2026-12-11 on Windows x86-64, CPython 3.12.7, with the PyPI wheels, in
two ways: by comparing the code the advisory cites between `orjson` 3.13.0 (tag `3.13.0`) and
`meteorjson` 3.13.0 (tag `v3.13.0`), and by running a trigger against both, each in its own
process. Each trigger was run several times and every run's exit code logged. The triggers also
run in `tests/test_orjson_replacement.py`, on Linux in CI. There, only the 4403 and 4405 triggers
are certain to fail against `orjson`: the overflows corrupt the heap on Linux too, but the damage
can go unnoticed, so those tests guard `meteorjson`'s fixes rather than prove a crash.

**Not yet published: CVE-2026-120505.** It is reserved, with no public record on cve.org, OSV or
GitHub's advisory database (checked 2026-12-11), so no audit can see it. CERT/CC's note
[VU#691395](https://kb.cert.org/vuls/id/691395) describes two flaws under its two CVE IDs:
unchecked writes of closing brackets (PYSEC-2026-4406 below) and an under-reservation when
serializing NumPy float64 arrays (8 bytes reserved per element, up to 24 needed). The note
numbers them the other way round from the published CVE-2026-120506 record, which describes the
bracket flaw, so CVE-2026-120505 is most likely the NumPy flaw. That is an inference, not
confirmed. The NumPy flaw itself is fixed in `meteorjson`: it reserves the widest float per
element (`src/serialize/numpy/array.rs`). On arrays of five sizes from 165 to 2,650 such
floats, `orjson` 3.13.0 crashed in 15 of 15 runs (arrays of 100 fit its first buffer and came out
right), while `meteorjson` returned the right bytes in all 18 runs. Neither of its two users
here passes `OPT_SERIALIZE_NUMPY`. Still unknown: what the record
will say, whether it describes yet another flaw, and whether more flaws are undisclosed. When an
advisory for it appears, the fork-base audit fails and it gets a section here.

### PYSEC-2026-4403

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4403](https://osv.dev/vulnerability/PYSEC-2026-4403) (aliases CVE-2026-111182, GHSA-8w9h-qcf8-jg86) |
| Flaw | `loads` caches object keys by a 64-bit hash and reuses a cached key without comparing the strings, so a colliding key comes back under another key's name, in the same document or a later one. |
| Fixed in meteorjson | Yes, verified. The cache compares the cached key with the decoded one and builds a new key when they differ (`src/deserialize/cache.rs`, `CachedKey::get`). |
| Evidence | The disclosure's demonstration decodes `{"group:tkim2bobgfja6gmln7n":true}` as `{'admin': True}` with `orjson` 3.13.0 and correctly with `meteorjson`, in 3 of 3 runs each. |
| Reachable in this project | `loads` reads only what DVC wrote itself: its cache of file hashes (`dvc-data`) and its index (`sqltrie`). |

### PYSEC-2026-4404

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4404](https://osv.dev/vulnerability/PYSEC-2026-4404) (aliases CVE-2026-111186, GHSA-gxwc-9pfr-x84p) |
| Flaw | Compact `dumps` of a list or tuple: strings can use up the space reserved for the numbers after them, which are then written past the end of the buffer (heap overflow). |
| Fixed in meteorjson | Yes, verified. `serialize` reserves space before every value, numbers included (`src/serialize/writer/container.rs`); `orjson` wrote numbers into whatever space was left. |
| Evidence | Escaped strings sized to leave the least room `orjson` 3.13.0's reservations allow, then 64 numbers: `orjson` crashed with heap corruption (`0xC0000374`) in 5 of 5 runs; `meteorjson` returned the same bytes as `json` in 5 of 5. |
| Reachable in this project | `dumps` serializes only records that DVC builds itself, for the same cache and index. |

### PYSEC-2026-4405

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4405](https://osv.dev/vulnerability/PYSEC-2026-4405) (aliases CVE-2026-111189, GHSA-xx49-6mph-j9xm) |
| Flaw | `loads` reads a `memoryview`'s buffer without checking whether the view was released; once its storage is freed, it reads freed memory. |
| Fixed in meteorjson | Yes, verified. A released view is refused (`src/ffi/pymemoryview.rs`, `PyMemoryView_IsReleased`). |
| Evidence | With the backing `bytearray` kept alive, so that the result is deterministic, `orjson` 3.13.0 decodes a released view and `meteorjson` raises `JSONDecodeError`, in 3 of 3 runs each. |
| Reachable in this project | No. The two users pass `bytes` or `str` to `loads`, never a `memoryview`. |

### PYSEC-2026-4406

| Field | Value |
|---|---|
| Advisory | [PYSEC-2026-4406](https://osv.dev/vulnerability/PYSEC-2026-4406) (aliases CVE-2026-120506, GHSA-x24x-6cph-g679; CERT/CC's note numbers this flaw CVE-2026-120505, see above) |
| Flaw | Compact `dumps` of nested arrays: the content can use up the space reserved for the closing brackets, and `]` is then written past the end of the buffer. The check is a `debug_assert!`, compiled out of release builds. |
| Fixed in meteorjson | Yes, verified. `array_close` reserves space before writing `]` (`src/serialize/writer/byteswriter.rs`). |
| Evidence | 250 nested arrays around escaped strings sized the same way: `orjson` 3.13.0 crashed in 5 of 5 runs (heap corruption four times, an access violation once); `meteorjson` returned the same bytes as `json` in 5 of 5. |
| Reachable in this project | `dumps` serializes only records that DVC builds itself, for its cache of file hashes and its index. |

## Scope

GoldenHour is a research prototype. It has no user accounts and stores no personal data. In
scope: the API (`api/`), the website (`web/`), the CI/CD workflows and the dependency tree.
Out of scope: the accuracy of predictions. GoldenHour is **not** an operational dispatch
system and must not be used as one.
