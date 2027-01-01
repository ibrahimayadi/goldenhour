---
status: accepted
date: 2026-12-31
decision-makers: project owner (choices 3, 6 and 8 of M4's plan and its conditions, 2026-12-31); Claude Code (proposed the rest in issue #22, for the owner's review before the merge)
---

# Give the API the frozen model as checked text files, kept in git

## Context and Problem Statement

The API (M4) must give the frozen model's answers. The model is a pickle that DVC keeps and git does not.
Loading it takes pandas and scikit-learn, which the API must not need (spec §5), and unpickling a file can
run any code. The API is deployed from git, where DVC's outputs do not exist, and there is no DVC remote (#67).

In which form does the API get the model, from where, and how do we know that it is the same model?

## Decision Drivers

* The model, its calibration, its cut-offs and the coding of its inputs are frozen (M4's conditions).
* The API's answers must be the frozen model's. This must be tested, not assumed.
* The repository is public, so whatever git holds is published. It must hold nothing private.
* LightGBM's parser trusts the text it reads (SECURITY.md, CVE-2026-92786).
* No cost, and no service to depend on.

## Considered Options

1. Text files, written by a pipeline stage and committed in `api/model/`.
2. The same files, downloaded from a GitHub release when the API is built.
3. The frozen pickle itself, committed.
4. Another model format, such as ONNX.

## Decision Outcome

Chosen option: "1". The owner approved the commit of the model's text (choice 3 of the plan).

**The stage `export_model`** (`goldenhour.models.bundle`) loads the frozen model after checking its MD5, trains
nothing, reads no collision data, and writes:

| File | Content |
|---|---|
| `model.txt` | LightGBM's own text for the first seed's model: 646 trees |
| `calibration.json` | Platt scaling's two parameters and its clipping bound |
| `thresholds.json` | The cut-offs of P1 and P2, and the rule for a tie |
| `metadata.json` | The years behind the model, its 26 inputs in order with their codes and labels, how a call is turned into numbers, when each police force adopted injury-based reporting, and the data's licence |

**It stops unless the files give the exact answers.** It rebuilds a model from the files' text and scores the
three invented calls of ADR-0024 and 250 made-up ones. These use every code that the model knows, and a
missing number wherever training had one. Each risk, level and SHAP contribution must equal the frozen
model's in every digit, and so must the calibration's parameters and the cut-offs. The frozen model's answers are kept in `reports/metrics/lightgbm_export.json`, for the API's
tests. The made-up calls are not plausible collisions, and their risks are not results.

**`make export`** (`goldenhour.export`) copies the files to `api/model/`. It checks each file's MD5 against
`dvc.lock` before the copy, and reads the copy back after it. It adds the model's entry of
`models/registry.json`, as `record.json`, with the metrics already published, and `checksums.json`, the
SHA-256 of each file. It is a separate command because no DVC stage may read the registry, which holds results of
the test year.

**A risk exactly at a cut-off gets the more urgent level** (choice 6). ADR-0021 left this open. The published
metrics share such ties out by a fraction, which one call cannot do. Little depends on it: one collision of
2023 sits at each cut-off.

**The map layers move to #28** (choice 8), with the page that shows them.

### What is published, and what was checked

The trained model becomes public: anyone can download it, use it, and study it. Before it was committed,
Claude Code read its text (2,316,822 bytes) for private or sensitive content, on 2026-12-31:

* The trees hold numbers only. The rest is the inputs' names, their public codes, how often each input is
  used, and the training settings. There is no path, name of a person, address, key or collision index.
* It was trained on 2019 to 2022. Nothing in it comes from 2024.
* Its smallest group, a leaf, stands for an estimated 278 collisions, so no leaf describes a single one.
* **A few numbers do come from single collisions.** LightGBM stores the lowest and the highest value of each
  number in training. So the text has the most northern, southern, eastern and western coordinates, to six
  decimals, each as a latitude or a longitude alone, and the largest number of vehicles, 17. DfT publishes
  these for every collision, so they reveal nothing new. They stay, because removing them would mean editing
  the frozen model's text.
* **The trees also split on coordinates**, at 213 latitudes and 205 longitudes. LightGBM places a split between
  two neighbouring values of the training data, so each one reflects two recorded coordinates, again as a
  latitude or a longitude alone.

The model is derived from data under the Open Government Licence, so `DATA_LICENSE.md` now names trained
models among the derived files, and `metadata.json` holds the attribution.

### What the checksums do and do not prove

They show that a file is the one that was reviewed. They do not show that the model is right, or that its text
is safe to parse. Whoever can change `model.txt` can also change `checksums.json` and `dvc.lock`. Three things
protect them: the pull request's review, the history of `main`, and a test that holds the approved model's
SHA-256 as a value written by hand. The API must check the file against its expected hash before LightGBM
parses it (#23).

### Consequences

* Good, because a clone holds all the API needs, with no download, account or cost.
* Good, because the API parses text, and unpickles nothing.
* Good, because every pull request checks that the committed files are the pipeline's and give the frozen answers.
* Bad, because git holds a 2.3 MB generated file for good. The hook that refuses files over 500 KB has an
  exception for that one path. Each new model would add as much.
* Bad, because the files exist twice, in DVC's folder and in `api/model/`. A test fails if they differ.
* Bad, because the four files' own bytes are not judged when CI reruns the pipeline on Linux: DVC keeps them, and
  ADR-0015 judges what git holds. What CI judges there is the answers, and the stage's own exact check.
* Bad, because the next model could not pass as things stand. `make export` needs the model's registry entry,
  which is made after the merge (ADR-0020), while the copy is checked on every pull request. The model is
  frozen, so nothing depends on this now. Whoever replaces it, or freezes it again with a new LightGBM, must
  first let the check accept the last registered model until the pull request that registers the new one.
* Neutral: local authorities have codes and no names, because DfT's guide does not list them. Whether the API
  or the website needs names is for their own issues.
* The model cannot be withdrawn once published, only replaced.

### Confirmation

* `ml/tests/test_bundle.py`: a change in the last digit of one leaf, of the calibration's slope or of a cut-off,
  another clipping bound, one round less or codes in another order each stop the stage, which then writes
  nothing. A second run writes the same bytes.
* `ml/tests/test_export.py`: a file changed before or after the copy is noticed, also if its checksum was changed
  with it, and so is a missing or an extra one.
* `tests/test_api_model.py`, on what git holds: the approved SHA-256, the registry's cut-offs, and the frozen
  answers within ADR-0015's 1e-9, computed without pandas, scikit-learn or project code.

## Pros and Cons of the Options

### 2. Download from a release

* Good, because git stays small.
* Bad, because no release exists: the owner has paused them. Every build would also depend on a download.

### 3. The pickle

* Good, because there is nothing to convert.
* Bad, because unpickling can run any code, and needs the pipeline's libraries at the same versions.
* Bad, because it holds all five seeds' models, in 11.7 MB, and the API serves one.

### 4. Another format

* Good, because the parser with the known flaw would not be used.
* Bad, because it adds libraries, and converting the model would need its own proof of equality, for the
  contributions too.

## More Information

* Issue #22; the plan's choices are in `docs/STATUS.md`, "Decided for M4".
* ADR-0015 (what CI judges), ADR-0020 (the registry), ADR-0021 (the frozen model and its cut-offs), ADR-0024
  (the invented calls and SHAP).
