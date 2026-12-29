---
status: accepted
date: 2026-12-25
decision-makers: project owner (the plan for issue #21 and its eight choices, approved as recommended on 2026-12-25); Claude Code (proposed in issue #21; the details under "Set in issue #21" below)
---

# How the single evaluation on 2024 is approved, run once and recorded

## Context and Problem Statement

Protocol §10 fixes what the test run scores, and that it happens once, by one command, after STOP 1
and only with the owner's explicit approval. Issue #21 adds that the command refuses to run unless
every frozen file matches the list approved at STOP 1. They leave open:

* what "once" means when a run is interrupted;
* who starts the run, and how the command knows that it is approved;
* whether the run is a DVC stage, which CI would repeat;
* what is checked on real data before STOP 1;
* what happens to the predictions of 2024;
* which of S4b's results get an interval;
* when STOP 1 takes place;
* whether the key secondary analysis covers 2025 as well.

## Decision Drivers

* 2024 stays out of reach until STOP 1 is approved, and nobody can start the run by accident.
* A model never sees 2024 twice, whatever goes wrong.
* No safeguard that exists today is weakened (ADR-0005, protocol §10).
* Nothing that identifies a collision of 2024 is published.
* The result can be checked by others, although it is not computed again.

## Considered Options

1. **What uses up the run:** (a) **the start of scoring**; (b) the first request to DfT.
2. **Who starts it:** (a) **the owner, at a terminal, by typing a confirmation**; (b) Claude Code, once
   the approval is merged.
3. **Where it runs:** (a) **outside DVC and CI**; (b) as a DVC stage.
4. **Real data before STOP 1:** (a) **one rehearsal on 2023, compared with the saved predictions**; (b)
   synthetic data only.
5. **The predictions of 2024:** (a) **private, with only their hash published**; (b) published.
6. **S4b's intervals:** (a) **for the five metrics of ADR-0025, point estimates for the rest**; (b) for
   every metric; (c) none.
7. **STOP 1's date:** (a) **after the Pillow upgrade (#154) and part 2 of issue #20**; (b) as soon as the
   command is ready.
8. **The key secondary analysis:** (a) **on 2024 and 2025**; (b) on 2024 only.

## Decision Outcome

Chosen: (a) for each, approved by the owner on 2026-12-25.

1. **The run is used up when scoring starts.** Until then no model has seen a row of 2024, so an
   approved run that was interrupted, by a dropped connection for example, may continue. From then on
   nothing is scored again. If scoring itself is cut short, the command refuses to go on and the owner
   decides. Metrics may be computed again, from the saved predictions only (protocol §10).
2. **The owner starts it.** The command needs a terminal and a typed sentence that contains the run's
   identifier. It refuses to run in CI. Claude Code does not type the sentence.
3. **Outside DVC and CI.** A stage would run again on every pull request and every release build, so
   2024 would be scored many times. The cost is that CI cannot reproduce the result. In exchange, the
   metrics are computed a second time from the saved predictions, in a new process, and must be
   identical; a separate script checks them; and the committed tables come from the committed metrics.
4. **One rehearsal on 2023.** The frozen models score 2023 again through the run's own code, and every
   score must equal the saved one. It produces no new number. It goes beyond the "synthetic data only"
   of issue #21, so it runs only after its pull request is merged and the owner says so. S4b is left
   out of it (protocol §3). Part 2 found limits to this comparison: see "The rehearsal's way in" below.
   *Amended on 2026-12-26:* the owner approved a second rehearsal. The first agreed with the pipeline,
   but it compared the uncalibrated scores only: see "The calibrated risks" below. The second ran the
   same day, with their check, and nothing that it compared differed.
5. **The predictions stay private,** on the owner's computer, with a private backup that the owner
   makes. Their SHA-256 is published, so that a later copy can be checked.
6. **S4b's intervals** follow the rule of S3 and S4a (ADR-0025, choice 5).
7. **STOP 1 comes after #154 and part 2 of issue #20.** The spec puts every analysis on the validation
   year before STOP 1, and #154 changes `uv.lock`, which the approval covers. The risk is that DfT
   publishes a new release first: the 2024 rows of the training data's release could then no longer be
   downloaded, and the owner would decide how to go on (protocol §10).
   *Amended on 2026-12-28:* STOP 1 comes after part 2 of issue #20 only. The owner took #154 out of M3
   and keeps Pillow 13.0.0, so the approval covers a `uv.lock` with that version. An upgrade between
   STOP 1 and the run would need a new approval. So would accepting a new advisory against 13.0.0 in
   that time, because it changes `main`. Until it is handled, `pip-audit` would also block the approval's
   own pull request.
8. **Both years.** Protocol §10 says "for each year"; issue #21 names 2024 only. 2025 stays a
   robustness check.

### Set in issue #21

Claude Code set these details on 2026-12-25, before any code that can fetch 2024 exists.

**The approval** is `docs/milestones/M3-stop1-approval.yaml`. It is added after STOP 1, by a pull request
that changes nothing else. It holds the run's identifier, the owner's words and their date, the commit
approved, the SHA-256 of every file listed in `goldenhour.test_run.approval`, and Python's version.
`uv.lock` is one of these files, so the approval covers every library.

**Before any request to DfT, the command refuses unless:**

* it is not in CI, and a person is at a terminal;
* the approval is in the last commit of `main`, as GitHub had it at the last fetch;
* the approval's own file is the only difference between that commit and the approved one;
* no file in the working copy is changed or new, except the run's log; the code and its settings are
  the commit's, byte for byte; and git ignores nothing among them but Python's own `__pycache__`
  folders;
* every listed file has its approved hash, and none is missing from the list;
* Python has the approved version, every installed package has its version in `uv.lock` and is
  installed once, and the code that runs is this repository's;
* no result exists in the working copy or in any commit git holds, and the log allows a start;
* the owner types the sentence.

Only then does it record the start and hand out a pass. Every public function that can reach 2024 asks
for that pass, and for the step of the run it belongs to. The download takes about an hour, so
the checks from the approval to the results are made again just before scoring.

**The run's log** has two copies. The private one is a folder inside git's own directory, which
`git clean` does not empty and which every worktree of the clone shares. Each step is a numbered file
there, which only one process can create, so two processes cannot both begin to score. It is written
first, and it decides. The public one lies with the results; after a crash, or while another program
holds it, it may lag behind, and the next step completes it. If it says anything else, the command
refuses to go on. No step is ever changed, and a step holds only names, hashes and counts, because it is
published. The start, and the start of scoring, are written before the work they name. The other steps
are written once their work is done.

**"Stored once".** Protocol §10 says that 2024 is stored and evaluated once. The approved plan already
lets an interrupted download start again. "Stored" is therefore read as one complete copy: what an
interrupted download left is deleted, and a complete copy is kept and used. A second copy is needed
only if the owner approves a run that replaces another, and DfT has published a new release or the
first copy was fetched by faulty code.

**When a run cannot go on:**

| What happened | What may follow |
|---|---|
| The download was cut short | The same approved run continues, and the owner types the sentence again. |
| A contract fails, DfT has published a new release, the code that fetches has an error, or `main` changed after the start | Nothing is scored, and the owner decides (protocol §10). To go on, a new approval names the run it replaces. The command accepts it only if no model had begun to score, and only with the same models, thresholds, features and `params.yaml`, because 2024 may have been fetched by then. The rest may change, the protocol's text and the code that computes the metrics included, so its pull request must say what changed and why. Both runs stay in the log. |
| Scoring was cut short, or may have begun | The run is used up. No approval can replace it. The owner decides what to report. |
| The metrics were not computed, or one was wrong | They are computed from the saved predictions, by code that cannot reach 2024 or a model. Each time is logged. |
| A step of the private log is damaged or missing, or the whole folder is | The command refuses, and the owner decides. If the public copy is gone or lags behind as well, the command cannot tell. |

The log of a run that stopped is not committed on its own: a commit that holds it counts as a result.

**What this cannot do.** DfT's data is public, so no code makes 2024 unobtainable. Another copy of the
repository, on this computer or another, does not know of a run until its results are pushed and
fetched. Someone who deletes both copies of the log makes this copy forget the run. The functions of the
download and build stages that take any year do not ask for the pass; a test fixes which modules may use
them. Python could run a stale `__pycache__` file whose source has the same size and time, so the
command will start Python without them (part 3). A program could type the sentence. These safeguards
stop accidents and unapproved project code, not a person who sets out to go round them.

### Set in part 2 of issue #21

Claude Code set these details on 2026-12-25, with the code that fetches, checks and scores. That code
had run on invented files only. *Note of 2026-12-26:* the rehearsal has since run the data contracts,
the features and the models' scoring on the real 2023; not the download, nor the private files and log.

**The private folder** is `data/test_run`, which git ignores. It holds the rows, the features, the
outcomes and the predictions of the test year, and the predictions of 2025. A first run refuses to start
if the folder exists: then something was stored, although the log is gone.

**The fetch** asks for DfT's published totals (RAS0101) first. The file is small, so a change there is
found before a row of 2024 is stored. Then it streams the three tables and writes the test year's rows
only, with the download stage's own functions. Each file's SHA-256 must be the one in
`data/manifest.json`, the training data's release. The record of what is stored is written last: a copy
without it is not complete, and is deleted unread. The record names the run that stored the copy, and
the log gets the record's hash. A complete copy that differs from the log, or belongs to another
release, is neither used nor deleted, and a run whose copy is gone does not fetch another. A run that
replaces another uses the copy that is there, if the log holds its hash. If that copy came from faulty
code, the owner removes it first. Once the new run has logged its own copy, the old one is refused.

**A complete file with other content stops the run**, whatever the reason. The code cannot tell a new
release from a web page that a network sent in its place, for example a hotel's sign-in page. The cost is
that such a page needs a new approval. A connection that fails, or that ends before the length the
server gave, does not stop the run. If the server gives no length, a file cut short looks like another
file, and stops it.

**The contracts** are the pipeline's own, with DfT's totals for the year. A failure's message and log
entry name the table, the column, the check and the number of rows. Its examples can be collision
identifiers, so they stay in the private folder, for the owner's decision.

**The features** come from the functions that build the training data. The outcomes go to a file of their
own. The scoring checks that file's hash, because the metrics need it later, and never reads its
content. For 2025, the scoring reads the pipeline's tables by column name, and never an outcome's column.

**The scoring** first checks what can be checked without asking a model: it loads the five frozen files,
each only if `dvc.lock` records its bytes; reads each input only if it has its hash; selects each model's
columns; compares the two years' columns and types; and writes a trial file as large as the predictions
can be. An error there does not use the run up. Then it records the start of scoring, and scores 2024
before 2025. It scores the prior rate, the heuristic, the logistic regression, LightGBM's five seeds, the
borderline model and S3 on both years, and S4a on 2024 only. Each model's two values are saved: the
uncalibrated score, and the calibrated risk, which its frozen thresholds are on. S4b's scores come last
(part 3).

**After the start of scoring, a write that fails is tried again until it succeeds**, because the
predictions are still in memory and nothing may be scored twice. Another program may hold the file for a
moment, or the disk may have filled up. Each file's hash is logged as soon as it is saved; part 3's
command must show these messages.

**The rehearsal's way in.** Two functions let the rehearsal use the run's own code on 2023. The one that
builds a year's inputs needs the pass for every other year. The one that scores a year refuses every
other year, even with the pass: after a scoring that was cut short, it could score 2024 again. So only
the run's own step scores 2024 and 2025.

The rehearsal does not cover S4a. S4a's switch months precede 2024, so in 2024 its inputs are the
primary model's (protocol §3), but one of them changes the regime of some 2023 collisions. On 2023, this
code would give S4a inputs that are not its own, and a number that was never published. The pipeline
kept the scores of the baselines and the five seeds only, so the rehearsal can compare the borderline
model and S3 by their published metrics (part 3).

### Set in part 3 of issue #21

The owner decided the first point on 2026-12-25. Claude Code set the others that day and the next, with
the code that measures, checks and publishes. That code has run on invented data only.

**S4b's two groups.** Protocol §3 asks for S4b's metrics on the whole year and on the collisions of the
five forces that switch in 2024. On the five forces, the alert budgets, the calibration bins and the
resamples are their own (**the owner's choice**): the 20% budget flags the 20% of *their* collisions with
the highest risk. The alternative was the national cut-off, under which these forces would get another
share of alerts for each shift, so recalls at different numbers of alerts would be compared. The
thresholds frozen on 2023 are shown as well, and they do show how many alerts a national rule would
give. `shifts.py` changes the regime of these forces' collisions and nothing else, and is the only
module that may read the offsets.

**The calibrated risk ranks both years.** Part 2 said that the uncalibrated score ranks the collisions.
That holds for 2023 only, where ADR-0014 avoids a calibrator that has seen the same year. On a later year
the calibrators are frozen, so ADR-0014 ranks by the calibrated risk. Both values are saved, and only the
calibrated one is read. Nothing is calibrated again on 2024; calibration in the large is reported instead.

**S4b comes after a step of its own.** The log records both years' predictions before S4b is scored
(`predicted`), and S4b's after (`scored`). If S4b is cut short, the run is used up and the command
publishes nothing, but the log vouches for everything that the primary comparison needs. Whether to
publish without S4b would then be the owner's decision, in a pull request.

**What gets an interval.** Every metric of the four headline models (prior rate, heuristic, logistic
regression, LightGBM's first seed), including recall, precision and alert rate at the frozen thresholds;
the five metrics of S3, S4a, the borderline model and S4b, and their paired differences from the primary
model; the subgroups as in ADR-0024; and the key secondary comparison. The five seeds have estimates, a
mean and a standard deviation.

**The group "Other"** (protocol §8) is the collisions of a force that DfT's Table 2 lists with the system
"Other", from that force's date on. It exists from 2024 only.

**Small groups.** A group below 500 collisions or 50 KSI is named without any number, and a calibration
curve is left out if one of its bins is below that minimum, because such numbers are not reliable
(protocol §8). This does not hide the group's size: when it is the only small one of its kind, its counts
are the year's less the other groups'. The subgroups of 2023 print the size of a small group
(ADR-0024). These are counts that anyone can make from DfT's file, and not records.

**Two computations and a second opinion.** `measure` computes every number twice, each time in a new
process, and the bytes must be equal. Then `check.py` computes the estimates and the sizes again with
numpy and pandas, without the project's functions for metrics, bins, budgets, groups or
resamples. It also applies the minimum size again, and computes the interval of the primary comparison.
All must agree within 1e-6. It starts from the same loaded files, so a mistake in what `measure.load`
reads would not show. The other intervals are not computed a second way. Each process uses one thread
for its linear algebra: with several, the last digit of a calibration intercept depends on their number,
so on the computer. That was found on invented data, before any real use.

**The publication** is refused if anything above fails, if the log's two copies differ, if the same
commit gave other results before, or if a text holds what looks like a collision's identifier. A public
copy of the log that only lags behind is completed first. A file that another program holds, to read or
to write, is tried again for two minutes; then the command stops, and `measure` can be started again.
Every result ever recorded is kept in the private folder, by its hash. The tables are made from the
metrics file only.

**Measuring again** needs no pass, because this step can reach no model, no raw row and no address. It
needs `main`'s last commit, which must contain the run's commit, the locked packages, and each file with
the hash that the log or the run's own approval gives. A corrected metric therefore goes through a pull
request, and both results stay in the log. `params.yaml` must still be the approved one, so a correction
has to come before a later milestone changes it.

**Python starts clean.** The command starts itself again with a new, empty folder for compiled modules,
and without `PYTHON*` variables, the user's own packages or the current folder. That closes the gap of a
stale `__pycache__` file noted above. It costs up to a minute at each start.

**The owner's command** is `python -m goldenhour.test_run` with `files` (the list for STOP 1), `rehearse`,
`run`, `continue` or `measure`. After a failure it says what is still possible, by the log's last step.

**The rehearsal** compares 2023's features with the pipeline's, value by value; the scores of the three
baselines and the five seeds with the saved ones; and the borderline model and S3 by their five published
metrics, within ADR-0015's 1e-9. It writes nothing, and prints no value that is not already published.

**The calibrated risks (2026-12-26).** The first rehearsal ran that day on `7d152e1`, and nothing that it
compared differed. The review of its record found what it left out: 2024 and 2025 are ranked and
measured by the calibrated risks, and it compared the uncalibrated scores only. The pipeline saved the
calibrated risks of 2023 from the cross-fitting, which the frozen calibrators do not give. But every
frozen cut-off is a quantile of the frozen calibrator's risks on 2023 (for the heuristic, of its score).
So the rehearsal now fixes the cut-offs again, on the run's own risks, and each must equal the frozen
one to the last digit. Each threshold then flags exactly the budget that it was frozen for, when the
collisions tied at it count by their frozen fraction. This covers every model that the rehearsal
scores, and the thresholds as the run saves them, except S4a's.

It is not a comparison collision by collision. It finds another calibrator, not a fault in a single
collision's risk. For the borderline model and S3, the uncalibrated scores were compared by their
metrics only, so their cut-offs are also a check of these scores. It uses no outcome, gives no new
number and changes nothing in the run. It needs the computer that froze the cut-offs, since another one
may give another last digit (ADR-0015). A failure names every model that differs, and says if rounding
could explain it. The second rehearsal ran it once, on 2026-12-26 on `f7042be`: every cut-off that
it checks was the frozen one.

**Time.** On the owner's laptop, one computation is expected to take about two hours, so the two take
about four. This is an estimate, from an invented year of 100,000 collisions with few resamples. The
functions of the validation year are used as they are; a faster version would be new code to trust. The
predictions are saved before, so an interruption costs time and nothing else.

### Note (2026-12-28, #172): a full pipeline run before STOP 1

Since ADR-0029, a push to `main` may skip the pipeline when it repeats a pull request's run. The report
for STOP 1 therefore names a manual full run of the pipeline on the exact commit to be approved. This is
a step of the procedure: the command does not check it, and none of the command's checks changes.

### Consequences

* Good, because a single changed byte in a model, a threshold, a setting or the code stops the run
  before 2024 is requested.
* Good, because the existing refusals stay as they are. New tests also fix which modules may use the
  network, the functions that take any year, and the split's test years, and which texts may mention
  the year. They catch a mistake, not code written to avoid them.
* Bad, because anything merged to `main` between STOP 1 and the run makes the approval invalid, and the
  owner has to approve again.
* Bad, because any package installed besides the locked ones stops the run as well.
* Bad, because CI cannot reproduce the test result.

### Confirmation

* `ml/tests/test_run_seal.py` and `ml/tests/test_run_log.py`: each refusal above, on an invented
  repository, before any network request.
* `ml/tests/test_run_scans.py`: the package's own source, `dvc.yaml`, the workflows and the Makefile.
* `ml/tests/test_run_fetch.py`, `test_run_prepare.py` and `test_run_score.py`: each step on an invented
  release, whose models the pipeline's own stages made. On the invented validation year, the run's
  features equal the pipeline's, the baselines' and the five seeds' scores equal the ones it saved, and
  the frozen thresholds of each LightGBM model scored on that year flag exactly their budgets. Turning
  every outcome of both years round changes no prediction. The log and the messages are searched for
  collision identifiers.
* `ml/tests/test_regime_variants.py` lists the modules that may name S3's and S4a's frozen models. The
  approval's list is now one of them, and the rehearsal, which reads S3's published metrics, another. No
  stage may depend on either. It also fixes the one module that may use S4b's offsets,
  `test_run/shifts.py`.
* `ml/tests/test_key_secondary.py` lists the modules that may use that analysis: the table of 2023, and
  now `test_run/measure.py`, which repeats it on the two later years. Only the table names its output.
* `ml/tests/test_run_shifts.py`, `test_run_measure.py`, `test_run_check.py`, `test_run_report.py` and
  `test_run_publish.py`: S4b, the metrics, the second opinion, the tables and each reason not to publish.
  A mistake planted in every kind of number that `check.py` covers is found.
* `ml/tests/test_run_files.py` and `test_run_rehearse.py`: STOP 1's list and the rehearsal, on the invented
  repository. A value that differs is named without being shown. The calibrator of another seed, and
  each model's calibrated risks changed by one part in 10^12, are found.
* `ml/tests/test_run_command.py`: the whole command, from the list to the published results; an
  interrupted download, scoring and measuring; and the clean process, in a real one. The texts are
  searched for collision identifiers.

## Pros and Cons of the Options

### 1 (b), the first request to DfT

* Good, because it is the strictest reading.
* Bad, because a dropped connection in an hour's download would end the evaluation, with nothing
  learned about any model.

### 2 (b), started by Claude Code

* Good, because it saves the owner a step.
* Bad, because the last action before an evaluation that cannot be repeated would not be the owner's.

### 3 (b), a DVC stage

* Good, because CI would reproduce the result.
* Bad, because it breaks "exactly once", and the raw rows of 2024 would be in CI's cache.

### 4 (b), synthetic data only

* Good, because it is what issue #21 says.
* Bad, because a difference between the run's code and the pipeline's would show only during the run.

### 5 (b), published predictions

* Good, because anyone could recompute the metrics.
* Bad, because it publishes a risk and an outcome for each real collision. Whether to do so for 2023 is
  still open with the owner.

### 6 (b), an interval for every metric; 6 (c), none

* (b) is bad, because twelve shifts on two sets of collisions make many bootstrap runs, for a
  descriptive result.
* (c) is bad, because a change could not be told from noise.

### 7 (b), as soon as the command is ready

* Good, because DfT has less time to publish a new release.
* Bad, because the spec's order is not kept, and #154 would change the approved environment.

### 8 (b), 2024 only

* Good, because it is what issue #21 names.
* Bad, because the protocol asks for each year.

## More Information

* Issue #21; protocol §3, §4, §7, §8 and §10.
* ADR-0005 (the seal), ADR-0021 (the frozen files), ADR-0025 (S3, S4a and S4b).
