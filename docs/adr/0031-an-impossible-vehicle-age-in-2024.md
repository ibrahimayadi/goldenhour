---
status: accepted
date: 2026-12-29
decision-makers: project owner (allowed the one private file to be opened, then asked for this correction to be prepared, on 2026-12-29; accepted the same day, with the merge of #183); Claude Code (proposed in issue #21)
---

# Accept one impossible vehicle age in the 2024 data

## Context and Problem Statement

The owner started the single test run, `test-2024-run-1`, on 2026-12-29. It fetched 2024, checked it
against the data contracts, and stopped:

    vehicle.age_of_vehicle: integer_in_range, 26 rows

No model had seen 2024. The protocol (§10) says that nothing is scored when a contract fails, and that
the owner decides, in an ADR. ADR-0028 lets a newly approved run replace one that stopped before scoring.

The contract asks for a whole number from -1 (unknown) to 150. The owner then allowed one private file to
be opened, the list of failures that the run keeps. It holds the distinct failing values, at most five.
It lists one: **2023**. So all 26 rows, of 183,514, have a vehicle age of 2023.

**It is not a vehicle's age.** From 2019 to 2023 the highest age is 123 (counted once in the raw files, on
2026-12-29), and 2023 never occurs.

**It is very unlikely to be a reading error:**

* the SHA-256 of DfT's three complete files are those of the training data's release;
* a shifted row would break the checks of the neighbouring columns, and no other check failed;
* the same check passes on every row of 2019 to 2023 and of 2025, read by the same code. For 2025, DfT had
  already corrected this very column in November 2026 (ADR-0005). Whether that was the same defect is not
  known;
* each row's collision year was checked to be 2024, so 2023 was not copied from there.

**The likely cause** is an age computed as 2024 minus a placeholder year of 1. A year entered in place of
an age is possible too, but 26 identical values make it less likely. Neither is proven, DfT has not
confirmed it, and the decision does not depend on it.

**The column cannot change a prediction or a metric.** The allowlist denies it, because it comes from a
registration lookup after the event. No feature, borderline feature, label, join or exclusion rule reads
it.

How can the test go on without weakening the contracts?

## Decision Drivers

* The correction comes after a value of 2024 was seen, so it must not be able to favour any model.
* The population of the test stays the one that the protocol defines.
* Any other unexpected value still stops the run.
* The data stay as DfT published them, and the exception is visible (ADR-0009).

## Considered Options

1. Accept this exact value, in this column, for 2024 only.
2. Raise the maximum to 2023.
3. Remove the range check of the column.
4. Replace the value with -1 (unknown).
5. Leave out the 26 rows, or their collisions.
6. Stop here, and report that the test was not carried out.

## Decision Outcome

Chosen option: "1". `ml/configs/contracts.yaml` lists the value with its year and its reason, as ADR-0009
does for the codes that DfT's guide omits. The comparison is on the exact text. The range stays -1 to 150,
in 2024 too. The rows stay, and the value is not altered.

**This is a deviation from the protocol**, which asks 2024 to pass "the same data contracts". It is
reported as one here, in `docs/STATUS.md` and with the final results.

**What was learned about 2024 before this decision:**

* the number of rows of the three tables;
* this value and its number of rows;
* that every other check of a single table passes, that every vehicle and casualty belongs to a collision
  of 2024, and that every casualty belongs to a vehicle, since the run reported one failed check only.

No outcome, feature or prediction was seen. The run also stored DfT's national totals for 2024 beside the
rows. They count outcomes. The run stopped before comparing them with the rows and did not display them,
and Claude Code has not opened them. Nothing else in the protocol changes: the models, the thresholds, the
features, the population and the primary comparison are the same.

**What must happen next.** The pipeline runs in full, started by hand, on the exact commit to be approved
(ADR-0028). The owner then approves a new run that names the one it replaces, in a pull request that
changes the approval file only. The command refuses the run if a model, a threshold, the allowlist or
`params.yaml` differs. It uses the copy of 2024 that is already stored, after checking it against the log.
Both runs stay in the log.

**What this does not settle.** The checks that come after the one that failed have not run on 2024:

* the numbers of vehicles and casualties that each collision declares, its severity against its
  casualties', and the vehicle type that some casualty types require;
* the population and the contract of the joined table;
* DfT's totals for the year;
* the building of the features, and the checks of the models' inputs before the scoring.

If one fails, nothing is scored. This exception does not cover it, and the owner decides again.

### Consequences

* Good, because the change is as narrow as the evidence: one value, one column, one year.
* Good, because every output of the pipeline stays byte-identical: no year that it reads is concerned.
* Bad, because the contract of a sealed year was changed after that year had been fetched. The defence is
  that nothing scored depends on the column, which the tests check.
* Bad, because the test run does not print how many rows passed through the exception. The number is
  known: the stored copy cannot change without the run refusing it, and the first run counted 26. The
  pipeline's report on data quality would count them if a build ever reads 2024, as for ADR-0009's codes.
* Later work that uses `age_of_vehicle` for 2024 must treat 2023 as unknown.

### Confirmation

* `ml/tests/test_contracts.py`: the repository accepts exactly this value, column and year. It refuses
  2023 in 2019, 2022, 2023 and 2025 and as a driver's age, and refuses other impossible ages in 2024.
* `ml/tests/test_run_prepare.py`, on invented data: with this value, the files of features and of outcomes
  are the same to the byte as without it. Another impossible age stops the run.
* The pipeline rebuilds every committed output unchanged.

### Note (2026-12-30): the second run

`test-2024-run-2` finished on 2026-12-30, with this exception. Every check listed under "What this does not
settle" passed, since the run stops otherwise. The deviation is reported with the results in the README and in
`docs/STATUS.md`. The generated tables do not mention it, because they are made from the metrics only.

Above, "Claude Code has not opened them" was true when written. On 2026-12-30, after the results were published,
a text search by Claude Code read the file with DfT's totals by mistake, without showing its content
(`docs/STATUS.md`, "Test-set evaluation log").

## Pros and Cons of the Options

### 2. Raise the maximum

* Bad, because any wrong age from 151 to 2022 would pass too, in every year.

### 3. Remove the check

* Bad, because it gives up a protection to accept a single value.

### 4. Replace the value

* Good, because -1 is what the value most likely means.
* Bad, because the test's data would no longer be DfT's, for a column that nothing reads.

### 5. Leave rows out

* Bad, because it changes the test's population after the data were fetched, on a criterion that the
  protocol does not have.

### 6. Stop here

* Good, because it keeps the protocol to the letter.
* Bad, because an error in an unused column would prevent the project's only unbiased estimate.

## More Information

Issue #21. Protocol §10. ADR-0005 (the release), ADR-0009 (reviewed exceptions), ADR-0028 (the run).
