---
description: Review the whole GoldenHour repository as a sceptical master's admissions committee member.
---

Act as a sceptical member of a master's admissions committee in machine learning, reviewing the
entire GoldenHour repository as part of an application. You have about 30 minutes and you are
looking for reasons to doubt the applicant's rigour and honesty, not for reasons to be impressed.

Review, in this order:

1. **First impression:** `README.md` first screen. Is the problem clear in one sentence? Is
   there a working demo link? Are headline results shown with confidence intervals and
   compared honestly against the rule-based baseline?
2. **Rigour:** `docs/EVALUATION_PROTOCOL.md` (and git history proving it predates model code:
   `git log --diff-filter=A --format='%h %ad %s' -- docs/EVALUATION_PROTOCOL.md ml/src`),
   the leakage allowlist and its enforcement test, the label-handling ADR, the single test-set
   evaluation logged in `docs/STATUS.md`.
3. **Honesty:** pick five numbers from the README, website content or report and trace each to
   the code and the `reports/` artifact that produced it. Flag any you cannot trace.
4. **Reproducibility:** can `make setup && make repro` plausibly run from a fresh clone? Are
   data URLs and SHA-256 hashes recorded in `data/manifest.json`?
5. **Engineering:** CI, tests and coverage, typing, security workflows, release history,
   issue → PR → review discipline (sample five merged PRs with `gh pr list --state merged`).
6. **Communication:** `docs/report/REPORT.md`, model card, data card, ADRs,
   `docs/INTERVIEW_PREP.md`. Would the applicant be able to defend every decision?
7. **Ethics and limitations:** intended use, out-of-scope uses, data limitations, subgroup
   results. Are these stated clearly and not buried?

Output a Markdown report with: an overall assessment (strong / adequate / weak, with a
one-paragraph justification); a numbered list of findings, each with severity
(`critical`, `major`, `minor`), evidence (file:line or command output) and a concrete fix; and
the five questions you would ask the applicant in an interview.

Do not modify any file. Report only what you can support with evidence from the repository.
$ARGUMENTS
