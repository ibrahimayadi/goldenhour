---
status: accepted
date: 2026-12-02
decision-makers: project owner, Claude Code
---

# Record architecture decisions as MADR files in `docs/adr/`

## Context and Problem Statement

GoldenHour involves many choices that a reviewer will question: label handling, splits,
feature allowlisting, model family, calibration, spatial resolution, deployment layout. The
owner must be able to explain each one later. Where and how should those decisions be recorded?

## Decision Drivers

* Decisions must be reviewable alongside the code that implements them (same pull request).
* The format must be lightweight enough to write one ADR per significant decision.
* Rejected alternatives must be recorded, not only the chosen option.

## Considered Options

* MADR (Markdown Any Decision Records) files in `docs/adr/`
* Free-form notes in `docs/STATUS.md`
* GitHub Discussions or issue comments

## Decision Outcome

Chosen option: "MADR files in `docs/adr/`", because they are versioned with the code, reviewed
in the same pull request, and the template forces the considered options and their trade-offs to
be written down.

Files are numbered `NNNN-kebab-title.md`. `0000-template.md` is the template. An ADR that is
replaced is not deleted; its status becomes "superseded by ADR-NNNN".

### Consequences

* Good, because every decision has a durable, reviewable record with alternatives.
* Bad, because it adds writing overhead to each significant change.

### Confirmation

The reviewer subagent (`.claude/agents/reviewer.md`) checks that significant choices in a pull
request come with an ADR.

## More Information

MADR project: <https://adr.github.io/madr/>
