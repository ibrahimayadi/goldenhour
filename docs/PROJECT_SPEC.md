# GoldenHour: Project Specification (v1)

> This file is the source of truth for scope. If reality (data, APIs, platform limits) contradicts it, follow reality, tell the owner, and record an ADR in `docs/adr/`.

---

## 1. Problem

When a road collision is reported, emergency dispatchers must decide quickly what to send: ambulance, air ambulance, fire rescue. For serious trauma, outcomes depend heavily on the first hour (the "golden hour"). Dispatch has to be prioritised before anyone knows how badly people are hurt.

**Research questions**
- **RQ1.** Using only information available at the first report, how well can we tell KSI (killed or seriously injured) collisions from slight ones, and are the predicted probabilities calibrated?
- **RQ2.** At a fixed dispatch alert budget (flagging the top 10/20/30% of reports), how many more KSI collisions does the model catch than a transparent rule-based heuristic?
- **RQ3.** Are performance and calibration consistent across England/Scotland/Wales, urban/rural areas, day/night and road-user groups?
- **RQ4.** Where are collisions systematically more severe than the model expects given their conditions? Those places are candidates for road-safety engineering review.

**Intended use:** a research demo and decision-support prototype.
**Out of scope:** real operational dispatch, judgments about individual drivers, insurance pricing, targeting enforcement at individuals. State this clearly on the website and in the model card.

---

## 2. Data

- **Source:** UK Department for Transport, "Road safety open data" (STATS19) on gov.uk: collision, vehicle and casualty CSV files. Use **2019–2024 final data** and **2025 provisional data**. Find the current URLs on the gov.uk page; don't hard-code guesses.
- **Codebook:** download the official data guide (xlsx) and decode every coded field from it, programmatically, with tests.
- **Label measurement issue:** police forces moved to injury-based reporting systems (CRaSH/COPA) at different times, and this changes how "serious" gets recorded. DfT publishes record-level severity-adjustment probabilities (`Adjusted_Serious` / `Adjusted_Slight`). Investigate this in EDA, then choose and justify in an ADR one of:
  - (a) adjusted probabilities as soft labels or sample weights,
  - (b) restricting to forces using injury-based systems,
  - (c) reporting system as a feature, plus a sensitivity analysis.
- **Licence:** Open Government Licence v3.0. Attribution goes in the README, the website footer and `DATA_CARD.md`.
- **Data contracts:** pandera schemas for the raw and processed tables. Tests for: unique collision IDs, referential integrity (every vehicle and casualty joins to a collision), date ranges, allowed code values, and expected row counts per year (±tolerance).
- **Versioning:** a DVC pipeline (`dvc.yaml`, parameters in `params.yaml`). Record each raw file's URL and SHA-256 in `data/manifest.json`. Raw data is never committed. Processed Parquet files and model artifacts are published as GitHub Release assets.
- Optional enrichment, kept only if it improves validation metrics: urban/rural classification, real darkness from sunrise/sunset times (astral).

---

## 3. Evaluation protocol (write and commit it BEFORE any modelling)

Commit `docs/EVALUATION_PROTOCOL.md` in milestone M1. The git history must show it came before any model code. Contents:

- **Splits (time-based, never random):** train 2019–2022, validation 2023, **test 2024 (sealed, evaluated once)**, plus 2025 provisional as an out-of-time drift and robustness check. Discuss the 2020 COVID anomaly. Hyperparameter tuning uses an inner time split (train 2019–2021, validate 2022). Calibration and decision thresholds are fitted on 2023 only.
- **Primary metric:** PR-AUC (KSI is the minority class).
- **Secondary metrics:** ROC-AUC, Brier score, log loss, calibration curve, ECE, calibration slope and intercept.
- **Operational metric:** KSI recall and precision at alert budgets of 10/20/30%.
- **Decision value:** decision curve analysis (net benefit vs treat-all, treat-none and the rule-based baseline).
- **Statistics:** 95% confidence intervals from 2,000 bootstrap resamples. Model-vs-baseline differences come from a *paired* bootstrap. Five seeds, reported as mean ± sd.
- **Reporting:** follow the TRIPOD+AI reporting guideline. Verify its current version and include the completed checklist as an appendix of the report.

---

## 4. Modelling

- **Unit:** one collision. **Target:** KSI (fatal or serious) vs slight. Secondary analysis: fatal only (very rare class).
- **Features:** call-time features only, joined from the vehicle and casualty tables: time and calendar; location and area type; road type; speed limit; junction; light, weather and road surface; number of vehicles; pedestrian / cyclist / motorcyclist / HGV / bus involved; vehicle manoeuvres; age bands where plausibly known at call time.
- **Leakage control:** `ml/configs/features_allowlist.yaml` lists every allowed feature with a one-line justification ("known at first report because…"). Exclude anything known only after investigation or derived from severity: police attendance, any adjusted or enhanced severity column, casualty severity. For borderline fields (e.g. number of casualties), train with and without them and report both. A test fails if any non-allowlisted column reaches a model.
- **Baselines (all required):**
  1. prior rate;
  2. a rule-based triage heuristic, written as transparent code (e.g. pedestrian or motorcyclist involved, OR speed limit ≥ 60 mph, OR darkness with no street lighting);
  3. logistic regression with one-hot features.
- **Main model:** LightGBM (try CatBoost only if there's a reason; write an ADR either way). Optuna tuning (≥ 50 trials) on the inner split; compare class weighting vs none on validation; deterministic settings. Then calibrate (isotonic vs Platt, chosen on 2023).
- **Analyses (all required, each with figures in `reports/figures/` and numbers in `reports/metrics/`):**
  - ablation by feature group (temporal, spatial, road, environment, involvement);
  - learning curve (performance vs training size);
  - per-year stability, 2019–2025;
  - subgroups with fairlearn `MetricFrame`: discrimination *and* calibration per group;
  - SHAP: global importance, dependence plots (speed limit, lighting, road type, vulnerable road users, age), local explanations;
  - error analysis of false negatives (KSI predicted as low risk), with patterns explained;
  - decision curve analysis;
  - fatal-only secondary model.
- **Spatial layer (RQ4):** compute expected KSI per collision from the model, then aggregate to H3 hexagons (resolution chosen for readability; ADR) and to local authorities. Show observed rate, expected rate and excess (observed − expected) with **empirical Bayes shrinkage** and a minimum count, plus a **funnel plot** so small areas don't look extreme.
- **Experiment tracking:** MLflow with a local file store (gitignored) logs every run's params, metrics and artifacts. DVC tracks params and metrics. `models/registry.json` records, per model version: model hash, data hash, git SHA, params, validation and test metrics, and promotion status.

---

## 5. Architecture

```
ml/ (DVC pipeline, offline)
  └─ artifacts: model.txt, calibration.json, thresholds.json, metadata.json, map layers
       └─ `make export` copies them, with checksum verification, into api/ and web/public/
api/ (FastAPI, Python function on Vercel)   ←  web/ (Next.js on Vercel) rewrites /api/v1/* here
```

Check Vercel's *current* docs for monorepos and the Python runtime before setting this up. Default plan: **two Vercel projects from one repo** (root directories `web/` and `api/`), with Next.js rewrites proxying `/api/v1/*` to the API project (no CORS problems). If a single project is cleaner today, write an ADR.

### API (`api/`)
- FastAPI + Pydantic v2. Runtime dependencies stay minimal: fastapi, pydantic, numpy, lightgbm. No pandas/sklearn/shap at runtime.
- Versioned routes under `/v1`:
  - `GET /v1/health`
  - `GET /v1/model`: version, training window, test metrics, data licence.
  - `POST /v1/triage`: call-time inputs → calibrated KSI probability, priority level P1/P2/P3 (thresholds from validation), top-5 factors via LightGBM `pred_contrib` (TreeSHAP), model version.
  - OpenAPI docs at `/v1/docs`.
- Input enums generated from the data guide. Errors in RFC 9457 `application/problem+json` format. Request-ID header. Structured JSON logs. CORS restricted to the site. Model loaded once per instance. Target: warm p95 latency < 300 ms.
- Tests: unit tests; **golden-prediction tests** (fixed inputs → stored outputs); **contract tests with Schemathesis** against the OpenAPI schema.

### Web (`web/`)
- Next.js App Router, TypeScript strict, Tailwind. Typed client generated from the API's OpenAPI schema, plus zod.

---

## 6. Website

**Pages**
1. **Triage simulator:** a dispatcher-style form (date/time, location picked on the map, road type, speed limit, junction, light/weather/surface, vehicles and road users involved) → risk gauge, priority level, and a "why" panel with the top factors. Three pre-filled realistic example calls.
2. **Severity map:** MapLibre GL with a free basemap that needs no API key (with attribution). Toggle observed / expected / excess (shrunk) severity; click a hexagon for its stats and funnel-plot position.
3. **Model performance:** PR curve, calibration curve, recall at budget vs the rule baseline, decision curve, subgroup table, per-year stability, 2025 drift check.
4. **What drives severity:** SHAP insights in plain language for a non-technical road-safety audience.
5. **Methodology & model card:** framing, data, label adjustment, leakage control, evaluation protocol, limitations (police-reported data undercounts injuries; no traffic-exposure data; decision support only).

**Quality bars (enforced in CI)**
- Lighthouse CI ≥ 95 for performance, accessibility, best practices and SEO on the home and triage pages (budgets in `lighthouserc`).
- WCAG 2.1 AA: axe checks in Playwright with zero serious or critical violations.
- Responsive down to 360 px; dark/light mode; loading, error and empty states everywhere.
- Metadata, Open Graph image, sitemap.xml, robots.txt.
- Vercel Analytics + Speed Insights.
- Map data ≤ 2 MB gzipped (otherwise use PMTiles).
- A visible "research prototype, not for operational use" notice.

---

## 7. Repository and GitHub standards

**Root files:** `README.md`, `LICENSE` (MIT for code; a separate note that the data is under OGL v3), `CITATION.cff`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `CHANGELOG.md` (release-please), `.editorconfig`, `.gitignore`, `.env.example`, `.pre-commit-config.yaml` (ruff, prettier, gitleaks, end-of-file, large-file check), `.devcontainer/` (Python + uv + Node + pnpm, one-click Codespaces), `Dockerfile` (reproduces the ML pipeline), `Makefile`, `dvc.yaml`, `params.yaml`.

**`.github/`:** `workflows/`, `ISSUE_TEMPLATE/` (bug, feature, experiment), `PULL_REQUEST_TEMPLATE.md`, `dependabot.yml` (uv/pip, npm, github-actions), `CODEOWNERS`.

**Workflows**

| Workflow | Trigger | Does |
|---|---|---|
| `ci.yml` | PR, push to main | lint, typecheck, tests + coverage for Python and TS; path filters; uv/pnpm caching |
| `ml-pipeline.yml` | every PR, pushes to main, weekly, by hand (the job is skipped when no pipeline file changed (#98, ADR-0004), or when a push to main is proven to repeat its PR's passed run (#172, ADR-0029); never on the weekly or manual run) | `dvc repro`, then posts `dvc metrics diff --md` vs main as a PR comment |
| `e2e.yml` | Vercel preview deployment ready | Playwright + axe + Lighthouse CI against the preview URL |
| `security.yml` | PR, weekly | CodeQL (Python, TS), gitleaks, pip-audit, pnpm audit, OpenSSF Scorecard |
| `release.yml` | push to main | release-please; on release, dispatch `release-assets.yml` with the new tag |
| `release-assets.yml` | dispatched by `release.yml`, or by hand | rebuild the tag and, only if it reproduced the committed outputs, attach the model, metrics and processed data, with checksums (a dry run attaches nothing) |
| `retrain.yml` | monthly cron + manual | checks for new DfT data; if found: retrain, evaluate, and **open a PR** with the metrics comparison (never auto-merge) |
| `uptime.yml` | daily | calls production `/v1/health`; opens an issue on failure |

The `release.yml` and `release-assets.yml` rows were amended by the owner on 2026-12-10
(ADR-0016).

All workflows: third-party actions pinned to commit SHAs, least-privilege `permissions:`, `concurrency` groups, timeouts.

**Repo settings (guide the owner step by step; they do these themselves):**
- a ruleset on `main` (PR required, required status checks, linear history, no force push, no deletion);
- squash-merge only; auto-delete head branches;
- Dependabot alerts; secret scanning + push protection;
- repo About text, website link, topics; a social preview image;
- Zenodo–GitHub integration (DOI minted on the v1.0.0 release).

**Project management:** a GitHub Project board (Backlog → In progress → In review → Done); milestones M0–M7; labels `type:*`, `area:ml|api|web|infra|docs`, `priority:*`.

**README badges:** CI, coverage, CodeQL, OpenSSF Scorecard, licence, Python version, live demo, DOI, "Open in GitHub Codespaces".

**Claude Code config (committed):**
- `.claude/agents/reviewer.md`: a strict reviewer subagent. It reviews each PR diff with fresh context for correctness, leakage, test gaps, security and clarity.
- `.claude/commands/committee-review.md`: reviews the entire repo as a sceptical admissions-committee member.
- A formatting hook that runs ruff format / prettier on edited files (check the current Claude Code hooks docs).

---

## 8. Documentation

- **README.md.** First screen: the problem in one sentence, live demo link, headline results table (model vs baselines, with 95% CIs), a screenshot or GIF, and a Mermaid architecture diagram. Then: quick start (Codespaces + local), reproduction, project structure, results, limitations, attribution, citation.
- `docs/STATUS.md`: running project status.
- `docs/adr/NNNN-title.md`: ADRs in MADR format.
- `docs/EVALUATION_PROTOCOL.md`: §3, written before modelling.
- `MODEL_CARD.md` (Mitchell et al. structure) and `DATA_CARD.md` (Datasheets-for-Datasets questions).
- `docs/report/REPORT.md`: a 6–8 page technical report written like a short paper (Abstract, Introduction, Related Work, Data, Methods, Evaluation Protocol, Results, Subgroup & Error Analysis, Spatial Analysis, Limitations, Ethics, Conclusion), with a TRIPOD+AI checklist appendix and a PDF built with pandoc.
- `docs/INTERVIEW_PREP.md`: 25 questions an admissions committee or ML interviewer would likely ask about this project, each with a concise answer that points to the evidence in the repo.

---

## 9. Milestones (each one is a GitHub milestone; STOP = wait for the owner's explicit "go")

| # | Milestone | Must deliver | Release |
|---|---|---|---|
| M0 | Bootstrap | `gh repo create` (public); skeleton with all root files; CI green on the skeleton; templates; pre-commit; devcontainer; Claude Code config; project board, labels, milestones; issues for M1–M7 with acceptance criteria; guide the owner through repo settings. **STOP** | – |
| M1 | Data & protocol | download + manifest; decoding; joins; pandera contracts + tests; DVC stages; EDA notebook (rows/year, KSI rate per year and per force, reporting-system finding, 5 key plots); feature allowlist; label-handling ADR; `EVALUATION_PROTOCOL.md`; `DATA_CARD.md` draft. **STOP** | v0.1.0 |
| M2 | Baselines | evaluation framework (metrics, bootstrap, plots); 3 baselines on validation; metrics-diff bot working. **STOP** with the results table | v0.2.0 |
| M3 | Model & analysis | tuning, calibration, 5 seeds, every analysis in §4 on validation. **STOP before touching the test set.** Then the single test evaluation. **STOP** with final results vs baselines | v0.3.0 |
| M4 | API | export step; FastAPI; golden + contract tests; preview deployment working | v0.4.0 |
| M5 | Website | all 5 pages; Lighthouse + axe passing in CI on previews | v0.5.0 |
| M6 | Production | production deploys of web + api; uptime workflow; retrain workflow dry run; e2e on production | v1.0.0-rc.1 |
| M7 | Docs & review | report + PDF, model card, data card, INTERVIEW_PREP; `/committee-review` pass; fix every finding; final README polish. **STOP** | v1.0.0 + DOI |

v0.1.0 was never cut: the owner decided on 2026-12-10 that the first release is v0.2.0, which covers M0–M2, with its assets (#100).

---

## 10. Project Definition of Done (the "10/10" checklist)

- [ ] Live site and API on Vercel, linked in the README and the repo About section.
- [ ] A fresh clone (or Codespace) runs `make setup && make repro` and reproduces the reported metrics (deterministic settings; identical to 1e-6).
- [ ] CI green; coverage ≥ 85% on `ml/src` and `api/`; `mypy --strict` and TS strict clean.
- [ ] The evaluation protocol is committed before any model code (provable from git history).
- [ ] Test set evaluated once; every headline number has a 95% CI; the README states honestly whether and by how much the model beats the rule baseline.
- [ ] Calibration, subgroup, ablation, learning-curve, decision-curve and error analyses present, with figures.
- [ ] Leakage allowlist + enforcement test in place.
- [ ] Every change went through an issue → branch → PR → green CI → review → squash merge; Conventional Commits; tagged releases with changelog.
- [ ] Security workflows green; gitleaks finds no secrets in history; actions pinned.
- [ ] Lighthouse ≥ 95 and zero serious axe violations on key pages.
- [ ] Model card, data card, ADRs, report (+ TRIPOD+AI checklist), CITATION.cff, Zenodo DOI.
- [ ] `INTERVIEW_PREP.md` complete, and the owner can explain every ADR.

---

## 11. Non-goals

No deep learning unless an ADR shows it clearly beats LightGBM on validation. No user accounts or auth. No real dispatch-system integration. No paid services. No scraping. No feature that can't be tested.
