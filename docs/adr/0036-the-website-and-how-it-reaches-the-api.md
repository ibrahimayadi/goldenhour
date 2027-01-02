---
status: accepted
date: 2027-01-02
decision-makers: project owner (the eight choices of M5's plan and ten conditions, 2027-01-02); Claude Code (proposed the rest in issue #26, for the owner's review before the merge)
---

# Build the website with Next.js, and let only its server call the API

## Context and Problem Statement

Spec §5 and §6 ask for a Next.js website on Vercel, in a project of its own, next to the API's (ADR-0035). Until M6
both are private previews: Vercel lets nobody in without the owner's login. Issue #26 planned plain rewrites from
`/api/v1/*` to the API. A rewrite cannot prove who is calling, so the locked API would refuse it.

How does the website call the locked API without giving anyone a credential? And which tools build it?

## Decision Drivers

* The owner's conditions for M5: no exposed credentials, both previews private, free services only, and accessibility,
  security and tests from the first step.
* The project's rules: strict TypeScript, API types generated from the API's contract, and no weaker checks.

## Considered Options

For the connection:

1. **Vercel's Trusted Sources.** The website's server sends a short-lived token that Vercel gives it, and the API's
   project lists the website's as trusted. It is on
   [all plans](https://vercel.com/docs/deployment-protection/methods-to-bypass-deployment-protection/trusted-sources).
2. **Protection Bypass for Automation:** one long-lived secret, stored in the website's project.
3. **A public API,** called from the visitor's browser.

## Decision Outcome

**Option 1** (the owner's choice 3). Nothing has to be stored, so nothing can be stolen from a setting or a file.
Option 2 stays valid until somebody replaces it. Option 3 is not allowed before M6.

### How a call travels

1. The page in the browser calls its own website: `/api/v1/model` or `/api/v1/triage`. There is no third address.
2. The website's server reads its token, for that call only, and sends the call on to the API.
3. Vercel checks the token's signature and its project, then lets the call through to the API.
4. The server checks the answer against the API's contract, and builds a new answer from the checked data.

What keeps the token inside (`web/src/server/`):

* It goes to one kind of address only: a preview of the project `goldenhour-api`, as Vercel itself lists it for the same
  branch (`relatedProjects`). On any other deployment than a preview, the website calls nobody.
* Redirects are not followed, because one could lead the token elsewhere.
* No header of the visitor's reaches the API, and of the API's only its request ID comes back.
* Failures are logged as one word and a status. The visitor is told only that the model did not answer.
* Vercel gives the website its token in a header of each request, and in the environment during the build. A policy test
  refuses any other code of the website that names either one, or that passes a whole request on. `server-only` makes the
  build fail if a file for the browser imports this code.
* On the owner's computer the API is not locked, and gets no token.

`relatedProjects` needs the identifier of the API's project, which is now public in `web/vercel.json`. It names the
project and opens nothing.

**What the token is worth.** It lasts [two hours at most](https://vercel.com/docs/oidc/reference), and says "the preview of this website". Whoever can change the
website's server code could use it, and that is the owner: with the setting below, Vercel does not build a pull request from
a fork without their approval. Vercel can also issue a token that is valid for one named service only. Its page on trusted sources does
not say whether it accepts one between two of its projects, so the website sends the ordinary one.

This is access control between two projects. It does not protect the API from too many calls. That question belongs to M6,
when the site becomes public.

### Settings kept at Vercel

No test of this repository sees them. The project `goldenhour-web` exists since 2027-01-02, on the free plan (owner's go:
"Create it"). It stores no variable.

| Setting | Value | Otherwise |
|---|---|---|
| Root directory | `web` | Vercel finds no website at the root |
| Vercel Authentication | All Deployments | A production deployment would be public |
| Vercel's system variables | Exposed | The website does not learn where the API's preview is, and the build command below cancels every build |
| Ignored build step | ADR-0035's command, after the first deployment was cancelled on purpose, as explained there | Branches without a pull request would be built |
| [Git Fork Protection](https://vercel.com/docs/projects/project-configuration/security-settings) | On | A stranger's pull request would run at Vercel with the website's token |
| Node.js | 24 | Vercel's default is a newer version than the one that CI tests |
| Vercel's toolbar | Off | It adds a script from another site, which the pages' policy refuses |
| In the API's project: Trusted Sources | `goldenhour-web`, from preview to preview | The API refuses the website |

### Tools

| Choice | Reason |
|---|---|
| Next.js 16, React 19, Tailwind 4, zod 4, Vitest 5, Playwright and axe | Named by the spec or the issue, each at its current major version |
| Node.js 24, on the host, in CI and in the dev container | Supported [until April 2028](https://github.com/nodejs/Release). 22 ends in April 2027 |
| TypeScript 5.9, not 7 | `openapi-typescript` needs 5, and `typescript-eslint` anything below 6.1 |
| ESLint 10 with three plugins, without `eslint-config-next` | M5's plan said ESLint 9, which is [no longer supported](https://eslint.org/version-support). Next's bundle still brings plugins that stop at 9. What they checked about accessibility, axe checks in the browser |
| `openapi-typescript` 7.13 | The project's rules name it. Its authors now only maintain it, without security fixes. It runs during development only, on this repository's own file, and the types it writes are read in review |

Packages have exact versions. pnpm refuses a release younger than 7 days, one that lost the proof of its origin, and any
script at installation. `pnpm audit` and CodeQL run on every pull request, and once a week. `pnpm audit` fails on any known
advisory, but it does not block a merge: the repository's rules require `CI OK` and `pip-audit` only, and the owner decides
on them.

### Pages

* They are built once and served as files. Only the two addresses above run code for each visit.
* A Content Security Policy lets a page contact this website and nothing else. It allows the small scripts that Next.js
  writes into pages (`'unsafe-inline'`). The stricter form, with a new number for each visit, would build every page
  anew each time, and Next's support for hashes instead is experimental. The site has no accounts and shows nothing that a
  visitor wrote, so little is at stake. #28 has to add the map's tile server to the policy.
* The look follows British road signs: green, white and yellow for the way, black on yellow for warnings. They are
  made to be read at a glance, by day and by night. The typeface, Atkinson Hyperlegible Next, was made by the
  Braille Institute for readers with low vision. The website serves it itself.
* The notice "Research prototype, not for operational use" is above every page.

### Consequences

* Good, because neither project holds a secret, and the API needs no change.
* Good, because the website can be tested on a computer and in CI with the API itself, without Vercel.
* Bad, because every call passes through one more server.
* Bad, because the lock depends on Vercel's settings, listed above, where no test of this repository sees them: most of all
  Vercel Authentication on both projects, the API's list of trusted sources, and Git Fork Protection.
* Bad, because the website needs its own code to pass calls on, where a rewrite would have been one line.

### Confirmation

* `web/tests/unit/`: the token goes to the API's preview and nowhere else, whatever goes wrong.
* `web/tests/browser/`, with the API itself: the same call gets the same answer directly and through the website. A token
  planted in both places appears in no built file and in nothing that a browser receives. Every page, the one for errors
  included, passes axe's default rules and its rule for the size of buttons in light and dark mode, and fits a screen
  360 pixels wide.
* `tests/test_web_project.py`: CI runs these checks, versions are exact and equal everywhere, `main` is not deployed, and
  no code outside `web/src/server/` names a place of the token or passes a request on. It looks for the known ways to do so:
  a new one still needs a reviewer's eye.
* On the first real preview (2027-01-02, by hand, with the owner logged in):
  * The website got its answers from the locked API. For the contract's invented call, and for the model's card, they were
    identical to those of the same model on the owner's computer.
  * Without a login, the API and the website refused every call (a redirect to Vercel's login, or 401). An invented token and
    the website's own address as the sender did not help.
  * No page, script, answer or header that the browser received held a token, nor did the logs of the two projects.

  No automatic test repeats this: CI has no login. Issue #31 plans the tests on previews.
