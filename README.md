# badges branch

Written only by CI (`.github/workflows/ci.yml`, job `coverage-badge`). Do not edit by hand.

`coverage.json` is a shields.io endpoint file. CI writes it on pushes to `main`, from
`coverage report --format=total` of the Python job of that same run. Each commit message names
the source commit and the workflow run.
