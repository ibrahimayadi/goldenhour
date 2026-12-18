"""Settings shared by the ML package's tests."""

import os

# MLflow starts its usage-telemetry client when it is imported, unless this is set (ADR-0020).
# goldenhour.tracking sets it before its own import, but a test module that imports MLflow
# first, as isort orders them, would start the client: so the whole session sets it first.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
