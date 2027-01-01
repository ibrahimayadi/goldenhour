"""What the server runs: ``uvicorn goldenhour_api.main:app``."""

from __future__ import annotations

import logging
import os

from goldenhour_api import logs
from goldenhour_api.app import create_app
from goldenhour_api.model_files import ModelFilesError
from goldenhour_api.settings import Settings, SettingsError

logs.configure()
logger = logging.getLogger(__name__)
try:
    app = create_app(Settings.from_environment(os.environ))
except (ModelFilesError, SettingsError) as error:
    logger.critical("the API does not start: %s", error)
    raise
logger.info("the API is ready")
