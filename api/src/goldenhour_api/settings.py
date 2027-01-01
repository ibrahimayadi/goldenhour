"""The API's settings, read from the environment when it starts."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

ALLOWED_ORIGINS = "GOLDENHOUR_ALLOWED_ORIGINS"
# https, or http on this computer only. No wildcard, path or trailing slash: a browser sends none.
ORIGIN = re.compile(r"https://[a-z0-9.-]+(:\d+)?|http://(localhost|127\.0\.0\.1)(:\d+)?")


class SettingsError(ValueError):
    """A setting is not one the API accepts."""


@dataclass(frozen=True)
class Settings:
    """What can differ between two places that run the API.

    Attributes:
        allowed_origins: The websites whose pages may call the API from a browser. None by default.
    """

    allowed_origins: tuple[str, ...] = ()

    @classmethod
    def from_environment(cls, environment: Mapping[str, str]) -> Self:
        """Read the settings.

        Args:
            environment: The environment variables.

        Returns:
            The settings.

        Raises:
            SettingsError: If an allowed origin is not one exact website.
        """
        listed = environment.get(ALLOWED_ORIGINS, "").split(",")
        origins = tuple(origin.strip() for origin in listed if origin.strip())
        for origin in origins:
            if not ORIGIN.fullmatch(origin):
                raise SettingsError(f"{ALLOWED_ORIGINS}: {origin!r} is not an exact https origin")
        return cls(allowed_origins=origins)
