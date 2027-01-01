"""The settings come from the environment, and a loose one stops the API."""

from __future__ import annotations

import pytest

from goldenhour_api.settings import ALLOWED_ORIGINS, Settings, SettingsError


def test_without_a_setting_no_website_is_allowed() -> None:
    assert Settings.from_environment({}) == Settings(allowed_origins=())


def test_several_websites_can_be_listed() -> None:
    listed = "https://site.example, http://localhost:3000,"
    settings = Settings.from_environment({ALLOWED_ORIGINS: listed})
    assert settings.allowed_origins == ("https://site.example", "http://localhost:3000")


@pytest.mark.parametrize(
    "origin",
    [
        "*",
        "https://*.site.example",
        "https://site.example/",
        "http://site.example",
        "site.example",
        "null",
        "http://localhost.site.example",
    ],
)
def test_anything_but_an_exact_website_is_refused(origin: str) -> None:
    with pytest.raises(SettingsError, match="not an exact https origin"):
        Settings.from_environment({ALLOWED_ORIGINS: f"https://site.example,{origin}"})
