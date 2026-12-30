"""DVC loads only plain data from its own caches (SECURITY.md, "DVC's cache folder").

diskcache stores Python pickles, and loading a pickle can run any function it names. diskcache has
no fixed release: `dvc-data` closes the hole since 3.18.5 by refusing every class and function. A
later release that dropped this would match no advisory, so no audit would report it.
"""

from __future__ import annotations

import os
from pathlib import Path

import diskcache
import pytest
from dvc_data.hashfile.cache import Cache, DiskError


def test_dvc_refuses_a_cache_entry_that_names_a_function(tmp_path: Path) -> None:
    with diskcache.Cache(str(tmp_path)) as plain:
        plain["planted"] = os.getcwd  # harmless, and stored as a reference to the function
        plain["ordinary"] = ("md5", 3)
        assert plain["planted"] is os.getcwd, "the entry must be one that diskcache itself loads"
    with Cache(str(tmp_path)) as cache:
        assert cache["ordinary"] == ("md5", 3)
        with pytest.raises(DiskError):
            cache["planted"]
