"""DVC uses meteorjson, a fork of orjson, whose own releases have unfixed advisories (ADR-0017).

Since DVC 3.68.0, `dvc-data` and `sqltrie` import meteorjson themselves. The lock still excludes
orjson, and no import hook puts anything in its place. These tests check that:

* orjson is not installed and cannot be imported, DVC's two packages use meteorjson, and the two
  others that would use orjson do without it;
* DVC still transfers data;
* the flaws in SECURITY.md ("Advisories inherited from orjson") stay fixed.

The inputs for the two dumps overflows were sized by replaying orjson 3.13.0's buffer
reservations, and the NumPy array has a size that crossed its buffer in a sweep of sizes, so that
each writes past the buffer. On Windows, each crashed orjson 3.13.0 in every run recorded on
2026-12-11. Elsewhere an overflow can go unnoticed, so these tests guard meteorjson's fixes, and
the import tests are what keep orjson itself out. They run in a child process, so a regression
fails one test instead of crashing the test run.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

# DVC's packages that import meteorjson, by the module that holds the reference.
METEORJSON_USERS = ("dvc_data.json_compat", "sqltrie.serialized")


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    """Runs `code` in a fresh interpreter of this environment, as any new process would."""
    return subprocess.run(  # noqa: S603 - fixed code, this interpreter
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=300, check=False
    )


def test_orjson_is_not_installed() -> None:
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.distribution("orjson")


@pytest.mark.parametrize("flags", [[], ["-I"]], ids=["default", "isolated"])
def test_orjson_cannot_be_imported_in_a_new_process(flags: list[str]) -> None:
    """An import hook would be a `.pth` file, which only a new interpreter shows."""
    code = "try:\n    import orjson\nexcept ModuleNotFoundError:\n    print('absent')"
    result = subprocess.run(  # noqa: S603 - fixed code, this interpreter
        [sys.executable, *flags, "-c", code],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )
    assert result.stdout.strip() == "absent"


@pytest.mark.parametrize("module_name", METEORJSON_USERS)
def test_dvcs_packages_use_meteorjson(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module.meteorjson.__name__ == "meteorjson"


def test_mypy_and_jupyter_client_do_without_orjson() -> None:
    """Both use orjson if it is there, and Python's own json otherwise."""
    assert importlib.import_module("mypy.util").orjson is None
    assert importlib.import_module("jupyter_client.session").has_orjson is False


def test_dvc_index_round_trip(tmp_path: Path) -> None:
    """Without a JSON library that sqltrie supports, DVC once could not read this index back."""
    from dvc_data.hashfile.hash_info import HashInfo
    from dvc_data.hashfile.meta import Meta
    from dvc_data.index import DataIndex, DataIndexEntry

    path, key = str(tmp_path / "db.db"), ("data", "collisions.csv")
    index = DataIndex.open(path)
    index[key] = DataIndexEntry(key=key, meta=Meta(size=3), hash_info=HashInfo("md5", "abc"))
    index.commit()
    index.close()
    reopened = DataIndex.open(path)
    try:
        assert reopened[key].hash_info == HashInfo("md5", "abc")
    finally:
        reopened.close()


def test_dvc_transfers_through_a_local_remote(tmp_path: Path) -> None:
    """`push`, `fetch`, `checkout` and `pull` round-trip a file through DVC's persisted index.

    DVC's global and system config come from empty folders here, so the developer's own settings
    (a shared `cache.dir`, say, which would let `fetch` succeed without the remote) cannot apply.
    """
    repo, remote, site_cache = tmp_path / "repo", tmp_path / "remote", tmp_path / "site-cache"
    global_config, system_config = tmp_path / "global-config", tmp_path / "system-config"
    for folder in (repo, global_config, system_config):
        folder.mkdir()
    (global_config / "config").write_text(
        "[core]\n    check_update = false\n    analytics = false\n", encoding="utf-8"
    )
    env = {
        **os.environ,
        "DVC_GLOBAL_CONFIG_DIR": str(global_config),
        "DVC_SYSTEM_CONFIG_DIR": str(system_config),
        "DVC_SITE_CACHE_DIR": str(site_cache),
        "DVC_NO_ANALYTICS": "1",
    }

    def dvc(*args: str) -> None:
        subprocess.run(  # noqa: S603 - fixed arguments, this interpreter
            [sys.executable, "-m", "dvc", *args],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,
            check=True,
        )

    data = repo / "data.txt"
    dvc("init", "--no-scm")
    dvc("remote", "add", "--default", "local", str(remote))
    data.write_text("collision,severity\n1,serious\n", encoding="utf-8")
    dvc("add", "data.txt")
    dvc("push")
    assert any(site_cache.rglob("db.db")), "push did not use DVC's persisted data index"

    def forget_local_copy() -> None:
        """Deletes the file and the local cache, so only the remote holds the data."""
        data.unlink()
        cached = [path for path in (repo / ".dvc" / "cache").rglob("*") if path.is_file()]
        assert cached, "the data was not cached in the repository's own cache"
        for path in cached:
            path.chmod(stat.S_IWRITE)  # DVC makes cached files read-only
            path.unlink()

    forget_local_copy()
    dvc("fetch")
    dvc("checkout")
    assert data.read_text(encoding="utf-8") == "collision,severity\n1,serious\n"
    forget_local_copy()
    dvc("pull")
    assert data.read_text(encoding="utf-8") == "collision,severity\n1,serious\n"


def test_pysec_2026_4403_keys_are_not_substituted() -> None:
    """The disclosure's demonstration: orjson 3.13.0 returns {'admin': True} here."""
    import meteorjson

    meteorjson.loads(b'{"admin":false}')
    assert meteorjson.loads(b'{"group:tkim2bobgfja6gmln7n":true}') == {
        "group:tkim2bobgfja6gmln7n": True
    }


def test_pysec_2026_4405_a_released_view_is_refused() -> None:
    """orjson 3.13.0 decodes a released memoryview (here its storage is still alive)."""
    import meteorjson

    backing = bytearray(b'{"a":1}')
    view = memoryview(backing)
    view.release()
    with pytest.raises(meteorjson.JSONDecodeError):
        meteorjson.loads(view)


# Each snippet builds `obj` and `expected`, then checks `meteorjson.dumps(obj)` in a child process.
OVERFLOW_TRIGGERS = {
    "PYSEC-2026-4404": (
        "obj = ['\\x01' * n for n in (2023, 506, 126, 31)] + [-9223372036854775808] * 64\n"
        "expected = json.dumps(obj, separators=(',', ':')).encode()\n"
        "out = meteorjson.dumps(obj)\n"
    ),
    "PYSEC-2026-4406": (
        "obj = ['\\x01' * n for n in (471, 117, 29, 7)]\n"
        "for _ in range(250):\n"
        "    obj = [obj]\n"
        "expected = json.dumps(obj, separators=(',', ':')).encode()\n"
        "out = meteorjson.dumps(obj)\n"
    ),
    # CERT/CC VU#691395's NumPy flaw, probably CVE-2026-120505 (SECURITY.md); no advisory yet.
    "numpy-float64": (
        "import numpy\n"
        "obj = numpy.full(1320, -1.2345678901234567e-300)\n"
        "expected = json.dumps(obj.tolist(), separators=(',', ':')).encode()\n"
        "out = meteorjson.dumps(obj, option=meteorjson.OPT_SERIALIZE_NUMPY)\n"
    ),
}


@pytest.mark.parametrize("flaw", sorted(OVERFLOW_TRIGGERS))
def test_dumps_does_not_overflow_its_buffer(flaw: str) -> None:
    code = (
        "import json, meteorjson\n"
        f"{OVERFLOW_TRIGGERS[flaw]}"
        "churn = [bytes(size) for size in range(1, 20000, 13)]  # surface heap corruption\n"
        "print(out == expected)\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, f"{flaw}: child exited {result.returncode:#x} {result.stderr}"
    assert result.stdout.strip() == "True", f"{flaw}: output differs from json"
