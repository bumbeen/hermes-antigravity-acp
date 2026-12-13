"""Standalone pytest fixtures and isolation guards for hermes-antigravity-acp.

Guarantees zero writes to the user's real ``~/.hermes`` or account home:
- Isolates ``HOME`` and ``HERMES_HOME`` into distinct directories (never
  ``HERMES_HOME == $HOME/.hermes``, which trips Hermes's live-DB guard).
- Sets ``HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME=1`` by default for fake-agy runs.
- Patches ``hermes_constants.account_default_hermes_home`` when importable.
- Tears down ``ACPSessionPool`` cleanly after each test.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import suppress
import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import sys
import tempfile
from typing import Any

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
FAKE_AGY_SCRIPT = Path(__file__).resolve().with_name("fake_agy.py")

if str(PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_ROOT))

_SESSION_ISOLATION: dict[str, Any] = {
    "root": None,
    "saved_env": None,
    "saved_tempdir": None,
    "orig_account_default": None,
}


def _patch_account_default(hermes_home: Path) -> None:
    try:
        import hermes_constants
    except ImportError:
        return
    if _SESSION_ISOLATION["orig_account_default"] is None:
        _SESSION_ISOLATION["orig_account_default"] = hermes_constants.account_default_hermes_home
    hermes_constants.account_default_hermes_home = lambda: hermes_home


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config: pytest.Config) -> None:
    """Establish isolated HOME/HERMES_HOME before collection imports Hermes modules."""
    del config
    if _SESSION_ISOLATION["root"] is not None:
        return
    root = Path(tempfile.mkdtemp(prefix="hermes-agy-acp-pytest-", dir="/tmp"))
    for sub in ("home", "hermes", "tmp"):
        (root / sub).mkdir()
    _SESSION_ISOLATION["root"] = root
    _SESSION_ISOLATION["saved_env"] = {
        k: os.environ.get(k) for k in ("HOME", "HERMES_HOME", "TMPDIR")
    }
    _SESSION_ISOLATION["saved_tempdir"] = tempfile.tempdir
    os.environ["HOME"] = str(root / "home")
    os.environ["HERMES_HOME"] = str(root / "hermes")
    os.environ["TMPDIR"] = str(root / "tmp")
    tempfile.tempdir = None
    _patch_account_default((root / "hermes").resolve())


def pytest_unconfigure(config: pytest.Config) -> None:
    """Tear down pools and restore process environment after pytest exits."""
    del config
    with suppress(Exception):
        import session_pool
        session_pool.shutdown_all_sync()

    if _SESSION_ISOLATION["orig_account_default"] is not None:
        with suppress(ImportError):
            import hermes_constants
            hermes_constants.account_default_hermes_home = _SESSION_ISOLATION["orig_account_default"]
        _SESSION_ISOLATION["orig_account_default"] = None

    if _SESSION_ISOLATION["saved_env"] is not None:
        for key, value in _SESSION_ISOLATION["saved_env"].items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        tempfile.tempdir = _SESSION_ISOLATION["saved_tempdir"]
        _SESSION_ISOLATION["saved_env"] = None

    if _SESSION_ISOLATION["root"] is not None:
        shutil.rmtree(_SESSION_ISOLATION["root"], ignore_errors=True)
        _SESSION_ISOLATION["root"] = None


def _shutdown_all_loaded_pools() -> None:
    """Shut down both the flat-imported pool and any plugin-loaded pool copies."""
    with suppress(Exception):
        import session_pool
        session_pool.shutdown_all_sync()
    with suppress(Exception):
        import config as plugin_config
        plugin_config.clear_observed_context_lengths()
        plugin_config.clear_observed_thinking_levels()
    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if mod_name.endswith(".session_pool") and hasattr(mod, "shutdown_all_sync"):
            with suppress(Exception):
                mod.shutdown_all_sync()
        if mod_name.endswith(".config") and hasattr(mod, "clear_observed_context_lengths"):
            with suppress(Exception):
                mod.clear_observed_context_lengths()
                mod.clear_observed_thinking_levels()


@pytest.fixture(autouse=True)
def isolated_hermes_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Per-test isolated ``HOME`` and ``HERMES_HOME`` (strictly distinct paths)."""
    fake_home = tmp_path / "home"
    fake_hermes = tmp_path / "hermes"
    fake_home.mkdir(parents=True, exist_ok=True)
    fake_hermes.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("HERMES_HOME", str(fake_hermes))
    monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", "1")
    for var in ("HERMES_ANTIGRAVITY_ACP_COMMAND", "AGY_COMMAND", "HERMES_ANTIGRAVITY_ACP_ARGS"):
        monkeypatch.delenv(var, raising=False)

    with suppress(ImportError):
        import hermes_constants
        monkeypatch.setattr(hermes_constants, "account_default_hermes_home", lambda: fake_hermes)

    yield {"home": fake_home, "hermes_home": fake_hermes, "tmp_path": tmp_path}

    _shutdown_all_loaded_pools()
    with suppress(Exception):
        from approval import gate
        gate.clear_session(gate.get_current_session_key())


@pytest.fixture
def make_fake_agy(tmp_path: Path) -> Callable[..., dict[str, Any]]:
    """Create an executable wrapper script launching ``tests/fake_agy.py``.

    Returns ``{"binary": Path, "log_path": Path, "read_log": Callable[[], list[dict]]}``.
    Passes ``--log <path>`` directly in the wrapper argv so ``build_clean_agy_env``
    stripping custom env vars does not hide the RPC transcript.
    """
    counter = [0]

    def _factory(
        *,
        name: str | None = None,
        extra_flags: Sequence[str] = (),
        log_path: Path | None = None,
    ) -> dict[str, Any]:
        counter[0] += 1
        stem = name or f"fake-agy-{counter[0]}"
        wrapper_path = tmp_path / "bin" / stem
        wrapper_path.parent.mkdir(parents=True, exist_ok=True)
        resolved_log = log_path or (tmp_path / "logs" / f"{stem}.jsonl")
        resolved_log.parent.mkdir(parents=True, exist_ok=True)

        cmd_parts = [
            sys.executable,
            "-B",
            str(FAKE_AGY_SCRIPT),
            "--log",
            str(resolved_log),
            *list(extra_flags),
        ]
        quoted = " ".join(shlex.quote(p) for p in cmd_parts)
        wrapper_path.write_text(
            f"#!/usr/bin/env bash\nexec {quoted} \"$@\"\n",
            encoding="utf-8",
        )
        wrapper_path.chmod(wrapper_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        def _read_log() -> list[dict[str, Any]]:
            if not resolved_log.is_file():
                return []
            out: list[dict[str, Any]] = []
            for line in resolved_log.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    out.append(json.loads(line))
            return out

        return {
            "binary": wrapper_path,
            "log_path": resolved_log,
            "read_log": _read_log,
        }

    return _factory
