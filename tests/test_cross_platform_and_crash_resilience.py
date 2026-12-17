"""Focused tests for Wave 4: cross-platform Windows/macOS hardening, crash recovery, interrupts, and v0.3.0."""
from __future__ import annotations

import asyncio
import importlib.util
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import acp_protocol
import client as acp_client_mod
import config as plugin_config
import mcp_bridge
import mcp_stdio_shim
import process_supervisor
import session_pool as pool_mod

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _make_exec(path: Path, body: str = "#!/usr/bin/env bash\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _load_plugin_init() -> Any:
    mod_name = "hermes_antigravity_acp_wave4_test_init"
    spec = importlib.util.spec_from_file_location(mod_name, PLUGIN_ROOT / "__init__.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


class TestCrossPlatformBinaryAndPaths:
    def test_expandvars_for_windows_and_posix_binary_workspace_and_gemini_dir(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # POSIX $VAR expansion for binary, workspace_dir, and gemini_dir
        custom_root = tmp_path / "posix_root"
        posix_bin = _make_exec(custom_root / "bin" / "agy")
        monkeypatch.setenv("CUSTOM_AGY_ROOT", str(custom_root))
        assert plugin_config._resolve_candidate_binary("$CUSTOM_AGY_ROOT/bin/agy") == str(posix_bin)

        ws = plugin_config.resolve_workspace_dir(
            plugin_config.PluginSettings(workspace_dir="$CUSTOM_AGY_ROOT/ws"),
            tmp_path / "hermes_home",
        )
        assert ws == (custom_root / "ws").resolve()
        assert ws.is_dir()

        argv = process_supervisor.build_agy_argv(
            str(posix_bin),
            plugin_config.PluginSettings(gemini_dir="$CUSTOM_AGY_ROOT/.gemini"),
        )
        assert "--gemini-dir" in argv
        assert argv[argv.index("--gemini-dir") + 1] == str(custom_root / ".gemini")

        # Windows %APPDATA% expansion + .cmd selection
        appdata = tmp_path / "AppData" / "Roaming"
        npm_dir = appdata / "npm"
        npm_dir.mkdir(parents=True)
        posix_shim = npm_dir / "agy"
        posix_shim.write_text("#!/bin/sh\necho posix\n", encoding="utf-8")
        win_cmd = npm_dir / "agy.cmd"
        win_cmd.write_text("@echo off\r\n", encoding="utf-8")

        monkeypatch.setattr(plugin_config, "_is_windows", lambda: True)
        monkeypatch.setenv("APPDATA", str(appdata))

        assert plugin_config._resolve_candidate_binary(r"%APPDATA%\npm\agy.cmd") == str(win_cmd)
        # Extensionless path on Windows must resolve to .cmd/.exe, NEVER the POSIX shim.
        assert plugin_config._resolve_candidate_binary(r"%APPDATA%\npm\agy") == str(win_cmd)

        # If .exe also exists alongside .cmd, .exe takes precedence.
        win_exe = npm_dir / "agy.exe"
        win_exe.write_bytes(b"MZ")
        assert plugin_config._resolve_candidate_binary(r"%APPDATA%\npm\agy") == str(win_exe)

        # Extensionless POSIX shim alone (no .exe/.cmd/.bat) is rejected on Windows!
        only_shim_dir = tmp_path / "only_shim"
        only_shim_dir.mkdir()
        only_shim = only_shim_dir / "agy"
        only_shim.write_text("#!/bin/sh\n", encoding="utf-8")
        assert plugin_config._resolve_candidate_binary(str(only_shim)) is None

    def test_posix_and_windows_gui_fallback_directories(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_COMMAND", raising=False)
        monkeypatch.delenv("AGY_COMMAND", raising=False)
        monkeypatch.setenv("PATH", str(tmp_path / "empty_path"))

        # POSIX fallback checks ~/.npm-global/bin/agy, ~/.bun/bin/agy, ~/.volta/bin/agy,
        # ~/.asdf/shims/agy, ~/.hermes/bin/agy (and Homebrew /usr/local)
        fake_home = tmp_path / "home_posix"
        fake_home.mkdir()
        monkeypatch.setenv("HOME", str(fake_home))
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
        monkeypatch.setattr(shutil, "which", lambda _name: None)

        fallback_list = plugin_config._posix_gui_fallback_paths()
        expected_posix = {
            Path("/opt/homebrew/bin/agy"),
            Path("/usr/local/bin/agy"),
            fake_home / ".local" / "share" / "mise" / "shims" / "agy",
            fake_home / ".local" / "bin" / "agy",
            fake_home / ".npm-global" / "bin" / "agy",
            fake_home / ".bun" / "bin" / "agy",
            fake_home / ".volta" / "bin" / "agy",
            fake_home / ".asdf" / "shims" / "agy",
            fake_home / ".hermes" / "bin" / "agy",
        }
        assert expected_posix <= set(fallback_list)

        bun_agy = _make_exec(fake_home / ".bun" / "bin" / "agy")
        assert plugin_config.resolve_agy_binary(plugin_config.PluginSettings()) == str(bun_agy)

        # Windows fallback directories check agy.exe / agy.cmd / agy.bat across all GUI dirs
        win_profile = tmp_path / "Users" / "dev"
        win_appdata = win_profile / "AppData" / "Roaming"
        win_local = win_profile / "AppData" / "Local"
        monkeypatch.setattr(plugin_config, "_is_windows", lambda: True)
        monkeypatch.setenv("USERPROFILE", str(win_profile))
        monkeypatch.setenv("APPDATA", str(win_appdata))
        monkeypatch.setenv("LOCALAPPDATA", str(win_local))

        win_dirs = set(plugin_config._windows_gui_fallback_dirs())
        assert {
            win_appdata / "npm",
            win_local / "Programs",
            win_local / "mise" / "shims",
            win_profile / ".local" / "bin",
            win_profile / "scoop" / "shims",
            win_local / "Microsoft" / "WinGet" / "Links",
            win_profile / ".bun" / "bin",
            win_local / "Volta" / "bin",
            win_profile / ".hermes" / "bin",
        } <= win_dirs

        # Extensionless POSIX shim in %APPDATA%\npm must be skipped in favor of real .cmd in scoop
        (win_appdata / "npm").mkdir(parents=True)
        (win_appdata / "npm" / "agy").write_text("#!/bin/sh\n", encoding="utf-8")
        scoop_cmd = win_profile / "scoop" / "shims" / "agy.cmd"
        scoop_cmd.parent.mkdir(parents=True)
        scoop_cmd.write_text("@echo off\r\n", encoding="utf-8")
        assert plugin_config.resolve_agy_binary(plugin_config.PluginSettings()) == str(scoop_cmd)


class TestWindowsSubprocessTreeKillEnvShimAndUri:
    def test_build_windows_cmd_command_line_quotes_spaces_and_metachars(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
        cmdline = process_supervisor.build_windows_cmd_command_line(
            r"C:\Users\John Smith\AppData\Roaming\npm\agy.cmd",
            ["acp", "--gemini-dir", r"C:\R&D\gem", "--include-default-customizations=false"],
        )
        assert cmdline.startswith(r'"C:\Windows\System32\cmd.exe" /d /s /c "')
        assert cmdline.endswith('"')
        inner = cmdline[len(r'"C:\Windows\System32\cmd.exe" /d /s /c "') : -1]
        assert inner.startswith(r'"C:\Users\John Smith\AppData\Roaming\npm\agy.cmd" acp ')
        assert r'--gemini-dir "C:\R&D\gem"' in inner
        assert '"--include-default-customizations=false"' in inner

        # Percent signs are caret-escaped outside quotes so cmd.exe cannot expand %VAR%.
        pct_cmd = process_supervisor.build_windows_cmd_command_line(
            r"C:\tools\AGY.BAT",
            ["--gemini-dir", r"C:\100%real\gem"],
        )
        assert "^%" in pct_cmd
        assert r'"C:\tools\AGY.BAT"' in pct_cmd

        # prepare_subprocess_command returns str for Windows .cmd/.bat and list[str] for .exe / POSIX
        assert isinstance(
            process_supervisor.prepare_subprocess_command(
                r"C:\Users\John Smith\AppData\Roaming\npm\agy.cmd",
                ["acp"],
                platform_name="nt",
            ),
            str,
        )
        assert process_supervisor.prepare_subprocess_command(
            r"C:\tools\agy.exe",
            ["acp"],
            platform_name="nt",
        ) == [r"C:\tools\agy.exe", "acp"]
        assert process_supervisor.prepare_subprocess_command(
            "/usr/local/bin/agy.cmd",
            ["acp"],
            platform_name="posix",
        ) == ["/usr/local/bin/agy.cmd", "acp"]

    def test_spawn_agy_process_dispatches_windows_cmd_via_shell_string_and_exe_via_exec(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(process_supervisor, "_is_windows", lambda: True)
        monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")

        shell_calls: list[str] = []
        exec_calls: list[tuple[str, ...]] = []

        async def _fake_shell(cmdline: str, **_kw: Any) -> SimpleNamespace:
            shell_calls.append(cmdline)
            return SimpleNamespace(pid=9101)

        async def _fake_exec(*args: str, **_kw: Any) -> SimpleNamespace:
            exec_calls.append(tuple(args))
            return SimpleNamespace(pid=9102)

        monkeypatch.setattr(asyncio, "create_subprocess_shell", _fake_shell)
        monkeypatch.setattr(asyncio, "create_subprocess_exec", _fake_exec)

        try:
            asyncio.run(
                process_supervisor.spawn_agy_process(
                    [
                        r"C:\Users\John Smith\AppData\Roaming\npm\agy.cmd",
                        "acp",
                        "--gemini-dir",
                        r"C:\R&D\gem",
                    ],
                    cwd=tmp_path,
                    env={"PATH": r"C:\Windows\System32"},
                )
            )
            assert len(shell_calls) == 1
            assert exec_calls == []
            assert shell_calls[0].startswith(r'"C:\Windows\System32\cmd.exe" /d /s /c "')
            assert r'"C:\Users\John Smith\AppData\Roaming\npm\agy.cmd"' in shell_calls[0]
            assert r'"C:\R&D\gem"' in shell_calls[0]

            # Windows .exe still uses direct create_subprocess_exec
            asyncio.run(
                process_supervisor.spawn_agy_process(
                    [r"C:\tools\agy.exe", "acp"],
                    cwd=tmp_path,
                    env={"PATH": r"C:\Windows\System32"},
                )
            )
            assert exec_calls == [(r"C:\tools\agy.exe", "acp")]
        finally:
            process_supervisor.unregister_live_pid(9101)
            process_supervisor.unregister_live_pid(9102)

    def test_auth_handler_uses_outer_quoted_cmd_string_with_shell_false_on_windows(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        plugin_mod = _load_plugin_init()
        spaced_dir = tmp_path / "John Smith" / "npm"
        spaced_dir.mkdir(parents=True)
        win_cmd = spaced_dir / "agy.cmd"
        win_cmd.write_text("@echo off\r\n", encoding="utf-8")

        monkeypatch.setattr(plugin_mod._process_supervisor, "_is_windows", lambda: True)
        monkeypatch.setenv("COMSPEC", r"C:\Windows\System32\cmd.exe")
        monkeypatch.setattr(plugin_mod, "_is_interactive_tty", lambda: True)
        monkeypatch.setattr(plugin_mod._config, "resolve_agy_binary", lambda _s: str(win_cmd))

        recorded_calls: list[tuple[Any, Any]] = []

        def _fake_run(cmd: Any, **kw: Any) -> SimpleNamespace:
            recorded_calls.append((cmd, kw.get("shell")))
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr(subprocess, "run", _fake_run)

        assert plugin_mod.antigravity_auth_handler("login", SimpleNamespace(no_browser=True)) is True
        assert plugin_mod.antigravity_auth_handler("logout", SimpleNamespace()) is True

        assert len(recorded_calls) == 2
        login_cmd, login_shell = recorded_calls[0]
        logout_cmd, logout_shell = recorded_calls[1]
        assert login_shell is False
        assert logout_shell is False
        assert isinstance(login_cmd, str)
        assert isinstance(logout_cmd, str)
        assert login_cmd == (
            f'"C:\\Windows\\System32\\cmd.exe" /d /s /c ""{win_cmd}" login --no-browser"'
        )
        assert logout_cmd == (
            f'"C:\\Windows\\System32\\cmd.exe" /d /s /c ""{win_cmd}" logout"'
        )

    def test_windows_tree_kill_calls_taskkill_before_fallback_kill(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(os, "name", "nt")
        events: list[str] = []

        def _fake_taskkill(pid: int, *, force: bool) -> None:
            events.append(f"taskkill:{pid}:force={force}")

        monkeypatch.setattr(process_supervisor, "_windows_taskkill", _fake_taskkill)

        # Async terminate_process_tree: graceful taskkill /T FIRST, then force taskkill + kill on timeout
        class _StubbornAsyncProc:
            pid = 4242
            returncode: int | None = None

            def terminate(self) -> None:
                events.append("proc.terminate")

            def kill(self) -> None:
                events.append("proc.kill")
                self.returncode = 1

            async def wait(self) -> int:
                if self.returncode is not None:
                    return self.returncode
                await asyncio.sleep(5.0)
                return 0

        asyncio.run(process_supervisor.terminate_process_tree(_StubbornAsyncProc(), grace_seconds=0.1))  # type: ignore[arg-type]
        assert events[0] == "taskkill:4242:force=False"
        assert "proc.terminate" not in events
        assert "taskkill:4242:force=True" in events
        assert events.index("taskkill:4242:force=True") < events.index("proc.kill")

        # Sync terminate_process_tree_sync: graceful taskkill /T FIRST, then force taskkill + kill
        events.clear()

        class _StubbornSyncProc:
            pid = 5151
            returncode: int | None = None

            def poll(self) -> int | None:
                return self.returncode

            def terminate(self) -> None:
                events.append("sync.terminate")

            def kill(self) -> None:
                events.append("sync.kill")
                self.returncode = 1

            def wait(self, timeout: float | None = None) -> int:
                del timeout
                return 1

        process_supervisor.terminate_process_tree_sync(_StubbornSyncProc(), grace_seconds=0.06)  # type: ignore[arg-type]
        assert events[0] == "taskkill:5151:force=False"
        assert "sync.terminate" not in events
        assert "taskkill:5151:force=True" in events
        assert events.index("taskkill:5151:force=True") < events.index("sync.kill")

    def test_windows_safe_env_preserves_home_and_shim_prefers_python_exe_with_utf8(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(process_supervisor, "_is_windows", lambda: True)
        monkeypatch.setattr(mcp_bridge, "_is_windows", lambda: True)
        monkeypatch.setenv("HOME", r"C:\Users\dev")
        monkeypatch.setenv("USERPROFILE", r"C:\Users\dev")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")

        env = process_supervisor.build_clean_agy_env()
        assert env.get("HOME") == r"C:\Users\dev"
        assert "OPENAI_API_KEY" not in env

        py_dir = tmp_path / "py"
        py_dir.mkdir()
        pythonw = py_dir / "pythonw.exe"
        python_exe = py_dir / "python.exe"
        pythonw.write_bytes(b"MZ")
        python_exe.write_bytes(b"MZ")

        with mcp_bridge.LoopbackMCPBridge() as bridge:
            entry = bridge.mcp_server_entry(python_exe=str(pythonw))
            assert entry["command"] == str(python_exe)
            env_map = {item["name"]: item["value"] for item in entry["env"]}
            assert env_map["PYTHONUTF8"] == "1"

    def test_windows_file_uri_encoding_preserves_drive_and_slashes(self) -> None:
        part = {
            "type": "file",
            "filename": r"C:\Users\me\a.txt",
            "text": "hello",
        }
        block = acp_client_mod._convert_file_part(part, supports_embedded_context=True)
        assert block["type"] == "resource"
        assert block["resource"]["uri"] == "file:///C:/Users/me/a.txt"

        spaced = acp_client_mod._convert_file_part(
            {"type": "file", "filename": r"C:\Users\me\my notes.txt", "text": "hi"},
            supports_embedded_context=True,
        )
        assert spaced["resource"]["uri"] == "file:///C:/Users/me/my%20notes.txt"
        assert "%5C" not in spaced["resource"]["uri"]
        assert "%3A" not in spaced["resource"]["uri"]


class TestCrashRecoveryInterruptsAndDiagnostics:
    def test_acp_error_status_codes_actionable_hints_and_classification(self) -> None:
        plugin_mod = _load_plugin_init()
        from agent.error_classifier import classify_api_error as hermes_classify

        auth_err = acp_protocol.ACPError("Authentication required", code=-32000)
        assert auth_err.status_code == 401
        assert auth_err.is_auth_required is True
        assert "agy login" in str(auth_err)

        rate_err = acp_protocol.ACPError("Daily quota exhausted", code=429)
        assert rate_err.status_code == 429

        crash_err = acp_protocol.ACPError("Antigravity ACP connection closed")
        assert crash_err.status_code == 503

        missing_err = acp_client_mod.AntigravityBinaryMissing("binary not found")
        assert "agy" in str(missing_err).lower()
        assert "install" in str(missing_err).lower()

        # Verify plugin classify_api_error verdicts directly
        crash_verdict = plugin_mod.classify_api_error(crash_err)
        assert crash_verdict is not None
        assert crash_verdict["reason"] == "server_error"
        assert crash_verdict["status_code"] == 503
        assert crash_verdict["retryable"] is True
        assert crash_verdict["should_fallback"] is True

        for msg in (
            "ACP stream failed: ValueError",
            "Antigravity process is not running",
            "Antigravity CLI exited unexpectedly (code 1)",
        ):
            v = plugin_mod.classify_api_error(acp_protocol.ACPError(msg))
            assert v is not None and v["reason"] == "server_error" and v["retryable"] is True

        quota_verdict = plugin_mod.classify_api_error(rate_err)
        assert quota_verdict is not None
        assert quota_verdict["reason"] == "rate_limit"
        assert quota_verdict["status_code"] == 429
        assert quota_verdict["should_fallback"] is True

        # Verify through Hermes's real classify_api_error pipeline
        classified_crash = hermes_classify(
            crash_err,
            provider="antigravity-acp",
            model="gemini-4-neon",
        )
        assert classified_crash.reason.value == "server_error"
        assert classified_crash.status_code == 503
        assert classified_crash.retryable is True
        assert classified_crash.should_fallback is True

        classified_auth = hermes_classify(
            auth_err,
            provider="antigravity-acp",
            model="gemini-4-neon",
        )
        assert classified_auth.reason.value == "auth_permanent"
        assert classified_auth.status_code == 401
        assert classified_auth.retryable is False

    def test_pre_delta_crash_auto_recovers_once_and_never_retries_after_delta(
        self,
        make_fake_agy: Any,
        tmp_path: Path,
    ) -> None:
        fake = make_fake_agy(name="agy-crash-recover")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            flag_file = tmp_path / "crash_once.flag"

            # 1. Pre-delta crash on first attempt -> dead session closed, retried ONCE, succeeds transparently
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": f"@@crash_once_before_delta {flag_file}"}],
                stream=False,
                _acp_session_id="sess-crash-once",
            )
            assert "RECOVERED_AFTER_CRASH" in resp.choices[0].message.content
            assert flag_file.exists()

            # 2. Persistent pre-delta crash -> retries ONCE (2 total prompts), then raises ACPError(503)
            always_counter = tmp_path / "always.attempts"
            with pytest.raises(acp_protocol.ACPError) as exc_info:
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": f"@@crash_always_before_delta {always_counter}"}],
                    stream=False,
                    _acp_session_id="sess-crash-always",
                )
            assert exc_info.value.status_code == 503
            assert always_counter.read_text(encoding="utf-8").splitlines() == ["attempt", "attempt"]

            # 3. Post-delta crash -> emits partial delta, MUST NOT retry (exactly 1 prompt),
            #    raises AntigravityMidTurnError with no status_code / cause / context so Hermes
            #    classifies it as non-retryable and never falls back to another provider!
            after_counter = tmp_path / "after.attempts"
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": f"@@crash_after_delta {after_counter}"}],
                stream=True,
                _acp_session_id="sess-crash-after",
            )
            received_text: list[str] = []
            with pytest.raises(acp_client_mod.AntigravityMidTurnError) as after_exc:
                for chunk in stream:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        received_text.append(delta)
            err = after_exc.value
            assert getattr(err, "status_code", None) is None
            assert err.__cause__ is None
            assert err.__context__ is None
            assert "PARTIAL_BEFORE_CRASH" in "".join(received_text)
            assert after_counter.read_text(encoding="utf-8").splitlines() == ["attempt"]

            from agent.error_classifier import _extract_status_code, classify_api_error as hermes_classify

            _load_plugin_init()
            assert _extract_status_code(err) is None
            classified = hermes_classify(
                err,
                provider="antigravity-acp",
                model="gemini-4-neon",
            )
            assert classified.reason.value == "server_error"
            assert classified.retryable is False
            assert classified.should_fallback is False
        finally:
            pool.shutdown_all_sync()

    def test_mid_turn_error_wraps_aux_path_and_crash_retry_clears_stale_usage(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        fake = make_fake_agy(name="agy-midturn-aux-usage")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            monkeypatch.setattr(
                plugin_config,
                "load_settings",
                lambda *_a, **_kw: plugin_config.PluginSettings(allow_aux_calls=True),
            )

            # 1. Aux path post-delta crash also raises AntigravityMidTurnError (not retryable 503)
            aux_counter = tmp_path / "aux_after.attempts"
            with pytest.raises(acp_client_mod.AntigravityMidTurnError) as aux_exc:
                client.chat.completions.create(
                    model="gemini-4-hydrogen",
                    messages=[{"role": "user", "content": f"@@crash_after_delta {aux_counter}"}],
                    stream=False,
                    _acp_is_aux=True,
                )
            assert aux_exc.value.__cause__ is None
            assert aux_exc.value.__context__ is None

            # 2. Pre-delta crash retry clears latest_usage accumulated during failed attempt 0
            attempt_num = 0
            orig_prompt = acp_protocol.ACPSession.prompt

            async def _prompt_usage_then_crash(self_sess: Any, blocks: Any, **kw: Any) -> Any:
                nonlocal attempt_num
                attempt_num += 1
                cb = kw.get("callbacks")
                if attempt_num == 1:
                    if cb and cb.on_usage:
                        cb.on_usage({"inputTokens": 99_999, "outputTokens": 777, "totalTokens": 100_776})
                    raise acp_protocol.ACPError("Antigravity ACP connection closed", status_code=503)
                return await orig_prompt(self_sess, blocks, **kw)

            monkeypatch.setattr(acp_protocol.ACPSession, "prompt", _prompt_usage_then_crash)
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@usage_none"}],
                stream=False,
                _acp_session_id="sess-clear-usage-retry",
            )
            assert attempt_num == 2
            assert resp.usage.prompt_tokens == 0
            assert resp.usage.total_tokens < 1000
        finally:
            pool.shutdown_all_sync()

    def test_uncommitted_cancel_timeout_immediately_closes_session_and_reaper_reaps_needs_reset(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-uncommitted-close")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            monkeypatch.setattr(
                plugin_config,
                "load_settings",
                lambda *_a, **_kw: plugin_config.PluginSettings(turn_inactivity_timeout_seconds=1),
            )

            # 1. Timeout after prompt dispatch immediately evicts & closes the session (no 30-min linger)
            orig_prompt = acp_protocol.ACPSession.prompt

            async def _timeout_prompt(self_sess: Any, blocks: Any, **kw: Any) -> Any:
                del self_sess, blocks, kw
                raise acp_protocol.ACPError("Antigravity turn timed out after 1s of inactivity")

            monkeypatch.setattr(acp_protocol.ACPSession, "prompt", _timeout_prompt)
            with pytest.raises(acp_protocol.ACPError, match="timed out"):
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "hang"}],
                    stream=False,
                    _acp_session_id="sess-timeout-close",
                )
            assert pool.list_session_keys() == []

            # 2. _reap_idle_sessions reaps an idle session with needs_reset=True even before TTL
            monkeypatch.setattr(acp_protocol.ACPSession, "prompt", orig_prompt)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "hello"}],
                stream=False,
                _acp_session_id="sess-reap-reset",
            )
            keys = pool.list_session_keys()
            assert len(keys) == 1
            key = keys[0]
            sess = pool._sessions[key]
            sess.needs_reset = True
            sess.touch()  # Fresh monotonic timestamp (well under 1800s TTL)
            pool.run_sync(pool._reap_idle_sessions(), timeout=5.0)
            assert pool.list_session_keys() == []
            assert not sess.acp.is_alive

            # 3. aclose_session(..., expected=old_sess) does NOT close a newer replacement session
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "hello again"}],
                stream=False,
                _acp_session_id="sess-expected-guard",
            )
            new_key = pool.list_session_keys()[0]
            current_sess = pool._sessions[new_key]
            pool.run_sync(
                pool.aclose_session(new_key[0], new_key[1], expected=sess),
                timeout=5.0,
            )
            assert pool._sessions.get(new_key) is current_sess
            assert current_sess.acp.is_alive
        finally:
            pool.shutdown_all_sync()

    @pytest.mark.skipif(os.name == "nt", reason="POSIX process-group drain test")
    def test_posix_terminate_process_tree_and_close_drain_surviving_grandchildren(
        self,
        tmp_path: Path,
    ) -> None:
        grandchild_pid_file = tmp_path / "grandchild.pid"
        script = (
            "import subprocess, sys, time\n"
            f"p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(grandchild_pid_file)!r}, 'w').write(str(p.pid))\n"
        )

        async def _run() -> None:
            proc = await process_supervisor.spawn_agy_process(
                [sys.executable, "-c", script],
                cwd=tmp_path,
                env=process_supervisor.build_clean_agy_env(),
            )
            await proc.wait()
            assert proc.returncode == 0
            deadline = time.monotonic() + 2.0
            while not grandchild_pid_file.is_file() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            gc_pid = int(grandchild_pid_file.read_text(encoding="utf-8").strip())
            # Grandchild is still alive even though leader exited (proc.returncode is not None)!
            os.kill(gc_pid, 0)

            # ACPSession.close() in proc.returncode is not None branch drains the PGID
            sess = acp_protocol.ACPSession("agy")
            sess.proc = proc
            await sess.close()

            # Grandchild must now be gone and leader PID unregistered
            dead_deadline = time.monotonic() + 2.0
            alive = True
            while time.monotonic() < dead_deadline:
                try:
                    os.kill(gc_pid, 0)
                except ProcessLookupError:
                    alive = False
                    break
                await asyncio.sleep(0.02)
            assert not alive, f"surviving grandchild {gc_pid} was not drained"
            assert not process_supervisor._is_live_pid(proc.pid)

            # Untracked PGID must never be signaled by _drain_posix_pgid
            await process_supervisor._drain_posix_pgid(os.getpgrp(), grace_seconds=0.1)

        asyncio.run(_run())

    def test_windows_client_init_defers_posix_shlex_args_to_windows_splitter(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import shlex

        raw_env = r'--gemini-dir "C:\Users\Alice Smith\.gemini" --flag="a b"'
        monkeypatch.setattr(plugin_config, "_is_windows", lambda: True)
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ARGS", raw_env)

        # Hermes passes shlex.split(raw_env, posix=True) into args=... on Windows
        mangled_args = shlex.split(raw_env, posix=True)
        client = acp_client_mod.AntigravityACPClient(command="agy", args=mangled_args)
        assert client._extra_args is None
        assert plugin_config.resolve_extra_args() == (
            "--gemini-dir",
            r"C:\Users\Alice Smith\.gemini",
            "--flag=a b",
        )

        # Explicit non-env custom args are still honored verbatim
        custom_client = acp_client_mod.AntigravityACPClient(command="agy", args=("--custom", "val"))
        assert custom_client._extra_args == ("--custom", "val")

    def test_user_stop_interrupt_raises_interrupted_error_for_hermes_agent(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-stop-interrupt")
        fake_agent = SimpleNamespace(
            session_id="sess-stop-1",
            _interrupt_requested=False,
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@slow 5.0"}],
                stream=True,
                _acp_session_id="sess-stop-1",
            )

            def _trigger_stop() -> None:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if any(m.get("method") == "session/prompt" for m in fake["read_log"]()):
                        break
                    time.sleep(0.02)
                fake_agent._interrupt_requested = True
                client.cancel()

            stopper = threading.Thread(target=_trigger_stop, daemon=True)
            stopper.start()
            t0 = time.monotonic()
            try:
                with pytest.raises(InterruptedError, match="interrupted"):
                    list(stream)
            finally:
                stopper.join(timeout=3.0)

            assert (time.monotonic() - t0) < 2.0
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                cancels = [m for m in fake["read_log"]() if m.get("method") == "session/cancel"]
                if cancels:
                    break
                time.sleep(0.02)
            cancels = [m for m in fake["read_log"]() if m.get("method") == "session/cancel"]
            assert len(cancels) == 1
        finally:
            pool.shutdown_all_sync()

    def test_v0_3_0_version_consistency_across_all_modules(self) -> None:
        plugin_mod = _load_plugin_init()
        from hermes_cli.plugins_manifest import parse_manifest_file

        manifest = parse_manifest_file(
            PLUGIN_ROOT / "plugin.yaml",
            PLUGIN_ROOT,
            source="user",
            prefix="antigravity-acp",
        )
        assert manifest is not None
        assert manifest.version == "0.5.1"
        assert plugin_config.PLUGIN_VERSION == "0.5.1"
        assert plugin_mod.PLUGIN_VERSION == "0.5.1"
        assert mcp_stdio_shim.SHIM_VERSION == "0.5.1"
