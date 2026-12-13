"""Real Hermes Desktop (`tui_gateway`), `hermes plugins` CLI, and live `agy` E2E tests.

Exercises the unmodified stock Hermes v1.0.0 surfaces end-to-end inside fresh `/tmp`
`HOME` / `HERMES_HOME` directories (strictly distinct from `$HOME/.hermes`):
1. `hermes plugins validate`, `doctor`, `install`, and `list` + `providers` discovery
   under both flat (`plugins/antigravity-acp/`) and nested
   (`plugins/model-providers/antigravity-acp/`) layouts.
2. Real Hermes Desktop `tui_gateway` JSON-RPC process (`python -m tui_gateway.entry`,
   with `HERMES_TEST_ISOLATION=1` strict wire-contract validation) covering:
   - Model Picker (`model.options`) discovery & capability reporting
   - `prompt.submit` streaming (`reasoning.delta`, `message.delta`, `tool.start`,
     `tool.complete`, `message.complete`)
   - Interactive `approval` server->client request (`once` allow vs `deny`)
   - Interactive `clarify` server->client request (`@@elicit` form)
   - Mid-turn `session.interrupt` cancellation (`@@slow` -> `session/cancel`, zero retry)
3. Opt-in (`@pytest.mark.live_agy`) real `agy 1.5.29` single-turn PONG and 2-turn
   persistent-session ORBIT-7 checks with the real `LoopbackMCPBridge` +
   `mcp_stdio_shim.py` attached and clean process teardown verification.
"""
from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import providers

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _isolated_subprocess_env(
    home: Path,
    hermes_home: Path,
    *,
    use_env_home: bool = True,
    extra: dict[str, str] | None = None,
) -> dict[str, str]:
    """Build a clean environment strictly isolated to `/tmp` HOME and HERMES_HOME."""
    env = dict(os.environ)
    env["HOME"] = str(home)
    env["HERMES_HOME"] = str(hermes_home)
    env["HERMES_TEST_ISOLATION"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    for var in ("HERMES_ANTIGRAVITY_ACP_COMMAND", "AGY_COMMAND", "HERMES_ANTIGRAVITY_ACP_ARGS"):
        env.pop(var, None)
    if use_env_home:
        env["HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME"] = "1"
    else:
        env.pop("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", None)
    if extra:
        env.update(extra)
    return env


def _copy_plugin_tree(dest: Path) -> Path:
    """Copy the standalone plugin directory (excluding git/caches) to *dest*."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        PLUGIN_ROOT,
        dest,
        ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", ".ruff_cache"),
    )
    return dest


def _build_temp_plugin_git_repo(repo_dir: Path) -> Path:
    """Create a committed throwaway git repo of the plugin for `hermes plugins install`."""
    _copy_plugin_tree(repo_dir)
    git_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Hermes Test",
        "GIT_AUTHOR_EMAIL": "hermes-test@example.com",
        "GIT_COMMITTER_NAME": "Hermes Test",
        "GIT_COMMITTER_EMAIL": "hermes-test@example.com",
    }
    subprocess.run(["git", "-C", str(repo_dir), "init", "-q"], check=True, env=git_env)
    subprocess.run(["git", "-C", str(repo_dir), "add", "."], check=True, env=git_env)
    subprocess.run(
        ["git", "-C", str(repo_dir), "commit", "-q", "-m", "Initial plugin snapshot"],
        check=True,
        env=git_env,
    )
    return repo_dir


def _event_type(frame: dict[str, Any]) -> str | None:
    if frame.get("method") == "event":
        params = frame.get("params")
        if isinstance(params, dict):
            ev = params.get("type")
            return str(ev) if ev is not None else None
    return None


def _event_payload(frame: dict[str, Any]) -> dict[str, Any]:
    params = frame.get("params")
    if isinstance(params, dict):
        payload = params.get("payload")
        if isinstance(payload, dict):
            return payload
    return {}


class _TuiGatewayClient:
    """Real newline-delimited JSON-RPC client driving `python -m tui_gateway.entry`."""

    def __init__(
        self,
        *,
        home: Path,
        hermes_home: Path,
        cwd: Path,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self._env = _isolated_subprocess_env(home, hermes_home, use_env_home=True, extra=extra_env)
        self._cwd = cwd
        self._proc: subprocess.Popen[str] | None = None
        self._frames: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._req_id = 0

    def __enter__(self) -> _TuiGatewayClient:
        self._proc = subprocess.Popen(
            [sys.executable, "-m", "tui_gateway.entry"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=self._env,
            cwd=str(self._cwd),
        )
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        assert self._proc.stderr is not None

        def _read_stdout() -> None:
            assert self._proc is not None and self._proc.stdout is not None
            try:
                for raw in self._proc.stdout:
                    line = raw.strip()
                    if not line:
                        continue
                    try:
                        self._frames.put(json.loads(line))
                    except json.JSONDecodeError:
                        # Ignore truncated trailing frame emitted during SIGTERM teardown.
                        if self._proc.poll() is not None:
                            break
                        raise
            finally:
                self._frames.put(None)

        def _read_stderr() -> None:
            assert self._proc is not None and self._proc.stderr is not None
            for raw in self._proc.stderr:
                self._stderr_lines.append(raw)

        threading.Thread(target=_read_stdout, name="tgw-stdout-reader", daemon=True).start()
        threading.Thread(target=_read_stderr, name="tgw-stderr-reader", daemon=True).start()

        _, ready = self.recv_until(lambda f: _event_type(f) == "gateway.ready", timeout=20.0)
        assert ready is not None, f"tui_gateway did not emit gateway.ready; stderr={self.stderr_tail()}"
        cap_resp = self.call("client.capabilities", {"server_requests": True}, timeout=10.0)
        assert "error" not in cap_resp, f"client.capabilities failed: {cap_resp}"
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        del exc_type, exc, tb
        self.close()

    def stderr_tail(self, chars: int = 1200) -> str:
        return "".join(self._stderr_lines)[-chars:]

    def send(self, frame: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(frame, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def send_request(self, method: str, params: dict[str, Any] | None = None) -> int:
        rid = self.next_id()
        self.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}})
        return rid

    def respond(self, request_id: str | int, result: dict[str, Any]) -> None:
        self.send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def recv_until(
        self,
        predicate: Callable[[dict[str, Any]], bool],
        *,
        timeout: float = 20.0,
    ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
        collected: list[dict[str, Any]] = []
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return collected, None
            try:
                frame = self._frames.get(timeout=remaining)
            except queue.Empty:
                return collected, None
            if frame is None:
                return collected, None
            collected.append(frame)
            if predicate(frame):
                return collected, frame

    def call(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float = 20.0,
    ) -> dict[str, Any]:
        rid = self.send_request(method, params)
        _, resp = self.recv_until(lambda f: f.get("id") == rid and "method" not in f, timeout=timeout)
        assert resp is not None, (
            f"Timed out waiting for RPC response to {method} (id={rid}); stderr={self.stderr_tail()}"
        )
        return resp

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        with suppress(Exception):
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
        if proc.poll() is None:
            with suppress(Exception):
                proc.terminate()
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                with suppress(Exception):
                    proc.kill()
                with suppress(Exception):
                    proc.wait(timeout=3.0)


def _write_desktop_config(
    hermes_home: Path,
    fake_binary: Path,
    *,
    set_default_provider: bool = True,
) -> None:
    lines: list[str] = []
    if set_default_provider:
        lines.extend([
            "model:",
            "  provider: antigravity-acp",
            "  default: gemini-4-neon",
        ])
    lines.extend([
        "display:",
        "  show_reasoning: true",
        "  tool_progress: all",
        "plugins:",
        "  entries:",
        "    antigravity-acp:",
        "      settings:",
        f"        binary: {json.dumps(str(fake_binary))}",
        "",
    ])
    (hermes_home / "config.yaml").write_text("\n".join(lines), encoding="utf-8")


def _wait_for_log_condition(
    read_log: Callable[[], list[dict[str, Any]]],
    predicate: Callable[[list[dict[str, Any]]], bool],
    *,
    timeout: float = 10.0,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        entries = read_log()
        if predicate(entries):
            return entries
        time.sleep(0.05)
    return read_log()


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _collect_pool_agy_pids(pool: Any) -> list[int]:
    pids: list[int] = []
    for pooled in list(pool._sessions.values()):
        proc = getattr(getattr(pooled, "acp", None), "proc", None)
        pid = getattr(proc, "pid", None)
        if isinstance(pid, int) and pid > 0:
            pids.append(pid)
    return pids


class TestHermesPluginsCLIAndLayouts:
    """Real `hermes plugins validate` / `doctor` / `install` / `list` on stock Hermes v1.0.0."""

    def test_hermes_plugins_validate_and_doctor(
        self,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        env = _isolated_subprocess_env(
            isolated_hermes_env["home"],
            isolated_hermes_env["hermes_home"],
        )
        val_proc = subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "plugins", "validate", "--json", str(PLUGIN_ROOT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=30,
            check=False,
        )
        assert val_proc.returncode == 0, f"validate failed: stdout={val_proc.stdout}\nstderr={val_proc.stderr}"
        report = json.loads(val_proc.stdout)
        assert report["ok"] is True

        checks = {item["name"]: item for item in report["checks"]}
        assert checks["manifest"]["ok"] is True
        assert checks["config schema"]["ok"] is True
        assert checks["capability probe"]["ok"] is True
        assert "antigravity-acp" in checks["capability probe"]["detail"]
        assert checks["security scan"]["ok"] is True
        assert checks["security scan"]["detail"] == "safe"
        assert checks["no core override"]["ok"] is True

        doc_proc = subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "plugins", "doctor", str(PLUGIN_ROOT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=30,
            check=False,
        )
        assert doc_proc.returncode == 0, f"doctor failed: stdout={doc_proc.stdout}\nstderr={doc_proc.stderr}"
        assert "antigravity-acp" in doc_proc.stdout

    def test_hermes_plugins_install_list_and_provider_discovery(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        tmp_path = isolated_hermes_env["tmp_path"]
        fake = make_fake_agy(name="agy-cli-install")
        env = _isolated_subprocess_env(home, hermes_home)

        repo_dir = _build_temp_plugin_git_repo(tmp_path / "plugin-git-src")
        install_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "hermes_cli.main",
                "plugins",
                "install",
                "--enable",
                f"file://{repo_dir}",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=60,
            check=False,
        )
        assert install_proc.returncode == 0, (
            f"plugins install failed: stdout={install_proc.stdout}\nstderr={install_proc.stderr}"
        )
        combined_install_out = f"{install_proc.stdout}\n{install_proc.stderr}"
        assert "declares Python dependencies" not in combined_install_out, combined_install_out

        # `hermes plugins install` places the plugin flat under `<hermes_home>/plugins/antigravity-acp/`.
        installed_dir = hermes_home / "plugins" / "antigravity-acp"
        assert (installed_dir / "plugin.yaml").is_file()
        assert not (hermes_home / "plugins" / "model-providers" / "antigravity-acp").exists()

        # Verify `hermes plugins list --json --no-bundled` shows `antigravity-acp` cleanly enabled.
        list_proc = subprocess.run(
            [sys.executable, "-m", "hermes_cli.main", "plugins", "list", "--json", "--no-bundled"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=30,
            check=False,
        )
        assert list_proc.returncode == 0, f"plugins list failed: {list_proc.stderr}"
        listed = json.loads(list_proc.stdout)
        row = next((item for item in listed if item.get("name") == "antigravity-acp"), None)
        assert row is not None, f"antigravity-acp missing from plugins list: {listed}"
        assert row["status"] == "enabled"
        assert row["version"] == "0.5.0"

        # Verify `providers` loads from the installed copy with zero load errors.
        _write_desktop_config(hermes_home, fake["binary"], set_default_provider=False)
        providers.refresh_bound_home()
        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None
        assert profile.name == "antigravity-acp"
        assert profile.auth_type == "external_process"
        assert profile.supports_streaming is True
        assert profile.strict_client is True
        if hasattr(providers, "get_plugin_load_errors"):
            errors = providers.get_plugin_load_errors()
            assert not any("antigravity-acp" in str(k) for k in errors), f"Plugin load errors: {errors}"

        for model_id in ("gemini-4-neon", "gemini-4-hydrogen", "claude-opus-5-5"):
            caps = profile.model_capabilities.get(model_id) or {}
            assert caps.get("supports_reasoning") is True
            assert caps.get("supports_vision") is True

        # Verify Hermes Desktop's `model.options` discovers the flat-installed copy too.
        with _TuiGatewayClient(home=home, hermes_home=hermes_home, cwd=tmp_path) as gw:
            mo = gw.call("model.options", {"explicit_only": True, "refresh": True})
            assert "error" not in mo, f"model.options error: {mo}"
            provs = mo["result"]["providers"]
            agy = next((p for p in provs if p.get("slug") == "antigravity-acp"), None)
            assert agy is not None, f"antigravity-acp missing from model.options: {[p.get('slug') for p in provs]}"
            assert agy["authenticated"] is True
            assert "gemini-4-neon" in agy["models"]
            assert agy["capabilities"]["gemini-4-neon"]["reasoning"] is True


class TestDesktopTuiGatewayE2E:
    """Real Hermes Desktop `tui_gateway` JSON-RPC end-to-end verification."""

    @pytest.mark.parametrize("layout", ["flat", "model-providers"])
    def test_desktop_model_picker_discovers_both_install_layouts(
        self,
        layout: str,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        tmp_path = isolated_hermes_env["tmp_path"]
        fake = make_fake_agy(name=f"agy-picker-{layout}")

        if layout == "flat":
            install_dir = hermes_home / "plugins" / "antigravity-acp"
        else:
            install_dir = hermes_home / "plugins" / "model-providers" / "antigravity-acp"
        _copy_plugin_tree(install_dir)
        _write_desktop_config(hermes_home, fake["binary"], set_default_provider=False)

        # In-process provider profile check (both supports_reasoning and supports_vision).
        providers.refresh_bound_home()
        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None
        assert profile.model_capabilities["gemini-4-neon"]["supports_reasoning"] is True
        assert profile.model_capabilities["gemini-4-neon"]["supports_vision"] is True

        # Real `tui_gateway` model.options check (Desktop Model Picker).
        with _TuiGatewayClient(home=home, hermes_home=hermes_home, cwd=tmp_path) as gw:
            resp = gw.call(
                "model.options",
                {"explicit_only": True, "include_unconfigured": False, "refresh": True},
            )
            assert "error" not in resp, f"model.options failed: {resp}"
            provider_rows = resp["result"]["providers"]
            agy = next((row for row in provider_rows if row.get("slug") == "antigravity-acp"), None)
            assert agy is not None, (
                f"antigravity-acp missing under layout={layout}; got {[r.get('slug') for r in provider_rows]}"
            )
            assert agy["name"] == "Antigravity ACP"
            assert agy["authenticated"] is True
            for model_id in ("gemini-4-neon", "gemini-4-hydrogen", "claude-opus-5-5"):
                assert model_id in agy["models"]
                assert agy["capabilities"][model_id]["reasoning"] is True

    def test_desktop_prompt_submit_streaming_reasoning_and_tool_cards(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        tmp_path = isolated_hermes_env["tmp_path"]
        fake = make_fake_agy(name="agy-desktop-stream")

        _copy_plugin_tree(hermes_home / "plugins" / "antigravity-acp")
        _write_desktop_config(hermes_home, fake["binary"], set_default_provider=True)

        with _TuiGatewayClient(home=home, hermes_home=hermes_home, cwd=tmp_path) as gw:
            created = gw.call(
                "session.create",
                {"provider": "antigravity-acp", "model": "gemini-4-neon", "cwd": str(tmp_path)},
            )
            assert "error" not in created, f"session.create failed: {created}"
            sid = created["result"]["session_id"]

            submit_resp = gw.call("prompt.submit", {"session_id": sid, "text": "@@tool hello desktop"})
            assert "error" not in submit_resp, f"prompt.submit failed: {submit_resp}"

            frames, complete = gw.recv_until(
                lambda f: _event_type(f) == "message.complete",
                timeout=20.0,
            )
            assert complete is not None, f"missing message.complete; stderr={gw.stderr_tail()}"

            events = [(_event_type(f), _event_payload(f)) for f in frames if _event_type(f)]
            event_names = [name for name, _ in events]

            assert "message.start" in event_names
            assert "reasoning.delta" in event_names
            assert "message.delta" in event_names
            assert "tool.start" in event_names
            assert "tool.complete" in event_names
            assert "message.complete" in event_names

            reasoning_text = "".join(p.get("text", "") for name, p in events if name == "reasoning.delta")
            assert "Checking file via tool." in reasoning_text

            streamed_text = "".join(p.get("text", "") for name, p in events if name == "message.delta")
            assert "Before tool." in streamed_text
            assert "After tool." in streamed_text

            tool_starts = [p for name, p in events if name == "tool.start"]
            tool_completes = [p for name, p in events if name == "tool.complete"]
            assert any(p.get("name") == "read_file" for p in tool_starts), f"tool.start={tool_starts}"
            read_start = next(p for p in tool_starts if p.get("name") == "read_file")
            assert read_start.get("context") == "example.py", f"blank/wrong tool subtitle: {read_start}"
            assert any(p.get("name") == "read_file" for p in tool_completes), f"tool.complete={tool_completes}"

            final_payload = _event_payload(complete)
            assert final_payload["status"] == "complete"
            assert "Before tool." in final_payload["text"]
            assert "After tool." in final_payload["text"]
            assert final_payload["usage"]["context_max"] == 1_048_576
            assert final_payload["usage"]["input"] > 0

    def test_desktop_plan_checklist_tool_progress_and_inline_diff(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        tmp_path = isolated_hermes_env["tmp_path"]
        fake = make_fake_agy(name="agy-desktop-wave3")

        _copy_plugin_tree(hermes_home / "plugins" / "antigravity-acp")
        _write_desktop_config(hermes_home, fake["binary"], set_default_provider=True)

        with _TuiGatewayClient(home=home, hermes_home=hermes_home, cwd=tmp_path) as gw:
            sid = gw.call(
                "session.create",
                {"provider": "antigravity-acp", "model": "gemini-4-neon", "cwd": str(tmp_path)},
            )["result"]["session_id"]

            # 1. ACP plan updates -> Desktop todo.updated + todo_list tool.complete
            gw.call("prompt.submit", {"session_id": sid, "text": "@@plan_update"})
            frames1, complete1 = gw.recv_until(
                lambda f: _event_type(f) == "message.complete",
                timeout=20.0,
            )
            assert complete1 is not None, f"missing message.complete; stderr={gw.stderr_tail()}"
            events1 = [(_event_type(f), _event_payload(f)) for f in frames1 if _event_type(f)]
            todo_updates = [p for name, p in events1 if name == "todo.updated"]
            assert len(todo_updates) == 2, f"expected 2 todo.updated events, got {todo_updates}"
            assert todo_updates[0]["revision"] == 1
            assert todo_updates[1]["revision"] == 2
            assert [t["status"] for t in todo_updates[1]["todos"]] == [
                "completed",
                "completed",
                "in_progress",
            ]
            todo_completes = [
                p for name, p in events1 if name == "tool.complete" and p.get("name") == "todo_list"
            ]
            assert len(todo_completes) == 2

            # 2. Tool-card preview subtitle, intermediate tool.progress, and inline_diff on real agy edit_file
            gw.call("prompt.submit", {"session_id": sid, "text": "@@tool_progress_and_diff edit_file"})
            frames2, complete2 = gw.recv_until(
                lambda f: _event_type(f) == "message.complete",
                timeout=20.0,
            )
            assert complete2 is not None, f"missing message.complete; stderr={gw.stderr_tail()}"
            events2 = [(_event_type(f), _event_payload(f)) for f in frames2 if _event_type(f)]

            patch_starts = [
                p for name, p in events2 if name == "tool.start" and p.get("name") == "patch"
            ]
            assert len(patch_starts) == 1
            assert patch_starts[0].get("context") == "src/app.py"

            patch_progress = [
                p for name, p in events2 if name == "tool.progress" and p.get("name") == "patch"
            ]
            assert [p.get("message") for p in patch_progress] == [
                "Applying edit to src/app.py",
                "Verifying edit in src/app.py",
            ]
            assert all(p.get("tool_id") == "tc-diff-1" for p in patch_progress)

            patch_completes = [
                p for name, p in events2 if name == "tool.complete" and p.get("name") == "patch"
            ]
            assert len(patch_completes) == 1
            assert patch_completes[0].get("inline_diff"), f"missing inline_diff: {patch_completes[0]}"
            assert isinstance(patch_completes[0].get("result"), dict)
            assert "+    return 'hello world'" in patch_completes[0]["result"]["diff"]

            # 3. Denied/failed edit must NOT render inline_diff and must preserve its error text
            gw.call("prompt.submit", {"session_id": sid, "text": "@@tool_edit_failed edit_file"})
            frames3, complete3 = gw.recv_until(
                lambda f: _event_type(f) == "message.complete",
                timeout=20.0,
            )
            assert complete3 is not None, f"missing message.complete; stderr={gw.stderr_tail()}"
            events3 = [(_event_type(f), _event_payload(f)) for f in frames3 if _event_type(f)]
            failed_completes = [
                p for name, p in events3 if name == "tool.complete" and p.get("tool_id") == "tc-edit-fail-1"
            ]
            assert len(failed_completes) == 1
            assert failed_completes[0].get("name") == "patch"
            assert not failed_completes[0].get("inline_diff"), f"failed edit must not emit inline_diff: {failed_completes[0]}"
            assert "Permission denied by user" in json.dumps(failed_completes[0])

    def test_desktop_interactive_approval_allow_and_deny(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        tmp_path = isolated_hermes_env["tmp_path"]
        fake = make_fake_agy(name="agy-desktop-approval")

        _copy_plugin_tree(hermes_home / "plugins" / "antigravity-acp")
        _write_desktop_config(hermes_home, fake["binary"], set_default_provider=True)

        with _TuiGatewayClient(home=home, hermes_home=hermes_home, cwd=tmp_path) as gw:
            sid = gw.call(
                "session.create",
                {"provider": "antigravity-acp", "model": "gemini-4-neon", "cwd": str(tmp_path)},
            )["result"]["session_id"]

            # 1. Allow once -> turn completes with allow_once.
            gw.send_request("prompt.submit", {"session_id": sid, "text": "@@perm_native"})
            _, allow_req = gw.recv_until(lambda f: f.get("method") == "approval", timeout=20.0)
            assert allow_req is not None, f"expected approval server request; stderr={gw.stderr_tail()}"
            params = allow_req["params"]
            assert params["session_id"] == sid
            assert "once" in params["choices"]
            assert "deny" in params["choices"]
            assert "run_command" in params["command"]
            # rawInput command args must never leak into the approval prompt.
            assert "echo hi" not in json.dumps(params)

            gw.respond(allow_req["id"], {"choice": "once"})
            _, done_allow = gw.recv_until(lambda f: _event_type(f) == "message.complete", timeout=20.0)
            assert done_allow is not None
            assert "PERM_NATIVE:selected:allow_once" in _event_payload(done_allow)["text"]

            # 2. Deny -> turn receives reject_once and blocks execution.
            gw.send_request("prompt.submit", {"session_id": sid, "text": "@@perm_native"})
            _, deny_req = gw.recv_until(lambda f: f.get("method") == "approval", timeout=20.0)
            assert deny_req is not None, f"expected second approval server request; stderr={gw.stderr_tail()}"
            gw.respond(deny_req["id"], {"choice": "deny"})
            _, done_deny = gw.recv_until(lambda f: _event_type(f) == "message.complete", timeout=20.0)
            assert done_deny is not None
            assert "PERM_NATIVE:selected:reject_once" in _event_payload(done_deny)["text"]

    def test_desktop_interactive_clarify_elicitation(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        tmp_path = isolated_hermes_env["tmp_path"]
        fake = make_fake_agy(name="agy-desktop-clarify")

        _copy_plugin_tree(hermes_home / "plugins" / "antigravity-acp")
        _write_desktop_config(hermes_home, fake["binary"], set_default_provider=True)

        with _TuiGatewayClient(home=home, hermes_home=hermes_home, cwd=tmp_path) as gw:
            sid = gw.call(
                "session.create",
                {"provider": "antigravity-acp", "model": "gemini-4-neon", "cwd": str(tmp_path)},
            )["result"]["session_id"]

            gw.send_request("prompt.submit", {"session_id": sid, "text": "@@elicit"})
            _, clarify_req = gw.recv_until(lambda f: f.get("method") == "clarify", timeout=20.0)
            assert clarify_req is not None, f"expected clarify server request; stderr={gw.stderr_tail()}"
            questions = clarify_req["params"]["questions"]
            assert len(questions) == 2
            assert questions[0]["qid"] == "q0"
            assert questions[0]["choices"] == ["staging", "prod"]
            assert questions[1]["qid"] == "q1"
            assert questions[1]["choices"] == ["Yes", "No"]

            gw.respond(
                clarify_req["id"],
                {"answers": {"q0": "staging", "q1": "Yes"}, "outcome": "submitted"},
            )
            _, done = gw.recv_until(lambda f: _event_type(f) == "message.complete", timeout=20.0)
            assert done is not None
            text = _event_payload(done)["text"]
            assert "ELICIT:" in text
            elicit_res = json.loads(text.split("ELICIT:", 1)[1])
            assert elicit_res == {
                "action": "accept",
                "content": {"confirm": True, "environment": "staging"},
            }

    def test_desktop_session_interrupt_cancels_cleanly_without_retry(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        tmp_path = isolated_hermes_env["tmp_path"]
        fake = make_fake_agy(name="agy-desktop-interrupt")

        _copy_plugin_tree(hermes_home / "plugins" / "antigravity-acp")
        _write_desktop_config(hermes_home, fake["binary"], set_default_provider=True)

        with _TuiGatewayClient(home=home, hermes_home=hermes_home, cwd=tmp_path) as gw:
            sid = gw.call(
                "session.create",
                {"provider": "antigravity-acp", "model": "gemini-4-neon", "cwd": str(tmp_path)},
            )["result"]["session_id"]

            submit_resp = gw.call("prompt.submit", {"session_id": sid, "text": "@@slow 20"})
            assert "error" not in submit_resp

            # Wait deterministically until fake_agy has actually received `session/prompt`.
            entries = _wait_for_log_condition(
                fake["read_log"],
                lambda log: any(
                    m.get("method") == "session/prompt" and "@@slow" in json.dumps(m)
                    for m in log
                ),
                timeout=15.0,
            )
            assert any(m.get("method") == "session/prompt" for m in entries), (
                f"fake_agy never received session/prompt; log={entries}"
            )

            t_cancel = time.monotonic()
            int_resp = gw.call("session.interrupt", {"session_id": sid}, timeout=10.0)
            assert "error" not in int_resp
            assert int_resp["result"]["status"] == "interrupted"

            _, done = gw.recv_until(lambda f: _event_type(f) == "message.complete", timeout=10.0)
            elapsed = time.monotonic() - t_cancel
            assert done is not None, f"missing message.complete after interrupt; stderr={gw.stderr_tail()}"
            assert elapsed < 8.0, f"cancel took too long ({elapsed:.2f}s)"
            assert _event_payload(done)["status"] == "interrupted"

            final_log = _wait_for_log_condition(
                fake["read_log"],
                lambda log: any(m.get("method") == "session/cancel" for m in log),
                timeout=5.0,
            )
            cancels = [m for m in final_log if m.get("method") == "session/cancel"]
            slow_prompts = [
                m
                for m in final_log
                if m.get("method") == "session/prompt" and "@@slow" in json.dumps(m)
            ]
            assert len(cancels) == 1, f"expected exactly 1 session/cancel in ACP transcript; log={final_log}"
            assert len(slow_prompts) == 1, (
                f"cancelled turn must not retry session/prompt; saw {len(slow_prompts)}"
            )


@pytest.mark.live_agy
class TestLiveAgyRealInferenceE2E:
    """Opt-in live `agy 1.5.29` single-turn and persistent 2-turn E2E verification."""

    def _make_bridge_agent(self, session_id: str) -> SimpleNamespace:
        return SimpleNamespace(
            session_id=session_id,
            valid_tool_names={"memory"},
            tools=[],
            _memory_store=None,
            _memory_manager=None,
            reasoning_callback=None,
            tool_start_callback=None,
            tool_complete_callback=None,
            clarify_callback=None,
            approval_callback=None,
        )

    def test_live_agy_single_turn_pong_with_mcp_bridge_and_clean_teardown(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")

        # Let real `agy` read the OS user's normal Antigravity login while HERMES_HOME stays isolated.
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)

        import acp_protocol
        import client as acp_client_mod
        import mcp_bridge
        import session_pool

        catalog_hits: list[list[str]] = []
        orig_catalog = mcp_bridge.LoopbackMCPBridge._handle_catalog

        def _spy_catalog(self_bridge: Any) -> dict[str, Any]:
            res = orig_catalog(self_bridge)
            catalog_hits.append([t.get("name", "") for t in res.get("tools", [])])
            return res

        cancel_calls: list[str | None] = []
        orig_cancel = acp_protocol.ACPSession.cancel_turn

        async def _spy_cancel(self_sess: Any, *args: Any, **kwargs: Any) -> Any:
            cancel_calls.append(getattr(self_sess, "session_id", None))
            return await orig_cancel(self_sess, *args, **kwargs)

        monkeypatch.setattr(mcp_bridge.LoopbackMCPBridge, "_handle_catalog", _spy_catalog)
        monkeypatch.setattr(acp_protocol.ACPSession, "cancel_turn", _spy_cancel)

        work_dir = isolated_hermes_env["tmp_path"] / "live-pong-workspace"
        work_dir.mkdir(parents=True, exist_ok=True)

        acp_client = acp_client_mod.AntigravityACPClient()
        agent = self._make_bridge_agent("live-e2e-pong")
        pids: list[int] = []

        try:
            stream = acp_client.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[{"role": "user", "content": "Reply with only the single word PONG."}],
                stream=True,
                _acp_session_id="live-e2e-pong",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
                _acp_agent=agent,
            )
            chunks = list(stream)
            text = "".join((ch.choices[0].delta.content or "") for ch in chunks if ch.choices).strip()
            finish_reason = next(
                (
                    ch.choices[0].finish_reason
                    for ch in reversed(chunks)
                    if ch.choices and ch.choices[0].finish_reason
                ),
                None,
            )
            usage = next((ch.usage for ch in reversed(chunks) if ch.usage is not None), None)

            assert text, "expected non-empty streamed reply from live agy"
            assert "PONG" in text.upper(), f"expected PONG reply, got {text!r}"
            assert finish_reason == "stop", f"unexpected finish_reason={finish_reason!r}"
            assert usage is not None, "expected usage metrics on live agy stream"
            assert getattr(usage, "prompt_tokens", 0) > 0, f"expected prompt_tokens > 0, got {usage}"
            assert cancel_calls == [], f"unexpected spurious session/cancel calls: {cancel_calls}"

            # Confirm real `agy` booted `mcp_stdio_shim.py` and queried `LoopbackMCPBridge`.
            assert len(catalog_hits) >= 1, "agy did not connect to LoopbackMCPBridge via mcp_stdio_shim.py"
            assert "memory" in catalog_hits[0], f"bridged Hermes tools missing memory: {catalog_hits}"

            pool = session_pool.get_session_pool()
            pids = _collect_pool_agy_pids(pool)
            assert len(pids) == 1 and _pid_is_alive(pids[0]), f"expected 1 live agy PID, got {pids}"
        finally:
            session_pool.shutdown_all_sync()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and any(_pid_is_alive(pid) for pid in pids):
            time.sleep(0.1)
        still_alive = [pid for pid in pids if _pid_is_alive(pid)]
        assert still_alive == [], f"leaked agy subprocess PID(s) after shutdown: {still_alive}"

    def test_live_agy_two_turn_persistent_session_orbit7(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")

        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)

        import acp_protocol
        import client as acp_client_mod
        import session_pool

        cancel_calls: list[str | None] = []
        orig_cancel = acp_protocol.ACPSession.cancel_turn

        async def _spy_cancel(self_sess: Any, *args: Any, **kwargs: Any) -> Any:
            cancel_calls.append(getattr(self_sess, "session_id", None))
            return await orig_cancel(self_sess, *args, **kwargs)

        monkeypatch.setattr(acp_protocol.ACPSession, "cancel_turn", _spy_cancel)

        work_dir = isolated_hermes_env["tmp_path"] / "live-orbit-workspace"
        work_dir.mkdir(parents=True, exist_ok=True)

        acp_client = acp_client_mod.AntigravityACPClient()
        agent = self._make_bridge_agent("live-e2e-orbit7")
        pids_t1: list[int] = []
        pids_t2: list[int] = []

        try:
            stream1 = acp_client.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[{"role": "user", "content": "Remember the code word ORBIT-7 and reply OK."}],
                stream=True,
                _acp_session_id="live-e2e-orbit7",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
                _acp_agent=agent,
            )
            chunks1 = list(stream1)
            text1 = "".join((ch.choices[0].delta.content or "") for ch in chunks1 if ch.choices).strip()
            finish1 = next(
                (
                    ch.choices[0].finish_reason
                    for ch in reversed(chunks1)
                    if ch.choices and ch.choices[0].finish_reason
                ),
                None,
            )
            assert text1, "Turn 1 returned empty text"
            assert finish1 == "stop"

            pool = session_pool.get_session_pool()
            pooled_after_t1 = list(pool._sessions.values())
            assert len(pooled_after_t1) == 1
            acp_sid_t1 = pooled_after_t1[0].acp_session_id
            pids_t1 = _collect_pool_agy_pids(pool)
            assert acp_sid_t1 and len(pids_t1) == 1

            # Turn 2: must reuse the exact same persistent ACP session and recall ORBIT-7.
            stream2 = acp_client.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[
                    {"role": "user", "content": "Remember the code word ORBIT-7 and reply OK."},
                    {"role": "assistant", "content": text1},
                    {"role": "user", "content": "What was the code word? Reply with just the code word."},
                ],
                stream=True,
                _acp_session_id="live-e2e-orbit7",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
                _acp_agent=agent,
            )
            chunks2 = list(stream2)
            text2 = "".join((ch.choices[0].delta.content or "") for ch in chunks2 if ch.choices).strip()
            finish2 = next(
                (
                    ch.choices[0].finish_reason
                    for ch in reversed(chunks2)
                    if ch.choices and ch.choices[0].finish_reason
                ),
                None,
            )
            usage2 = next((ch.usage for ch in reversed(chunks2) if ch.usage is not None), None)

            assert "ORBIT-7" in text2.upper(), f"expected ORBIT-7 recall on Turn 2, got {text2!r}"
            assert finish2 == "stop"
            assert usage2 is not None and getattr(usage2, "prompt_tokens", 0) > 0
            assert cancel_calls == [], f"unexpected spurious session/cancel calls: {cancel_calls}"

            pooled_after_t2 = list(pool._sessions.values())
            assert len(pooled_after_t2) == 1
            assert pooled_after_t2[0].acp_session_id == acp_sid_t1
            pids_t2 = _collect_pool_agy_pids(pool)
            assert pids_t2 == pids_t1
        finally:
            session_pool.shutdown_all_sync()

        deadline = time.monotonic() + 5.0
        all_pids = list(dict.fromkeys([*pids_t1, *pids_t2]))
        while time.monotonic() < deadline and any(_pid_is_alive(pid) for pid in all_pids):
            time.sleep(0.1)
        still_alive = [pid for pid in all_pids if _pid_is_alive(pid)]
        assert still_alive == [], f"leaked agy subprocess PID(s) after shutdown: {still_alive}"

    def test_live_agy_cross_restart_session_resume_recalls_token(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")

        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)

        import acp_protocol
        import client as acp_client_mod
        import session_pool

        work_dir = isolated_hermes_env["tmp_path"] / "live-resume-workspace"
        work_dir.mkdir(parents=True, exist_ok=True)

        # Spy on start_session to prove Turn 2 passes resume_session_id and never falls back to session/new.
        start_calls: list[str | None] = []
        orig_start = acp_protocol.ACPSession.start_session

        async def _spy_start(self_sess: Any, *args: Any, **kwargs: Any) -> Any:
            start_calls.append(kwargs.get("resume_session_id"))
            return await orig_start(self_sess, *args, **kwargs)

        monkeypatch.setattr(acp_protocol.ACPSession, "start_session", _spy_start)

        agent = self._make_bridge_agent("live-e2e-resume")
        pids_t1: list[int] = []
        pids_t2: list[int] = []

        # Turn 1: create fresh ACP session, remember token CEDAR-94, then tear down pool completely!
        try:
            client1 = acp_client_mod.AntigravityACPClient()
            stream1 = client1.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[{"role": "user", "content": "Remember the code word CEDAR-94 and reply OK."}],
                stream=True,
                _acp_session_id="live-e2e-resume",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
                _acp_agent=agent,
            )
            chunks1 = list(stream1)
            text1 = "".join((ch.choices[0].delta.content or "") for ch in chunks1 if ch.choices).strip()
            assert text1, "Turn 1 returned empty text"

            pool1 = session_pool.get_session_pool()
            pooled1 = list(pool1._sessions.values())
            assert len(pooled1) == 1
            acp_sid_t1 = pooled1[0].acp_session_id
            assert acp_sid_t1
            pids_t1 = _collect_pool_agy_pids(pool1)
            assert len(pids_t1) == 1
        finally:
            session_pool.shutdown_all_sync()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and any(_pid_is_alive(pid) for pid in pids_t1):
            time.sleep(0.1)
        assert [pid for pid in pids_t1 if _pid_is_alive(pid)] == []

        # Turn 2: brand-new client after full pool shutdown MUST resume the exact same agy session and recall CEDAR-94!
        try:
            client2 = acp_client_mod.AntigravityACPClient()
            stream2 = client2.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[
                    {"role": "user", "content": "Remember the code word CEDAR-94 and reply OK."},
                    {"role": "assistant", "content": text1},
                    {"role": "user", "content": "What was the code word? Reply with just the code word."},
                ],
                stream=True,
                _acp_session_id="live-e2e-resume",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
                _acp_agent=agent,
            )
            chunks2 = list(stream2)
            text2 = "".join((ch.choices[0].delta.content or "") for ch in chunks2 if ch.choices).strip()
            assert "CEDAR-94" in text2.upper(), f"expected CEDAR-94 recall after resume, got {text2!r}"

            pool2 = session_pool.get_session_pool()
            pooled2 = list(pool2._sessions.values())
            assert len(pooled2) == 1
            assert pooled2[0].acp_session_id == acp_sid_t1
            assert start_calls == [None, acp_sid_t1]
            pids_t2 = _collect_pool_agy_pids(pool2)
            assert len(pids_t2) == 1 and pids_t2[0] != pids_t1[0]
        finally:
            session_pool.shutdown_all_sync()

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and any(_pid_is_alive(pid) for pid in pids_t2):
            time.sleep(0.1)
        assert [pid for pid in pids_t2 if _pid_is_alive(pid)] == []

    def test_live_agy_cross_process_session_fork_recalls_token_and_keeps_parent_resumable(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")

        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)

        import acp_protocol
        import client as acp_client_mod
        import session_pool
        import session_store

        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = session_pool.resolve_home_key(hermes_home)
        work_dir = isolated_hermes_env["tmp_path"] / "live-fork-workspace"
        work_dir.mkdir(parents=True, exist_ok=True)

        # Record real Hermes parent -> branch child lineage in isolated state.db
        from persistence.conversation.sessions import NewSession, SessionLineageKind
        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope(home=hermes_home)) as pstore:
            pstore.sessions.create(
                NewSession(session_id="live-e2e-branch-parent", source="cli", model="gemini-4-hydrogen")
            )
            pstore.sessions.create(
                NewSession(
                    session_id="live-e2e-branch-child",
                    source="cli",
                    model="gemini-4-hydrogen",
                    parent_session_id="live-e2e-branch-parent",
                    lineage_kind=SessionLineageKind.BRANCH,
                )
            )

        start_calls: list[tuple[str | None, str | None]] = []
        orig_start = acp_protocol.ACPSession.start_session

        async def _spy_start(self_sess: Any, *args: Any, **kwargs: Any) -> Any:
            start_calls.append((kwargs.get("resume_session_id"), kwargs.get("fork_session_id")))
            return await orig_start(self_sess, *args, **kwargs)

        monkeypatch.setattr(acp_protocol.ACPSession, "start_session", _spy_start)
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: None)

        store = session_store.SessionStore(hermes_home)
        all_pids: list[int] = []

        # 1. Parent Turn 1: remember MAPLE-51, then shut down pool completely (exercises graceful session/close)
        try:
            client1 = acp_client_mod.AntigravityACPClient()
            stream1 = client1.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[{"role": "user", "content": "Remember the code word MAPLE-51 and reply OK."}],
                stream=True,
                _acp_session_id="live-e2e-branch-parent",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
            )
            chunks1 = list(stream1)
            text1 = "".join((ch.choices[0].delta.content or "") for ch in chunks1 if ch.choices).strip()
            assert text1, "Parent Turn 1 returned empty text"

            pool1 = session_pool.get_session_pool()
            pooled1 = list(pool1._sessions.values())
            assert len(pooled1) == 1
            parent_acp_sid = pooled1[0].acp_session_id
            assert parent_acp_sid
            all_pids.extend(_collect_pool_agy_pids(pool1))
        finally:
            session_pool.shutdown_all_sync()

        parent_record_after_t1 = store.load(home_key, "live-e2e-branch-parent")
        assert parent_record_after_t1 is not None
        assert parent_record_after_t1.acp_session_id == parent_acp_sid

        # 2. Child branch Turn 2 (cross-process): MUST call session/fork, get distinct acp_session_id, recall MAPLE-51
        try:
            client2 = acp_client_mod.AntigravityACPClient()
            stream2 = client2.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[
                    {"role": "user", "content": "Remember the code word MAPLE-51 and reply OK."},
                    {"role": "assistant", "content": text1},
                    {"role": "user", "content": "What was the code word? Reply with just the code word."},
                ],
                stream=True,
                _acp_session_id="live-e2e-branch-child",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
            )
            chunks2 = list(stream2)
            text2 = "".join((ch.choices[0].delta.content or "") for ch in chunks2 if ch.choices).strip()
            assert "MAPLE-51" in text2.upper(), f"expected MAPLE-51 recall on forked branch, got {text2!r}"

            pool2 = session_pool.get_session_pool()
            pooled2 = list(pool2._sessions.values())
            assert len(pooled2) == 1
            child_acp_sid = pooled2[0].acp_session_id
            assert child_acp_sid and child_acp_sid != parent_acp_sid
            all_pids.extend(_collect_pool_agy_pids(pool2))
        finally:
            session_pool.shutdown_all_sync()

        assert store.load(home_key, "live-e2e-branch-parent") == parent_record_after_t1

        # 3. Parent Turn 3 (cross-process): parent MUST still resume cleanly and recall MAPLE-51
        try:
            client3 = acp_client_mod.AntigravityACPClient()
            stream3 = client3.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[
                    {"role": "user", "content": "Remember the code word MAPLE-51 and reply OK."},
                    {"role": "assistant", "content": text1},
                    {"role": "user", "content": "Confirm the code word again. Reply with just the code word."},
                ],
                stream=True,
                _acp_session_id="live-e2e-branch-parent",
                _acp_cwd=str(work_dir),
                _acp_reasoning_config={"effort": "low"},
            )
            chunks3 = list(stream3)
            text3 = "".join((ch.choices[0].delta.content or "") for ch in chunks3 if ch.choices).strip()
            assert "MAPLE-51" in text3.upper(), f"expected MAPLE-51 recall on resumed parent, got {text3!r}"

            pool3 = session_pool.get_session_pool()
            pooled3 = list(pool3._sessions.values())
            assert len(pooled3) == 1
            assert pooled3[0].acp_session_id == parent_acp_sid
            all_pids.extend(_collect_pool_agy_pids(pool3))
        finally:
            session_pool.shutdown_all_sync()

        assert start_calls == [
            (None, None),
            (None, parent_acp_sid),
            (parent_acp_sid, None),
        ]

        deadline = time.monotonic() + 5.0
        unique_pids = list(dict.fromkeys(all_pids))
        while time.monotonic() < deadline and any(_pid_is_alive(pid) for pid in unique_pids):
            time.sleep(0.1)
        assert [pid for pid in unique_pids if _pid_is_alive(pid)] == []
