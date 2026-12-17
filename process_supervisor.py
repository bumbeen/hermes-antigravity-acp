"""Cross-platform subprocess environment hygiene and lifecycle management for ``agy acp``."""
from __future__ import annotations

import asyncio
import atexit
from collections.abc import Mapping, Sequence
from contextlib import suppress
import ctypes
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from typing import Any

try:
    from .config import PluginSettings, expand_path, validate_extra_args
except ImportError:
    from config import PluginSettings, expand_path, validate_extra_args

ACP_STREAM_LIMIT = 40 * 1024 * 1024  # 40 MiB line buffer for large JSON-RPC messages

_POSIX_SAFE_ENV_KEYS: frozenset[str] = frozenset({
    "HOME",
    "USER",
    "LOGNAME",
    "PATH",
    "SHELL",
    "LANG",
    "TERM",
    "COLORTERM",
    "TMPDIR",
    "TZ",
    "XDG_CONFIG_HOME",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
    "XDG_RUNTIME_DIR",
    "DBUS_SESSION_BUS_ADDRESS",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
})

_WINDOWS_SAFE_ENV_KEYS: frozenset[str] = frozenset({
    "HOME",
    "USERPROFILE",
    "HOMEDRIVE",
    "HOMEPATH",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "PATH",
    "TEMP",
    "TMP",
    "USERNAME",
    "COMPUTERNAME",
    "OS",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "NODE_EXTRA_CA_CERTS",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
})

_STRIPPED_ENV_PREFIXES: tuple[str, ...] = (
    "GEMINI_",
    "GOOGLE_",
    "OPENAI_",
    "ANTHROPIC_",
    "OPENROUTER_",
    "CLAUDE_",
    "VERTEX_",
    "HERMES_PROVIDER_",
    "HERMES_CUSTOM_",
    "GATEWAY_RELAY_",
    "SSH_",
)

_STRIPPED_ENV_KEYS: frozenset[str] = frozenset({
    "API_KEY",
    "SSH_CONNECTION",
    "SSH_CLIENT",
    "SSH_TTY",
    "SSH_AUTH_SOCK",
})

_PR_SET_PDEATHSIG = 1
_LIBC: Any = None
if sys.platform.startswith("linux"):
    with suppress(Exception):
        _candidate = ctypes.CDLL(None, use_errno=True)
        if hasattr(_candidate, "prctl"):
            _LIBC = _candidate

_LIVE_LOCK = threading.Lock()
_LIVE_PIDS: set[int] = set()


def _cleanup_live_processes() -> None:
    with _LIVE_LOCK:
        pids = list(_LIVE_PIDS)
        _LIVE_PIDS.clear()
    for pid in pids:
        with suppress(Exception):
            terminate_process_tree_sync(pid, grace_seconds=1.5)


atexit.register(_cleanup_live_processes)


def register_live_pid(pid: int | None) -> None:
    """Track a spawned ``agy`` PID for best-effort ``atexit`` cleanup."""
    if isinstance(pid, int) and pid > 0:
        with _LIVE_LOCK:
            _LIVE_PIDS.add(pid)


def unregister_live_pid(pid: int | None) -> None:
    """Remove an exited ``agy`` PID from the ``atexit`` registry."""
    if isinstance(pid, int) and pid > 0:
        with _LIVE_LOCK:
            _LIVE_PIDS.discard(pid)


def list_live_pids() -> tuple[int, ...]:
    """Return a sorted read-only snapshot of currently tracked live ``agy`` PIDs."""
    with _LIVE_LOCK:
        return tuple(sorted(_LIVE_PIDS))


def _is_stripped_env_key(key: str) -> bool:
    upper = key.upper()
    if upper in _STRIPPED_ENV_KEYS:
        return True
    return any(upper.startswith(prefix) for prefix in _STRIPPED_ENV_PREFIXES)


def build_clean_agy_env(gemini_dir: str = "", temp_dir: str | None = None) -> dict[str, str]:
    """Build a sanitized environment for spawning unmodified ``agy acp``.

    Keeps safe OS/locale/path/TLS/desktop variables and strips provider/API-key/SSH variables so
    ``agy`` relies solely on the normal OS user Antigravity login.
    """
    del gemini_dir  # Passed explicitly via `--gemini-dir` in build_agy_argv; never via GEMINI_* env.
    is_windows = _is_windows()
    if is_windows:
        safe_upper = {k.upper() for k in _WINDOWS_SAFE_ENV_KEYS}
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in safe_upper and not _is_stripped_env_key(k)
        }
    else:
        env = {
            k: v
            for k, v in os.environ.items()
            if (k in _POSIX_SAFE_ENV_KEYS or k.startswith("LC_")) and not _is_stripped_env_key(k)
        }
        if os.environ.get("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME") != "1":
            with suppress(Exception):
                import pwd
                env["HOME"] = pwd.getpwuid(os.getuid()).pw_dir

    env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "1"

    if temp_dir:
        temp_str = str(temp_dir)
        if is_windows:
            env["TEMP"] = temp_str
            env["TMP"] = temp_str
        else:
            env["TMPDIR"] = temp_str

    return env


def _has_flag(args: Sequence[str], flag: str) -> bool:
    prefix = f"{flag}="
    return any(a == flag or a.startswith(prefix) for a in args)


_WINDOWS_CMD_META_CHARS: frozenset[str] = frozenset('&|^<>%()!";,= \t')


def _is_windows() -> bool:
    return os.name == "nt"


def is_windows_cmd_shim(binary: str, *, platform_name: str | None = None) -> bool:
    """Return True when *binary* is a Windows ``.cmd``/``.bat`` shim requiring ``cmd.exe``."""
    is_win = _is_windows() if platform_name is None else (platform_name == "nt")
    return is_win and str(binary).lower().endswith((".cmd", ".bat"))


def _quote_windows_cmd_arg(arg: str, *, always_quote: bool = False) -> str:
    """Quote one argument safely for execution inside ``cmd.exe /d /s /c "..."``."""
    text = str(arg)
    if any(ch in text for ch in ("\r", "\n", "\x00")):
        raise ValueError("Windows command argument cannot contain NUL or newline characters")
    needs_quote = always_quote or not text or any(ch in _WINDOWS_CMD_META_CHARS for ch in text)
    if not needs_quote:
        return text

    out: list[str] = ['"']
    bs_count = 0
    for ch in text:
        if ch == "\\":
            bs_count += 1
        elif ch == '"':
            out.append("\\" * (bs_count * 2 + 1))
            out.append('"')
            bs_count = 0
        elif ch == "%":
            if bs_count:
                out.append("\\" * (bs_count * 2))
                bs_count = 0
            # Close quote, emit caret-escaped %, reopen quote so cmd.exe cannot expand %VAR%.
            out.append('"^%"')
        else:
            if bs_count:
                out.append("\\" * bs_count)
                bs_count = 0
            out.append(ch)
    if bs_count:
        out.append("\\" * (bs_count * 2))
    out.append('"')
    quoted = "".join(out)
    if quoted.startswith('""^%'):
        quoted = quoted[2:]
    if quoted.endswith('^%""'):
        quoted = quoted[:-2]
    return quoted


def build_windows_cmd_command_line(
    binary: str,
    args: Sequence[str],
    *,
    comspec: str | None = None,
) -> str:
    """Build an outer-quoted ``cmd.exe /d /s /c "..."`` command string for Windows ``.cmd``/``.bat`` shims."""
    resolved_comspec = (
        comspec.strip()
        if isinstance(comspec, str) and comspec.strip()
        else (os.environ.get("COMSPEC", "").strip() or "cmd.exe")
    )
    resolved_comspec = resolved_comspec.strip('"')
    if any(ch in resolved_comspec for ch in ("\r", "\n", "\x00")):
        raise ValueError("COMSPEC cannot contain NUL or newline characters")
    inner_parts = [_quote_windows_cmd_arg(str(binary), always_quote=True)]
    inner_parts.extend(_quote_windows_cmd_arg(str(a)) for a in args)
    inner = " ".join(inner_parts)
    return f'"{resolved_comspec}" /d /s /c "{inner}"'


def prepare_subprocess_command(
    binary: str,
    args: Sequence[str],
    *,
    platform_name: str | None = None,
) -> str | list[str]:
    """Return an outer-quoted ``cmd.exe`` string for Windows ``.cmd``/``.bat``, else a direct argv list."""
    bin_str = str(binary)
    arg_list = [str(a) for a in args]
    if is_windows_cmd_shim(bin_str, platform_name=platform_name):
        return build_windows_cmd_command_line(bin_str, arg_list)
    return [bin_str, *arg_list]


def build_agy_argv(
    binary: str,
    settings: PluginSettings,
    extra_args: tuple[str, ...] = (),
) -> list[str]:
    """Construct the command-line argv for ``agy acp``."""
    extra = list(validate_extra_args(extra_args))
    if "acp" in extra:
        argv = [str(binary), *extra]
    else:
        argv = [str(binary), "acp", *extra]

    if not settings.include_default_customizations and not _has_flag(argv[1:], "--include-default-customizations"):
        argv.append("--include-default-customizations=false")

    if settings.gemini_dir and not _has_flag(argv[1:], "--gemini-dir"):
        argv.extend(["--gemini-dir", str(expand_path(settings.gemini_dir))])

    return argv


def _make_linux_preexec(parent_pid: int):
    libc = _LIBC
    if libc is None:
        return None

    def _set_pdeathsig() -> None:
        with suppress(Exception):
            libc.prctl(_PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)
        if os.getppid() != parent_pid:
            with suppress(OSError):
                os.kill(os.getpid(), signal.SIGTERM)

    return _set_pdeathsig


async def spawn_agy_process(
    argv: Sequence[str],
    cwd: str | Path,
    env: Mapping[str, str],
) -> asyncio.subprocess.Process:
    """Spawn ``agy acp`` inside an owned process group with a large stdio line limit."""
    if not argv:
        raise ValueError("argv must not be empty")

    kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": dict(env),
        "stdin": asyncio.subprocess.PIPE,
        "stdout": asyncio.subprocess.PIPE,
        "stderr": asyncio.subprocess.PIPE,
        "limit": ACP_STREAM_LIMIT,
    }

    if _is_windows():
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        kwargs["creationflags"] = flags
    else:
        kwargs["start_new_session"] = True
        preexec = _make_linux_preexec(os.getpid())
        if preexec is not None:
            kwargs["preexec_fn"] = preexec

    if is_windows_cmd_shim(str(argv[0])):
        cmdline = build_windows_cmd_command_line(str(argv[0]), argv[1:])
        proc = await asyncio.create_subprocess_shell(cmdline, **kwargs)
    else:
        proc = await asyncio.create_subprocess_exec(*(str(a) for a in argv), **kwargs)
    register_live_pid(proc.pid)
    return proc


def _is_unreaped_posix(pid: int) -> bool:
    if not hasattr(os, "waitid"):
        return True
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        return True
    except ChildProcessError:
        return False
    except OSError:
        return True


def _signal_posix_tree(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, sig)
    except OSError:
        pass


def _is_live_pid(pid: int | None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    with _LIVE_LOCK:
        return pid in _LIVE_PIDS


def _pgid_exists_posix(pgid: int) -> bool:
    if pgid <= 0 or not hasattr(os, "killpg"):
        return False
    try:
        os.killpg(pgid, 0)
        return True
    except (ProcessLookupError, PermissionError, OSError):
        return False


async def _drain_posix_pgid(pgid: int, grace_seconds: float) -> None:
    if os.name == "nt" or not _is_live_pid(pgid):
        return
    if not _pgid_exists_posix(pgid):
        return
    with suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + max(0.0, float(grace_seconds))
    while _pgid_exists_posix(pgid):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await asyncio.sleep(min(0.05, remaining))
    if _pgid_exists_posix(pgid):
        with suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(pgid, signal.SIGKILL)


def _windows_taskkill(pid: int, *, force: bool) -> None:
    cmd = ["taskkill"]
    if force:
        cmd.append("/F")
    cmd.extend(["/T", "/PID", str(pid)])
    kwargs: dict[str, Any] = {
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if no_window:
        kwargs["creationflags"] = no_window
    with suppress(OSError):
        subprocess.run(cmd, check=False, **kwargs)


async def terminate_process_tree(
    proc: asyncio.subprocess.Process | None,
    grace_seconds: float = 4.0,
) -> None:
    """Cleanly terminate an async ``agy`` subprocess and its entire process tree."""
    if proc is None:
        return
    pid = proc.pid
    try:
        if proc.returncode is not None:
            if os.name != "nt" and pid:
                await _drain_posix_pgid(pid, min(grace_seconds, 0.5))
            return

        if os.name == "nt":
            if pid:
                await asyncio.to_thread(_windows_taskkill, pid, force=False)
            else:
                with suppress(ProcessLookupError, OSError):
                    proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=max(0.1, grace_seconds))
                return
            except TimeoutError:
                pass
            if pid:
                await asyncio.to_thread(_windows_taskkill, pid, force=True)
            with suppress(ProcessLookupError, OSError):
                proc.kill()
            with suppress(TimeoutError, OSError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            return

        if pid and _is_unreaped_posix(pid):
            _signal_posix_tree(pid, signal.SIGTERM)
        else:
            with suppress(ProcessLookupError, OSError):
                proc.terminate()

        try:
            await asyncio.wait_for(proc.wait(), timeout=max(0.1, grace_seconds))
            if pid:
                await _drain_posix_pgid(pid, min(grace_seconds, 0.5))
            return
        except TimeoutError:
            pass

        if pid and _is_unreaped_posix(pid):
            _signal_posix_tree(pid, signal.SIGKILL)
        else:
            with suppress(ProcessLookupError, OSError):
                proc.kill()

        with suppress(TimeoutError, OSError):
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        if pid:
            await _drain_posix_pgid(pid, min(grace_seconds, 0.5))
    finally:
        unregister_live_pid(pid)


def _pid_alive_posix(pid: int, proc: Any = None) -> bool:
    if proc is not None:
        if hasattr(proc, "poll"):
            return proc.poll() is None
        if getattr(proc, "returncode", None) is not None:
            return False
    try:
        waited_pid, _ = os.waitpid(pid, os.WNOHANG)
        return waited_pid == 0
    except (ChildProcessError, OSError):
        return False


def terminate_process_tree_sync(
    pid_or_proc: int | subprocess.Popen[Any] | asyncio.subprocess.Process | None,
    grace_seconds: float = 2.0,
) -> None:
    """Synchronously terminate a process tree (safe for ``atexit`` cleanup)."""
    if pid_or_proc is None:
        return

    proc: Any = None
    if isinstance(pid_or_proc, int):
        pid = pid_or_proc
    else:
        proc = pid_or_proc
        pid = getattr(proc, "pid", None)
        if hasattr(proc, "poll") and proc.poll() is not None:
            unregister_live_pid(pid)
            return
        if getattr(proc, "returncode", None) is not None:
            unregister_live_pid(pid)
            return

    if not isinstance(pid, int) or pid <= 0:
        return

    try:
        if os.name == "nt":
            _windows_taskkill(pid, force=False)
            deadline = time.monotonic() + max(0.05, grace_seconds)
            while time.monotonic() < deadline:
                if proc is not None:
                    if hasattr(proc, "poll") and proc.poll() is not None:
                        return
                    if getattr(proc, "returncode", None) is not None:
                        return
                time.sleep(0.05)
            _windows_taskkill(pid, force=True)
            if proc is not None:
                with suppress(OSError):
                    proc.kill()
                if hasattr(proc, "wait"):
                    with suppress(Exception):
                        proc.wait(timeout=1.0)
            return

        if not _pid_alive_posix(pid, proc):
            return

        _signal_posix_tree(pid, signal.SIGTERM)
        deadline = time.monotonic() + max(0.05, grace_seconds)
        while time.monotonic() < deadline:
            if not _pid_alive_posix(pid, proc):
                return
            time.sleep(0.05)

        _signal_posix_tree(pid, signal.SIGKILL)
        if proc is not None and hasattr(proc, "wait"):
            with suppress(Exception):
                proc.wait(timeout=1.0)
        else:
            with suppress(ChildProcessError, OSError):
                os.waitpid(pid, os.WNOHANG)
    finally:
        unregister_live_pid(pid)
