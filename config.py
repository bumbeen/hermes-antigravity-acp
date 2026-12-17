"""Configuration, constants, and path resolution for the Antigravity ACP Hermes plugin."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
import logging
import ntpath
import os
from pathlib import Path
import shlex
import shutil
import threading
from typing import Any

logger = logging.getLogger(__name__)

PROVIDER_ID = "antigravity-acp"
BRIDGE_SERVER_NAME = "hermes-antigravity-acp"
PLUGIN_VERSION = "0.5.1"

DISALLOWED_AGENT_FLAG_ERROR = (
    "Disallowed agy CLI argument '--agent': passing --agent to `agy acp` is blocked by "
    "antigravity-acp because it triggers 4x quota billing and carries Google Antigravity "
    "Terms of Service risk. Remove --agent from HERMES_ANTIGRAVITY_ACP_ARGS or custom CLI args."
)


class DisallowedAgyArgError(ValueError):
    """Raised when disallowed ``agy`` CLI flags (such as ``--agent``) are supplied."""

_WINDOWS_EXECUTABLE_EXTS: tuple[str, ...] = (".exe", ".cmd", ".bat")

HERMES_ATTACHMENT_CACHE_SPECS: tuple[tuple[str, str], ...] = (
    ("cache/documents", "document_cache"),
    ("cache/images", "image_cache"),
    ("cache/audio", "audio_cache"),
)

NEVER_BRIDGED: frozenset[str] = frozenset({
    "terminal",
    "read_file",
    "write_file",
    "patch",
    "search_files",
    "execute_code",
    "process",
    "process_manage",
    "delegate_task",
})

DEFAULT_HERMES_TOOLS: tuple[str, ...] = (
    "memory",
    "session_search",
    "skills_list",
    "skill_view",
    "skill_manage",
    "cronjob_manage",
    "browser_exec",
    "browser_vault",
    "browser_cdp",
    "browser_dialog",
    "image_generate",
    "text_to_speech",
    "vision_analyze",
    "video_generate",
    "video_analyze",
    "web_search",
    "web_extract",
    "clarify",
    "todo_list",
    "discord",
    "discord_admin",
    "manage_connections",
    "desktop_preview",
    "drive_preview",
    "annotate_preview",
    "desktop_project",
    "react_to_message",
    "focus_pane",
    "set_theme",
)

DEFAULT_ASK_TOOLS: tuple[str, ...] = (
    "computer_use",
    "browser_vault",
    "manage_catalog",
    "discord_admin",
)

VALID_THINKING_LEVELS: tuple[str, ...] = ("", "low", "medium", "high", "xhigh")
VALID_MODES: tuple[str, ...] = ("default", "accept-edits", "auto", "plan")

FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-pro-orchestrator-neon",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)

MODEL_ALIASES: dict[str, str] = {
    "neon": "gemini-4-neon",
    "hydrogen": "gemini-4-hydrogen",
    "carbon": "gemini-4-carbon",
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
}

REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")


def normalize_model_id_value(
    model: str,
    *,
    aliases: Mapping[str, str] = MODEL_ALIASES,
    known_models: tuple[str, ...] = FALLBACK_MODELS,
) -> str | None:
    """Resolve model aliases, alias+effort shorthands, and known model IDs case-insensitively."""
    cleaned = (model or "").strip()
    if not cleaned:
        return None
    lower = cleaned.lower()

    for alias_key, target in aliases.items():
        if alias_key.lower() == lower:
            return target

    for effort in REASONING_EFFORTS:
        suffix = f"-{effort}"
        if lower.endswith(suffix):
            stem = lower[: -len(suffix)]
            for alias_key, target in aliases.items():
                if alias_key.lower() == stem:
                    return f"{target}-{effort}"

    for known in known_models:
        if known.lower() == lower:
            return known

    return None

_MIN_CONCURRENT_SESSIONS = 1
_MAX_CONCURRENT_SESSIONS = 64
_MIN_TTL_SECONDS = 30
_MAX_TTL_SECONDS = 7 * 86400
_MIN_TIMEOUT_SECONDS = 30
_MAX_TIMEOUT_SECONDS = 86400

_OBSERVED_CONTEXT_LOCK = threading.Lock()
_OBSERVED_CONTEXT_LENGTHS: dict[str, int] = {}


def _normalize_observed_model_key(model_id: str) -> str:
    cleaned = str(model_id or "").strip().lower()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    return cleaned


def record_observed_context_length(model_id: str, size: int) -> None:
    """Cache a live context window length observed from an ACP turn for *model_id*."""
    if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
        return
    key = _normalize_observed_model_key(model_id)
    if not key or key == PROVIDER_ID:
        return
    with _OBSERVED_CONTEXT_LOCK:
        _OBSERVED_CONTEXT_LENGTHS[key] = size


def get_observed_context_length(model_id: str) -> int | None:
    """Return the most recently observed live context length for *model_id*, if any."""
    key = _normalize_observed_model_key(model_id)
    if not key:
        return None
    with _OBSERVED_CONTEXT_LOCK:
        return _OBSERVED_CONTEXT_LENGTHS.get(key)


def clear_observed_context_lengths() -> None:
    """Clear cached live-observed context lengths (primarily for test isolation)."""
    with _OBSERVED_CONTEXT_LOCK:
        _OBSERVED_CONTEXT_LENGTHS.clear()


# Per-model ``thought_level`` choices as advertised by live ``agy 1.5.30`` configOptions. An
# empty tuple means the model has no thinking control (agy omits the thought_level option).
_FOUR_LEVEL_THINKING: tuple[str, ...] = ("low", "medium", "high", "xhigh")
_THREE_LEVEL_THINKING: tuple[str, ...] = ("low", "medium", "high")
STATIC_THINKING_LEVELS: dict[str, tuple[str, ...]] = {
    "gemini-4-neon": _FOUR_LEVEL_THINKING,
    "gemini-4-hydrogen": _FOUR_LEVEL_THINKING,
    "gemini-4-carbon": _THREE_LEVEL_THINKING,
    "claude-opus-5-5": _THREE_LEVEL_THINKING,
    "claude-sonnet-5-5": _THREE_LEVEL_THINKING,
}
_ORCHESTRATOR_PREFIX = "gemini-pro-orchestrator"

_OBSERVED_THINKING_LOCK = threading.Lock()
_OBSERVED_THINKING_LEVELS: dict[str, tuple[str, ...]] = {}


def _thinking_model_key(model_id: str | None) -> str:
    """Canonical lookup key: provider prefix dropped, aliases and ``-<effort>`` suffixes resolved."""
    key = _normalize_observed_model_key(model_id or "")
    if not key or key == PROVIDER_ID:
        return ""
    key = (normalize_model_id_value(key) or key).lower()
    for effort in REASONING_EFFORTS:
        suffix = f"-{effort}"
        stem = key[: -len(suffix)]
        if key.endswith(suffix) and (stem in STATIC_THINKING_LEVELS or stem.startswith(_ORCHESTRATOR_PREFIX)):
            return stem
    return key


def record_observed_thinking_levels(model_id: str, levels: Sequence[str]) -> None:
    """Cache the ``thought_level`` values a live ACP session advertised for *model_id*."""
    key = _thinking_model_key(model_id)
    if not key:
        return
    cleaned = tuple(dict.fromkeys(
        str(level).strip().lower() for level in levels if isinstance(level, str) and level.strip()
    ))
    with _OBSERVED_THINKING_LOCK:
        _OBSERVED_THINKING_LEVELS[key] = cleaned


def get_observed_thinking_levels(model_id: str) -> tuple[str, ...] | None:
    """Return the live-observed ``thought_level`` values for *model_id*, if any were seen."""
    key = _thinking_model_key(model_id)
    if not key:
        return None
    with _OBSERVED_THINKING_LOCK:
        return _OBSERVED_THINKING_LEVELS.get(key)


def clear_observed_thinking_levels() -> None:
    """Clear cached live-observed thinking levels (catalog invalidation and test isolation)."""
    with _OBSERVED_THINKING_LOCK:
        _OBSERVED_THINKING_LEVELS.clear()


def thinking_levels_for_model(model_id: str | None) -> tuple[str, ...]:
    """Thinking levels for *model_id*: live-observed first, then the static family table.

    ``()`` means the model has no thinking control; an unknown model gets ``REASONING_EFFORTS``.
    """
    key = _thinking_model_key(model_id)
    if not key:
        return REASONING_EFFORTS
    with _OBSERVED_THINKING_LOCK:
        observed = _OBSERVED_THINKING_LEVELS.get(key)
    if observed is not None:
        return observed
    if key in STATIC_THINKING_LEVELS:
        return STATIC_THINKING_LEVELS[key]
    if key.startswith(_ORCHESTRATOR_PREFIX):
        return ()
    return REASONING_EFFORTS


@dataclass(frozen=True)
class PluginSettings:
    """Validated settings from ``plugins.entries.antigravity-acp.settings``."""

    binary: str = ""
    default_model: str = ""
    default_thinking: str = ""
    default_mode: str = "default"
    gemini_dir: str = ""
    include_default_customizations: bool = False
    workspace_dir: str = ""
    hermes_tools: tuple[str, ...] = ()
    extra_mcp_servers: tuple[Any, ...] = ()
    bridge_all_hermes_mcp: bool = True
    bridged_mcp_servers: tuple[str, ...] = ()
    auto_approve_mcp: bool = True
    auto_approve_servers: tuple[str, ...] = ()
    ask_tools: tuple[str, ...] = DEFAULT_ASK_TOOLS
    max_concurrent_sessions: int = 4
    session_idle_ttl_seconds: int = 1800
    turn_inactivity_timeout_seconds: int = 1800
    aux_model: str = ""
    allow_aux_calls: bool = False
    persist_sessions: bool = True
    share_hermes_attachment_dirs: bool = True

    def resolved_hermes_tools(self) -> tuple[str, ...]:
        """Return effective bridged Hermes tool names with ``NEVER_BRIDGED`` excluded."""
        base = self.hermes_tools if self.hermes_tools else DEFAULT_HERMES_TOOLS
        return tuple(name for name in base if name not in NEVER_BRIDGED)


def _as_str(raw: Mapping[str, Any], key: str, default: str = "") -> str:
    if key not in raw or raw[key] is None:
        return default
    val = raw[key]
    if not isinstance(val, str):
        logger.warning("%s: setting %r must be a string (got %s); using default %r",
                       PROVIDER_ID, key, type(val).__name__, default)
        return default
    return val.strip()


def _as_choice(raw: Mapping[str, Any], key: str, choices: tuple[str, ...], default: str) -> str:
    val = _as_str(raw, key, default).lower()
    if val not in choices:
        logger.warning("%s: setting %r value %r is invalid (expected one of %s); using default %r",
                       PROVIDER_ID, key, val, ", ".join(repr(c) for c in choices), default)
        return default
    return val


def _as_bool(raw: Mapping[str, Any], key: str, default: bool) -> bool:
    if key not in raw or raw[key] is None:
        return default
    val = raw[key]
    if isinstance(val, bool):
        return val
    logger.warning("%s: setting %r must be a bool (got %s); using default %r",
                   PROVIDER_ID, key, type(val).__name__, default)
    return default


def _as_int(raw: Mapping[str, Any], key: str, default: int, *, minimum: int, maximum: int) -> int:
    if key not in raw or raw[key] is None:
        return default
    val = raw[key]
    if isinstance(val, bool) or not isinstance(val, int):
        logger.warning("%s: setting %r must be an integer (got %s); using default %d",
                       PROVIDER_ID, key, type(val).__name__, default)
        return default
    if val < minimum or val > maximum:
        clamped = max(minimum, min(maximum, val))
        logger.warning("%s: setting %r=%d out of range [%d, %d]; clamping to %d",
                       PROVIDER_ID, key, val, minimum, maximum, clamped)
        return clamped
    return val


def _as_str_tuple(raw: Mapping[str, Any], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    if key not in raw or raw[key] is None:
        return default
    val = raw[key]
    if not isinstance(val, (list, tuple)):
        logger.warning("%s: setting %r must be a list of strings (got %s); using default",
                       PROVIDER_ID, key, type(val).__name__)
        return default
    out: list[str] = []
    seen: set[str] = set()
    for item in val:
        if not isinstance(item, str) or not item.strip():
            logger.warning("%s: ignoring non-string or empty entry %r in %r", PROVIDER_ID, item, key)
            continue
        cleaned = item.strip()
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


def _as_mcp_tuple(raw: Mapping[str, Any], key: str) -> tuple[Any, ...]:
    if key not in raw or raw[key] is None:
        return ()
    val = raw[key]
    if not isinstance(val, (list, tuple)):
        logger.warning("%s: setting %r must be a list (got %s); ignoring",
                       PROVIDER_ID, key, type(val).__name__)
        return ()
    out: list[Any] = []
    for item in val:
        if isinstance(item, Mapping):
            out.append(dict(item))
        elif isinstance(item, str) and item.strip():
            out.append(item.strip())
        else:
            logger.warning("%s: ignoring invalid entry %r in %r", PROVIDER_ID, item, key)
    return tuple(out)


def parse_settings(raw: Mapping[str, Any] | None) -> PluginSettings:
    """Validate and normalize a raw settings mapping into :class:`PluginSettings`."""
    if raw is None:
        return PluginSettings()
    if not isinstance(raw, Mapping):
        logger.warning("%s: plugin settings must be a mapping (got %s); using defaults",
                       PROVIDER_ID, type(raw).__name__)
        return PluginSettings()

    return PluginSettings(
        binary=_as_str(raw, "binary", ""),
        default_model=_as_str(raw, "default_model", ""),
        default_thinking=_as_choice(raw, "default_thinking", VALID_THINKING_LEVELS, ""),
        default_mode=_as_choice(raw, "default_mode", VALID_MODES, "default"),
        gemini_dir=_as_str(raw, "gemini_dir", ""),
        include_default_customizations=_as_bool(raw, "include_default_customizations", False),
        workspace_dir=_as_str(raw, "workspace_dir", ""),
        hermes_tools=_as_str_tuple(raw, "hermes_tools", ()),
        extra_mcp_servers=_as_mcp_tuple(raw, "extra_mcp_servers"),
        bridge_all_hermes_mcp=_as_bool(raw, "bridge_all_hermes_mcp", True),
        bridged_mcp_servers=_as_str_tuple(raw, "bridged_mcp_servers", ()),
        auto_approve_mcp=_as_bool(raw, "auto_approve_mcp", True),
        auto_approve_servers=_as_str_tuple(raw, "auto_approve_servers", ()),
        ask_tools=_as_str_tuple(raw, "ask_tools", DEFAULT_ASK_TOOLS),
        max_concurrent_sessions=_as_int(
            raw, "max_concurrent_sessions", 4,
            minimum=_MIN_CONCURRENT_SESSIONS, maximum=_MAX_CONCURRENT_SESSIONS,
        ),
        session_idle_ttl_seconds=_as_int(
            raw, "session_idle_ttl_seconds", 1800,
            minimum=_MIN_TTL_SECONDS, maximum=_MAX_TTL_SECONDS,
        ),
        turn_inactivity_timeout_seconds=_as_int(
            raw, "turn_inactivity_timeout_seconds", 1800,
            minimum=_MIN_TIMEOUT_SECONDS, maximum=_MAX_TIMEOUT_SECONDS,
        ),
        aux_model=_as_str(raw, "aux_model", ""),
        allow_aux_calls=_as_bool(raw, "allow_aux_calls", False),
        persist_sessions=_as_bool(raw, "persist_sessions", True),
        share_hermes_attachment_dirs=_as_bool(raw, "share_hermes_attachment_dirs", True),
    )


def _is_windows() -> bool:
    return os.name == "nt"


def expand_path_vars(raw: str) -> str:
    """Expand environment variables in *raw* (supporting ``%VAR%`` on Windows and ``$VAR`` everywhere)."""
    if _is_windows():
        return ntpath.expandvars(raw)
    return os.path.expandvars(raw)


def expand_path(raw: Path | str) -> Path:
    """Expand environment variables and ``~`` in *raw* into a :class:`Path`."""
    expanded = expand_path_vars(str(raw))
    if _is_windows() and os.sep == "/" and "\\" in expanded:
        expanded = expanded.replace("\\", "/")
    return Path(expanded).expanduser()


def resolve_hermes_home(hermes_home: Path | str | None = None) -> Path:
    """Resolve the active Hermes home directory without mutating global state."""
    if hermes_home is not None:
        return expand_path(hermes_home)
    try:
        from hermes_constants import get_hermes_home
        return expand_path(get_hermes_home())
    except Exception:
        env_home = os.environ.get("HERMES_HOME", "").strip()
        if env_home:
            return expand_path(env_home)
        return Path.home() / ".hermes"


def _load_yaml_file(path: Path) -> Mapping[str, Any] | None:
    if not path.is_file():
        return None
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError as exc:
        logger.warning("%s: could not read %s: %s", PROVIDER_ID, path, exc)
        return None
    if not text.strip():
        return {}

    loaders = []
    try:
        from utils import fast_safe_load
        loaders.append(fast_safe_load)
    except Exception:
        pass
    try:
        import yaml as pyyaml
        loaders.append(pyyaml.safe_load)
    except Exception:
        pass
    try:
        import hermes_yaml
        loaders.append(hermes_yaml.safe_load)
    except Exception:
        pass

    for loader in loaders:
        try:
            data = loader(text)
            if data is None:
                return {}
            if isinstance(data, Mapping):
                return data
            logger.warning("%s: top-level YAML in %s must be a mapping (got %s)",
                           PROVIDER_ID, path, type(data).__name__)
            return None
        except Exception as exc:
            logger.warning("%s: failed to parse YAML in %s: %s", PROVIDER_ID, path, exc)
            return None

    logger.warning("%s: no YAML parser available to read %s; using default settings", PROVIDER_ID, path)
    return None


def _extract_plugin_settings(cfg: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    current: Any = cfg
    for segment in ("plugins", "entries", PROVIDER_ID, "settings"):
        if not isinstance(current, Mapping):
            return None
        current = current.get(segment)
    return current if isinstance(current, Mapping) else None


def load_settings(hermes_home: Path | None = None) -> PluginSettings:
    """Load validated :class:`PluginSettings` for the active or specified Hermes profile."""
    cfg: Mapping[str, Any] | None = None
    if hermes_home is not None:
        cfg = _load_yaml_file(Path(hermes_home).expanduser() / "config.yaml")
    else:
        loaded_via_hermes = False
        try:
            from hermes_cli.config import load_config_readonly
            cfg = load_config_readonly()
            loaded_via_hermes = True
        except ImportError:
            pass
        except Exception as exc:
            logger.warning("%s: hermes_cli.config.load_config_readonly failed: %s; reading config.yaml directly",
                           PROVIDER_ID, exc)
        if not loaded_via_hermes:
            cfg = _load_yaml_file(resolve_hermes_home() / "config.yaml")

    return parse_settings(_extract_plugin_settings(cfg))


def _resolve_windows_file_candidate(expanded: Path) -> str | None:
    """Return an absolute Windows runnable binary (``.exe``/``.cmd``/``.bat``), never a POSIX shim."""
    suffix = expanded.suffix.lower()
    if suffix in _WINDOWS_EXECUTABLE_EXTS:
        return os.path.abspath(str(expanded)) if expanded.is_file() else None
    if not suffix:
        for ext in _WINDOWS_EXECUTABLE_EXTS:
            sibling = Path(f"{expanded}{ext}")
            if sibling.is_file():
                return os.path.abspath(str(sibling))
    return None


def _resolve_candidate_binary(candidate: str) -> str | None:
    cleaned = candidate.strip()
    if not cleaned:
        return None
    var_expanded = expand_path_vars(cleaned).strip()
    if not var_expanded:
        return None
    expanded = expand_path(var_expanded)
    is_win = _is_windows()
    has_sep = (
        os.sep in var_expanded
        or (os.altsep is not None and os.altsep in var_expanded)
        or (is_win and ("\\" in var_expanded or "/" in var_expanded))
    )
    has_drive = bool(
        ntpath.splitdrive(var_expanded)[0] if is_win else os.path.splitdrive(var_expanded)[0]
    )
    if has_sep or has_drive or var_expanded.startswith("~"):
        if is_win:
            return _resolve_windows_file_candidate(expanded)
        if expanded.is_file() and os.access(expanded, os.X_OK):
            # Preserve symlink names (e.g. mise/asdf shims dispatch on argv[0]).
            return os.path.abspath(str(expanded))
        return None

    if is_win:
        lower = var_expanded.lower()
        if lower.endswith(_WINDOWS_EXECUTABLE_EXTS):
            found = shutil.which(var_expanded)
            if found and found.lower().endswith(_WINDOWS_EXECUTABLE_EXTS):
                return os.path.abspath(found)
            return None
        for ext in _WINDOWS_EXECUTABLE_EXTS:
            found = shutil.which(f"{var_expanded}{ext}")
            if found and found.lower().endswith(_WINDOWS_EXECUTABLE_EXTS):
                return os.path.abspath(found)
        found = shutil.which(var_expanded)
        if found:
            return _resolve_windows_file_candidate(Path(found))
        return None

    found = shutil.which(var_expanded)
    return os.path.abspath(found) if found else None


def _windows_gui_fallback_dirs() -> list[Path]:
    specs: tuple[tuple[str, tuple[str, ...]], ...] = (
        ("APPDATA", ("npm",)),
        ("LOCALAPPDATA", ("Programs",)),
        ("LOCALAPPDATA", ("mise", "shims")),
        ("USERPROFILE", (".local", "bin")),
        ("USERPROFILE", ("scoop", "shims")),
        ("LOCALAPPDATA", ("Microsoft", "WinGet", "Links")),
        ("USERPROFILE", (".bun", "bin")),
        ("LOCALAPPDATA", ("Volta", "bin")),
        ("USERPROFILE", (".hermes", "bin")),
    )
    dirs: list[Path] = []
    seen: set[str] = set()
    for env_key, parts in specs:
        base = os.environ.get(env_key, "").strip()
        if not base and env_key == "USERPROFILE":
            base = str(Path.home())
        if not base:
            continue
        candidate_dir = Path(base).joinpath(*parts)
        key = str(candidate_dir)
        if key not in seen:
            seen.add(key)
            dirs.append(candidate_dir)
    return dirs


def _posix_gui_fallback_paths() -> tuple[Path, ...]:
    home = Path.home()
    return (
        Path("/opt/homebrew/bin/agy"),
        Path("/usr/local/bin/agy"),
        home / ".local" / "share" / "mise" / "shims" / "agy",
        home / ".local" / "bin" / "agy",
        home / ".npm-global" / "bin" / "agy",
        home / ".bun" / "bin" / "agy",
        home / ".volta" / "bin" / "agy",
        home / ".asdf" / "shims" / "agy",
        home / ".hermes" / "bin" / "agy",
    )


def resolve_agy_binary(
    settings: PluginSettings | None = None,
    command_override: str | None = None,
) -> str | None:
    """Locate the official ``agy`` executable across Linux, macOS, and Windows.

    Resolution order:
      1. ``HERMES_ANTIGRAVITY_ACP_COMMAND`` env var (if non-empty)
      2. ``AGY_COMMAND`` env var (if non-empty)
      3. Explicit ``command_override`` (when non-empty and either not the bare
         default ``"agy"`` or ``settings.binary`` is unset)
      4. ``settings.binary`` (if non-empty)
      5. ``shutil.which("agy")`` (enforcing ``.exe``/``.cmd``/``.bat`` on Windows)
      6. Well-known GUI Desktop fallback directories (Homebrew, mise, npm, bun,
         Volta, asdf, scoop, WinGet, ``~/.hermes/bin``)
    """
    settings_binary = settings.binary.strip() if (settings is not None and settings.binary) else ""
    cleaned_override = command_override.strip() if isinstance(command_override, str) else ""
    effective_override = (
        cleaned_override
        if cleaned_override and (cleaned_override != "agy" or not settings_binary)
        else None
    )

    explicit_candidates = (
        os.environ.get("HERMES_ANTIGRAVITY_ACP_COMMAND"),
        os.environ.get("AGY_COMMAND"),
        effective_override,
        settings_binary or None,
    )
    for raw in explicit_candidates:
        if isinstance(raw, str) and raw.strip():
            return _resolve_candidate_binary(raw)

    path_found = _resolve_candidate_binary("agy")
    if path_found:
        return path_found

    if _is_windows():
        for directory in _windows_gui_fallback_dirs():
            for ext in _WINDOWS_EXECUTABLE_EXTS:
                candidate = directory / f"agy{ext}"
                if candidate.is_file():
                    return os.path.abspath(str(candidate))
        return None

    for path in _posix_gui_fallback_paths():
        if path.is_file() and os.access(path, os.X_OK):
            return os.path.abspath(str(path))
    return None


def _split_windows_args(raw: str) -> list[str]:
    """Split Windows-style CLI args while preserving path backslashes and stripping outer quotes."""
    args: list[str] = []
    buf: list[str] = []
    in_quotes = False
    has_token = False
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch.isspace() and not in_quotes:
            if has_token:
                args.append("".join(buf))
                buf.clear()
                has_token = False
            i += 1
            continue
        has_token = True
        if ch == "\\":
            bs_start = i
            while i < n and raw[i] == "\\":
                i += 1
            bs_count = i - bs_start
            if i < n and raw[i] == '"':
                buf.append("\\" * (bs_count // 2))
                if bs_count % 2 == 1:
                    buf.append('"')
                else:
                    in_quotes = not in_quotes
                i += 1
            else:
                buf.append("\\" * bs_count)
            continue
        if ch == '"':
            in_quotes = not in_quotes
            i += 1
            continue
        buf.append(ch)
        i += 1
    if in_quotes:
        raise ValueError("No closing quotation")
    if has_token:
        args.append("".join(buf))
    return args


def _is_disallowed_agent_flag(arg: str) -> bool:
    lower = arg.strip().lower()
    return (
        lower in ("--agent", "-agent")
        or lower.startswith("--agent=")
        or lower.startswith("-agent=")
    )


def validate_extra_args(args: Sequence[str]) -> tuple[str, ...]:
    """Validate extra ``agy`` CLI arguments, hard-blocking ``--agent`` (4x billing + ToS risk)."""
    cleaned = tuple(str(a) for a in args if str(a))
    for arg in cleaned:
        if _is_disallowed_agent_flag(arg):
            raise DisallowedAgyArgError(DISALLOWED_AGENT_FLAG_ERROR)
    return cleaned


def resolve_extra_args() -> tuple[str, ...]:
    """Parse optional extra ``agy`` arguments from ``HERMES_ANTIGRAVITY_ACP_ARGS``."""
    raw = os.environ.get("HERMES_ANTIGRAVITY_ACP_ARGS", "").strip()
    if not raw:
        return ()
    try:
        if _is_windows():
            parsed = tuple(_split_windows_args(raw))
        else:
            parsed = tuple(shlex.split(raw, posix=True))
    except ValueError as exc:
        logger.warning("%s: could not parse HERMES_ANTIGRAVITY_ACP_ARGS: %s", PROVIDER_ID, exc)
        return ()
    return validate_extra_args(parsed)


def resolve_workspace_dir(
    settings: PluginSettings,
    hermes_home: Path,
    session_cwd: str | None = None,
) -> Path:
    """Resolve a safe existing workspace directory for an ACP session."""
    if isinstance(session_cwd, str) and session_cwd.strip():
        candidate = expand_path(session_cwd.strip())
        if candidate.is_dir():
            return candidate.resolve()

    if settings.workspace_dir:
        configured = expand_path(settings.workspace_dir)
        configured.mkdir(parents=True, exist_ok=True)
        return configured.resolve()

    default_dir = expand_path(hermes_home) / "plugin-data" / PROVIDER_ID / "workspace"
    default_dir.mkdir(parents=True, exist_ok=True)
    if os.name != "nt":
        with suppress(OSError):
            default_dir.chmod(0o700)
    return default_dir.resolve()


def _resolve_hermes_cache_dir(home_path: Path, new_subpath: str, old_name: str) -> Path:
    """Resolve a Hermes cache directory via ``hermes_constants.get_hermes_dir`` scoped to *home_path*."""
    try:
        from hermes_constants import get_hermes_dir

        return Path(get_hermes_dir(new_subpath, old_name, home=home_path))
    except Exception:
        old_path = home_path / old_name
        with suppress(OSError):
            if old_path.is_dir() and any(old_path.iterdir()):
                return old_path
        return home_path / new_subpath


def _is_within_or_equal(path: Path, root: Path) -> bool:
    if path == root:
        return True
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_attachment_dirs(
    settings: PluginSettings,
    hermes_home: Path | str,
    cwd: Path | str,
    *,
    ensure_exists: bool = True,
) -> tuple[str, ...]:
    """Collect Hermes attachment & media cache directories to share via ACP ``additionalDirectories``.

    Includes ``<hermes_home>/attachments`` and Hermes's three canonical media cache
    directories resolved via ``hermes_constants.get_hermes_dir`` scoped to *hermes_home*:
    ``cache/documents`` (legacy ``document_cache``), ``cache/images`` (legacy ``image_cache``),
    and ``cache/audio`` (legacy ``audio_cache``). When *ensure_exists* is True, creates missing
    attachment and cache directories at ``0o700`` (ignoring ``OSError`` on read-only homes) so
    late-arriving Desktop uploads and media attachments on fresh profiles work on warm sessions
    without recreating the ACP session. Always deduplicates real paths and excludes *cwd* itself
    or directories already inside *cwd*.
    """
    if not settings.share_hermes_attachment_dirs:
        return ()

    home_path = Path(hermes_home).expanduser()
    try:
        resolved_cwd = Path(cwd).expanduser().resolve()
    except OSError:
        resolved_cwd = Path(cwd).expanduser()

    candidates: list[tuple[Path, bool]] = [(home_path / "attachments", ensure_exists)]
    for new_subpath, old_name in HERMES_ATTACHMENT_CACHE_SPECS:
        candidates.append((_resolve_hermes_cache_dir(home_path, new_subpath, old_name), ensure_exists))

    out: list[str] = []
    seen: set[str] = set()
    for candidate, should_create in candidates:
        try:
            lexical = candidate.resolve(strict=False)
        except OSError:
            lexical = candidate
        if _is_within_or_equal(lexical, resolved_cwd):
            continue

        if should_create and not candidate.exists():
            with suppress(OSError):
                candidate.mkdir(parents=True, exist_ok=True)
                if os.name != "nt":
                    candidate.chmod(0o700)

        try:
            if not candidate.is_dir():
                continue
            resolved = candidate.resolve()
        except OSError:
            continue
        if _is_within_or_equal(resolved, resolved_cwd):
            continue
        key = str(resolved)
        if key not in seen:
            seen.add(key)
            out.append(key)
    return tuple(out)
