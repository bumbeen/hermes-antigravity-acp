"""Configuration, constants, and path resolution for the Antigravity ACP Hermes plugin."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import shlex
import shutil
import threading
from typing import Any

logger = logging.getLogger(__name__)

PROVIDER_ID = "antigravity-acp"
BRIDGE_SERVER_NAME = "hermes-antigravity-acp"
PLUGIN_VERSION = "0.2.0"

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
    allow_aux_calls: bool = True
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
        allow_aux_calls=_as_bool(raw, "allow_aux_calls", True),
        persist_sessions=_as_bool(raw, "persist_sessions", True),
        share_hermes_attachment_dirs=_as_bool(raw, "share_hermes_attachment_dirs", True),
    )


def resolve_hermes_home(hermes_home: Path | str | None = None) -> Path:
    """Resolve the active Hermes home directory without mutating global state."""
    if hermes_home is not None:
        return Path(hermes_home).expanduser()
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home()).expanduser()
    except Exception:
        env_home = os.environ.get("HERMES_HOME", "").strip()
        if env_home:
            return Path(env_home).expanduser()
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


def _resolve_candidate_binary(candidate: str) -> str | None:
    cleaned = candidate.strip()
    if not cleaned:
        return None
    expanded = Path(cleaned).expanduser()
    has_sep = os.sep in cleaned or (os.altsep is not None and os.altsep in cleaned)
    if has_sep or bool(os.path.splitdrive(cleaned)[0]) or cleaned.startswith("~"):
        if expanded.is_file() and (os.name == "nt" or os.access(expanded, os.X_OK)):
            # Preserve symlink names (e.g. mise/asdf shims dispatch on argv[0]).
            return os.path.abspath(str(expanded))
        return None
    found = shutil.which(cleaned)
    return os.path.abspath(found) if found else None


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
      5. ``shutil.which("agy")``
      6. Common user shim fallback (``~/.local/share/mise/shims/agy``)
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

    found = shutil.which("agy")
    if found:
        return os.path.abspath(found)

    if os.name == "nt":
        for name in ("agy.exe", "agy.cmd", "agy.bat"):
            win_found = shutil.which(name)
            if win_found:
                return os.path.abspath(win_found)
        return None

    fallback_paths = (
        Path.home() / ".local" / "share" / "mise" / "shims" / "agy",
        Path.home() / ".local" / "bin" / "agy",
    )
    for path in fallback_paths:
        if path.is_file() and os.access(path, os.X_OK):
            return os.path.abspath(str(path))
    return None


def resolve_extra_args() -> tuple[str, ...]:
    """Parse optional extra ``agy`` arguments from ``HERMES_ANTIGRAVITY_ACP_ARGS``."""
    raw = os.environ.get("HERMES_ANTIGRAVITY_ACP_ARGS", "").strip()
    if not raw:
        return ()
    try:
        return tuple(shlex.split(raw, posix=(os.name != "nt")))
    except ValueError as exc:
        logger.warning("%s: could not parse HERMES_ANTIGRAVITY_ACP_ARGS: %s", PROVIDER_ID, exc)
        return ()


def resolve_workspace_dir(
    settings: PluginSettings,
    hermes_home: Path,
    session_cwd: str | None = None,
) -> Path:
    """Resolve a safe existing workspace directory for an ACP session."""
    if isinstance(session_cwd, str) and session_cwd.strip():
        candidate = Path(session_cwd.strip()).expanduser()
        if candidate.is_dir():
            return candidate.resolve()

    if settings.workspace_dir:
        configured = Path(settings.workspace_dir).expanduser()
        configured.mkdir(parents=True, exist_ok=True)
        return configured.resolve()

    default_dir = Path(hermes_home).expanduser() / "plugin-data" / PROVIDER_ID / "workspace"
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

    Includes ``<hermes_home>/attachments`` (when present) and Hermes's three canonical media
    cache directories resolved via ``hermes_constants.get_hermes_dir`` scoped to *hermes_home*:
    ``cache/documents`` (legacy ``document_cache``), ``cache/images`` (legacy ``image_cache``),
    and ``cache/audio`` (legacy ``audio_cache``). When *ensure_exists* is True, creates missing
    cache directories at ``0o700`` (ignoring ``OSError`` on read-only homes) so first-turn
    attachments arriving mid-session work without recreating the ACP session. Always deduplicates
    real paths and excludes *cwd* itself or directories already inside *cwd*.
    """
    if not settings.share_hermes_attachment_dirs:
        return ()

    home_path = Path(hermes_home).expanduser()
    try:
        resolved_cwd = Path(cwd).expanduser().resolve()
    except OSError:
        resolved_cwd = Path(cwd).expanduser()

    candidates: list[tuple[Path, bool]] = [(home_path / "attachments", False)]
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
