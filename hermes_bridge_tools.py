"""Hermes tool catalog discovery and dispatch for the Antigravity ACP bridge.

Exposes stock Hermes v1.0.0 capabilities (built-in memory for both ``memory``
and ``user`` targets, external memory provider tools, ``session_search``,
selected registry tools, and a 2-tool lazy MCP bridge for configured Hermes MCP
servers) without reimplementing any Hermes handler.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from contextlib import suppress
import copy
import hashlib
import importlib
import json
import logging
import re
import threading
import time
from typing import Any
from urllib import parse as urllib_parse

try:
    from . import acp_protocol as _acp_protocol
    from . import config as _config
except ImportError:
    import acp_protocol as _acp_protocol
    import config as _config

logger = logging.getLogger(__name__)

BRIDGE_SERVER_NAME = _config.BRIDGE_SERVER_NAME
NEVER_BRIDGED = _config.NEVER_BRIDGED
DEFAULT_HERMES_TOOLS = _config.DEFAULT_HERMES_TOOLS
DEFAULT_ASK_TOOLS = _config.DEFAULT_ASK_TOOLS
SECRET_FIELD_RE = _acp_protocol.SECRET_FIELD_RE

HERMES_MCP_PREFIX = "mcp__"
MCP_LIST_SUMMARY = 160
_DATA_IMAGE_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.DOTALL)

_CREDENTIAL_HEADER_NAMES: frozenset[str] = frozenset({
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "apikey",
    "x-auth-token",
    "x-access-token",
})
_CREDENTIAL_VALUE_RE = re.compile(
    r"(?i)(?:^|\s)(?:bearer|basic)\s+\S+|"
    r"\b(?:gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|"
    r"sk-[A-Za-z0-9_.-]{10,}|AIza[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|"
    r"AKIA[0-9A-Z]{16}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,})"
)
_SECRET_ENV_PREFIXES: tuple[str, ...] = (
    "GEMINI_",
    "GOOGLE_",
    "OPENAI_",
    "ANTHROPIC_",
    "CLAUDE_",
    "OPENROUTER_",
    "VERTEX_",
    "SSH_",
    "AWS_SECRET",
    "AWS_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
)
_SECRET_ENV_SUBSTRINGS: tuple[str, ...] = (
    "_API_KEY",
    "_TOKEN",
    "_SECRET",
    "_PASSWORD",
    "_PASSWD",
    "_CREDENTIAL",
)
_SECRET_ENV_EXACT: frozenset[str] = frozenset({
    "API_KEY",
    "TOKEN",
    "SECRET",
    "PASSWORD",
    "PASSWD",
    "COOKIE",
    "CREDENTIAL",
    "CREDENTIALS",
})


class _CredentialBearingExtraMCPError(ValueError):
    """Internal marker for credential-bearing direct ``extra_mcp_servers`` entries."""


class TurnApprovalTracker:
    """Thread-safe one-shot token tracker avoiding double prompts within a turn.

    When ACP's ``session/request_permission`` handler just obtained explicit user
    approval for a bridged ``ask_tools`` call, recording ``(server, tool)`` lets
    the immediately following execution-time guard in :func:`dispatch_tool`
    consume that single-use token without prompting the user twice. Calls that
    bypassed ACP permission prompts (e.g. ``default_mode: auto``) or nested
    ``mcp_call`` targets still enforce ``approval.gate.request_tool_approval``.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: dict[tuple[str, str], int] = {}

    def record(self, server: str, tool: str) -> None:
        key = (str(server), str(tool))
        with self._lock:
            self._counts[key] = self._counts.get(key, 0) + 1

    def consume(self, server: str, tool: str) -> bool:
        key = (str(server), str(tool))
        with self._lock:
            count = self._counts.get(key, 0)
            if count <= 0:
                return False
            if count == 1:
                self._counts.pop(key, None)
            else:
                self._counts[key] = count - 1
            return True


# --- Producer-tool media (mirrors Hermes gateway/run_media_append.py) -------------------------
# A bridged tool runs inside agy, so its result never reaches Hermes's own message list and the
# gateway's auto-append cannot see it. ``dispatch_tool`` records each successful producer result
# into ``session_meta["_turn_media"]`` (a per-turn list of ``(path, is_voice)``); the client adds
# any missing ``MEDIA:`` tags to the reply at clean turn completion.
TURN_MEDIA_KEY = "_turn_media"
VOICE_DIRECTIVE = "[[audio_as_voice]]"
JSON_MEDIA_TOOL_PATH_FIELDS: dict[str, tuple[str, ...]] = {
    "image_generate": ("host_image", "image", "agent_visible_image"),
    "video_generate": ("video",),
}
TTS_MEDIA_TOOL_NAMES: frozenset[str] = frozenset({"text_to_speech", "text_to_speech_tool"})
AUTO_APPEND_MEDIA_TOOL_NAMES: frozenset[str] = frozenset({
    *TTS_MEDIA_TOOL_NAMES,
    *JSON_MEDIA_TOOL_PATH_FIELDS,
})
# Surfaces that render MEDIA: lines but print ``[[audio_as_voice]]`` as literal text.
NO_VOICE_DIRECTIVE_PLATFORMS: frozenset[str] = frozenset({"desktop"})
_ABS_PATH_PREFIX = r'(?:[A-Za-z]:[/\\]|/|~\/)'
_MEDIA_EXTENSION = (r'\.(?:png|jpe?g|gif|webp|'
                    r'mp4|mov|avi|mkv|webm|ogg|opus|mp3|wav|m4a|'
                    r'flac|epub|pdf|zip|rar|7z|docx?|xlsx?|pptx?|'
                    r'txt|csv|apk|ipa)')
_TOOL_MEDIA_RE = re.compile(r'MEDIA:(' + _ABS_PATH_PREFIX + r'\S+' + _MEDIA_EXTENSION + ')', re.IGNORECASE)
_JSON_MEDIA_PATH_RE = re.compile(_ABS_PATH_PREFIX + r'.+' + _MEDIA_EXTENSION, re.IGNORECASE)
_MAX_MEDIA_PATH_CHARS = 4096


def _is_safe_media_path(path: str) -> bool:
    return (
        0 < len(path) <= _MAX_MEDIA_PATH_CHARS
        and path == path.strip()
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in path)
    )


def _is_json_media_path(path: Any) -> bool:
    return isinstance(path, str) and bool(path) and _JSON_MEDIA_PATH_RE.fullmatch(path) is not None and (
        _is_safe_media_path(path)
    )


def _tts_media_from_payload(payload: Mapping[str, Any]) -> tuple[list[str], bool]:
    """Paths and voice flag of a stock Hermes ``text_to_speech_tool`` JSON result.

    Reads ``file_paths``/``file_path`` and the decoded ``media_tag`` lines (split on real
    newlines only), so paths with spaces or Windows backslashes survive intact.
    """
    if not payload.get("success"):
        return [], False
    candidates: list[Any] = []
    file_paths = payload.get("file_paths")
    if isinstance(file_paths, Sequence) and not isinstance(file_paths, (str, bytes, bytearray)):
        candidates.extend(file_paths)
    candidates.append(payload.get("file_path"))
    media_tag = payload.get("media_tag")
    tag_text = media_tag if isinstance(media_tag, str) else ""
    for line in tag_text.splitlines():
        line = line.strip()
        if line.startswith("MEDIA:"):
            candidates.append(line[len("MEDIA:"):].strip())
    paths: list[str] = []
    for candidate in candidates:
        if _is_json_media_path(candidate) and candidate not in paths:
            paths.append(candidate)
    is_voice = bool(paths) and (bool(payload.get("voice_compatible")) or VOICE_DIRECTIVE in tag_text)
    return paths, is_voice


def extract_produced_media(tool_name: str, raw: Any) -> tuple[list[str], bool]:
    """``(paths, is_voice)`` a successful producer-tool result delivers.

    JSON producers yield only the first valid path field of a ``success`` payload (their text
    echoes the prompt, so a ``MEDIA:`` in it can neither hide nor forge an attachment). TTS reads
    the stock JSON result (``file_paths``/``file_path``/``media_tag``/``voice_compatible``) and
    falls back to extension-anchored ``MEDIA:`` tags only for a non-JSON text result.
    """
    if tool_name not in AUTO_APPEND_MEDIA_TOOL_NAMES:
        return [], False
    payload: Any = raw
    text_result: str | None = None
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", errors="replace")
    if isinstance(raw, str):
        try:
            payload = json.loads(raw)
        except ValueError:
            payload = None
            text_result = raw
    fields = JSON_MEDIA_TOOL_PATH_FIELDS.get(tool_name)
    if fields:
        if not (isinstance(payload, Mapping) and payload.get("success")):
            return [], False
        for field_name in fields:
            path = payload.get(field_name)
            if _is_json_media_path(path):
                return [path], False
        return [], False
    if isinstance(payload, Mapping):
        return _tts_media_from_payload(payload)
    if text_result is None:
        return [], False
    content = text_result
    if "MEDIA:" not in content:
        return [], False
    paths: list[str] = []
    for match in _TOOL_MEDIA_RE.finditer(content):
        path = match.group(1).strip().rstrip('",}')
        if path and _is_safe_media_path(path) and path not in paths:
            paths.append(path)
    return paths, bool(paths) and VOICE_DIRECTIVE in content


def record_turn_media(tool_name: str, raw: Any, session_meta: Mapping[str, Any] | None) -> None:
    """Append a successful producer result's media to the turn's shared ``_turn_media`` list."""
    sink = session_meta.get(TURN_MEDIA_KEY) if isinstance(session_meta, Mapping) else None
    if not isinstance(sink, list):
        return
    paths, is_voice = extract_produced_media(tool_name, raw)
    for path in paths:
        sink.append((path, is_voice))


# What may follow a referenced path: end, whitespace, a closing quote/emphasis/bracket, or
# sentence punctuation that itself ends there (so ``/a.png.bak`` never counts as ``/a.png``).
_MEDIA_REF_CLOSERS = r'[\s"\'`*_)\]}>]'
_MEDIA_REF_END = r'(?=$|' + _MEDIA_REF_CLOSERS + r'|[.,;:!?](?:$|' + _MEDIA_REF_CLOSERS + r'))'


def _text_references_media(text: str, path: str) -> bool:
    """Whether *text* already delivers *path*: ``MEDIA:`` with optional space, quote or backtick."""
    return re.search(r'MEDIA:\s*[`"\']?' + re.escape(path) + _MEDIA_REF_END, text) is not None


def build_turn_media_suffix(entries: Iterable[Any], text: str, *, platform: str | None = None) -> str:
    """Closing ``MEDIA:`` lines for recorded media that *text* does not already deliver.

    Deduplicated in record order; ``[[audio_as_voice]]`` leads when any appended path came from
    a voice TTS result (the same layout as Hermes ``_append_auto_media_tags``), except on
    *platform* values in ``NO_VOICE_DIRECTIVE_PLATFORMS`` that would print it literally.
    """
    text = text or ""
    tags: list[str] = []
    seen: set[str] = set()
    voice = False
    for entry in entries:
        if not (isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str)):
            continue
        path, is_voice = entry
        if not _is_safe_media_path(path) or path in seen:
            continue
        seen.add(path)
        if _text_references_media(text, path):
            continue
        tags.append(f"MEDIA:{path}")
        voice = voice or bool(is_voice)
    if not tags:
        return ""
    if platform in NO_VOICE_DIRECTIVE_PLATFORMS:
        voice = False
    lines = ([VOICE_DIRECTIVE] if voice and VOICE_DIRECTIVE not in text else []) + tags
    separator = "" if not text or text.endswith("\n") else "\n"
    return separator + "\n".join(lines)


def _resolved_ask_tools(settings: Any) -> frozenset[str]:
    if settings is None:
        return frozenset(DEFAULT_ASK_TOOLS)
    raw = _setting(settings, "ask_tools", DEFAULT_ASK_TOOLS)
    if raw is None:
        return frozenset(DEFAULT_ASK_TOOLS)
    return frozenset(
        str(t).strip()
        for t in raw
        if isinstance(t, str) and t.strip()
    )


def _enforce_ask_tool_approval(
    server: str,
    tool: str,
    *,
    agent: Any,
    session_meta: Mapping[str, Any] | None,
    allow_preapproved_token: bool,
) -> dict[str, Any] | None:
    """Enforce Hermes's approval gate at execution time for ``ask_tools``.

    Returns ``None`` when approved, or an MCP error result dict when denied.
    """
    if allow_preapproved_token and isinstance(session_meta, Mapping):
        tracker = session_meta.get("_approved_ask_calls")
        consume = getattr(tracker, "consume", None)
        if callable(consume) and consume(server, tool):
            return None

    tool_label = f"{server}.{tool}"
    rule_key = f"agy_mcp:{server}:{tool}"
    safe_reason = f"Run {tool_label}"
    approval_callback = getattr(agent, "approval_callback", None) if agent is not None else None

    try:
        from approval.gate import request_tool_approval

        res = request_tool_approval(
            tool_label,
            safe_reason,
            rule_key=rule_key,
            approval_callback=approval_callback,
        )
    except Exception as exc:
        logger.warning(
            "antigravity-acp: execution-time approval gate failed for %s; failing closed: %s",
            tool_label,
            exc,
        )
        return {
            "content": [{"type": "text", "text": "Denied by user"}],
            "isError": True,
        }

    if isinstance(res, Mapping) and res.get("approved") is True:
        return None

    message = ""
    if isinstance(res, Mapping):
        message = str(res.get("message") or "").strip()
    return {
        "content": [{"type": "text", "text": message or "Denied by user"}],
        "isError": True,
    }


def _setting(settings: Any, key: str, default: Any = None) -> Any:
    if settings is None:
        return default
    if isinstance(settings, Mapping):
        return settings.get(key, default)
    return getattr(settings, key, default)


def _resolved_tool_names(settings: Any) -> tuple[str, ...]:
    raw = _setting(settings, "hermes_tools", None)
    base = tuple(raw) if raw else DEFAULT_HERMES_TOOLS
    seen: set[str] = set()
    out: list[str] = []
    for item in base:
        name = str(item or "").strip()
        if name and name not in NEVER_BRIDGED and name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def _extra_mcp_server_names(settings: Any) -> set[str]:
    excluded: set[str] = set()
    for entry in _setting(settings, "extra_mcp_servers", None) or ():
        if isinstance(entry, Mapping):
            raw = entry.get("name")
            if isinstance(raw, str) and raw.strip():
                excluded.add(raw.strip())
        elif isinstance(entry, str) and entry.strip():
            excluded.add(entry.strip())
    return excluded


def _raw_bridged_mcp_servers(settings: Any) -> tuple[str, ...]:
    raw = _setting(settings, "bridged_mcp_servers", None) or ()
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        name = str(item or "").strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


def _is_auto_bridging_mcp(settings: Any) -> bool:
    if bool(_setting(settings, "bridge_all_hermes_mcp", True)):
        return True
    return "*" in _raw_bridged_mcp_servers(settings)


def _discover_hermes_mcp_servers() -> list[str]:
    """Discover enabled Hermes MCP servers scoped strictly to the active profile."""
    try:
        from tools.mcp import get_mcp_status

        entries = get_mcp_status(include_runtime=True)
    except Exception as exc:
        logger.debug("antigravity-acp: could not inspect Hermes MCP status (%s)", type(exc).__name__)
        return []
    if not isinstance(entries, Iterable) or isinstance(entries, (str, bytes)):
        return []
    discovered: list[str] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        if entry.get("disabled") or entry.get("status") == "disabled":
            continue
        name = str(entry.get("name") or "").strip()
        if name:
            discovered.append(name)
    return discovered


def _resolved_bridged_servers(settings: Any) -> tuple[str, ...]:
    excluded = {BRIDGE_SERVER_NAME, *_extra_mcp_server_names(settings)}
    raw_explicit = _raw_bridged_mcp_servers(settings)
    explicit = [name for name in raw_explicit if name != "*" and name not in excluded]
    if _is_auto_bridging_mcp(settings):
        discovered = [
            name
            for name in _discover_hermes_mcp_servers()
            if name != "*" and name not in excluded
        ]
        return tuple(sorted(set(discovered) | set(explicit)))
    return tuple(explicit)


def _sanitize_mcp_component(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", str(value or ""))


def _mcp_prefixed_name(server_name: str, tool_name: str) -> str:
    try:
        from tools.mcp.schema import mcp_prefixed_tool_name

        return mcp_prefixed_tool_name(server_name, tool_name)
    except Exception:
        full = (
            f"{HERMES_MCP_PREFIX}{_sanitize_mcp_component(server_name)}"
            f"__{_sanitize_mcp_component(tool_name)}"
        )
        if len(full) <= 64:
            return full
        suffix = "_" + hashlib.sha256(full.encode("utf-8")).hexdigest()[:8]
        return full[: 64 - len(suffix)] + suffix


def _allowed_bridged_servers(
    settings: Any,
    agent: Any,
    *,
    registry: Any = None,
    allowed_tool_names: set[str] | None = None,
) -> tuple[str, ...]:
    servers = _resolved_bridged_servers(settings)
    if not servers or agent is None:
        return servers
    enabled_ts = getattr(agent, "enabled_toolsets", None)
    disabled_ts = getattr(agent, "disabled_toolsets", None)
    if enabled_ts is None and not disabled_ts:
        return servers

    try:
        from tools.toolsets import is_parked_mcp_tool_selected
    except Exception:
        is_parked_mcp_tool_selected = None

    if callable(is_parked_mcp_tool_selected):
        return tuple(
            server
            for server in servers
            if is_parked_mcp_tool_selected(
                f"{HERMES_MCP_PREFIX}{server}____probe__",
                server,
                enabled_ts,
                disabled_ts,
            )
        )

    if allowed_tool_names is None:
        return servers

    allowed: list[str] = []
    for server in servers:
        if registry is not None:
            server_map = bridged_mcp_names(registry, (server,)).get(server, {})
            if any(reg_name in allowed_tool_names for reg_name in server_map.values()):
                allowed.append(server)
                continue
        prefixes = (
            f"{HERMES_MCP_PREFIX}{server}__",
            f"{HERMES_MCP_PREFIX}{_sanitize_mcp_component(server)}__",
        )
        if any(tool_name.startswith(prefixes) for tool_name in allowed_tool_names):
            allowed.append(server)
    return tuple(allowed)


def _matches_mcp_ask_tools(
    server: str,
    bare_tool: str,
    registry_name: str,
    ask_tools: Iterable[str],
    *,
    known_servers: Iterable[str] = (),
) -> bool:
    ask_set = {str(t).strip() for t in ask_tools if isinstance(t, str) and t.strip()}
    if not ask_set:
        return False

    sanitized_server = _sanitize_mcp_component(server)
    sanitized_bare = _sanitize_mcp_component(bare_tool)
    exact_candidates = {
        bare_tool,
        registry_name,
        f"{server}.{bare_tool}",
        f"{server}__{bare_tool}",
        f"{sanitized_server}.{bare_tool}",
        f"{sanitized_server}__{bare_tool}",
        f"{HERMES_MCP_PREFIX}{server}__{bare_tool}",
        f"{HERMES_MCP_PREFIX}{sanitized_server}__{bare_tool}",
    }
    if exact_candidates & ask_set:
        return True

    own_prefixes = tuple(
        dict.fromkeys((
            f"{HERMES_MCP_PREFIX}{server}__",
            f"{HERMES_MCP_PREFIX}{sanitized_server}__",
            f"{server}.",
            f"{server}__",
            f"{sanitized_server}.",
            f"{sanitized_server}__",
        ))
    )
    own_server_ids = {server, sanitized_server}
    other_prefixes_list: list[str] = []
    for raw_other in known_servers or ():
        other = str(raw_other or "").strip()
        if not other or other == "*":
            continue
        san_other = _sanitize_mcp_component(other)
        if other in own_server_ids or san_other in own_server_ids:
            continue
        other_prefixes_list.extend((
            f"{other}.",
            f"{other}__",
            f"{san_other}.",
            f"{san_other}__",
        ))
    other_prefixes = tuple(dict.fromkeys(other_prefixes_list))

    for entry in ask_set:
        candidate_tool: str | None = None
        for prefix in own_prefixes:
            if entry.startswith(prefix):
                candidate_tool = entry[len(prefix):]
                break
        if candidate_tool is None:
            if entry.startswith(HERMES_MCP_PREFIX):
                continue
            if other_prefixes and entry.startswith(other_prefixes):
                continue
            candidate_tool = entry
        if not candidate_tool:
            continue
        if (
            candidate_tool == bare_tool
            or _sanitize_mcp_component(candidate_tool) == sanitized_bare
            or _mcp_prefixed_name(server, candidate_tool) == registry_name
        ):
            return True

    return False


def _function_to_spec(
    function: Mapping[str, Any],
    *,
    dispatch: str,
    registry_name: str | None = None,
) -> dict[str, Any]:
    description = str(function.get("description") or function.get("name") or "")[:6000]
    parameters = copy.deepcopy(
        function.get("parameters")
        or function.get("inputSchema")
        or {"type": "object", "properties": {}}
    )
    spec: dict[str, Any] = {
        "description": description,
        "inputSchema": parameters,
        "_dispatch": dispatch,
    }
    if registry_name:
        spec["registry_name"] = registry_name
    return spec


def _apply_dynamic_rewriter(
    definition: Mapping[str, Any],
    available: set[str],
) -> dict[str, Any] | None:
    """Apply Hermes's per-process dynamic schema rewriter when registered."""
    fn = definition.get("function") or {}
    name = fn.get("name")
    if not name:
        return None
    rewriters = None
    try:
        from tools.schemas import _DYNAMIC_SCHEMA_REWRITERS
        rewriters = _DYNAMIC_SCHEMA_REWRITERS
    except Exception:
        try:
            import model_tools
            rewriters = getattr(model_tools, "_DYNAMIC_SCHEMA_REWRITERS", None)
        except Exception:
            rewriters = None

    if not isinstance(rewriters, Mapping) or name not in rewriters:
        return dict(fn)

    try:
        rewritten = rewriters[name](copy.deepcopy(dict(definition)), set(available))
    except Exception as exc:
        logger.warning(
            "antigravity-acp: dynamic schema rewriter failed for %s (%s); keeping static schema",
            name,
            type(exc).__name__,
        )
        return dict(fn)
    if not rewritten:
        return None
    return dict((rewritten or {}).get("function") or {})


def bridged_mcp_names(registry: Any, servers: Iterable[str]) -> dict[str, dict[str, str]]:
    """Return ``{server: {bare_tool_name: registry_name}}`` for configured MCP servers.

    Strictly scoped to ``mcp-<server>`` toolsets and ``mcp__*`` registered names so
    no unconfigured MCP server or core tool can ever be reached through the bridge.
    """
    names: dict[str, dict[str, str]] = {}
    for server in servers:
        server_tools = names.setdefault(server, {})
        own_prefix = f"{HERMES_MCP_PREFIX}{server}__"
        for reg_name in registry.get_tool_names_for_toolset(f"mcp-{server}"):
            if reg_name.startswith(HERMES_MCP_PREFIX) and reg_name not in NEVER_BRIDGED:
                rest = reg_name[len(HERMES_MCP_PREFIX):]
                bare = (
                    reg_name[len(own_prefix):]
                    if reg_name.startswith(own_prefix)
                    else rest.partition("__")[2] or rest
                )
                if bare:
                    server_tools[bare] = reg_name
    return names


def _live_mcp_definitions(
    registry: Any,
    names: Mapping[str, Mapping[str, str]],
) -> dict[str, dict[str, dict[str, Any]]]:
    """Return ``{server: {bare_name: function_def}}`` for currently live MCP tools."""
    wanted = {reg_name for tools in names.values() for reg_name in tools.values()}
    if not wanted:
        return {server: {} for server in names}
    live = {
        d["function"]["name"]: d["function"]
        for d in registry.get_definitions(wanted, quiet=True)
        if isinstance(d, dict) and isinstance(d.get("function"), dict) and d["function"].get("name")
    }
    return {
        server: {
            bare: live[reg_name]
            for bare, reg_name in sorted(tools.items())
            if reg_name in live
        }
        for server, tools in names.items()
    }


def _bare_mcp_tool(server: str, tool: Any) -> str:
    cleaned = str(tool or "").strip()
    sanitized = _sanitize_mcp_component(server)
    for prefix in (
        f"{HERMES_MCP_PREFIX}{server}__",
        f"{HERMES_MCP_PREFIX}{sanitized}__",
        f"{server}__",
        f"{sanitized}__",
    ):
        if cleaned.startswith(prefix):
            return cleaned[len(prefix):]
    return cleaned


def _resolve_mcp_tool_name(
    server: str,
    raw_tool: Any,
    available: Mapping[str, Any],
) -> str:
    """Resolve *raw_tool* against *available*, preferring an exact match before stripping prefixes."""
    cleaned = str(raw_tool or "").strip()
    if not cleaned:
        return ""
    if cleaned in available:
        return cleaned
    sanitized = _sanitize_mcp_component(server)
    for prefix in (
        f"{HERMES_MCP_PREFIX}{server}__",
        f"{HERMES_MCP_PREFIX}{sanitized}__",
        f"{server}__",
        f"{sanitized}__",
    ):
        if cleaned.startswith(prefix):
            candidate = cleaned[len(prefix):]
            if candidate in available:
                return candidate
    return _bare_mcp_tool(server, cleaned)


def _lookup_parked_mcp_tool(tool_name: str) -> str | None:
    """Return the owning MCP server name for a parked tool in scope, or None."""
    lookup_fn = None
    with suppress(Exception):
        import tools.mcp as tools_mcp

        candidate = getattr(tools_mcp, "lookup_parked_mcp_tool", None)
        if callable(candidate):
            lookup_fn = candidate
    if lookup_fn is None:
        with suppress(Exception):
            from tools.mcp.manager import lookup_parked_mcp_tool

            if callable(lookup_parked_mcp_tool):
                lookup_fn = lookup_parked_mcp_tool
    if lookup_fn is None:
        return None
    with suppress(Exception):
        owner = lookup_fn(tool_name)
        return str(owner) if isinstance(owner, str) and owner else None
    return None


def _mcp_bridge_specs(
    servers: tuple[str, ...],
    counts: Mapping[str, int] | None = None,
    *,
    allow_dynamic_servers: bool = False,
) -> dict[str, dict[str, Any]]:
    """Build the 2 compact lazy-bridge tools (``mcp_list`` and ``mcp_call``)."""
    counts = counts or {}

    def _label(server: str) -> str:
        if server not in counts:
            return server
        return (
            f"{server} ({counts[server]} tools)"
            if counts[server]
            else f"{server} (not connected now)"
        )

    if servers:
        listing = ", ".join(_label(s) for s in servers)
        list_desc = (
            f"List tools on bridged Hermes MCP servers: {listing}. No arguments lists "
            "all available tools; server/query filter by server and text in the name "
            "or description; tool returns that tool's full inputSchema. Inspect the "
            "schema here, then invoke it with mcp_call."
        )
        call_desc = (
            f"Call a tool on a bridged Hermes MCP server ({listing}). Call mcp_list "
            "first to verify tool names and parameters."
        )
    else:
        list_desc = (
            "List tools on bridged Hermes MCP servers configured in the active Hermes "
            "profile (none enabled at session start; servers added or enabled mid-session "
            "appear automatically). No arguments lists all available tools; server/query "
            "filter by server and text in the name or description; tool returns that "
            "tool's full inputSchema. Inspect the schema here, then invoke it with mcp_call."
        )
        call_desc = (
            "Call a tool on a bridged Hermes MCP server. Call mcp_list first to verify "
            "available servers, tool names, and parameters."
        )
    server_schema: dict[str, Any] = (
        {"type": "string"}
        if allow_dynamic_servers
        else {"type": "string", "enum": list(servers)}
    )
    return {
        "mcp_list": {
            "description": list_desc,
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "server": dict(server_schema),
                    "tool": {"type": "string"},
                    "query": {"type": "string"},
                },
            },
            "_dispatch": "mcp_list",
        },
        "mcp_call": {
            "description": call_desc,
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["server", "tool"],
                "properties": {
                    "server": dict(server_schema),
                    "tool": {"type": "string", "minLength": 1, "maxLength": 160},
                    "arguments": {"type": "object"},
                },
            },
            "_dispatch": "mcp_call",
        },
    }


def _agent_has_empty_enabled_toolsets(agent: Any) -> bool:
    """Return True when *agent* explicitly restricts ``enabled_toolsets`` to an empty collection."""
    if agent is None:
        return False
    enabled_ts = getattr(agent, "enabled_toolsets", None)
    if enabled_ts is None:
        return False
    if isinstance(enabled_ts, (str, bytes)):
        return not enabled_ts.strip()
    try:
        return len(enabled_ts) == 0
    except TypeError:
        return not any(True for _ in enabled_ts)


def _memory_provider_tools_allowed(agent: Any, *, memory_tool_present: bool) -> bool:
    try:
        from agent.memory_manager_tools import memory_provider_tools_enabled
        enabled = getattr(agent, "enabled_toolsets", None)
        disabled = getattr(agent, "disabled_toolsets", None)
        return memory_provider_tools_enabled(
            enabled,
            disabled,
            memory_tool_present=memory_tool_present,
        )
    except Exception:
        return True


def _add_memory_provider_tools(
    catalog: dict[str, dict[str, Any]],
    agent: Any,
    *,
    memory_tool_present: bool,
) -> None:
    memory_manager = getattr(agent, "_memory_manager", None) if agent is not None else None
    if memory_manager is None:
        return
    get_schemas = getattr(memory_manager, "get_all_tool_schemas", None)
    if not callable(get_schemas):
        return
    if not _memory_provider_tools_allowed(agent, memory_tool_present=memory_tool_present):
        return

    try:
        schemas = get_schemas() or []
    except Exception as exc:
        logger.warning("antigravity-acp: memory provider get_all_tool_schemas failed: %s", exc)
        return

    for raw_schema in schemas:
        if not isinstance(raw_schema, Mapping):
            continue
        fn = (
            raw_schema.get("function")
            if raw_schema.get("type") == "function" and isinstance(raw_schema.get("function"), Mapping)
            else raw_schema
        )
        name = str(fn.get("name") or "").strip()
        if not name or name in NEVER_BRIDGED or name in catalog:
            continue
        catalog[name] = _function_to_spec(fn, dispatch="memory_provider")


def build_catalog(settings: Any = None, agent: Any = None) -> dict[str, dict[str, Any]]:
    """Build the full internal tool catalog for this Hermes session."""
    requested = _resolved_tool_names(settings)
    requested_set = set(requested)

    catalog: dict[str, dict[str, Any]] = {}
    registry = None
    model_tools_mod = None
    try:
        model_tools_mod = importlib.import_module("model_tools")  # triggers built-in + plugin tool discovery
        from tools.registry import registry as _registry
        registry = _registry
    except Exception as exc:
        logger.warning("antigravity-acp: could not load Hermes tool registry (%s)", type(exc).__name__)

    allowed_by_toolsets: set[str] | None = None
    if agent is not None:
        enabled_ts = getattr(agent, "enabled_toolsets", None)
        disabled_ts = getattr(agent, "disabled_toolsets", None)
        if enabled_ts is not None or disabled_ts:
            select_fn = getattr(model_tools_mod, "_select_tool_names", None) if model_tools_mod is not None else None
            if callable(select_fn):
                try:
                    selected = select_fn(enabled_ts, disabled_ts, quiet_mode=True)
                    if selected is not None:
                        allowed_by_toolsets = set(selected)
                        if requested_set:
                            requested_set &= allowed_by_toolsets
                except Exception as exc:
                    logger.warning(
                        "antigravity-acp: model_tools._select_tool_names failed (%s)",
                        type(exc).__name__,
                    )

    bridged_servers = _allowed_bridged_servers(
        settings,
        agent,
        registry=registry,
        allowed_tool_names=allowed_by_toolsets,
    )

    if registry is not None and requested_set:
        try:
            definitions = registry.get_definitions(requested_set, quiet=True)
        except Exception as exc:
            logger.warning("antigravity-acp: registry.get_definitions failed (%s)", type(exc).__name__)
            definitions = []

        available = {
            (d.get("function") or {}).get("name")
            for d in definitions
            if isinstance(d, Mapping)
        }
        available.discard(None)

        for definition in definitions:
            if not isinstance(definition, Mapping):
                continue
            raw_fn = definition.get("function") or {}
            name = str(raw_fn.get("name") or "").strip()
            if not name or name in NEVER_BRIDGED or name not in requested_set:
                continue

            if name == "memory":
                catalog["memory"] = _function_to_spec(raw_fn, dispatch="memory_builtin")
                continue
            if name == "session_search":
                catalog["session_search"] = _function_to_spec(raw_fn, dispatch="session_search")
                continue

            fn = _apply_dynamic_rewriter(definition, available)
            if fn is None:
                continue
            catalog[name] = _function_to_spec(fn, dispatch="registry", registry_name=name)

    # Ensure built-in memory is included when requested and enabled even if
    # registry discovery was skipped or mocked in tests.
    if "memory" in requested_set and "memory" not in catalog:
        try:
            from tools.memory_tool import MEMORY_SCHEMA, check_memory_requirements
            if agent is not None:
                if getattr(agent, "_memory_store", None) is not None:
                    catalog["memory"] = _function_to_spec(MEMORY_SCHEMA, dispatch="memory_builtin")
            elif check_memory_requirements():
                catalog["memory"] = _function_to_spec(MEMORY_SCHEMA, dispatch="memory_builtin")
        except Exception as exc:
            logger.debug("antigravity-acp: built-in memory unavailable (%s)", type(exc).__name__)

    if "session_search" in requested_set and "session_search" not in catalog:
        try:
            from tools.session_search_tool import (
                SESSION_SEARCH_SCHEMA,
                check_session_search_requirements,
            )
            if check_session_search_requirements():
                catalog["session_search"] = _function_to_spec(
                    SESSION_SEARCH_SCHEMA,
                    dispatch="session_search",
                )
        except Exception as exc:
            logger.debug("antigravity-acp: session_search unavailable (%s)", type(exc).__name__)

    # External memory provider tools (e.g. Honcho, Mem0, Hindsight).
    _add_memory_provider_tools(catalog, agent, memory_tool_present=("memory" in catalog))

    # Lazy 2-tool MCP bridge to stay well under agy's 127-tool cap.
    # When auto-bridging is active, emit mcp_list/mcp_call even at 0 initial servers
    # (unless agent explicitly passed an empty enabled_toolsets) so servers enabled
    # mid-session via manage_connections or `hermes mcp add` work immediately.
    auto_bridge = _is_auto_bridging_mcp(settings)
    if bridged_servers or (auto_bridge and not _agent_has_empty_enabled_toolsets(agent)):
        counts: dict[str, int] | None = None
        if registry is not None and bridged_servers:
            try:
                live = _live_mcp_definitions(registry, bridged_mcp_names(registry, bridged_servers))
                counts = {server: len(tools) for server, tools in live.items()}
            except Exception as exc:
                logger.warning("antigravity-acp: could not count bridged MCP tools (%s)", type(exc).__name__)
        catalog.update(
            _mcp_bridge_specs(
                bridged_servers,
                counts,
                allow_dynamic_servers=auto_bridge,
            )
        )

    return catalog


def public_catalog(catalog: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Strip internal dispatch keys and return the MCP ``tools/list`` payload."""
    out: list[dict[str, Any]] = []
    for name, spec in (catalog or {}).items():
        if not isinstance(spec, Mapping):
            continue
        entry = {
            "name": str(name),
            **{
                k: v
                for k, v in spec.items()
                if k != "registry_name" and not str(k).startswith("_")
            },
        }
        out.append(entry)
    return out


def _redact_text(text: str) -> str:
    """Apply Hermes secret redaction when available."""
    if not text:
        return text
    try:
        from agent.redact import redact_sensitive_text
        return redact_sensitive_text(text)
    except Exception:
        return text


def _format_mcp_output(raw: Any, *, force_error: bool = False) -> dict[str, Any]:
    """Convert a Hermes tool output into redacted MCP ``{content, isError}`` blocks."""
    if isinstance(raw, str):
        # Some tools return JSON-encoded multimodal envelopes or plain JSON strings.
        stripped = raw.strip()
        if stripped.startswith("{") and '"_multimodal"' in stripped:
            try:
                parsed_mm = json.loads(stripped)
                if isinstance(parsed_mm, dict) and parsed_mm.get("_multimodal"):
                    raw = parsed_mm
            except ValueError:
                pass

    if isinstance(raw, Mapping) and raw.get("_multimodal"):
        blocks: list[dict[str, Any]] = []
        for part in raw.get("content") or []:
            if not isinstance(part, Mapping):
                continue
            part_type = part.get("type")
            if part_type == "text":
                blocks.append({"type": "text", "text": _redact_text(str(part.get("text", "")))})
            elif part_type == "image_url":
                url = str((part.get("image_url") or {}).get("url") or "")
                match = _DATA_IMAGE_RE.fullmatch(url)
                if match:
                    blocks.append({
                        "type": "image",
                        "mimeType": match.group(1),
                        "data": match.group(2),
                    })
                elif url:
                    blocks.append({"type": "text", "text": _redact_text(url)})
            elif part_type == "image" and part.get("data") and part.get("mimeType"):
                blocks.append({
                    "type": "image",
                    "mimeType": str(part["mimeType"]),
                    "data": str(part["data"]),
                })
        if not blocks:
            summary = _redact_text(str(raw.get("text_summary") or ""))
            blocks = [{"type": "text", "text": summary}]
        return {"content": blocks, "isError": bool(force_error or raw.get("error"))}

    # Detect standalone data-URL image string.
    if isinstance(raw, str):
        img_match = _DATA_IMAGE_RE.fullmatch(raw.strip())
        if img_match:
            return {
                "content": [{
                    "type": "image",
                    "mimeType": img_match.group(1),
                    "data": img_match.group(2),
                }],
                "isError": bool(force_error),
            }
        is_error = force_error
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            if parsed.get("error") or parsed.get("success") is False:
                is_error = True
        return {
            "content": [{"type": "text", "text": _redact_text(raw)}],
            "isError": is_error,
        }

    if isinstance(raw, Mapping):
        if isinstance(raw.get("_mcp_content"), list):
            sanitized_blocks = []
            for block in raw["_mcp_content"]:
                if isinstance(block, Mapping) and block.get("type") == "text":
                    sanitized_blocks.append({
                        "type": "text",
                        "text": _redact_text(str(block.get("text", ""))),
                    })
                elif isinstance(block, Mapping):
                    sanitized_blocks.append(dict(block))
            return {
                "content": sanitized_blocks,
                "isError": bool(force_error or raw.get("isError")),
            }
        is_error = bool(force_error or raw.get("error") or raw.get("success") is False)
        serialized = _redact_text(json.dumps(dict(raw), ensure_ascii=False))
        return {"content": [{"type": "text", "text": serialized}], "isError": is_error}

    serialized = _redact_text(json.dumps({"result": raw}, ensure_ascii=False))
    return {"content": [{"type": "text", "text": serialized}], "isError": bool(force_error)}


def _agent_task_id(agent: Any, session_meta: Mapping[str, Any] | None = None) -> str | None:
    meta = session_meta or {}
    raw = (
        meta.get("task_id")
        or getattr(agent, "_current_task_id", None)
        or getattr(agent, "task_id", None)
    )
    return str(raw) if raw else None


def _session_call_kwargs(
    agent: Any,
    session_meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    meta = session_meta or {}
    task_id = _agent_task_id(agent, meta)
    session_id = meta.get("session_id") or getattr(agent, "session_id", None)
    tool_call_id = meta.get("tool_call_id")
    turn_id = (
        meta.get("turn_id")
        or getattr(agent, "_current_turn_id", None)
        or getattr(agent, "turn_id", None)
    )
    api_request_id = (
        meta.get("api_request_id")
        or getattr(agent, "_current_api_request_id", None)
        or getattr(agent, "api_request_id", None)
    )
    conversation_id = meta.get("conversation_id")
    if not conversation_id and agent is not None:
        direct_conv = getattr(agent, "conversation_id", None)
        if isinstance(direct_conv, str) and direct_conv:
            conversation_id = direct_conv
        else:
            try:
                from agent.prompt_cache_scope import conversation_id as _resolve_conversation_id

                conversation_id = _resolve_conversation_id(agent)
            except Exception:
                conversation_id = getattr(agent, "_inherited_conversation_id", None)

    kwargs: dict[str, Any] = {}
    if task_id:
        kwargs["task_id"] = str(task_id)
    if session_id:
        kwargs["session_id"] = str(session_id)
    if tool_call_id:
        kwargs["tool_call_id"] = str(tool_call_id)
    if turn_id:
        kwargs["turn_id"] = str(turn_id)
    if api_request_id:
        kwargs["api_request_id"] = str(api_request_id)
    if conversation_id:
        kwargs["conversation_id"] = str(conversation_id)
    return kwargs


def _emit_post_tool_call_safe(
    *,
    function_name: str,
    function_args: dict[str, Any],
    result: Any,
    hook_ids: Mapping[str, str],
    duration_ms: int = 0,
    status: str | None = None,
    error_type: str | None = None,
    error_message: str | None = None,
) -> None:
    try:
        from tools.calls import _emit_post_tool_call_hook

        _emit_post_tool_call_hook(
            function_name=function_name,
            function_args=function_args,
            result=result,
            task_id=hook_ids.get("task_id", ""),
            session_id=hook_ids.get("session_id", ""),
            tool_call_id=hook_ids.get("tool_call_id", ""),
            turn_id=hook_ids.get("turn_id", ""),
            api_request_id=hook_ids.get("api_request_id", ""),
            conversation_id=hook_ids.get("conversation_id", ""),
            duration_ms=duration_ms,
            status=status,
            error_type=error_type,
            error_message=error_message,
        )
    except Exception as exc:
        logger.debug("antigravity-acp: post_tool_call hook failed for %s: %s", function_name, exc)


def _dispatch_via_inline_executor(
    name: str,
    arguments: dict[str, Any],
    agent: Any,
    session_meta: Mapping[str, Any] | None,
) -> tuple[bool, Any]:
    """Run an agent-bound inline tool via Hermes's ``agent._invoke_tool`` / ``invoke_tool``."""
    try:
        from agent.inline_tool_executors import resolve_invoke_tool_executor, tool_hook_ids
    except Exception:
        return False, None

    if resolve_invoke_tool_executor(agent, name) is None:
        return False, None

    meta = session_meta or {}
    effective_task_id = _agent_task_id(agent, meta) or "default"
    raw_tc_id = meta.get("tool_call_id")
    tool_call_id = str(raw_tc_id) if raw_tc_id else None
    call_args = dict(arguments)
    started = time.monotonic()

    invoke_bound = getattr(agent, "_invoke_tool", None)
    try:
        if callable(invoke_bound):
            result = invoke_bound(name, call_args, effective_task_id, tool_call_id=tool_call_id)
        else:
            from agent.agent_runtime_helpers import invoke_tool

            result = invoke_tool(agent, name, call_args, effective_task_id, tool_call_id=tool_call_id)
    except Exception as exc:
        duration_ms = int((time.monotonic() - started) * 1000)
        hook_ids = dict(tool_hook_ids(agent, effective_task_id, tool_call_id))
        if not hook_ids.get("session_id") and meta.get("session_id"):
            hook_ids["session_id"] = str(meta["session_id"])
        if not hook_ids.get("turn_id") and meta.get("turn_id"):
            hook_ids["turn_id"] = str(meta["turn_id"])
        if not hook_ids.get("api_request_id") and meta.get("api_request_id"):
            hook_ids["api_request_id"] = str(meta["api_request_id"])
        if not hook_ids.get("conversation_id") and meta.get("conversation_id"):
            hook_ids["conversation_id"] = str(meta["conversation_id"])
        _emit_post_tool_call_safe(
            function_name=name,
            function_args=call_args,
            result=json.dumps({"error": str(exc)}, ensure_ascii=False),
            hook_ids=hook_ids,
            duration_ms=duration_ms,
            status="error",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )
        raise

    return True, result


def _dispatch_memory_agentless(arguments: dict[str, Any]) -> Any:
    from tools.memory_tool import load_on_disk_store, memory_tool

    return memory_tool(
        action=arguments.get("action"),
        target=arguments.get("target"),
        content=arguments.get("content"),
        old_text=arguments.get("old_text"),
        new_text=arguments.get("new_text"),
        operations=arguments.get("operations"),
        store=load_on_disk_store(),
    )


def _dispatch_mcp_list(arguments: dict[str, Any], settings: Any, agent: Any = None) -> dict[str, Any]:
    importlib.import_module("model_tools")
    from tools.registry import registry

    configured = _allowed_bridged_servers(settings, agent, registry=registry)
    if not configured:
        return {"error": "No bridged MCP servers are configured"}

    server = str(arguments.get("server") or "").strip()
    if server and server not in configured:
        return {
            "error": (
                f"{server!r} is not a bridged MCP server; configured servers: "
                f"{', '.join(configured)}"
            )
        }

    target_servers = (server,) if server else configured
    live = _live_mcp_definitions(registry, bridged_mcp_names(registry, target_servers))

    tool = str(arguments.get("tool") or "").strip()
    if tool:
        matches: list[dict[str, Any]] = []
        for srv_name, tools in live.items():
            bare = _resolve_mcp_tool_name(srv_name, tool, tools)
            if bare in tools:
                fn = tools[bare]
                matches.append({
                    "server": srv_name,
                    "tool": bare,
                    "description": str(fn.get("description") or ""),
                    "inputSchema": fn.get("parameters") or {"type": "object", "properties": {}},
                })
        if not matches:
            scope_note = f" on {server!r}" if server else ""
            return {
                "error": (
                    f"No bridged tool {tool!r}{scope_note}; call mcp_list without "
                    "'tool' to inspect available names"
                )
            }
        return {"tools": matches}

    query = str(arguments.get("query") or "").strip().casefold()
    listed: list[dict[str, str]] = []
    for srv_name, tools in live.items():
        for bare, fn in tools.items():
            description = str(fn.get("description") or "").strip()
            if query and query not in bare.casefold() and query not in description.casefold():
                continue
            first_line = description.split("\n", 1)[0].strip()
            listed.append({
                "server": srv_name,
                "tool": bare,
                "description": first_line[:MCP_LIST_SUMMARY],
            })

    result: dict[str, Any] = {
        "servers": {srv_name: len(tools) for srv_name, tools in live.items()},
        "tools": listed,
    }
    idle = [srv_name for srv_name, tools in live.items() if not tools]
    if idle:
        result["note"] = (
            "No live tools right now (server not connected or not signed in to Hermes): "
            + ", ".join(idle)
        )
    return result


def _dispatch_mcp_call(
    arguments: dict[str, Any],
    settings: Any,
    agent: Any,
    session_meta: Mapping[str, Any] | None,
) -> Any:
    importlib.import_module("model_tools")
    from model_tools import handle_function_call
    from tools.registry import registry

    configured = _allowed_bridged_servers(settings, agent, registry=registry)
    server = str(arguments.get("server") or "").strip()
    if not server or server not in configured:
        return {"error": f"{server!r} is not a configured bridged MCP server"}

    raw_tool = str(arguments.get("tool") or "").strip()
    if not raw_tool:
        return {"error": "Missing required 'tool' argument for mcp_call"}

    allowed_tools = bridged_mcp_names(registry, (server,)).get(server, {})
    bare_tool = _resolve_mcp_tool_name(server, raw_tool, allowed_tools)
    if not bare_tool:
        return {"error": "Missing required 'tool' argument for mcp_call"}

    registry_name = allowed_tools.get(bare_tool)
    if registry_name is None:
        parked_candidates: list[str] = [raw_tool]
        stripped_candidate = _bare_mcp_tool(server, raw_tool)
        if stripped_candidate and stripped_candidate not in parked_candidates:
            parked_candidates.append(stripped_candidate)
        for candidate in parked_candidates:
            if not candidate or candidate in NEVER_BRIDGED:
                continue
            candidate_reg = _mcp_prefixed_name(server, candidate)
            if not candidate_reg or candidate_reg in NEVER_BRIDGED:
                continue
            if _lookup_parked_mcp_tool(candidate_reg) == server:
                bare_tool = candidate
                registry_name = candidate_reg
                break

    if registry_name is None:
        if not allowed_tools:
            return {
                "error": (
                    f"Unknown tool {bare_tool!r} on bridged server {server!r}: "
                    f"{server} has no live tools right now"
                )
            }
        return {
            "error": (
                f"Unknown tool {bare_tool!r} on bridged server {server!r}; "
                "check mcp_list for valid tool names"
            )
        }

    inner_args = arguments.get("arguments")
    if inner_args is None:
        inner_args = {}
    elif not isinstance(inner_args, Mapping):
        return {"error": "'arguments' must be a JSON object"}

    ask_tools = _resolved_ask_tools(settings)
    known_servers = (
        set(configured)
        | set(_resolved_bridged_servers(settings))
        | _extra_mcp_server_names(settings)
    )
    if _matches_mcp_ask_tools(
        server,
        bare_tool,
        registry_name,
        ask_tools,
        known_servers=known_servers,
    ):
        denied = _enforce_ask_tool_approval(
            server,
            bare_tool,
            agent=agent,
            session_meta=session_meta,
            allow_preapproved_token=False,
        )
        if denied is not None:
            return denied

    return handle_function_call(
        registry_name,
        dict(inner_args),
        **_session_call_kwargs(agent, session_meta),
    )


def _collect_string_values(value: Any, out: list[str]) -> None:
    if isinstance(value, str):
        if value.strip():
            out.append(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            _collect_string_values(item, out)
    elif isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for item in value:
            _collect_string_values(item, out)


def _clarify_solicits_secret(args: Mapping[str, Any]) -> bool:
    texts: list[str] = []
    _collect_string_values(args, texts)
    return any(SECRET_FIELD_RE.search(text) for text in texts)


def dispatch_tool(
    name: str,
    arguments: Mapping[str, Any] | None,
    catalog: Mapping[str, Mapping[str, Any]],
    settings: Any = None,
    agent: Any = None,
    session_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one bridged Hermes tool and return an MCP ``{content, isError}`` dict."""
    if not isinstance(name, str) or not name.strip():
        return _format_mcp_output({"error": "Missing tool name"}, force_error=True)

    if name in NEVER_BRIDGED:
        return _format_mcp_output(
            {"error": f"Tool '{name}' is not available through the ACP bridge"},
            force_error=True,
        )

    spec = (catalog or {}).get(name)
    if not isinstance(spec, Mapping):
        return _format_mcp_output(
            {"error": f"Tool '{name}' is not in the active ACP tool catalog"},
            force_error=True,
        )

    if arguments is None:
        args: dict[str, Any] = {}
    elif isinstance(arguments, Mapping):
        args = dict(arguments)
    else:
        return _format_mcp_output(
            {"error": "Tool arguments must be a JSON object"},
            force_error=True,
        )

    dispatch_kind = str(spec.get("_dispatch") or "registry")
    registry_name = str(spec.get("registry_name") or name)
    if registry_name in NEVER_BRIDGED:
        return _format_mcp_output(
            {"error": f"Tool '{registry_name}' is not allowed through the bridge"},
            force_error=True,
        )

    if (name == "clarify" or registry_name == "clarify") and _clarify_solicits_secret(args):
        return _format_mcp_output(
            {
                "error": (
                    "Refused: clarify cannot be used to solicit passwords, PINs, OTPs, "
                    "cookies, API keys, or recovery phrases."
                )
            },
            force_error=True,
        )

    ask_tools = _resolved_ask_tools(settings)
    if (
        name in ask_tools
        or registry_name in ask_tools
        or f"{BRIDGE_SERVER_NAME}.{name}" in ask_tools
    ):
        denied = _enforce_ask_tool_approval(
            BRIDGE_SERVER_NAME,
            name,
            agent=agent,
            session_meta=session_meta,
            allow_preapproved_token=True,
        )
        if denied is not None:
            return denied

    try:
        if agent is not None and dispatch_kind not in ("mcp_list", "mcp_call"):
            inline_name = registry_name if dispatch_kind == "registry" else name
            handled, raw = _dispatch_via_inline_executor(inline_name, args, agent, session_meta)
            if not handled:
                if dispatch_kind == "memory_provider":
                    raw = json.dumps(
                        {"success": False, "error": f"Memory provider is not active for tool '{name}'"},
                        ensure_ascii=False,
                    )
                elif dispatch_kind == "memory_builtin":
                    raw = _dispatch_memory_agentless(args)
                else:
                    from model_tools import handle_function_call

                    raw = handle_function_call(
                        inline_name,
                        args,
                        **_session_call_kwargs(agent, session_meta),
                    )
        elif dispatch_kind == "memory_builtin":
            raw = _dispatch_memory_agentless(args)
        elif dispatch_kind == "memory_provider":
            raw = json.dumps(
                {"success": False, "error": f"Memory provider is not active for tool '{name}'"},
                ensure_ascii=False,
            )
        elif dispatch_kind == "session_search":
            from model_tools import handle_function_call

            raw = handle_function_call(
                "session_search",
                args,
                **_session_call_kwargs(agent, session_meta),
            )
        elif dispatch_kind == "mcp_list":
            raw = _dispatch_mcp_list(args, settings, agent=agent)
        elif dispatch_kind == "mcp_call":
            raw = _dispatch_mcp_call(args, settings, agent, session_meta)
            if isinstance(raw, Mapping) and isinstance(raw.get("content"), list) and "isError" in raw:
                return {"content": list(raw["content"]), "isError": bool(raw["isError"])}
        else:
            from model_tools import handle_function_call

            raw = handle_function_call(
                registry_name,
                args,
                **_session_call_kwargs(agent, session_meta),
            )
    except Exception as exc:
        logger.warning("antigravity-acp: tool '%s' failed: %s", name, exc, exc_info=True)
        return _format_mcp_output(
            {"error": f"Tool '{name}' failed: {exc}"},
            force_error=True,
        )

    output = _format_mcp_output(raw)
    if not output.get("isError") and dispatch_kind not in ("mcp_list", "mcp_call"):
        producer = registry_name if registry_name in AUTO_APPEND_MEDIA_TOOL_NAMES else name
        with suppress(Exception):
            record_turn_media(producer, raw, session_meta)
    return output


def _credential_violation_in_kv(items: Sequence[Mapping[str, str]], *, kind: str) -> str | None:
    for item in items:
        key = str(item.get("name") or "").strip()
        val = str(item.get("value") or "")
        if kind == "headers":
            if key.lower() in _CREDENTIAL_HEADER_NAMES or SECRET_FIELD_RE.search(key):
                return f"credential-bearing HTTP header {key!r}"
            if val and _CREDENTIAL_VALUE_RE.search(val):
                return f"credential-bearing value in HTTP header {key!r}"
        elif kind == "env":
            upper = key.upper()
            if (
                upper in _SECRET_ENV_EXACT
                or upper.startswith(_SECRET_ENV_PREFIXES)
                or any(sub in upper for sub in _SECRET_ENV_SUBSTRINGS)
                or SECRET_FIELD_RE.search(key)
            ):
                return f"secret/provider environment variable {key!r}"
            if val and _CREDENTIAL_VALUE_RE.search(val):
                return f"credential-bearing value in environment variable {key!r}"
    return None


def _url_has_userinfo(url: str) -> bool:
    parsed = urllib_parse.urlsplit(str(url or ""))
    return parsed.username is not None or parsed.password is not None or "@" in (parsed.netloc or "")


def find_extra_mcp_credential_violation(entry: Mapping[str, Any]) -> str | None:
    """Return a human-readable violation reason if an ACP ``mcpServers`` entry carries credentials."""
    raw_url = entry.get("url")
    if isinstance(raw_url, str) and raw_url.strip() and _url_has_userinfo(raw_url):
        return "URL contains embedded userinfo credentials"
    headers = _convert_env_or_headers(entry.get("headers"))
    header_violation = _credential_violation_in_kv(headers, kind="headers")
    if header_violation:
        return header_violation
    env_items = _convert_env_or_headers(entry.get("env"))
    env_violation = _credential_violation_in_kv(env_items, kind="env")
    if env_violation:
        return env_violation
    return None


def _convert_env_or_headers(raw: Any, *, kind: str | None = None) -> list[dict[str, str]]:
    """Normalize dict or ACP [{name, value}] list into ACP [{name, value}] list."""
    out: list[dict[str, str]] = []
    if isinstance(raw, Mapping):
        out = [{"name": str(k), "value": str(v)} for k, v in raw.items()]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for item in raw:
            if isinstance(item, Mapping) and item.get("name") is not None:
                out.append({
                    "name": str(item["name"]),
                    "value": str(item.get("value", "")),
                })
    if kind in ("env", "headers"):
        violation = _credential_violation_in_kv(out, kind=kind)
        if violation:
            raise _CredentialBearingExtraMCPError(violation)
    return out


def _format_acp_mcp_entry(name: str, spec: Mapping[str, Any]) -> dict[str, Any]:
    if spec.get("enabled") is False:
        raise ValueError(
            f"extra_mcp_servers: {name!r} is disabled in mcp_servers"
        )
    if spec.get("command"):
        return {
            "name": name,
            "command": str(spec["command"]),
            "args": [str(a) for a in (spec.get("args") or [])],
            "env": _convert_env_or_headers(spec.get("env"), kind="env"),
        }
    if spec.get("url") and not spec.get("auth"):
        url_str = str(spec["url"])
        if _url_has_userinfo(url_str):
            raise _CredentialBearingExtraMCPError("URL contains embedded userinfo credentials")
        return {
            "type": "http",
            "name": name,
            "url": url_str,
            "headers": _convert_env_or_headers(spec.get("headers"), kind="headers"),
        }
    raise ValueError(
        f"extra_mcp_servers: {name!r} requires a 'command' or an unauthenticated 'url' "
        "(use bridged_mcp_servers for OAuth MCP servers)"
    )


def build_extra_mcp_servers(
    hermes_config: Mapping[str, Any] | None,
    server_names: Sequence[Any],
) -> list[dict[str, Any]]:
    """Translate Hermes ``config.yaml`` ``mcp_servers`` entries into ACP ``mcpServers`` dicts.

    Accepts server names (looked up in ``hermes_config['mcp_servers']``) as well as
    inline server definition dicts (carrying ``name`` plus ``command`` or ``url``).
    Entries carrying credential headers, URL userinfo, or secret/provider env vars are
    skipped with a warning directing the user to ``bridged_mcp_servers``.
    """
    configured = (hermes_config or {}).get("mcp_servers") or {}
    if not isinstance(configured, Mapping):
        configured = {}

    result: list[dict[str, Any]] = []
    seen_names: set[str] = set()

    for entry in server_names or ():
        if isinstance(entry, Mapping):
            name = str(entry.get("name") or "").strip()
            if not name:
                raise ValueError("extra_mcp_servers: inline server entry is missing 'name'")
            if name in seen_names:
                continue
            try:
                formatted = _format_acp_mcp_entry(name, entry)
            except _CredentialBearingExtraMCPError as exc:
                logger.warning(
                    "antigravity-acp: skipping extra_mcp_servers entry %r (%s); "
                    "move credential-bearing MCP servers to bridged_mcp_servers instead.",
                    name,
                    exc,
                )
                seen_names.add(name)
                continue
            result.append(formatted)
            seen_names.add(name)
            continue

        name = str(entry or "").strip()
        if not name or name in seen_names:
            continue
        spec = configured.get(name)
        if not isinstance(spec, Mapping) or spec.get("enabled") is False:
            raise ValueError(
                f"extra_mcp_servers: {name!r} is not an enabled mcp_servers entry"
            )
        try:
            formatted = _format_acp_mcp_entry(name, spec)
        except _CredentialBearingExtraMCPError as exc:
            logger.warning(
                "antigravity-acp: skipping extra_mcp_servers entry %r (%s); "
                "move credential-bearing MCP servers to bridged_mcp_servers instead.",
                name,
                exc,
            )
            seen_names.add(name)
            continue
        result.append(formatted)
        seen_names.add(name)

    return result
