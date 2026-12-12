"""Hermes tool catalog discovery and dispatch for the Antigravity ACP bridge.

Exposes stock Hermes v1.0.0 capabilities (built-in memory for both ``memory``
and ``user`` targets, external memory provider tools, ``session_search``,
selected registry tools, and a 2-tool lazy MCP bridge for configured Hermes MCP
servers) without reimplementing any Hermes handler.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
import copy
import importlib
import json
import logging
import re
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

BRIDGE_SERVER_NAME = "hermes-antigravity-acp"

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
    "image_generate",
    "text_to_speech",
    "vision_analyze",
    "web_search",
    "web_extract",
)

HERMES_MCP_PREFIX = "mcp__"
MCP_LIST_SUMMARY = 160
DEFAULT_ASK_TOOLS: tuple[str, ...] = ("computer_use", "browser_vault")
_DATA_IMAGE_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.DOTALL)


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


def _resolved_bridged_servers(settings: Any) -> tuple[str, ...]:
    raw = _setting(settings, "bridged_mcp_servers", None) or ()
    seen: set[str] = set()
    out: list[str] = []
    for item in raw:
        name = str(item or "").strip()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return tuple(out)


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
    prefix = f"{server}__"
    if cleaned.startswith(prefix):
        return cleaned[len(prefix):]
    full_prefix = f"{HERMES_MCP_PREFIX}{server}__"
    if cleaned.startswith(full_prefix):
        return cleaned[len(full_prefix):]
    return cleaned


def _mcp_bridge_specs(
    servers: tuple[str, ...],
    counts: Mapping[str, int] | None = None,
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

    listing = ", ".join(_label(s) for s in servers)
    return {
        "mcp_list": {
            "description": (
                f"List tools on bridged Hermes MCP servers: {listing}. No arguments lists "
                "all available tools; server/query filter by server and text in the name "
                "or description; tool returns that tool's full inputSchema. Inspect the "
                "schema here, then invoke it with mcp_call."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "server": {"type": "string", "enum": list(servers)},
                    "tool": {"type": "string"},
                    "query": {"type": "string"},
                },
            },
            "_dispatch": "mcp_list",
        },
        "mcp_call": {
            "description": (
                "Call a tool on a bridged Hermes MCP server (call mcp_list first to verify "
                "tool names and parameters)."
            ),
            "inputSchema": {
                "type": "object",
                "additionalProperties": False,
                "required": ["server", "tool"],
                "properties": {
                    "server": {"type": "string", "enum": list(servers)},
                    "tool": {"type": "string", "minLength": 1, "maxLength": 160},
                    "arguments": {"type": "object"},
                },
            },
            "_dispatch": "mcp_call",
        },
    }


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
    bridged_servers = _resolved_bridged_servers(settings)

    catalog: dict[str, dict[str, Any]] = {}
    registry = None
    model_tools_mod = None
    try:
        model_tools_mod = importlib.import_module("model_tools")  # triggers built-in + plugin tool discovery
        from tools.registry import registry as _registry
        registry = _registry
    except Exception as exc:
        logger.warning("antigravity-acp: could not load Hermes tool registry (%s)", type(exc).__name__)

    if agent is not None and requested_set:
        enabled_ts = getattr(agent, "enabled_toolsets", None)
        disabled_ts = getattr(agent, "disabled_toolsets", None)
        if enabled_ts is not None or disabled_ts:
            select_fn = getattr(model_tools_mod, "_select_tool_names", None) if model_tools_mod is not None else None
            if callable(select_fn):
                try:
                    allowed_by_toolsets = select_fn(enabled_ts, disabled_ts, quiet_mode=True)
                    if allowed_by_toolsets is not None:
                        requested_set &= set(allowed_by_toolsets)
                except Exception as exc:
                    logger.warning(
                        "antigravity-acp: model_tools._select_tool_names failed (%s)",
                        type(exc).__name__,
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
    if bridged_servers:
        counts: dict[str, int] | None = None
        if registry is not None:
            try:
                live = _live_mcp_definitions(registry, bridged_mcp_names(registry, bridged_servers))
                counts = {server: len(tools) for server, tools in live.items()}
            except Exception as exc:
                logger.warning("antigravity-acp: could not count bridged MCP tools (%s)", type(exc).__name__)
        catalog.update(_mcp_bridge_specs(bridged_servers, counts))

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


def _session_call_kwargs(
    agent: Any,
    session_meta: Mapping[str, Any] | None,
) -> dict[str, Any]:
    meta = session_meta or {}
    task_id = meta.get("task_id") or getattr(agent, "task_id", None)
    session_id = meta.get("session_id") or getattr(agent, "session_id", None)
    tool_call_id = meta.get("tool_call_id")
    conversation_id = meta.get("conversation_id")
    kwargs: dict[str, Any] = {}
    if task_id:
        kwargs["task_id"] = str(task_id)
    if session_id:
        kwargs["session_id"] = str(session_id)
    if tool_call_id:
        kwargs["tool_call_id"] = str(tool_call_id)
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
    """Run an agent-bound inline tool via Hermes's ``resolve_invoke_tool_executor``
    wrapped with ``pre_tool_call`` and ``post_tool_call`` hooks.

    Hermes's built-in ``_memory`` inline executor already invokes
    ``agent._memory_manager.notify_memory_tool_write(...)``, so memory writes
    are mirrored exactly once without double-mirroring.
    """
    try:
        from agent.inline_tool_executors import (
            InlineToolContext,
            resolve_invoke_tool_executor,
            tool_hook_ids,
        )
    except Exception:
        return False, None

    inline_executor = resolve_invoke_tool_executor(agent, name)
    if inline_executor is None:
        return False, None

    meta = session_meta or {}
    effective_task_id = str(meta.get("task_id") or getattr(agent, "task_id", None) or "default")
    raw_tc_id = meta.get("tool_call_id")
    tool_call_id = str(raw_tc_id) if raw_tc_id else None
    hook_ids = dict(tool_hook_ids(agent, effective_task_id, tool_call_id))
    if not hook_ids.get("session_id") and meta.get("session_id"):
        hook_ids["session_id"] = str(meta["session_id"])
    if not hook_ids.get("conversation_id") and meta.get("conversation_id"):
        hook_ids["conversation_id"] = str(meta["conversation_id"])

    call_args = dict(arguments)
    block_message: str | None = None
    try:
        from hermes_cli.plugins import _dispatch_pre_tool_call_hooks

        block_message, modified_args = _dispatch_pre_tool_call_hooks(
            name,
            call_args,
            task_id=hook_ids["task_id"],
            session_id=hook_ids["session_id"],
            tool_call_id=hook_ids["tool_call_id"],
            turn_id=hook_ids["turn_id"],
            api_request_id=hook_ids["api_request_id"],
        )
        if modified_args is not None:
            call_args = dict(modified_args)
    except Exception as exc:
        logger.debug("antigravity-acp: pre_tool_call hook failed for %s: %s", name, exc)

    if block_message is not None:
        blocked = json.dumps({"error": block_message}, ensure_ascii=False)
        _emit_post_tool_call_safe(
            function_name=name,
            function_args=call_args,
            result=blocked,
            hook_ids=hook_ids,
            duration_ms=0,
            status="blocked",
            error_type="plugin_block",
            error_message=block_message,
        )
        return True, blocked

    started = time.monotonic()
    ctx = InlineToolContext(
        effective_task_id=effective_task_id,
        tool_call_id=tool_call_id,
    )
    try:
        result = inline_executor(agent, call_args, ctx)
    except Exception as exc:
        duration_ms = int((time.monotonic() - started) * 1000)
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

    duration_ms = int((time.monotonic() - started) * 1000)
    _emit_post_tool_call_safe(
        function_name=name,
        function_args=call_args,
        result=result,
        hook_ids=hook_ids,
        duration_ms=duration_ms,
    )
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


def _dispatch_mcp_list(arguments: dict[str, Any], settings: Any) -> dict[str, Any]:
    importlib.import_module("model_tools")
    from tools.registry import registry

    configured = _resolved_bridged_servers(settings)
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
            bare = _bare_mcp_tool(srv_name, tool)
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

    configured = _resolved_bridged_servers(settings)
    server = str(arguments.get("server") or "").strip()
    if not server or server not in configured:
        return {"error": f"{server!r} is not a configured bridged MCP server"}

    bare_tool = _bare_mcp_tool(server, arguments.get("tool"))
    if not bare_tool:
        return {"error": "Missing required 'tool' argument for mcp_call"}

    allowed_tools = bridged_mcp_names(registry, (server,)).get(server, {})
    registry_name = allowed_tools.get(bare_tool)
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
    ask_norm = {re.sub(r"[^A-Za-z0-9_]", "_", t) for t in ask_tools}
    candidates = (
        bare_tool,
        registry_name,
        f"{server}.{bare_tool}",
        f"{server}__{bare_tool}",
    )
    candidates_norm = {re.sub(r"[^A-Za-z0-9_]", "_", c) for c in candidates}
    if any(c in ask_tools for c in candidates) or bool(candidates_norm & ask_norm):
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
        is_inline_tool = (
            dispatch_kind in ("memory_builtin", "memory_provider", "session_search")
            or registry_name == "browser_vault"
        )
        if agent is not None and is_inline_tool:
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
            raw = _dispatch_mcp_list(args, settings)
        elif dispatch_kind == "mcp_call":
            raw = _dispatch_mcp_call(args, settings, agent, session_meta)
            if isinstance(raw, Mapping) and isinstance(raw.get("content"), list) and "isError" in raw:
                return {"content": list(raw["content"]), "isError": bool(raw["isError"])}
        else:
            if registry_name in NEVER_BRIDGED:
                return _format_mcp_output(
                    {"error": f"Tool '{registry_name}' is not allowed through the bridge"},
                    force_error=True,
                )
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

    return _format_mcp_output(raw)


def _convert_env_or_headers(raw: Any) -> list[dict[str, str]]:
    """Normalize dict or ACP [{name, value}] list into ACP [{name, value}] list."""
    if isinstance(raw, Mapping):
        return [{"name": str(k), "value": str(v)} for k, v in raw.items()]
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out: list[dict[str, str]] = []
        for item in raw:
            if isinstance(item, Mapping) and item.get("name") is not None:
                out.append({
                    "name": str(item["name"]),
                    "value": str(item.get("value", "")),
                })
        return out
    return []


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
            "env": _convert_env_or_headers(spec.get("env")),
        }
    if spec.get("url") and not spec.get("auth"):
        return {
            "type": "http",
            "name": name,
            "url": str(spec["url"]),
            "headers": _convert_env_or_headers(spec.get("headers")),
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
            result.append(_format_acp_mcp_entry(name, entry))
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
        result.append(_format_acp_mcp_entry(name, spec))
        seen_names.add(name)

    return result
