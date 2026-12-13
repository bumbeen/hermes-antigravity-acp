"""Google-ToS-safe permission policy, Hermes approval escalation, and elicitation.

Native ``agy`` tools (``run_command``, ``write_file``, ``edit_file``, etc.) NEVER
auto-approve — every native tool permission request escalates through Hermes's
own human-approval gate (``approval.gate.request_tool_approval``). Trusted MCP
auto-approval requires strict allowlist verification.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import hashlib
import json
import logging
import math
import re
from typing import Any

try:
    from .acp_protocol import SECRET_FIELD_RE
    from .config import BRIDGE_SERVER_NAME
except ImportError:
    from acp_protocol import SECRET_FIELD_RE
    from config import BRIDGE_SERVER_NAME

logger = logging.getLogger(__name__)

_IDENT_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_.:-]")
_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_RECOMMENDED_SUFFIX = "(Recommended)"
_MAX_REASON_LEN = 160
_MAX_COMMAND_PREVIEW_LEN = 96
_MAX_CWD_PREVIEW_LEN = 64
# Approval prompts for native ``execute`` calls show the FULL redacted command and cwd. A
# reason longer than this is refused outright instead of being truncated, so the approver
# never signs off on a command tail they cannot see.
_MAX_EXECUTE_APPROVAL_LEN = 4096
_MAX_CLARIFY_QUESTIONS = 5
_MAX_CLARIFY_CHOICES = 4

_COMMAND_KEYS: tuple[str, ...] = ("CommandLine", "command", "cmd", "Cmd")
_CWD_KEYS: tuple[str, ...] = ("Cwd", "cwd", "WorkingDirectory", "working_directory", "workdir", "workingDirectory")
_BEARER_REDACT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(Bearer\s+)(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{8,}=*|\S*\.\.\.\S*)",
    re.IGNORECASE,
)
_FALLBACK_DISPLAY_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)(\S+)"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(?<![A-Za-z0-9_])(bearer\s+)(\S+)"), r"\1[REDACTED]"),
    (
        re.compile(
            r"\b(?:gh[pousr]_[A-Za-z0-9]{10,}|github_pat_[A-Za-z0-9_]{10,}|"
            r"sk-[A-Za-z0-9_.-]{10,}|AIza[A-Za-z0-9_-]{20,}|xox[baprs]-[A-Za-z0-9-]{10,})"
        ),
        "[REDACTED]",
    ),
    (
        re.compile(
            r"(?i)\b((?:api[_-]?key|password|passwd|secret|access[_-]?token|auth[_-]?token)"
            r"\s*[:=]\s*['\"]?)([^'\"\s&,;]+)"
        ),
        r"\1[REDACTED]",
    ),
    (re.compile(r"(https?://)([^/\s@:]+:[^/\s@]+@)"), r"\1[REDACTED]@"),
)

SENSITIVE_ELICITATION_RE = SECRET_FIELD_RE


def _setting(settings: Any, key: str, default: Any = None) -> Any:
    if settings is None:
        return default
    if isinstance(settings, Mapping):
        return settings.get(key, default)
    return getattr(settings, key, default)


def _flatten_options(options: Sequence[Mapping[str, Any]] | None) -> list[dict[str, Any]]:
    """Flatten ACP permission options (handles both flat lists and option groups)."""
    flat: list[dict[str, Any]] = []
    for item in options or ():
        if not isinstance(item, Mapping):
            continue
        nested = item.get("options")
        if "group" in item and isinstance(nested, Sequence):
            flat.extend(_flatten_options(nested))
        else:
            flat.append(dict(item))
    return flat


def _extract_raw_tool_name(call: Mapping[str, Any]) -> str:
    meta = call.get("_meta") if isinstance(call.get("_meta"), Mapping) else {}
    candidates: list[Any] = [call.get("name"), call.get("toolName")]
    for value in meta.values():
        if isinstance(value, Mapping):
            candidates.append(value.get("toolName"))
            candidates.append(value.get("name"))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return ""


def _catalog_tool_names(catalog_for: Callable[[], Any] | Any) -> set[str]:
    raw = catalog_for() if callable(catalog_for) else catalog_for
    if isinstance(raw, Mapping):
        return {str(k) for k in raw.keys()}
    if isinstance(raw, Iterable) and not isinstance(raw, (str, bytes)):
        names: set[str] = set()
        for item in raw:
            if isinstance(item, Mapping) and item.get("name"):
                names.add(str(item["name"]))
            elif isinstance(item, str) and item:
                names.add(item)
        return names
    return set()


def extract_mcp_call(
    call: Mapping[str, Any],
    allowed_servers: Iterable[str] | None = None,
    *,
    known_servers: Iterable[str] | None = None,
) -> tuple[str, str] | None:
    """Return ``(server, tool)`` if *call* is a verified MCP tool call, else ``None``.

    Supports both:
      (a) Legacy ACP MCP calls: ``name == "mcp_<server>_<tool>"``, ``kind in (None, "other")``,
          ``title in (None, f"Run {name}")``.
      (b) Newer ``agy`` (1.5.29+) lazy ``call_mcp_tool`` wrapper: ``name == "call_mcp_tool"``,
          ``rawInput`` containing valid string ``ServerName`` and ``ToolName``, and expected title.

    When *known_servers* (or *allowed_servers*) is supplied, legacy ``mcp_<server>_<tool>``
    names are matched against the longest known server prefix first so an unapproved server
    whose name shares a prefix with an approved server (e.g. ``google_drive`` vs ``google``)
    cannot be misattributed.

    Native ``agy`` tools (``run_command``, ``write_file``, ``edit_file``,
    ``replace_file_content``, ``multi_replace_file_content``, ``browser_*``, etc.)
    ALWAYS return ``None``.
    """
    if not isinstance(call, Mapping):
        return None

    name = _extract_raw_tool_name(call)
    title = call.get("title")
    kind = call.get("kind")

    # (b) Newer agy 1.5.29+ lazy call_mcp_tool wrapper
    if name == "call_mcp_tool":
        if kind not in (None, "other", "execute"):
            return None
        raw_input = call.get("rawInput")
        if not isinstance(raw_input, Mapping):
            return None
        server = raw_input.get("ServerName")
        tool = raw_input.get("ToolName")
        if not (isinstance(server, str) and isinstance(tool, str)):
            return None
        if not (_IDENT_RE.fullmatch(server) and _IDENT_RE.fullmatch(tool)):
            return None
        if title is not None:
            allowed_titles = {f"MCP Tool {tool}", "Run call_mcp_tool", f"Run {tool}"}
            if title not in allowed_titles:
                return None
        return server, tool

    # (a) Legacy ACP MCP call: mcp_<server>_<tool>
    if not name.startswith("mcp_"):
        return None
    if kind not in (None, "other"):
        return None
    if title is not None and title != f"Run {name}":
        return None

    if known_servers is not None or allowed_servers is not None:
        pool: set[str] = set()
        for source in (known_servers, allowed_servers):
            if source is None:
                continue
            for srv in source:
                if isinstance(srv, str) and srv.strip():
                    pool.add(srv.strip())
        sorted_servers = sorted(pool, key=len, reverse=True)
        matched_server = next(
            (s for s in sorted_servers if name.startswith(f"mcp_{s}_")),
            None,
        )
        if matched_server is None:
            return None
        tool = name[len(f"mcp_{matched_server}_"):]
        if not (_IDENT_RE.fullmatch(matched_server) and _IDENT_RE.fullmatch(tool)):
            return None
        return matched_server, tool

    rest = name[len("mcp_"):]
    server, sep, tool = rest.partition("_")
    if sep != "_" or not server or not tool:
        return None
    if not (_IDENT_RE.fullmatch(server) and _IDENT_RE.fullmatch(tool)):
        return None
    return server, tool


def _configured_server_names(settings: Any) -> tuple[str, ...]:
    names: list[str] = []
    for entry in _setting(settings, "extra_mcp_servers", None) or ():
        if isinstance(entry, Mapping):
            raw = entry.get("name")
            if isinstance(raw, str) and raw.strip():
                names.append(raw.strip())
        elif isinstance(entry, str) and entry.strip():
            names.append(entry.strip())
    for raw in _setting(settings, "bridged_mcp_servers", None) or ():
        if isinstance(raw, str) and raw.strip() and raw.strip() != "*":
            names.append(raw.strip())
    return tuple(names)


def make_permission_policy(
    settings: Any,
    catalog_for: Callable[[], Any] | Any,
    bridge_server_name: str = BRIDGE_SERVER_NAME,
    extra_servers: Iterable[str] = (),
    known_servers: Iterable[str] = (),
) -> Callable[[dict[str, Any], list[dict[str, Any]]], str | None]:
    """Build an ACP permission policy that auto-approves ONLY allowlisted MCP calls.

    Returns ``allow_once`` optionId for verified allowlisted MCP tools, or ``None``
    to force explicit user escalation via Hermes's approval gate. Native ``agy``
    tools ALWAYS return ``None``. ``ask_tools`` is enforced across ALL servers.
    """
    auto_servers = _setting(settings, "auto_approve_servers", None) or ()
    allowed_servers = frozenset(
        str(s).strip()
        for s in (bridge_server_name, *auto_servers, *extra_servers)
        if isinstance(s, str) and s.strip()
    )
    all_known_servers = frozenset(
        str(s).strip()
        for s in (
            *allowed_servers,
            *known_servers,
            *_configured_server_names(settings),
        )
        if isinstance(s, str) and s.strip()
    )
    ask_tools = frozenset(
        str(t).strip()
        for t in (_setting(settings, "ask_tools", None) or ())
        if isinstance(t, str) and t.strip()
    )

    def policy(call: dict[str, Any], options: list[dict[str, Any]]) -> str | None:
        if not bool(_setting(settings, "auto_approve_mcp", True)):
            return None

        extracted = extract_mcp_call(call, known_servers=all_known_servers)
        if extracted is None:
            return None

        server, tool = extracted
        if server not in allowed_servers:
            return None

        if tool in ask_tools or f"{server}.{tool}" in ask_tools:
            return None

        if server == bridge_server_name:
            catalog_names = _catalog_tool_names(catalog_for)
            if tool not in catalog_names:
                return None

        flat = _flatten_options(options)
        for opt in flat:
            if opt.get("kind") == "allow_once" and isinstance(opt.get("optionId"), str):
                return opt["optionId"]
        return None

    return policy


def _sanitize_display_fragment(value: Any) -> str:
    raw = _ANSI_CSI_RE.sub(" ", str(value or ""))
    text = _CONTROL_RE.sub(" ", raw)
    text = " ".join(text.split())
    if not text:
        return ""
    used_hermes = False
    try:
        from agent.redact import redact_approval_display

        text = redact_approval_display(text, prose=True)
        used_hermes = True
    except Exception:
        pass
    if used_hermes:
        if "earer" in text.lower():
            text = _BEARER_REDACT_RE.sub(r"\1[REDACTED]", text)
    else:
        for pattern, repl in _FALLBACK_DISPLAY_SECRET_PATTERNS:
            text = pattern.sub(repl, text)
    return " ".join(str(text).split())


def _extract_command_candidates(call_map: Mapping[str, Any]) -> list[str]:
    """Every command string under a known command key in ``rawInput`` / ``args``, in lookup order."""
    found: list[str] = []
    for container_key in ("rawInput", "args"):
        container = call_map.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for key in _COMMAND_KEYS:
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                found.append(val.strip())
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                parts = [str(item).strip() for item in val if str(item).strip()]
                if parts:
                    found.append(" ".join(parts))
    return found


def _extract_command_preview(call_map: Mapping[str, Any]) -> str:
    candidates = _extract_command_candidates(call_map)
    return candidates[0] if candidates else ""


def _extract_effective_cwd(call_map: Mapping[str, Any], explicit_cwd: Any = None) -> str:
    for container_key in ("rawInput", "args"):
        container = call_map.get(container_key)
        if not isinstance(container, Mapping):
            continue
        for key in _CWD_KEYS:
            val = container.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    for key in _CWD_KEYS:
        val = call_map.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if explicit_cwd is not None:
        cleaned = str(explicit_cwd).strip()
        if cleaned:
            return cleaned
    return ""


def sanitize_tool_label(
    call: Mapping[str, Any],
    allowed_servers: Iterable[str] | None = None,
    *,
    cwd: Any = None,
    full_execute: bool = False,
) -> tuple[str, str, str]:
    """Return ``(tool_name, rule_key, safe_reason)`` with redacted command/cwd visibility.

    By default the reason is a compact label (command, cwd and reason capped). With
    ``full_execute=True`` a native ``execute`` call keeps its full redacted command, cwd and
    reason untruncated for the approval prompt; the caller bounds its length.
    """
    call_map = call if isinstance(call, Mapping) else {}
    mcp = extract_mcp_call(call_map, allowed_servers=allowed_servers)
    is_unknown = False
    raw_kind = str(call_map.get("kind") or "").strip().lower()
    raw_title = call_map.get("title")
    raw_input = call_map.get("rawInput")
    raw_args = call_map.get("args")
    effective_cwd = _extract_effective_cwd(call_map, cwd)

    if mcp is not None:
        server, tool = mcp
        tool_name = f"{server}.{tool}"
        rule_key = f"agy_mcp:{server}:{tool}"
    else:
        raw_name = _extract_raw_tool_name(call_map)
        cleaned = _SAFE_NAME_RE.sub("", raw_name)[:64]
        if cleaned:
            tool_name = cleaned
            if raw_kind == "execute":
                digest = hashlib.sha256(
                    json.dumps(
                        [raw_title, raw_input, raw_args, effective_cwd],
                        sort_keys=True,
                        default=str,
                    ).encode("utf-8")
                ).hexdigest()[:12]
                rule_key = f"agy:{tool_name}:{digest}"
            else:
                rule_key = f"agy:{tool_name}"
        else:
            tool_name = "unknown_tool"
            rule_key = ""
            is_unknown = True

    title = _sanitize_display_fragment(raw_title)
    kind = _SAFE_NAME_RE.sub("", str(call_map.get("kind") or ""))[:32]

    parts: list[str] = []
    if title:
        parts.append(title)
    else:
        parts.append(f"Run {tool_name}")

    untruncated = full_execute and mcp is None and raw_kind == "execute"
    if mcp is None:
        raw_cmd = _extract_command_preview(call_map)
        if raw_cmd:
            cmd_preview = _sanitize_display_fragment(raw_cmd)
            if not untruncated and len(cmd_preview) > _MAX_COMMAND_PREVIEW_LEN:
                cmd_preview = cmd_preview[: _MAX_COMMAND_PREVIEW_LEN - 1].rstrip() + "…"
            if cmd_preview and cmd_preview not in parts[0]:
                parts.append(f": {cmd_preview}")
        if effective_cwd and (raw_kind == "execute" or raw_cmd):
            safe_cwd = _sanitize_display_fragment(effective_cwd)
            if not untruncated and len(safe_cwd) > _MAX_CWD_PREVIEW_LEN:
                safe_cwd = "…" + safe_cwd[-(_MAX_CWD_PREVIEW_LEN - 1):]
            if safe_cwd and safe_cwd not in " ".join(parts):
                parts.append(f"(in {safe_cwd})")

    if kind and kind.lower() not in (title or "").lower():
        parts.append(f"[{kind}]")
    if mcp is not None and tool_name not in parts[0]:
        parts.append(f"({tool_name})")

    safe_reason = " ".join(parts).replace(" : ", ": ").strip() or f"Run {tool_name}"
    if not untruncated and len(safe_reason) > _MAX_REASON_LEN:
        safe_reason = safe_reason[: _MAX_REASON_LEN - 1].rstrip() + "…"
    if is_unknown:
        if raw_kind == "execute":
            digest = hashlib.sha256(
                json.dumps(
                    [raw_title, raw_input, raw_args, effective_cwd],
                    sort_keys=True,
                    default=str,
                ).encode("utf-8")
            ).hexdigest()[:12]
        else:
            digest = hashlib.sha256(safe_reason.encode("utf-8")).hexdigest()[:12]
        rule_key = f"agy:unknown:{digest}"
    return tool_name, rule_key, safe_reason


def _pick_allow_option(options: list[dict[str, Any]]) -> str | None:
    for opt in options:
        if opt.get("kind") == "allow_once" and isinstance(opt.get("optionId"), str):
            return opt["optionId"]
    return None


def _pick_reject_option(options: list[dict[str, Any]]) -> str | None:
    for opt in options:
        if opt.get("kind") == "reject_once" and isinstance(opt.get("optionId"), str):
            return opt["optionId"]
    return None


def _command_guards_allow(commands: Sequence[str]) -> bool:
    """Run Hermes's pre-confirmed command guards (the floor no approval setting can lift) on
    each command. True only if every verdict is exactly approved; any error fails closed."""
    try:
        from approval.gate import check_preconfirmed_command_guards

        for command in commands:
            verdict = check_preconfirmed_command_guards(command, "local")
            if not (isinstance(verdict, Mapping) and verdict.get("approved") is True):
                logger.warning(
                    "antigravity-acp: Hermes command guard blocked execute request: %s",
                    (verdict.get("message") if isinstance(verdict, Mapping) else None) or "blocked",
                )
                return False
    except Exception as exc:
        logger.warning("antigravity-acp: Hermes command guard failed; failing closed: %s", exc)
        return False
    return True


def _approval_bypass_active_or_unknown() -> bool:
    """Whether Hermes approvals are bypassed (``/yolo``, ``--yolo``, ``approvals.mode: off``, or
    an unattended ``hermes -z`` turn, which the approval gate also auto-approves); True if that
    cannot be determined."""
    try:
        from approval.gate import is_approval_bypass_active
        from gateway.session_finite import unattended_turn

        return bool(is_approval_bypass_active() or unattended_turn())
    except Exception as exc:
        logger.warning("antigravity-acp: could not read Hermes approval bypass state: %s", exc)
        return True


def escalate_permission_sync(
    call: Mapping[str, Any],
    options: Sequence[Mapping[str, Any]],
    agent: Any = None,
    *,
    allowed_servers: Iterable[str] | None = None,
    cwd: Any = None,
) -> str | None:
    """Escalate an ACP permission request through Hermes's human-approval gate.

    Returns the selected ACP ``optionId`` (strictly ``allow_once`` when approved,
    ``reject_once`` when denied, or ``None`` if no matching one-time option is offered).
    Fails closed on any error or unattended denial.

    For ``execute`` calls, Hermes's non-bypassable command floor (hardline blocks, the
    ``sudo -S`` guard, ``approvals.deny`` rules) runs first on every command string the call
    carries, so ``/yolo`` and ``approvals.mode: off`` cannot wave a blocked command through.
    A native ``execute`` call whose command cannot be read is refused while approvals are
    bypassed (no human would see it), and one whose full redacted command would not fit the
    approval prompt is refused instead of truncated.
    """
    call_map = call if isinstance(call, Mapping) else {}
    flat_options = _flatten_options(options)
    is_execute = str(call_map.get("kind") or "").strip().lower() == "execute"
    is_native = extract_mcp_call(call_map, allowed_servers=allowed_servers) is None

    if is_execute:
        commands = _extract_command_candidates(call_map)
        if commands:
            if not _command_guards_allow(commands):
                return _pick_reject_option(flat_options)
        elif is_native and _approval_bypass_active_or_unknown():
            logger.warning(
                "antigravity-acp: execute request with no readable command while approvals are "
                "bypassed; refusing"
            )
            return _pick_reject_option(flat_options)

    tool_name, rule_key, safe_reason = sanitize_tool_label(
        call_map,
        allowed_servers=allowed_servers,
        cwd=cwd,
        full_execute=True,
    )
    if is_execute and is_native and len(safe_reason) > _MAX_EXECUTE_APPROVAL_LEN:
        logger.warning(
            "antigravity-acp: %s execute request is %d chars, over the %d-char approval display "
            "bound; refusing instead of truncating",
            tool_name,
            len(safe_reason),
            _MAX_EXECUTE_APPROVAL_LEN,
        )
        return _pick_reject_option(flat_options)

    approval_callback = getattr(agent, "approval_callback", None) if agent is not None else None

    try:
        from approval.gate import request_tool_approval

        res = request_tool_approval(
            tool_name,
            safe_reason,
            rule_key=rule_key,
            approval_callback=approval_callback,
        )
    except Exception as exc:
        logger.warning(
            "antigravity-acp: request_tool_approval(%s) failed; failing closed: %s",
            tool_name,
            exc,
        )
        return _pick_reject_option(flat_options)

    if isinstance(res, Mapping) and res.get("approved") is True:
        return _pick_allow_option(flat_options)
    return _pick_reject_option(flat_options)


def _strip_recommended(text: str) -> str:
    stripped = str(text).strip()
    if stripped.casefold().endswith(_RECOMMENDED_SUFFIX.casefold()):
        return stripped[: -len(_RECOMMENDED_SUFFIX)].strip()
    return stripped


def _coerce_elicitation_value(raw: Any, prop_schema: Mapping[str, Any]) -> tuple[bool, Any]:
    """Convert a clarify answer back into the JSON Schema type; returns ``(ok, value)``."""
    prop_type = prop_schema.get("type")
    enum_vals = prop_schema.get("enum")

    if isinstance(raw, str):
        cleaned: Any = _strip_recommended(raw)
    elif isinstance(raw, list):
        cleaned = [_strip_recommended(item) if isinstance(item, str) else item for item in raw]
    else:
        cleaned = raw

    if prop_type == "boolean":
        if isinstance(cleaned, bool):
            val: Any = cleaned
        else:
            token = str(cleaned).strip().casefold()
            if token in {"true", "yes", "y", "1", "on"}:
                val = True
            elif token in {"false", "no", "n", "0", "off"}:
                val = False
            else:
                return False, None
    elif prop_type == "integer":
        if isinstance(cleaned, bool):
            return False, None
        try:
            val = int(str(cleaned).strip())
        except (ValueError, TypeError):
            return False, None
    elif prop_type == "number":
        if isinstance(cleaned, bool):
            return False, None
        try:
            val = float(str(cleaned).strip())
        except (ValueError, TypeError):
            return False, None
        if not math.isfinite(val):
            return False, None
    elif prop_type == "array":
        if isinstance(cleaned, list):
            val = cleaned
        elif isinstance(cleaned, str):
            text = cleaned.strip()
            if text.startswith("["):
                try:
                    parsed = json.loads(text)
                    val = parsed if isinstance(parsed, list) else [text]
                except ValueError:
                    val = [item.strip() for item in text.split(",") if item.strip()]
            else:
                val = [item.strip() for item in text.split(",") if item.strip()]
        else:
            val = [cleaned]
    else:
        val = str(cleaned)

    if isinstance(enum_vals, list) and enum_vals:
        if val in enum_vals:
            return True, val
        if isinstance(val, str):
            by_lower = {str(e).casefold(): e for e in enum_vals}
            matched = by_lower.get(val.casefold())
            if matched is not None:
                return True, matched
        return False, None

    return True, val


def _build_clarify_question(
    qid: str,
    prop_name: str,
    prop_schema: Mapping[str, Any],
    *,
    header: str = "",
) -> dict[str, Any]:
    label = str(prop_schema.get("title") or prop_name).strip()
    desc = str(prop_schema.get("description") or "").strip()
    prop_type = prop_schema.get("type")
    enum_vals = prop_schema.get("enum")

    question_parts: list[str] = []
    if header:
        question_parts.append(header)
    if desc and desc != label:
        question_parts.append(f"{label}: {desc}")
    else:
        question_parts.append(label)

    choices: list[str] | None = None
    multi_select = False

    if isinstance(enum_vals, list) and enum_vals:
        str_choices = [str(v) for v in enum_vals if str(v).strip()]
        if 1 <= len(str_choices) <= _MAX_CLARIFY_CHOICES:
            choices = str_choices
        elif str_choices:
            question_parts.append(f"Allowed values: {', '.join(str_choices)}")
    elif prop_type == "boolean":
        choices = ["Yes", "No"]
    elif prop_type == "array":
        items = prop_schema.get("items")
        if isinstance(items, Mapping) and isinstance(items.get("enum"), list):
            str_choices = [str(v) for v in items["enum"] if str(v).strip()]
            if 1 <= len(str_choices) <= _MAX_CLARIFY_CHOICES:
                choices = str_choices
                multi_select = True
    elif prop_type in ("integer", "number"):
        question_parts.append(f"(Enter a {prop_type})")

    question_text = "\n".join(part for part in question_parts if part).strip()
    return {
        "qid": qid,
        "question": question_text,
        "choices": list(choices) if choices else None,
        "choices_offered": list(choices) if choices else None,
        "multi_select": multi_select,
    }


def _match_interaction_answer(raw: Any, options: Sequence[Mapping[str, Any]]) -> str | None:
    """Map a clarify answer (a label, or its 1-based number) back to its exact ``optionId``."""
    if isinstance(raw, list):
        raw = raw[0] if len(raw) == 1 else None
    if not isinstance(raw, str) or not raw.strip():
        return None

    def _match_label(answer: str) -> str | None:
        for opt in options:
            if opt.get("label") == answer:
                return opt.get("optionId")
        folded = [opt for opt in options if str(opt.get("label") or "").casefold() == answer.casefold()]
        if len(folded) == 1:
            return folded[0].get("optionId")
        return None

    # agy labels may already carry "(Recommended)"; match the raw reply first and only
    # strip the suffix when the UI appended it to a label that did not have it.
    stripped_raw = raw.strip()
    matched = _match_label(stripped_raw)
    if matched is not None:
        return matched
    answer = _strip_recommended(raw)
    if answer != stripped_raw:
        matched = _match_label(answer)
        if matched is not None:
            return matched
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1].get("optionId")
    return None


def handle_interaction_question_sync(
    question: Mapping[str, Any],
    agent: Any = None,
) -> str | None:
    """Ask an ``agy`` multiple-choice question (``interaction_*``) via ``agent.clarify_callback``.

    Returns the chosen option's exact ``optionId``, or ``None`` (the caller answers
    ``cancelled``) when no human can answer or the answer matches no option. Never consults
    Hermes approvals, so ``/yolo`` and ``approvals.mode: off`` can never pick an answer.
    """
    if not isinstance(question, Mapping):
        return None
    raw_options = question.get("options")
    options = [
        opt
        for opt in (raw_options if isinstance(raw_options, list) else [])
        if isinstance(opt, Mapping) and isinstance(opt.get("optionId"), str) and opt.get("label")
    ]
    text = str(question.get("question") or "").strip()
    if not options or not text:
        return None
    if SECRET_FIELD_RE.search(json.dumps([text, [o.get("label") for o in options]], ensure_ascii=False)):
        return None
    clarify_callback = getattr(agent, "clarify_callback", None) if agent is not None else None
    if not callable(clarify_callback):
        return None
    labels = [str(opt["label"]) for opt in options]
    choices: list[str] | None = labels if len(labels) <= _MAX_CLARIFY_CHOICES else None
    if choices is None:
        listing = "\n".join(f"{idx}. {label}" for idx, label in enumerate(labels, start=1))
        text = f"{text}\n{listing}\n(Answer with one option's number or exact text.)"
    try:
        reply = clarify_callback([{
            "qid": "q0",
            "question": text,
            "choices": choices,
            "choices_offered": list(choices) if choices else None,
            "multi_select": False,
        }])
    except Exception as exc:
        logger.warning("antigravity-acp: clarify_callback failed for an agy question: %s", exc)
        return None
    if not isinstance(reply, Mapping) or reply.get("outcome") != "submitted":
        return None
    answers = reply.get("answers")
    if not isinstance(answers, Mapping):
        return None
    return _match_interaction_answer(answers.get("q0"), options)


def handle_elicitation_sync(
    params: Mapping[str, Any],
    agent: Any = None,
) -> dict[str, Any]:
    """Handle an ACP/MCP form elicitation request via ``agent.clarify_callback``.

    Declines immediately if ``mode != "form"`` or if ``SENSITIVE_ELICITATION_RE``
    matches the schema or message. Returns ``{"action": "accept", "content": ...}``,
    ``{"action": "cancel"}``, or ``{"action": "decline"}``.
    """
    if not isinstance(params, Mapping):
        return {"action": "decline"}

    mode = params.get("mode")
    if mode is None:
        if not isinstance(params.get("requestedSchema"), Mapping):
            return {"action": "decline"}
    elif mode != "form":
        return {"action": "decline"}

    message = str(params.get("message") or "").strip()
    schema = params.get("requestedSchema")
    if schema is None:
        schema = params.get("schema")
    if not isinstance(schema, Mapping):
        return {"action": "decline"}

    # Never collect credentials, tokens, passphrases, OTPs, or payment info.
    try:
        serialized_probe = json.dumps([schema, message], ensure_ascii=False)
    except (TypeError, ValueError):
        return {"action": "decline"}
    if SECRET_FIELD_RE.search(serialized_probe):
        return {"action": "decline"}

    properties = schema.get("properties")
    if not isinstance(properties, Mapping) or not properties:
        return {"action": "decline"}

    clarify_callback = getattr(agent, "clarify_callback", None) if agent is not None else None
    if not callable(clarify_callback):
        return {"action": "decline"}

    required_fields = {
        str(r) for r in (schema.get("required") or []) if isinstance(r, str)
    }

    prop_items: list[tuple[str, Mapping[str, Any]]] = [
        (str(k), v)
        for k, v in properties.items()
        if isinstance(k, str) and isinstance(v, Mapping)
    ]
    if not prop_items:
        return {"action": "decline"}

    collected: dict[str, Any] = {}
    answered_any = False
    first_batch = True

    for start in range(0, len(prop_items), _MAX_CLARIFY_QUESTIONS):
        chunk = prop_items[start : start + _MAX_CLARIFY_QUESTIONS]
        questions: list[dict[str, Any]] = []
        qid_map: dict[str, tuple[str, Mapping[str, Any]]] = {}
        for idx, (prop_name, prop_schema) in enumerate(chunk):
            qid = f"q{idx}"
            header = message if (first_batch and idx == 0) else ""
            questions.append(_build_clarify_question(qid, prop_name, prop_schema, header=header))
            qid_map[qid] = (prop_name, prop_schema)
        first_batch = False

        try:
            reply = clarify_callback(questions)
        except Exception as exc:
            logger.warning("antigravity-acp: clarify_callback failed during elicitation: %s", exc)
            return {"action": "decline"}

        if not isinstance(reply, Mapping):
            return {"action": "decline"}

        outcome = str(reply.get("outcome") or "")
        if outcome == "cancelled":
            return {"action": "cancel"}
        if outcome != "submitted":
            return {"action": "decline"}

        answers = reply.get("answers")
        if not isinstance(answers, Mapping):
            return {"action": "decline"}

        for qid, (prop_name, prop_schema) in qid_map.items():
            raw_answer = answers.get(qid)
            is_skipped = (
                raw_answer is None
                or raw_answer == ""
                or raw_answer == []
                or (isinstance(raw_answer, str) and not raw_answer.strip())
            )
            if is_skipped:
                if prop_name in required_fields:
                    return {"action": "decline"}
                if "default" in prop_schema:
                    collected[prop_name] = prop_schema["default"]
                continue

            ok, coerced = _coerce_elicitation_value(raw_answer, prop_schema)
            if not ok:
                return {"action": "decline"}
            answered_any = True
            collected[prop_name] = coerced

    if not answered_any:
        return {"action": "decline"}
    return {"action": "accept", "content": collected}
