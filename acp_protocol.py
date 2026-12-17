"""Stateful Agent Client Protocol (ACP) client over stdio for unmodified ``agy acp``."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
import difflib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any
from urllib import parse as urllib_parse

try:
    from . import agy_session_db as _session_db
    from . import quota as _quota
    from .config import (
        PLUGIN_VERSION,
        REASONING_EFFORTS,
        DisallowedAgyArgError,
        PluginSettings,
        record_observed_thinking_levels,
        resolve_extra_args,
    )
    from .process_supervisor import (
        build_agy_argv,
        build_clean_agy_env,
        spawn_agy_process,
        terminate_process_tree,
    )
except ImportError:
    import agy_session_db as _session_db
    import quota as _quota
    from config import (
        PLUGIN_VERSION,
        REASONING_EFFORTS,
        DisallowedAgyArgError,
        PluginSettings,
        record_observed_thinking_levels,
        resolve_extra_args,
    )
    from process_supervisor import (
        build_agy_argv,
        build_clean_agy_env,
        spawn_agy_process,
        terminate_process_tree,
    )

logger = logging.getLogger(__name__)

PermissionHandler = Callable[[dict[str, Any], list[dict[str, Any]]], Awaitable[str | None] | str | None]
ElicitationHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]] | dict[str, Any]]
# Receives ``{"id", "question", "options": [{"optionId", "label"}]}``; returns the chosen optionId.
QuestionHandler = Callable[[dict[str, Any]], Awaitable[str | None] | str | None]

SECRET_FIELD_RE = re.compile(
    r"password|passwd|passphrase|passcode|cookie|(?:(?<![a-z])pin|(?-i:(?<=[a-z])(?:Pin|PIN)))(?=[^a-z]|code|num|$)|"
    r"secret|secret.?key|token|api.?key|access[ _-]?key|private.?key|"
    r"credit.?card|2fa|two[ _-]?factor|authenticator|otp|totp|cvc|cvv|ssn|"
    r"recovery[ _-]?code|recovery[ _-]?phrase|backup.?code|seed.?phrase|mnemonic|"
    r"(?:verification|one.?time|security|auth(?:entication)?|mfa|sms|login)[ _-]?code",
    re.IGNORECASE,
)

_FALLBACK_TITLE_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?i)(authorization\s*[:=]\s*(?:bearer|basic|token)\s+)(\S+)"), r"\1[REDACTED]"),
    (re.compile(r"(?i)(?<![A-Za-z0-9_])(bearer\s+)([A-Za-z0-9._~+/-]{12,}=*)"), r"\1[REDACTED]"),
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
_STANDALONE_BEARER_RE = re.compile(
    r"(?<![A-Za-z0-9_])Bearer\s+(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{12,}=*)",
    re.IGNORECASE,
)

_STATE_UPDATES: frozenset[str] = frozenset({
    "available_commands_update",
    "usage_update",
    "config_option_update",
    "current_mode_update",
})

_USAGE_FIELD_GROUPS: tuple[tuple[str, ...], ...] = (
    ("used",),
    ("size",),
    ("inputTokens", "input_tokens", "prompt_tokens"),
    ("outputTokens", "output_tokens", "completion_tokens"),
    (
        "cachedReadTokens",
        "cached_read_tokens",
        "cacheReadInputTokens",
        "cache_read_input_tokens",
        "cachedTokens",
        "cached_tokens",
    ),
    (
        "cachedWriteTokens",
        "cached_write_tokens",
        "cacheWriteTokens",
        "cache_write_tokens",
        "cacheCreationInputTokens",
        "cache_creation_input_tokens",
    ),
    ("thoughtTokens", "thought_tokens", "reasoningTokens", "reasoning_tokens"),
    ("totalTokens", "total_tokens"),
    ("cost",),
)

_USAGE_KEY_TO_GROUP: dict[str, tuple[str, ...]] = {
    key: group for group in _USAGE_FIELD_GROUPS for key in group
}


def extract_usage_fields(source: Mapping[str, Any] | None) -> dict[str, Any]:
    """Extract recognized non-None usage fields from *source* (at most one key per bucket)."""
    if not isinstance(source, Mapping):
        return {}
    out: dict[str, Any] = {}
    for group in _USAGE_FIELD_GROUPS:
        chosen_key: str | None = None
        chosen_val: Any = None
        for key in group:
            if key not in source or source[key] is None:
                continue
            val = source[key]
            if chosen_key is None or (
                isinstance(chosen_val, (int, float))
                and not isinstance(chosen_val, bool)
                and chosen_val == 0
                and isinstance(val, (int, float))
                and not isinstance(val, bool)
                and val > 0
            ):
                chosen_key, chosen_val = key, val
        if chosen_key is not None:
            out[chosen_key] = chosen_val
    return out


def merge_usage_fields(target: dict[str, Any], source: Mapping[str, Any] | None) -> dict[str, Any]:
    """Merge non-None recognized usage fields from *source* into *target*.

    Clears stale sibling aliases for the same bucket so later authoritative
    ``PromptResponse`` snapshots cleanly override earlier ``usage_update`` values.
    """
    extracted = extract_usage_fields(source)
    for key, val in extracted.items():
        group = _USAGE_KEY_TO_GROUP.get(key)
        if group:
            for sibling in group:
                if sibling != key:
                    target.pop(sibling, None)
        target[key] = val
    return target

_TERMINAL_TOOL_STATUSES: frozenset[str] = frozenset({
    "completed",
    "complete",
    "done",
    "succeeded",
    "failed",
    "error",
    "cancelled",
    "canceled",
})
_ERROR_TOOL_STATUSES: frozenset[str] = frozenset({
    "failed",
    "error",
    "cancelled",
    "canceled",
})

_THOUGHT_LEVEL_IDS: tuple[str, ...] = (
    "thought_level",
    "thinking_level",
    "thinkingLevel",
    "reasoning",
    "effort",
)

_PREVIEW_KEYS: tuple[str, ...] = (
    "CommandLine",
    "command",
    "cmd",
    "Query",
    "query",
    "Pattern",
    "pattern",
    "Url",
    "url",
    "Urls",
    "urls",
    "AbsolutePath",
    "TargetFile",
    "Path",
    "path",
    "file_path",
    "File",
    "file",
    "DirectoryPath",
    "SearchPath",
    "name",
    "action",
    "prompt",
)

_MAX_TRACKED_TOOL_CALLS = 512
_MAX_DIFF_LINES = 120
_MAX_DIFF_CHARS = 4000
_MAX_DIFF_INPUT_BYTES = 256 * 1024
_MAX_DIFF_LINE_PRODUCT = 4_000_000
_DIFF_OMITTED_NOTE = "[diff omitted: file too large for inline preview]"
_AUTH_LOGIN_HINT = "Antigravity CLI (`agy`) is not signed in. Run `agy login` in a terminal, then try again."
CANCEL_GRACE_SECONDS: float = 10.0
# `agy acp` 1.5.0+ steers a running turn with another `session/prompt` on the same session
# (verified live on 1.5.30): it answers the running prompt `end_turn` (no usage) at once and
# carries the turn on under the new one; 1.4 queues the second prompt as its own turn.
PROMPT_STEER_MIN_VERSION: tuple[int, int, int] = (1, 5, 0)
# How often a turn that can be steered checks for a pending steer.
STEER_POLL_SECONDS: float = 0.2
_AGY_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)")
# Token counters that add up across the prompts of one steered turn (context fill does not).
_SUMMED_USAGE_GROUPS: tuple[tuple[str, ...], ...] = tuple(
    group for group in _USAGE_FIELD_GROUPS if group[0] not in ("used", "size")
)
# Stray non-JSON stdout lines (a native diagnostic printed to stdout) are logged and skipped;
# only this many in a row fail the stream as corrupt.
MAX_CONSECUTIVE_NON_JSON_LINES = 50
# While a native command or subagent tool call is open, the inactivity timeout waits up to
# max(inactivity_timeout * 2, this) seconds of silence, so a hung process still times out.
OPEN_TOOL_TIMEOUT_FLOOR_SECONDS: float = 3600.0
# agy asks a multiple-choice user question as a session/request_permission whose toolCallId
# starts with this; its options are answers, not approvals (T3 AntigravityProtocol.ts).
INTERACTION_TOOL_CALL_PREFIX = "interaction_"
_QUESTION_TEXT_LIMIT = 8000
_QUESTION_LABEL_LIMIT = 512
# agy reports its update_steps checklist only as tool calls, never as ACP `plan` updates.
_UPDATE_STEPS_TOOL = "update_steps"
_UPDATE_STEPS_TITLES: frozenset[str] = frozenset({"Run update_steps", "Running update_steps"})
_UPDATE_STEPS_STATUS: dict[str, str] = {
    "done": "completed",
    "completed": "completed",
    "in_progress": "in_progress",
    "pending": "pending",
}
_SUBAGENT_TOOL_NAMES: frozenset[str] = frozenset({"start_subagent", "invoke_subagent", "subagent"})
_SUBAGENT_TITLES: frozenset[str] = frozenset({
    "Running start_subagent",
    "Run start_subagent?",
    "Running invoke_subagent",
    "Run invoke_subagent?",
    "Run invoke_subagent",
})
# agy keeps its own `schedule` call in progress until the wake fires, then replies by itself
# (T3 AntigravityProtocol.ts ANTIGRAVITY_SCHEDULE_TITLES).
_SCHEDULE_TOOL_NAMES: frozenset[str] = frozenset({"schedule"})
_SCHEDULE_TITLES: frozenset[str] = frozenset({"Run schedule", "Running schedule"})
# Post-settle hold (T3 enablePostSettleContinuation / deferFinalizeForBackgroundWork): when
# `session/prompt` ends `end_turn` while a native command, scheduled wake or subagent it started
# still runs, agy goes on with it and replies by itself (permission requests included) with no
# prompt open. The turn stays open until those tools end, then until agy's own reply ends.
# Hard cap on one hold (T3 postSettleCommandHold: 30 minutes), for a lost terminal update.
POST_SETTLE_HOLD_MAX_SECONDS: float = 1800.0
# Quiet after agy's self-started reply closed with its `usage_update` (replyEndsWithUsageUpdate).
POST_SETTLE_REPLY_GRACE_SECONDS: float = 0.75
# Quiet after the last held tool ended with no reply from agy (it may already have said it all).
POST_SETTLE_QUIET_SECONDS: float = 3.0
# Silence allowed inside a self-started reply that has not sent its closing `usage_update` yet
# (T3 ACP_OPEN_REPLY_QUIET_LIMIT).
POST_SETTLE_OPEN_REPLY_QUIET_SECONDS: float = 120.0
# How often a held turn re-checks its tools, quiet timers, cancel and steer.
POST_SETTLE_POLL_SECONDS: float = 0.1
# Tool statuses before a call really started: it has nothing to report after the prompt.
_NOT_STARTED_TOOL_STATUSES: frozenset[str] = frozenset({"", "pending"})
_MAX_IMAGE_PATH_CHARS = 4096
# agy's native image tool; only it may hand back a local ``rawOutput.imagePath`` to attach.
_NATIVE_IMAGE_TOOL = "generate_image"
_NATIVE_IMAGE_TITLE_RE = re.compile(r"(?i)(?<![A-Za-z0-9_])generat(?:e|ing)[ _]image(?![A-Za-z0-9_])")
_MCP_CALL_TOOL_NAMES: frozenset[str] = frozenset({"call_mcp_tool", "mcp_call", "mcp_list"})
# Shell output tail window redacted before the preview is sliced to its budget.
_SHELL_REDACT_WINDOW = 4096

_TRUNCATION_FENCE_OPEN_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_TRUNCATION_MESSAGE_LINE_RE = re.compile(
    r"^\s*(?:[\[\(\*>\s]|note:\s*|warning:\s*)*"
    r"your message was truncated\b[^\n]{0,120}?\b(\d[\d,]*)\s+bytes?\b[^\n]{0,40}$",
    re.IGNORECASE,
)
_TRUNCATION_TAG_LINE_RE = re.compile(
    r"^\s*<truncated\s+(\d[\d,]*)\s+bytes?(?:\s[^>\n]{0,60})?>\s*$",
    re.IGNORECASE,
)
_TRUNCATION_ATTACHED_TAG_RE = re.compile(
    r"(?:\.\.\.\s*|…\s*|(?<![\s`\"']))<truncated\s+(\d[\d,]*)\s+bytes?(?:\s[^>\n]{0,60})?>\s*$",
    re.IGNORECASE,
)


def detect_truncation_notice(text: str, *, include_tag_markers: bool = False) -> str | None:
    """Return a short truncation notice summary when *text* contains an ``agy`` truncation notice.

    Tracks CommonMark fenced code blocks (a fence of ``N >= 3`` backticks/tildes only closes on a
    matching line of ``>= N`` identical characters) so code examples never trigger false positives.
    Set ``include_tag_markers=True`` for ``user_message_chunk`` payloads where ``<truncated N bytes>``
    markers indicate actual user-message clipping; leave ``False`` for assistant replies so models
    quoting tool-output ``<truncated N bytes>`` lines do not trigger noisy warnings.
    """
    if not isinstance(text, str) or not text or "truncated" not in text.lower():
        return None
    fence_char: str | None = None
    fence_len = 0
    for line in text.splitlines():
        if fence_char is None:
            open_match = _TRUNCATION_FENCE_OPEN_RE.match(line)
            if open_match:
                marker, rest = open_match.group(1), open_match.group(2)
                # CommonMark: a backtick info string cannot contain backticks (inline code line).
                if marker[0] == "~" or "`" not in rest:
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue
        else:
            stripped = line.strip()
            if (
                len(stripped) >= fence_len
                and set(stripped) == {fence_char}
            ):
                fence_char = None
                fence_len = 0
            continue
        match = _TRUNCATION_MESSAGE_LINE_RE.match(line)
        if match:
            return f"message truncated ({match.group(1)} bytes)"
        if include_tag_markers:
            match = _TRUNCATION_TAG_LINE_RE.match(line)
            if match:
                return f"<truncated {match.group(1)} bytes>"
    if include_tag_markers and fence_char is None:
        tail = text.rstrip()
        if tail.endswith(">"):
            last_line = tail.rsplit("\n", 1)[-1]
            match = _TRUNCATION_ATTACHED_TAG_RE.search(last_line)
            if match:
                return f"<truncated {match.group(1)} bytes>"
    return None


def _check_refusal_quota_exhausted(
    binary: str,
    settings: PluginSettings,
    model: str | None,
) -> tuple[bool, float | None]:
    """Cross-check live/cached quota when ``stopReason=refusal`` lacks explicit quota text/DB evidence."""
    try:
        snapshot = _quota.fetch_quota_snapshot(
            command=binary,
            settings=settings,
            timeout=5.0,
            max_age=15.0,
        )
    except Exception:
        return False, None
    if snapshot is None:
        return False, None
    active_model = (model or "").strip() or (settings.default_model or "").strip()
    group = _quota.find_group_for_model(snapshot, active_model) if active_model else None
    if group is None:
        if snapshot.groups and all(g.exhausted for g in snapshot.groups):
            group = snapshot.groups[0]
        else:
            return False, None
    if not group.exhausted:
        return False, None
    reset_after: float | None = None
    blocking = group.blocking_bucket()
    if blocking is not None and blocking.reset_time is not None:
        from datetime import UTC, datetime

        delta = (blocking.reset_time - datetime.now(UTC)).total_seconds()
        if delta > 0:
            reset_after = delta
    return True, reset_after


def _is_rejected_thinking_error(exc: ACPError, *, is_alive: bool) -> bool:
    """True when *exc* is an invalid/unsupported ``thought_level`` rejection from ``agy``."""
    if not is_alive or exc.is_auth_required or exc.status_code in (401, 429, 503):
        return False
    if exc.code == -32602:
        return True
    lower = str(exc).lower()
    if "cannot configure acp session before start_session" in lower:
        return False
    return any(
        token in lower
        for token in (
            "invalid param",
            "invalid argument",
            "invalid value",
            "invalid thought",
            "invalid reasoning",
            "invalid effort",
            "unsupported thought",
            "unsupported reasoning",
            "unsupported effort",
            "thought_level",
            "did not apply thought_level",
            "did not advertise a selectable thought_level",
        )
    )


def parse_agy_version(raw: Any) -> tuple[int, int, int] | None:
    """``agentInfo.version`` as ``(major, minor, patch)``; None when missing or unparseable."""
    if not isinstance(raw, str):
        return None
    match = _AGY_VERSION_RE.match(raw.strip())
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def _usage_number(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def sum_segment_usage(segments: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Add the token counters of a steered turn's prompt responses (context fill excluded).

    Live agy 1.5.30 answers a superseded prompt with no usage and reports the whole steered
    turn on the last prompt, so the sum counts each token once; a prompt that ended on its own
    before the steer arrived reports its own tokens, which the sum then adds correctly.
    """
    total: dict[str, Any] = {}
    for group in _SUMMED_USAGE_GROUPS:
        values = [
            num
            for seg in segments
            for num in (_usage_number(extract_usage_fields(seg).get(key)) for key in group)
            if num is not None
        ]
        if values:
            total[group[0]] = sum(values)
    return total


class ACPError(RuntimeError):
    """Error raised by ACP transport, protocol negotiation, or JSON-RPC failure."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        data: Any = None,
        status_code: int | None = None,
    ) -> None:
        raw_message = str(message)
        lower = raw_message.lower()
        is_auth = code == -32000 or "authentication required" in lower or "not logged in" in lower
        if is_auth and "agy login" not in lower:
            raw_message = f"{raw_message} — {_AUTH_LOGIN_HINT}"
            lower = raw_message.lower()

        if status_code is None:
            if is_auth:
                status_code = 401
            elif (
                code == 429
                or "rate limit" in lower
                or "too many requests" in lower
                or "resource_exhausted" in lower
                or "quota" in lower
            ):
                status_code = 429
            elif (
                "connection closed" in lower
                or "acp stream failed" in lower
                or "process is not running" in lower
                or "exited unexpectedly" in lower
            ):
                status_code = 503

        super().__init__(raw_message)
        self.code = code
        self.data = data
        self.status_code = status_code

    @property
    def is_auth_required(self) -> bool:
        lower = str(self).lower()
        return self.code == -32000 or "authentication required" in lower or "not logged in" in lower


class AntigravityTurnOutcomeError(ACPError):
    """An upstream failure ``agy`` reported as a normal turn end.

    Raised for a typed ``stopReason: "refusal"`` (agy's quota exhaustion, not a safety refusal)
    or an error step ending the turn in agy's session log. ``agy_outcome`` names the failure
    (see :class:`agy_session_db.TurnFailure`); the client never rewraps it as a mid-turn error,
    so ``classify_api_error`` can route quota into the plan-limit verdict.
    """

    def __init__(self, failure: _session_db.TurnFailure) -> None:
        super().__init__(failure.message, status_code=failure.status_code)
        self.failure = failure
        self.agy_outcome = failure.kind
        self.retryable = failure.retryable
        self.needs_fresh_session = failure.needs_fresh_session
        self.reset_after_seconds = failure.reset_after_seconds


@dataclass
class TurnCallbacks:
    """Optional streaming callbacks invoked during :meth:`ACPSession.prompt`."""

    on_text_delta: Callable[[str], None] | None = None
    on_reasoning_delta: Callable[[str], None] | None = None
    on_tool_start: Callable[..., None] | None = None
    on_tool_progress: Callable[..., None] | None = None
    on_tool_complete: Callable[..., None] | None = None
    on_plan: Callable[[list[dict[str, Any]]], None] | None = None
    on_usage: Callable[[dict[str, Any]], None] | None = None
    on_keepalive: Callable[[], None] | None = None


@dataclass
class TurnResult:
    """Structured outcome of a single ``session/prompt`` turn."""

    text: str = ""
    reasoning: str = ""
    stop_reason: str = ""
    usage: dict[str, Any] | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    auto_approved: list[str] = field(default_factory=list)
    interrupted: bool = False
    # True when ``prompt()`` gave up after ``CANCEL_GRACE_SECONDS`` without agy answering
    # ``session/cancel``: the ``session/prompt`` may still be running, so the session is unusable.
    cancel_grace_expired: bool = False


def options_flat(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Flatten grouped or flat ACP ``configOptions[].options`` lists."""
    flat: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        if "group" in item and isinstance(item.get("options"), Sequence):
            flat.extend(options_flat(item["options"]))
        else:
            flat.append(dict(item))
    return flat


# Explicitly disabled reasoning: lowered to the model's lowest advertised thought_level.
THINKING_DISABLED = "none"


def clamp_thinking_to_levels(thinking: str | None, available: Sequence[str]) -> str | None:
    """Clamp *thinking* onto *available* levels; ``THINKING_DISABLED`` picks the lowest level."""
    if not thinking or not available:
        return None
    order = REASONING_EFFORTS
    if thinking == THINKING_DISABLED:
        return min(available, key=lambda lv: order.index(lv) if lv in order else len(order))
    if thinking in available:
        return thinking
    if thinking in order:
        idx = order.index(thinking)
        for weaker in reversed(order[:idx]):
            if weaker in available:
                return weaker
    return available[0]


def clamp_thinking_for_session(acp: ACPSession, thinking: str | None) -> str | None:
    """Clamp requested thinking onto the session's live ``thought_level`` choices (``None`` if absent)."""
    if not thinking:
        return None
    opt = acp._find_config_option("thought_level")
    if opt is None:
        return None
    available = [
        str(item["value"]).lower()
        for item in options_flat(opt.get("options") or [])
        if isinstance(item.get("value"), str) and item["value"]
    ]
    return clamp_thinking_to_levels(thinking, available)


def is_secret_elicitation(params: Mapping[str, Any]) -> bool:
    """Return True if an ``elicitation/create`` form appears to request a secret/credential."""
    payload = [
        params.get("requestedSchema") or {},
        params.get("message") or "",
        params.get("title") or "",
    ]
    return bool(SECRET_FIELD_RE.search(json.dumps(payload, default=str)))


def _redact_title_fallback(text: str) -> str:
    redacted = text
    used_hermes = False
    try:
        from agent.redact import redact_sensitive_text

        redacted = redact_sensitive_text(text, force=True)
        used_hermes = True
    except Exception:
        pass
    if used_hermes:
        if "earer" in redacted.lower():
            redacted = _STANDALONE_BEARER_RE.sub("Bearer [REDACTED]", redacted)
        return redacted
    for pattern, repl in _FALLBACK_TITLE_SECRET_PATTERNS:
        redacted = pattern.sub(repl, redacted)
    return redacted


def _extract_tool_name(call: Mapping[str, Any]) -> str:
    meta = call.get("_meta") if isinstance(call.get("_meta"), Mapping) else {}
    candidates: list[Any] = [call.get("name"), call.get("toolName")]
    for value in meta.values():
        if isinstance(value, Mapping):
            candidates.append(value.get("toolName"))
            candidates.append(value.get("name"))
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return " ".join(candidate.split())[:120]
    title = call.get("title")
    if isinstance(title, str) and title.strip():
        return " ".join(_redact_title_fallback(title).split())[:120]
    return "tool"


def _extract_locations(call: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw = call.get("locations")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        path = item.get("path")
        if not isinstance(path, str) or not path.strip():
            continue
        loc: dict[str, Any] = {"path": path.strip()}
        for key in ("line", "endLine", "column"):
            val = item.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                loc[key] = val
        out.append(loc)
    return out


def _format_location_label(loc: Mapping[str, Any]) -> str:
    path = str(loc.get("path") or "").strip()
    if not path:
        return ""
    line = loc.get("line")
    if isinstance(line, int) and not isinstance(line, bool) and line > 0:
        return f"{path}:{line}"
    return path


def _normalize_plan_entries(raw_entries: Sequence[Any]) -> list[dict[str, Any]]:
    """Normalize ACP ``plan`` entries, keeping valid items with non-empty content."""
    entries: list[dict[str, Any]] = []
    for item in raw_entries:
        if not isinstance(item, Mapping):
            continue
        raw_content = item.get("content")
        content = raw_content.strip() if isinstance(raw_content, str) else ""
        if not content:
            continue
        raw_status = item.get("status")
        status = (
            raw_status.strip().lower()
            if isinstance(raw_status, str) and raw_status.strip()
            else "pending"
        )
        entry: dict[str, Any] = {
            "content": content,
            "status": status,
        }
        raw_priority = item.get("priority")
        if isinstance(raw_priority, str) and raw_priority.strip():
            entry["priority"] = raw_priority.strip().lower()
        raw_id = item.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            entry["id"] = raw_id.strip()
        entries.append(entry)
    return entries


def _format_diff_block(
    block: Mapping[str, Any],
    *,
    max_lines: int = _MAX_DIFF_LINES,
    max_chars: int = _MAX_DIFF_CHARS,
) -> str:
    """Format an ACP ``type == "diff"`` content block as a capped unified diff."""
    if not isinstance(block, Mapping) or block.get("type") != "diff":
        return ""
    raw_path = block.get("path")
    path = str(raw_path).strip() if isinstance(raw_path, str) and raw_path.strip() else "file"
    display_path = path.lstrip("/") or path

    raw_old = block.get("oldText") if "oldText" in block else block.get("old_text")
    raw_new = block.get("newText") if "newText" in block else block.get("new_text")
    old_text = "" if raw_old is None else (raw_old if isinstance(raw_old, str) else str(raw_old))
    new_text = "" if raw_new is None else (raw_new if isinstance(raw_new, str) else str(raw_new))

    if old_text == new_text:
        return ""

    if len(old_text) + len(new_text) > _MAX_DIFF_INPUT_BYTES:
        return _DIFF_OMITTED_NOTE

    old_lines = old_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    if len(old_lines) * len(new_lines) > _MAX_DIFF_LINE_PRODUCT:
        return _DIFF_OMITTED_NOTE
    if old_lines and not old_lines[-1].endswith(("\n", "\r")):
        old_lines[-1] = old_lines[-1] + "\n"
    if new_lines and not new_lines[-1].endswith(("\n", "\r")):
        new_lines[-1] = new_lines[-1] + "\n"

    diff_lines = list(
        difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{display_path}",
            tofile=f"b/{display_path}",
            n=3,
        )
    )
    if not diff_lines:
        return ""

    raw_lines = [line.rstrip("\r\n") for line in diff_lines]
    total_lines = len(raw_lines)
    kept: list[str] = []
    char_count = 0
    truncated = False
    notice_reserve = 64

    for idx, line in enumerate(raw_lines):
        if max_lines > 0 and idx >= max_lines:
            truncated = True
            break
        added = len(line) + (1 if kept else 0)
        remaining_after = total_lines - idx - 1
        budget = (max_chars - notice_reserve) if (max_chars > notice_reserve and remaining_after > 0) else max_chars
        if max_chars > 0 and kept and (char_count + added) > budget:
            truncated = True
            break
        if max_chars > 0 and not kept and len(line) > max_chars:
            kept.append(line[: max(0, max_chars - notice_reserve)])
            truncated = True
            break
        kept.append(line)
        char_count += added

    if truncated:
        omitted = max(1, total_lines - len(kept))
        kept.append(f"... [diff truncated: {omitted} more line(s) omitted]")
    return "\n".join(kept)


def _extract_diff_blocks(
    call: Mapping[str, Any],
    *,
    max_lines: int = _MAX_DIFF_LINES,
    max_chars: int = _MAX_DIFF_CHARS,
) -> list[dict[str, str]]:
    """Extract formatted unified diffs from ACP ``content`` blocks of ``type == "diff"``."""
    content = call.get("content")
    if not isinstance(content, list):
        return []
    diffs: list[dict[str, str]] = []
    for item in content:
        if not isinstance(item, Mapping):
            continue
        inner = item.get("content") if isinstance(item.get("content"), Mapping) else item
        if not isinstance(inner, Mapping) or inner.get("type") != "diff":
            continue
        formatted = _format_diff_block(inner, max_lines=max_lines, max_chars=max_chars)
        if not formatted:
            continue
        raw_path = inner.get("path")
        path = str(raw_path).strip() if isinstance(raw_path, str) else ""
        diffs.append({"path": path, "diff": formatted})
    return diffs


def _extract_tool_summary(call: Mapping[str, Any], limit: int = 120) -> str:
    raw = call.get("rawInput") if isinstance(call.get("rawInput"), Mapping) else (
        call.get("args") if isinstance(call.get("args"), Mapping) else {}
    )
    for key in _PREVIEW_KEYS:
        val = raw.get(key)
        if val not in (None, "", []):
            if isinstance(val, list):
                val = val[0] if val else ""
            text = " ".join(str(val).split())
            if text:
                return text[:limit]
    locations = _extract_locations(call)
    if locations:
        loc_label = _format_location_label(locations[0])
        if loc_label:
            return loc_label[:limit]
    title = call.get("title")
    if isinstance(title, str) and title.strip():
        return " ".join(title.split())[:limit]
    return ""


def _shell_output_preview(raw_out: Mapping[str, Any], limit: int) -> str:
    """agy ``run_command`` output (``combinedOutput``/``exitCode``): the output tail + exit code."""
    output = raw_out.get("combinedOutput")
    if not isinstance(output, str):
        output = raw_out.get("combined_output")
    code = raw_out.get("exitCode", raw_out.get("exit_code"))
    has_code = isinstance(code, int) and not isinstance(code, bool)
    if not isinstance(output, str) and not has_code:
        return ""
    suffix = f"[exit {code}]" if has_code else ""
    text = " ".join(output.split()) if isinstance(output, str) else ""
    if text:
        # Redact a bounded suffix window BEFORE tail-slicing, so a prefix-anchored secret
        # (``Authorization: Bearer …``, ``API_KEY=…``, ``https://user:pass@host``) that
        # straddles the slice boundary can never leak its raw tail.
        text = " ".join(_redact_title_fallback(text[-_SHELL_REDACT_WINDOW:]).split())
    budget = max(1, limit - (len(suffix) + 1 if suffix else 0))
    if len(text) > budget:
        text = "…" + text[-(budget - 1):].lstrip()
    return " ".join(part for part in (text, suffix) if part)


def _is_native_generate_image_call(call: Mapping[str, Any]) -> bool:
    """True only for agy's own ``generate_image`` tool, never an MCP tool or server call."""
    if str(call.get("kind") or "").strip().lower() == "mcp":
        return False
    raw_input = call.get("rawInput") if isinstance(call.get("rawInput"), Mapping) else call.get("args")
    if isinstance(raw_input, Mapping) and any(
        key in raw_input for key in ("ServerName", "serverName", "server_name", "ToolName", "toolName")
    ):
        return False
    meta = call.get("_meta") if isinstance(call.get("_meta"), Mapping) else {}
    names: list[str] = []
    for candidate in (call.get("name"), call.get("toolName"), *(
        value.get(key) for value in meta.values() if isinstance(value, Mapping) for key in ("toolName", "name")
    )):
        if isinstance(candidate, str) and candidate.strip():
            names.append(candidate.strip().lower())
    if any(name.startswith(("mcp_", "mcp:", "mcp__")) or name in _MCP_CALL_TOOL_NAMES for name in names):
        return False
    if _NATIVE_IMAGE_TOOL in names:
        return True
    title = call.get("title")
    return isinstance(title, str) and bool(_NATIVE_IMAGE_TITLE_RE.search(title))


def _native_image_path(call: Mapping[str, Any]) -> str:
    """A local ``rawOutput.imagePath`` from agy's native ``generate_image`` ("" when absent/remote).

    Only the path's shape is checked here; the client validates the file before attaching it.
    Any other tool (an MCP tool included) returning ``rawOutput.imagePath`` is never attached.
    """
    if not _is_native_generate_image_call(call):
        return ""
    raw_out = call.get("rawOutput")
    if not isinstance(raw_out, Mapping):
        return ""
    raw = raw_out.get("imagePath")
    if not isinstance(raw, str) or not raw.strip() or len(raw) > _MAX_IMAGE_PATH_CHARS:
        return ""
    path = raw.strip()
    if path.lower().startswith("file://"):
        parsed = urllib_parse.urlsplit(path)
        if parsed.netloc not in ("", "localhost"):
            return ""
        path = urllib_parse.unquote(parsed.path or "")
        if os.name == "nt" and re.match(r"^/[A-Za-z]:[/\\]", path):
            path = path[1:]
    elif re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", path) and not re.match(r"^[A-Za-z]:[/\\]", path):
        return ""
    if not path or path.startswith(("\\\\", "//")) or not os.path.isabs(path):
        return ""
    return path


def _is_update_steps_call(call: Mapping[str, Any]) -> bool:
    kind = call.get("kind")
    if kind not in (None, "", "other"):
        return False
    return call.get("name") == _UPDATE_STEPS_TOOL or call.get("title") in _UPDATE_STEPS_TITLES


def _update_steps_plan_entries(call: Mapping[str, Any]) -> list[dict[str, Any]] | None:
    """ACP ``plan`` entries from an ``update_steps`` call's ``steps[{title, status}]`` (None if absent)."""
    raw_input = call.get("rawInput") if isinstance(call.get("rawInput"), Mapping) else call.get("args")
    if not isinstance(raw_input, Mapping) or not isinstance(raw_input.get("steps"), list):
        return None
    entries: list[dict[str, Any]] = []
    for step in raw_input["steps"]:
        if not isinstance(step, Mapping) or not isinstance(step.get("title"), str):
            continue
        raw_status = step.get("status")
        status = (
            _UPDATE_STEPS_STATUS.get(raw_status.strip().lower(), raw_status.strip().lower())
            if isinstance(raw_status, str) and raw_status.strip()
            else "pending"
        )
        entries.append({"content": step["title"], "status": status, "priority": "medium"})
    return entries


def _is_long_running_tool(call: Mapping[str, Any]) -> bool:
    """A native command (not a daemon), scheduled wake or subagent call that may outlive its prompt.

    The turn waits on it while it runs (inactivity pause) and holds open after ``end_turn``
    while it is still running (post-settle hold); a daemon may never finish, so it does neither.
    """
    if call.get("title") in _SCHEDULE_TITLES or call.get("name") in _SCHEDULE_TOOL_NAMES:
        return True
    kind = call.get("kind")
    raw_input = call.get("rawInput") if isinstance(call.get("rawInput"), Mapping) else call.get("args")
    if kind == "execute":
        return not (
            isinstance(raw_input, Mapping)
            and (raw_input.get("IsDaemon") is True or raw_input.get("isDaemon") is True)
        )
    if kind not in (None, "", "other"):
        return False
    return call.get("name") in _SUBAGENT_TOOL_NAMES or call.get("title") in _SUBAGENT_TITLES


def is_interaction_request(call: Mapping[str, Any]) -> bool:
    """True for agy's multiple-choice user question riding on ``session/request_permission``."""
    call_id = call.get("toolCallId")
    return isinstance(call_id, str) and call_id.startswith(INTERACTION_TOOL_CALL_PREFIX)


def _bounded_question_text(text: str, limit: int) -> str:
    cleaned = " ".join(re.sub(r"[\x00-\x1f\x7f]", " ", text).split())
    return cleaned if len(cleaned) <= limit else cleaned[: limit - 1].rstrip() + "…"


def extract_interaction_question(
    call: Mapping[str, Any],
    options: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """``{"id", "question", "options": [{"optionId", "label"}]}`` for an agy question, or None.

    Mirrors T3 Code's ``extractAntigravityUserInputQuestion``: the question is the tool call's
    title, each option's label its name (or id); options need unique non-empty ids. Labels are
    sanitized (control chars, length, redaction) and made unique so an answer maps back to one id.
    """
    if not is_interaction_request(call) or not options:
        return None
    seen_ids: set[str] = set()
    labels_seen: dict[str, int] = {}
    out_options: list[dict[str, str]] = []
    for opt in options:
        option_id = opt.get("optionId")
        if not isinstance(option_id, str) or not option_id.strip() or option_id in seen_ids:
            return None
        seen_ids.add(option_id)
        raw_name = opt.get("name")
        name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else option_id
        label = _bounded_question_text(_redact_title_fallback(name), _QUESTION_LABEL_LIMIT) or option_id
        count = labels_seen.get(label, 0) + 1
        labels_seen[label] = count
        if count > 1:
            label = f"{label} ({count})"
        out_options.append({"optionId": option_id, "label": label})
    raw_title = call.get("title")
    title = raw_title.strip() if isinstance(raw_title, str) and raw_title.strip() else "Choose an option."
    return {
        "id": str(call.get("toolCallId")),
        "question": _bounded_question_text(_redact_title_fallback(title), _QUESTION_TEXT_LIMIT),
        "options": out_options,
    }


def _extract_result_preview(
    call: Mapping[str, Any],
    limit: int = 200,
    *,
    diffs: Sequence[Mapping[str, Any]] | None = None,
    include_diffs: bool = True,
) -> str:
    content = call.get("content")
    if include_diffs:
        diff_parts: list[str] = []
        text_parts: list[str] = []
        if diffs is not None:
            for entry in diffs:
                if isinstance(entry, Mapping):
                    formatted = entry.get("diff")
                    if isinstance(formatted, str) and formatted:
                        diff_parts.append(formatted)
            if isinstance(content, list):
                for item in content:
                    if not isinstance(item, Mapping):
                        continue
                    inner = item.get("content") if isinstance(item.get("content"), Mapping) else item
                    if not isinstance(inner, Mapping) or inner.get("type") == "diff":
                        continue
                    if isinstance(inner.get("text"), str) and inner["text"].strip():
                        text_parts.append(inner["text"].strip())
        elif isinstance(content, list):
            for item in content:
                if not isinstance(item, Mapping):
                    continue
                inner = item.get("content") if isinstance(item.get("content"), Mapping) else item
                if not isinstance(inner, Mapping):
                    continue
                if inner.get("type") == "diff":
                    formatted = _format_diff_block(inner)
                    if formatted:
                        diff_parts.append(formatted)
                elif isinstance(inner.get("text"), str) and inner["text"].strip():
                    text_parts.append(inner["text"].strip())
        if diff_parts:
            combined = "\n\n".join([*text_parts, *diff_parts])
            if len(combined) > _MAX_DIFF_CHARS:
                suffix = "\n... [diff truncated]"
                combined = combined[: max(0, _MAX_DIFF_CHARS - len(suffix))].rstrip() + suffix
            return combined

    raw_out = call.get("rawOutput")
    if isinstance(raw_out, str) and raw_out.strip():
        return " ".join(raw_out.split())[:limit]
    if isinstance(raw_out, Mapping):
        shell_preview = _shell_output_preview(raw_out, limit)
        if shell_preview:
            return shell_preview
        for key in ("output", "text", "message", "error", "stdout", "result"):
            val = raw_out.get(key)
            if isinstance(val, str) and val.strip():
                return " ".join(val.split())[:limit]
        with suppress(Exception):
            return json.dumps(raw_out, ensure_ascii=False)[:limit]

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, Mapping):
                continue
            inner = item.get("content") if isinstance(item.get("content"), Mapping) else item
            if isinstance(inner, Mapping) and inner.get("type") != "diff" and isinstance(inner.get("text"), str):
                parts.append(inner["text"])
        if parts:
            return " ".join(" ".join(parts).split())[:limit]
    elif isinstance(content, str) and content.strip():
        return " ".join(content.split())[:limit]
    return ""


def _extract_progress_text(
    update: Mapping[str, Any],
    existing: Mapping[str, Any],
    limit: int = 160,
) -> str:
    """Build a compact single-line progress message for an intermediate tool update."""
    if update.get("content") is not None or update.get("rawOutput") is not None:
        raw_preview = _extract_result_preview(update, limit=limit, include_diffs=False)
        if raw_preview:
            return " ".join(raw_preview.split())[:limit]
    title = update.get("title")
    if isinstance(title, str) and title.strip():
        return " ".join(title.split())[:limit]
    locations = _extract_locations(update)
    if locations:
        loc_label = _format_location_label(locations[0])
        if loc_label:
            return loc_label[:limit]
    if isinstance(update.get("rawInput"), Mapping) or isinstance(update.get("args"), Mapping):
        summary = _extract_tool_summary(existing, limit=limit)
        if summary:
            return summary
    for key in ("message", "statusMessage", "detail"):
        val = update.get(key)
        if isinstance(val, str) and val.strip():
            return " ".join(val.split())[:limit]
    return ""


def _build_tool_call_meta(
    existing: Mapping[str, Any],
    *,
    update: Mapping[str, Any] | None = None,
    status: str = "",
    include_diffs: bool = False,
    diffs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    raw_input = existing.get("rawInput") if isinstance(existing.get("rawInput"), Mapping) else (
        existing.get("args") if isinstance(existing.get("args"), Mapping) else {}
    )
    resolved_diffs: list[dict[str, str]]
    if diffs is not None:
        resolved_diffs = [dict(d) for d in diffs if isinstance(d, Mapping)]
    elif include_diffs:
        resolved_diffs = _extract_diff_blocks(existing)
    else:
        resolved_diffs = []
    meta: dict[str, Any] = {
        "raw_input": dict(raw_input),
        "locations": _extract_locations(existing),
        "title": existing.get("title") if isinstance(existing.get("title"), str) else "",
        "kind": existing.get("kind") if isinstance(existing.get("kind"), str) else "",
        "status": status,
        "diffs": resolved_diffs,
    }
    if isinstance(update, Mapping):
        for key in ("progress", "total", "percent"):
            val = update.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                meta[key] = val
    image_path = _native_image_path(existing)
    if image_path:
        meta["image_path"] = image_path
    return meta


def _accepts_positional_arity(callback: Callable[..., Any], target_arity: int) -> bool:
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        return False
    positional = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return True
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            positional += 1
    return positional >= target_arity


def _safe_invoke(callback: Callable[..., Any] | None, *args: Any) -> None:
    if callback is None:
        return
    with suppress(Exception):
        callback(*args)


def _safe_invoke_with_optional_meta(
    callback: Callable[..., Any] | None,
    base_args: tuple[Any, ...],
    meta: dict[str, Any],
) -> None:
    if callback is None:
        return
    with suppress(Exception):
        if _accepts_positional_arity(callback, len(base_args) + 1):
            callback(*base_args, meta)
        else:
            callback(*base_args)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class _TurnState:
    """Mutable per-turn accumulator active while ``session/prompt`` is in flight."""

    def __init__(self, callbacks: TurnCallbacks) -> None:
        self.callbacks = callbacks
        self.text_parts: list[str] = []
        self.segment_text_parts: list[str] = []
        self.reset_segment_on_next_text: bool = False
        self.reasoning_parts: list[str] = []
        self.last_message_id: str | None = None
        self.tool_calls: dict[str, dict[str, Any]] = {}
        self.started_tools: set[str] = set()
        self.completed_tools: set[str] = set()
        self.last_tool_progress: dict[str, tuple[str, Any, Any, Any]] = {}
        self.auto_approved: list[str] = []
        self.usage: dict[str, Any] = {}
        self.cancelled: bool = False
        self.cancelled_at: float | None = None
        # Open native command/subagent tool calls (pause the inactivity timeout, bounded).
        self.open_long_tools: set[str] = set()
        # update_steps calls, translated into on_plan updates instead of tool cards.
        self.update_steps_calls: set[str] = set()
        # Post-settle hold: set while the last prompt has ended but a tool it started still runs.
        self.post_settle: bool = False
        self.post_settle_last_update_at: float = 0.0
        # agy's self-started reply streamed output and its closing usage_update has not come.
        self.post_settle_reply_open: bool = False
        self.post_settle_output_at: float | None = None
        self.post_settle_usage_at: float | None = None
        self.post_settle_usage: dict[str, Any] = {}
        self.long_tool_done_at: float | None = None
        self.truncation_warned: bool = False

    def held_tools(self) -> list[str]:
        """Open command/schedule/subagent calls that really started (they outlive the prompt)."""
        return [
            call_id
            for call_id in self.open_long_tools
            if str((self.tool_calls.get(call_id) or {}).get("status") or "").lower()
            not in _NOT_STARTED_TOOL_STATUSES
        ]


@dataclass
class _PromptRpc:
    """One ``session/prompt`` RPC of a running turn (a steer carries its text for requeue)."""

    rid: int
    fut: asyncio.Future[dict[str, Any]]
    steer_text: str | None = None
    # Sent during a post-settle hold: no running prompt it supersedes, so an error is a refusal.
    after_settle: bool = False


def _prompt_response_usage(result: Mapping[str, Any]) -> dict[str, Any]:
    """A ``session/prompt`` response's usage merged with its ``_meta.antigravity.turnUsage``."""
    usage: dict[str, Any] = {}
    resp_usage = result.get("usage")
    if isinstance(resp_usage, Mapping):
        merge_usage_fields(usage, resp_usage)
    meta = result.get("_meta")
    ag_meta = meta.get("antigravity") if isinstance(meta, Mapping) else None
    turn_meta_usage = ag_meta.get("turnUsage") if isinstance(ag_meta, Mapping) else None
    if isinstance(turn_meta_usage, Mapping):
        merge_usage_fields(usage, turn_meta_usage)
    return usage


class ACPSession:
    """Persistent stateful JSON-RPC 2.0 ACP client driving one ``agy acp`` subprocess."""

    def __init__(
        self,
        binary: str,
        settings: PluginSettings | None = None,
        *,
        cwd: str | Path | None = None,
        temp_dir: str | Path | None = None,
        extra_args: tuple[str, ...] | None = None,
        auto_permission: PermissionHandler | None = None,
        interactive_permission: PermissionHandler | None = None,
        elicitation_handler: ElicitationHandler | None = None,
        question_handler: QuestionHandler | None = None,
        client_name: str = "hermes-antigravity-acp",
        client_title: str = "Hermes Antigravity ACP",
        client_version: str = PLUGIN_VERSION,
    ) -> None:
        self.binary = str(binary)
        self.settings = settings or PluginSettings()
        self.cwd = str(cwd) if cwd is not None else os.getcwd()
        self.temp_dir = str(temp_dir) if temp_dir is not None else None
        self.extra_args = extra_args
        self.auto_permission = auto_permission
        self.interactive_permission = interactive_permission
        self.elicitation_handler = elicitation_handler
        self.question_handler = question_handler
        self.client_name = client_name
        self.client_title = client_title
        self.client_version = client_version

        self.proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._request_tasks: set[asyncio.Task[None]] = set()
        self._waiters: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._write_lock = asyncio.Lock()
        self._interaction_lock = asyncio.Lock()
        self._counter = 0

        self.protocol_version: int | None = None
        self.agent_capabilities: dict[str, Any] = {}
        self.agent_info: dict[str, Any] = {}
        self.auth_methods: list[dict[str, Any]] = []

        self.session_id: str | None = None
        self.session_state: dict[str, Any] = {}
        self.config_options: list[dict[str, Any]] = []
        self.available_models: list[dict[str, Any]] = []
        self.available_commands: set[str] | None = None
        self.tier: Any = None
        self.context_window_size: int | None = None
        self.context_used: int | None = None
        self.usage: dict[str, Any] | None = None

        self._replaying = False
        self._pending_first_prompt: str | None = None
        self._turn: _TurnState | None = None
        self._turn_cancelled = False
        self._cancel_sent_for_turn = False
        self._pending_interactions: dict[Any, tuple[str, asyncio.Future[None]]] = {}
        self._answered_requests: set[Any] = set()
        self._waiting_for_user_count = 0
        self._last_activity = time.monotonic()
        self._closing = False
        self._closed = False
        self._failed = False

    @property
    def is_alive(self) -> bool:
        return (
            not self._closed
            and not self._failed
            and self.proc is not None
            and self.proc.returncode is None
        )

    @property
    def waiting_for_user(self) -> bool:
        return self._waiting_for_user_count > 0

    @property
    def supports_images(self) -> bool:
        prompt_caps = self.agent_capabilities.get("promptCapabilities")
        return isinstance(prompt_caps, Mapping) and prompt_caps.get("image") is True

    @property
    def supports_audio(self) -> bool:
        prompt_caps = self.agent_capabilities.get("promptCapabilities")
        return isinstance(prompt_caps, Mapping) and prompt_caps.get("audio") is True

    @property
    def supports_embedded_context(self) -> bool:
        prompt_caps = self.agent_capabilities.get("promptCapabilities")
        return isinstance(prompt_caps, Mapping) and prompt_caps.get("embeddedContext") is True

    @property
    def agy_version(self) -> tuple[int, int, int] | None:
        return parse_agy_version(self.agent_info.get("version"))

    @property
    def supports_prompt_steer(self) -> bool:
        """True when agy (>= 1.5.0) steers a running turn with a concurrent ``session/prompt``."""
        version = self.agy_version
        return version is not None and version >= PROMPT_STEER_MIN_VERSION

    @property
    def supports_system_append(self) -> bool:
        meta = self.agent_capabilities.get("_meta")
        if not isinstance(meta, Mapping):
            return False
        ag = meta.get("antigravity")
        if not isinstance(ag, Mapping):
            return False
        sp = ag.get("systemPrompt")
        return isinstance(sp, Mapping) and sp.get("append") is True

    def _session_capabilities(self) -> Mapping[str, Any]:
        sc = self.agent_capabilities.get("sessionCapabilities")
        if not isinstance(sc, Mapping):
            sc = self.agent_capabilities.get("session_capabilities")
        return sc if isinstance(sc, Mapping) else {}

    @property
    def supports_additional_directories(self) -> bool:
        sc = self._session_capabilities()
        if "additionalDirectories" not in sc:
            return False
        val = sc.get("additionalDirectories")
        return val is not False and val is not None

    @property
    def supports_fork(self) -> bool:
        sc = self._session_capabilities()
        if "fork" not in sc:
            return False
        val = sc.get("fork")
        return val is not False and val is not None

    @property
    def supports_close(self) -> bool:
        sc = self._session_capabilities()
        if "close" not in sc:
            return False
        val = sc.get("close")
        return val is not False and val is not None

    @property
    def selected_model(self) -> str | None:
        current = {
            (o.get("category") or o.get("id")): o.get("currentValue")
            for o in self.config_options
            if isinstance(o, Mapping)
        }
        base = current.get("model")
        effort = next((current.get(k) for k in _THOUGHT_LEVEL_IDS if current.get(k)), None)
        full_ids = [
            o["modelId"]
            for o in self.available_models
            if isinstance(o, Mapping) and isinstance(o.get("modelId"), str)
        ]
        if base and effort:
            combined = f"{base}-{effort}"
            if combined in full_ids:
                return combined
        if isinstance(base, str) and base:
            return base
        models_block = self.session_state.get("models")
        if isinstance(models_block, Mapping) and isinstance(models_block.get("currentModelId"), str):
            return models_block["currentModelId"]
        return None

    @property
    def selected_thinking(self) -> str:
        for opt in self.config_options:
            if not isinstance(opt, Mapping):
                continue
            if opt.get("category") == "thought_level" or opt.get("id") in _THOUGHT_LEVEL_IDS:
                val = opt.get("currentValue")
                return str(val) if val is not None else ""
        return ""

    @property
    def selected_mode(self) -> str:
        for opt in self.config_options:
            if not isinstance(opt, Mapping):
                continue
            if opt.get("category") == "mode" or opt.get("id") == "mode":
                val = opt.get("currentValue")
                return str(val) if val is not None else ""
        modes_block = self.session_state.get("modes")
        if isinstance(modes_block, Mapping) and isinstance(modes_block.get("currentModeId"), str):
            return modes_block["currentModeId"]
        return ""

    @property
    def current_mode(self) -> str:
        """Return the active ACP session permission mode."""
        return self.selected_mode

    def touch_activity(self) -> None:
        self._last_activity = time.monotonic()
        if self._turn is not None and self._turn.post_settle:
            # A fast/auto-approved interaction during a hold is activity for its quiet timer.
            self._turn.post_settle_last_update_at = self._last_activity

    @property
    def agy_data_root(self) -> Path:
        """agy's native data dir for this session's ``--gemini-dir`` (session logs live below it)."""
        return _session_db.resolve_agy_data_root(self.settings.gemini_dir)

    async def _send(self, payload: Mapping[str, Any]) -> None:
        if self.proc is None or self.proc.returncode is not None or self.proc.stdin is None:
            raise ACPError("Antigravity process is not running", status_code=503)
        line = (json.dumps({"jsonrpc": "2.0", **payload}, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            if self.proc is None or self.proc.returncode is not None or self.proc.stdin is None:
                raise ACPError("Antigravity process is not running", status_code=503)
            self.proc.stdin.write(line)
            await self.proc.stdin.drain()

    async def request(
        self,
        method: str,
        params: Mapping[str, Any],
        timeout: float | None = 60.0,
    ) -> dict[str, Any]:
        self._counter += 1
        rid = self._counter
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._waiters[rid] = fut
        try:
            await self._send({"id": rid, "method": method, "params": dict(params)})
            if timeout is not None:
                return await asyncio.wait_for(fut, timeout=timeout)
            return await fut
        finally:
            self._waiters.pop(rid, None)

    async def open(
        self,
        cwd: str | Path | None = None,
        timeout: float = 30.0,
    ) -> dict[str, Any]:
        """Spawn ``agy acp``, start stdio loops, and complete ACP ``initialize``."""
        if self.proc is not None and self.proc.returncode is None:
            raise ACPError("ACPSession is already open")

        self._closing = False
        self._closed = False
        self._failed = False
        launch_cwd = str(cwd) if cwd is not None else self.cwd
        self.cwd = launch_cwd

        effective_extra = self.extra_args if self.extra_args is not None else resolve_extra_args()
        argv = build_agy_argv(self.binary, self.settings, extra_args=effective_extra)
        env = build_clean_agy_env(gemini_dir=self.settings.gemini_dir, temp_dir=self.temp_dir)

        self.proc = await spawn_agy_process(argv, cwd=launch_cwd, env=env)
        self._reader_task = asyncio.create_task(self._read_loop(), name="acp-reader")
        self._stderr_task = asyncio.create_task(self._drain_stderr(), name="acp-stderr")

        try:
            result = await self.request(
                "initialize",
                {
                    "protocolVersion": 2,
                    "clientInfo": {
                        "name": self.client_name,
                        "title": self.client_title,
                        "version": self.client_version,
                    },
                    "clientCapabilities": {
                        "elicitation": {"form": {}},
                    },
                },
                timeout=timeout,
            )
            proto = result.get("protocolVersion")
            if proto not in (1, 2):
                raise ACPError(f"Unsupported ACP protocol version: {proto!r}")
            self.protocol_version = proto
            self.agent_capabilities = dict(result.get("agentCapabilities") or {})
            self.agent_info = dict(result.get("agentInfo") or {})
            raw_auth = result.get("authMethods")
            self.auth_methods = list(raw_auth) if isinstance(raw_auth, list) else []
            self.touch_activity()
            return result
        except BaseException:
            await self.close()
            raise

    async def _drain_stderr(self) -> None:
        # Drain stderr silently without storing or logging (native diagnostics may include auth URLs).
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        with suppress(asyncio.CancelledError, OSError):
            while await proc.stderr.read(8192):
                pass

    async def _read_loop(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        non_json_run = 0
        try:
            while line := await proc.stdout.readline():
                if not line.strip():
                    continue
                try:
                    msg = json.loads(line)
                except ValueError:
                    # A stray native diagnostic on stdout: skip it (never log its content,
                    # which may carry auth URLs) unless the stream is persistently garbage.
                    non_json_run += 1
                    logger.debug(
                        "antigravity-acp: skipped a non-JSON agy stdout line (%d bytes, %d in a row)",
                        len(line),
                        non_json_run,
                    )
                    if non_json_run > MAX_CONSECUTIVE_NON_JSON_LINES:
                        raise
                    continue
                non_json_run = 0
                if not isinstance(msg, dict):
                    continue
                if "id" in msg and "method" not in msg:
                    self._handle_response(msg)
                elif "id" in msg and "method" in msg:
                    self.touch_activity()
                    task = asyncio.create_task(self._handle_server_request(msg))
                    self._request_tasks.add(task)
                    task.add_done_callback(self._request_tasks.discard)
                elif msg.get("method") == "session/update":
                    self._handle_session_update(msg.get("params") or {})
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._failed = True
            self._fail_waiters(ACPError(f"ACP stream failed: {type(exc).__name__}", status_code=503))
            with suppress(Exception):
                while await proc.stdout.read(8192):
                    pass
        finally:
            self._failed = True
            if not self._closing and not self._closed:
                self._fail_waiters(ACPError("Antigravity ACP connection closed", status_code=503))

    def _handle_response(self, msg: Mapping[str, Any]) -> None:
        rid = msg.get("id")
        fut = self._waiters.get(rid)
        if fut is None or fut.done():
            return
        if "error" in msg:
            err = msg.get("error")
            if isinstance(err, Mapping):
                code = err.get("code") if isinstance(err.get("code"), int) else None
                message = str(err.get("message") or f"Antigravity RPC error (code {code})")
                data = err.get("data")
            else:
                code, message, data = None, str(err or "Antigravity RPC error"), None
            fut.set_exception(ACPError(message, code=code, data=data))
        else:
            res = msg.get("result")
            fut.set_result(dict(res) if isinstance(res, Mapping) else {})

    def _fail_waiters(self, exc: ACPError) -> None:
        for fut in list(self._waiters.values()):
            if not fut.done():
                fut.set_exception(exc)

    def _observe_thinking_levels(self) -> None:
        """Record the current model's advertised ``thought_level`` values (``()`` when absent)."""
        model_opt = self._find_config_option("model")
        model_id = model_opt.get("currentValue") if model_opt is not None else None
        if not isinstance(model_id, str) or not model_id:
            return
        thought_opt = self._find_config_option("thought_level")
        levels = (
            [item.get("value") for item in options_flat(thought_opt.get("options") or [])]
            if thought_opt is not None
            else []
        )
        with suppress(Exception):
            record_observed_thinking_levels(model_id, levels)

    def _clear_cached_context_window(self) -> None:
        """Clear cached context window size when the session switches models."""
        self.context_window_size = None
        if isinstance(self.usage, dict):
            self.usage.pop("size", None)
            if not self.usage:
                self.usage = None

    def _record_session_context_usage(self, usage_fields: Mapping[str, Any]) -> None:
        raw_size = usage_fields.get("size")
        if isinstance(raw_size, (int, float)) and not isinstance(raw_size, bool) and int(raw_size) > 0:
            self.context_window_size = int(raw_size)
        raw_used = usage_fields.get("used")
        if isinstance(raw_used, (int, float)) and not isinstance(raw_used, bool) and int(raw_used) >= 0:
            self.context_used = int(raw_used)
        session_ctx: dict[str, Any] = {}
        if self.context_used is not None:
            session_ctx["used"] = self.context_used
        if self.context_window_size is not None:
            session_ctx["size"] = self.context_window_size
        if session_ctx:
            self.usage = session_ctx

    def _handle_session_update(self, params: Mapping[str, Any]) -> None:
        if not isinstance(params, Mapping):
            return
        update = params.get("update")
        if not isinstance(update, Mapping):
            return
        kind = update.get("sessionUpdate")
        sid = params.get("sessionId")
        if sid != self.session_id and not (self.session_id is None and kind in _STATE_UPDATES):
            return

        self.touch_activity()

        if kind == "available_commands_update":
            cmds = update.get("availableCommands")
            if isinstance(cmds, list):
                self.available_commands = {
                    str(c["name"])
                    for c in cmds
                    if isinstance(c, Mapping) and c.get("name")
                }
            return

        if kind == "config_option_update":
            opts = update.get("configOptions")
            if isinstance(opts, list):
                prev_model_opt = self._find_config_option("model")
                prev_model_val = prev_model_opt.get("currentValue") if prev_model_opt is not None else None
                self.config_options = list(opts)
                self._observe_thinking_levels()
                new_model_opt = self._find_config_option("model")
                new_model_val = new_model_opt.get("currentValue") if new_model_opt is not None else None
                if (
                    prev_model_val is not None
                    and new_model_val is not None
                    and new_model_val != prev_model_val
                ):
                    self._clear_cached_context_window()
            return

        if kind == "current_mode_update":
            new_mode = update.get("currentModeId") or update.get("modeId")
            if isinstance(new_mode, str) and new_mode:
                modes_block = self.session_state.get("modes")
                if isinstance(modes_block, dict):
                    modes_block["currentModeId"] = new_mode
                for opt in self.config_options:
                    if isinstance(opt, dict) and (opt.get("category") == "mode" or opt.get("id") == "mode"):
                        opt["currentValue"] = new_mode
            return

        if kind == "usage_update":
            usage_payload = extract_usage_fields(update)
            if usage_payload:
                self._record_session_context_usage(usage_payload)
                if self._turn is not None and not self._replaying:
                    merge_usage_fields(self._turn.usage, usage_payload)
                    if self._turn.post_settle:
                        # Closes agy's self-started reply (replyEndsWithUsageUpdate).
                        now = time.monotonic()
                        merge_usage_fields(self._turn.post_settle_usage, usage_payload)
                        self._turn.post_settle_reply_open = False
                        self._turn.post_settle_usage_at = now
                        self._turn.post_settle_last_update_at = now
                    _safe_invoke(self._turn.callbacks.on_usage, dict(usage_payload))
            return

        if self._turn is None and not self._replaying:
            # A turn held for background work keeps self._turn; this is output after it ended.
            logger.info(
                "antigravity-acp: session update %r arrived after the turn settled (dropped)",
                str(kind)[:64],
            )
            return
        if self._replaying or self._turn is None or self._turn.cancelled:
            return

        turn = self._turn
        if turn.post_settle:
            turn.post_settle_last_update_at = time.monotonic()
            if kind in ("agent_message_chunk", "agent_thought_chunk", "plan", "tool_call"):
                # agy streams a reply of its own; its usage_update ends it.
                turn.post_settle_reply_open = True
                turn.post_settle_output_at = turn.post_settle_last_update_at
        if kind == "user_message_chunk":
            content = update.get("content")
            if isinstance(content, Mapping) and content.get("type") == "text":
                text = content.get("text")
                if isinstance(text, str) and text and not turn.truncation_warned:
                    notice = detect_truncation_notice(text, include_tag_markers=True)
                    if notice is not None:
                        turn.truncation_warned = True
                        logger.warning("antigravity-acp: agy reported message truncation (%s)", notice)
            return

        if kind == "agent_message_chunk":
            content = update.get("content")
            if isinstance(content, Mapping) and content.get("type") == "text":
                text = content.get("text")
                if isinstance(text, str) and text:
                    msg_id = update.get("messageId")
                    if (
                        isinstance(msg_id, str)
                        and msg_id
                        and turn.last_message_id
                        and msg_id != turn.last_message_id
                        and turn.text_parts
                    ):
                        prev = turn.text_parts[-1]
                        if prev and not prev[-1].isspace() and not text[0].isspace():
                            turn.text_parts.append("\n\n")
                            _safe_invoke(turn.callbacks.on_text_delta, "\n\n")
                        turn.segment_text_parts.clear()
                        turn.reset_segment_on_next_text = False
                    elif turn.reset_segment_on_next_text:
                        turn.segment_text_parts.clear()
                        turn.reset_segment_on_next_text = False
                    if isinstance(msg_id, str) and msg_id:
                        turn.last_message_id = msg_id
                    turn.text_parts.append(text)
                    turn.segment_text_parts.append(text)
                    _safe_invoke(turn.callbacks.on_text_delta, text)
            return

        if kind == "agent_thought_chunk":
            content = update.get("content")
            thought = ""
            if isinstance(content, Mapping) and isinstance(content.get("text"), str):
                thought = content["text"]
            elif isinstance(update.get("text"), str):
                thought = update["text"]
            if thought:
                turn.reasoning_parts.append(thought)
                _safe_invoke(turn.callbacks.on_reasoning_delta, thought)
            return

        if kind == "plan":
            raw_entries = update.get("entries")
            if isinstance(raw_entries, list):
                normalized_entries = _normalize_plan_entries(raw_entries)
                if normalized_entries or not raw_entries:
                    _safe_invoke(turn.callbacks.on_plan, normalized_entries)
            return

        if kind in ("tool_call", "tool_call_update"):
            turn.reset_segment_on_next_text = True
            self._handle_tool_update(turn, kind, update)

    def _handle_tool_update(
        self,
        turn: _TurnState,
        kind: str,
        update: Mapping[str, Any],
    ) -> None:
        call_id = update.get("toolCallId")
        if not isinstance(call_id, str) or not call_id:
            return

        existing = turn.tool_calls.get(call_id)
        if existing is None:
            existing = {"id": call_id}
            turn.tool_calls[call_id] = existing
            while len(turn.tool_calls) > _MAX_TRACKED_TOOL_CALLS:
                evicted_id = next(iter(turn.tool_calls))
                turn.tool_calls.pop(evicted_id, None)
                turn.last_tool_progress.pop(evicted_id, None)
                turn.open_long_tools.discard(evicted_id)
                turn.update_steps_calls.discard(evicted_id)

        for field_name, value in update.items():
            if value is None:
                continue
            if field_name in ("rawInput", "args") and isinstance(value, Mapping):
                if isinstance(existing.get(field_name), Mapping):
                    existing[field_name] = {**existing[field_name], **value}
                elif value or field_name not in existing:
                    existing[field_name] = dict(value)
            elif field_name == "locations":
                if isinstance(value, list) and value:
                    existing["locations"] = [dict(loc) for loc in value if isinstance(loc, Mapping)]
            elif field_name in ("title", "kind", "name", "toolName"):
                if isinstance(value, str) and value.strip():
                    existing[field_name] = value
            elif field_name == "content":
                if (isinstance(value, list) and value) or (isinstance(value, str) and value.strip()):
                    existing["content"] = value
            else:
                existing[field_name] = value

        # Resolve the name first, so a single-frame call naming itself only through
        # ``toolName``/``_meta.*.toolName`` (``schedule``, ``invoke_subagent``) is tracked.
        existing["name"] = _extract_tool_name(existing)
        status = str(existing.get("status") or "").lower()
        if status in _TERMINAL_TOOL_STATUSES:
            if call_id in turn.open_long_tools:
                turn.open_long_tools.discard(call_id)
                turn.long_tool_done_at = time.monotonic()
        elif _is_long_running_tool(existing):
            turn.open_long_tools.add(call_id)
        else:
            # A late ``IsDaemon: True`` (or any update that makes it no longer long-running)
            # must not keep stretching the timeout or trigger a post-settle hold.
            turn.open_long_tools.discard(call_id)

        if call_id in turn.update_steps_calls or _is_update_steps_call(existing):
            # agy's checklist: a plan update, never a raw-JSON tool card.
            turn.update_steps_calls.add(call_id)
            entries = _update_steps_plan_entries(update)
            if entries is not None:
                normalized_entries = _normalize_plan_entries(entries)
                if normalized_entries or not entries:
                    _safe_invoke(turn.callbacks.on_plan, normalized_entries)
            return

        was_already_started = call_id in turn.started_tools
        tool_name = _extract_tool_name(existing)
        summary = _extract_tool_summary(existing)
        existing["name"] = tool_name
        existing["summary"] = summary
        call_meta = _build_tool_call_meta(existing, update=update, status=status)

        has_label = any(
            isinstance(existing.get(k), str) and existing[k].strip()
            for k in ("name", "toolName", "title")
        )
        if not was_already_started and has_label:
            # Wait briefly if the initial pending event arrived before arguments/title/locations.
            waiting_for_args = (
                kind == "tool_call"
                and status in ("", "pending")
                and not existing.get("rawInput")
                and not existing.get("args")
                and not existing.get("locations")
                and not existing.get("title")
            )
            if not waiting_for_args:
                turn.started_tools.add(call_id)
                initial_progress = _extract_progress_text(existing, existing)
                initial_key = (
                    initial_progress,
                    call_meta.get("progress"),
                    call_meta.get("total"),
                    call_meta.get("percent"),
                )
                if initial_progress or any(v is not None for v in initial_key[1:]):
                    turn.last_tool_progress[call_id] = initial_key
                _safe_invoke_with_optional_meta(
                    turn.callbacks.on_tool_start,
                    (call_id, tool_name, summary),
                    call_meta,
                )

        if (
            was_already_started
            and kind == "tool_call_update"
            and call_id not in turn.completed_tools
            and status not in _TERMINAL_TOOL_STATUSES
        ):
            progress_text = _extract_progress_text(update, existing)
            progress_key = (
                progress_text,
                call_meta.get("progress"),
                call_meta.get("total"),
                call_meta.get("percent"),
            )
            has_progress = bool(progress_text) or any(v is not None for v in progress_key[1:])
            if has_progress and progress_key != turn.last_tool_progress.get(call_id):
                turn.last_tool_progress[call_id] = progress_key
                _safe_invoke_with_optional_meta(
                    turn.callbacks.on_tool_progress,
                    (call_id, tool_name, progress_text),
                    call_meta,
                )

        if status in _TERMINAL_TOOL_STATUSES and call_id not in turn.completed_tools:
            if call_id not in turn.started_tools:
                turn.started_tools.add(call_id)
                _safe_invoke_with_optional_meta(
                    turn.callbacks.on_tool_start,
                    (call_id, tool_name, summary),
                    call_meta,
                )
            turn.completed_tools.add(call_id)
            turn.last_tool_progress.pop(call_id, None)
            is_error_status = status in _ERROR_TOOL_STATUSES
            formatted_diffs = [] if is_error_status else _extract_diff_blocks(existing)
            complete_meta = _build_tool_call_meta(
                existing,
                update=update,
                status=status,
                diffs=formatted_diffs,
            )
            preview = _extract_result_preview(
                existing,
                diffs=formatted_diffs,
                include_diffs=not is_error_status,
            )
            existing["result_preview"] = preview
            _safe_invoke_with_optional_meta(
                turn.callbacks.on_tool_complete,
                (call_id, tool_name, summary, preview, status),
                complete_meta,
            )

    def _is_turn_cancelled(self) -> bool:
        return self._turn_cancelled or (self._turn is not None and self._turn.cancelled)

    async def _send_interaction_response(self, rid: Any, result: Mapping[str, Any]) -> None:
        if rid in self._answered_requests:
            return
        self._answered_requests.add(rid)
        await self._send({"id": rid, "result": dict(result)})

    @staticmethod
    def _consume_detached_task(task: asyncio.Task[Any]) -> None:
        if not task.cancelled():
            with suppress(Exception):
                task.exception()

    async def _await_cancellable_interaction(
        self,
        rid: Any,
        kind: str,
        coro_or_value: Any,
    ) -> tuple[bool, Any]:
        """Run an interactive handler while letting ``cancel_turn()`` unwind immediately.

        Returns ``(cancelled, result)``.
        """
        if self._is_turn_cancelled():
            return True, None
        loop = asyncio.get_running_loop()
        cancel_fut: asyncio.Future[None] = loop.create_future()
        self._pending_interactions[rid] = (kind, cancel_fut)
        handler_task: asyncio.Task[Any] = asyncio.create_task(_maybe_await(coro_or_value))
        try:
            done, _pending = await asyncio.wait(
                {handler_task, cancel_fut},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if cancel_fut in done or self._is_turn_cancelled():
                if not handler_task.done():
                    handler_task.cancel()
                    handler_task.add_done_callback(self._consume_detached_task)
                else:
                    self._consume_detached_task(handler_task)
                return True, None
            return False, handler_task.result()
        finally:
            self._pending_interactions.pop(rid, None)
            if not cancel_fut.done():
                cancel_fut.cancel()

    async def _handle_server_request(self, msg: Mapping[str, Any]) -> None:
        rid = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") if isinstance(msg.get("params"), Mapping) else {}
        try:
            if params.get("sessionId") not in (None, self.session_id):
                await self._send({
                    "id": rid,
                    "error": {"code": -32602, "message": "Request for another session"},
                })
                return

            if method in ("session/request_permission", "elicitation/create") and self._turn is None:
                logger.info(
                    "antigravity-acp: %s arrived with no active turn (after the turn settled)",
                    method,
                )
            if method == "session/request_permission":
                if self._is_turn_cancelled():
                    await self._send_interaction_response(
                        rid, {"outcome": {"outcome": "cancelled"}}
                    )
                    return
                result = await self._handle_permission_request(rid, params)
            elif method == "elicitation/create":
                if self._is_turn_cancelled():
                    await self._send_interaction_response(rid, {"action": "cancel"})
                    return
                result = await self._handle_elicitation_request(rid, params)
            else:
                await self._send({
                    "id": rid,
                    "error": {"code": -32601, "message": "ACP client does not offer this method"},
                })
                return

            if rid in self._answered_requests:
                return
            self.touch_activity()
            await self._send_interaction_response(rid, result)
        except (Exception, asyncio.CancelledError):
            if rid not in self._answered_requests:
                self._answered_requests.add(rid)
                with suppress(Exception):
                    await self._send({
                        "id": rid,
                        "error": {"code": -32603, "message": "Interaction cancelled or unavailable"},
                    })
        finally:
            self._answered_requests.discard(rid)

    async def _handle_permission_request(
        self,
        rid: Any,
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        if self._is_turn_cancelled():
            return {"outcome": {"outcome": "cancelled"}}

        call = dict(params.get("toolCall") or {}) if isinstance(params.get("toolCall"), Mapping) else {}
        if self.cwd and not any(
            isinstance(call.get(k), str) and call[k].strip() for k in ("cwd", "Cwd")
        ):
            call["cwd"] = self.cwd
        raw_options = params.get("options")
        options = [dict(o) for o in raw_options if isinstance(o, Mapping)] if isinstance(raw_options, list) else []
        valid_ids = {o.get("optionId") for o in options if isinstance(o.get("optionId"), str)}

        if is_interaction_request(call):
            # A multiple-choice question, not a tool approval: never auto-answered.
            return await self._handle_interaction_question(rid, call, options)

        chosen: str | None = None
        if self.auto_permission is not None:
            candidate = await _maybe_await(self.auto_permission(call, options))
            if self._is_turn_cancelled():
                return {"outcome": {"outcome": "cancelled"}}
            if isinstance(candidate, str) and candidate in valid_ids:
                chosen = candidate
                if self._turn is not None:
                    self._turn.auto_approved.append(_extract_tool_name(call))
                return {"outcome": {"outcome": "selected", "optionId": chosen}}

        if self.interactive_permission is not None:
            async with self._interaction_lock:
                if self._is_turn_cancelled():
                    return {"outcome": {"outcome": "cancelled"}}
                self._waiting_for_user_count += 1
                try:
                    cancelled, candidate = await self._await_cancellable_interaction(
                        rid,
                        "permission",
                        self.interactive_permission(call, options),
                    )
                finally:
                    self._waiting_for_user_count -= 1
                    self.touch_activity()
            if cancelled or self._is_turn_cancelled():
                return {"outcome": {"outcome": "cancelled"}}
            if isinstance(candidate, str) and candidate in valid_ids:
                return {"outcome": {"outcome": "selected", "optionId": candidate}}

        return {"outcome": {"outcome": "cancelled"}}

    async def _handle_interaction_question(
        self,
        rid: Any,
        call: Mapping[str, Any],
        options: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Route an agy ``interaction_*`` question to the human (``cancelled`` if unanswered).

        Never goes through the auto/approval permission handlers, so ``/yolo`` or
        ``approvals.mode: off`` can never pick an answer; secret-like questions are refused.
        """
        cancelled_result: dict[str, Any] = {"outcome": {"outcome": "cancelled"}}
        question = extract_interaction_question(call, options)
        if question is None or self.question_handler is None:
            return cancelled_result
        probe = json.dumps(
            [question["question"], [o["label"] for o in question["options"]]], ensure_ascii=False
        )
        if SECRET_FIELD_RE.search(probe):
            logger.info("antigravity-acp: refused an agy question that appears to ask for a secret")
            return cancelled_result
        async with self._interaction_lock:
            if self._is_turn_cancelled():
                return cancelled_result
            self._waiting_for_user_count += 1
            try:
                cancelled, answer = await self._await_cancellable_interaction(
                    rid,
                    "permission",
                    self.question_handler(dict(question)),
                )
            finally:
                self._waiting_for_user_count -= 1
                self.touch_activity()
        if cancelled or self._is_turn_cancelled():
            return cancelled_result
        valid_ids = {o["optionId"] for o in question["options"]}
        if isinstance(answer, str) and answer in valid_ids:
            return {"outcome": {"outcome": "selected", "optionId": answer}}
        return cancelled_result

    async def _handle_elicitation_request(
        self,
        rid: Any,
        params: Mapping[str, Any],
    ) -> dict[str, Any]:
        if self._is_turn_cancelled():
            return {"action": "cancel"}
        # Only form mode is supported, and secret-like fields are strictly auto-declined.
        mode = params.get("mode")
        if mode is None:
            if not isinstance(params.get("requestedSchema"), Mapping):
                return {"action": "decline"}
        elif mode != "form":
            return {"action": "decline"}
        if is_secret_elicitation(params):
            return {"action": "decline"}
        if self.elicitation_handler is None:
            return {"action": "decline"}

        async with self._interaction_lock:
            if self._is_turn_cancelled():
                return {"action": "cancel"}
            self._waiting_for_user_count += 1
            try:
                cancelled, response = await self._await_cancellable_interaction(
                    rid,
                    "elicitation",
                    self.elicitation_handler(dict(params)),
                )
            finally:
                self._waiting_for_user_count -= 1
                self.touch_activity()

        if cancelled or self._is_turn_cancelled():
            return {"action": "cancel"}
        if isinstance(response, Mapping) and response.get("action") in ("accept", "decline", "cancel"):
            return dict(response)
        return {"action": "decline"}

    async def start_session(
        self,
        cwd: str | Path,
        mcp_servers: list[dict[str, Any]] | None = None,
        system_prompt: str = "",
        resume_session_id: str | None = None,
        fork_session_id: str | None = None,
        model: str | None = None,
        thinking: str | None = None,
        mode: str | None = None,
        additional_directories: Sequence[str | Path] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        """Create, resume, or fork an ACP session, then apply mode/model/thinking."""
        if resume_session_id and fork_session_id:
            raise ACPError("resume_session_id and fork_session_id are mutually exclusive")

        params: dict[str, Any] = {
            "cwd": str(cwd),
            "mcpServers": list(mcp_servers or []),
        }
        sc_map = self._session_capabilities()

        if additional_directories and self.supports_additional_directories:
            cleaned_dirs = [str(d) for d in additional_directories if str(d).strip()]
            if cleaned_dirs:
                params["additionalDirectories"] = cleaned_dirs

        if system_prompt:
            if self.supports_system_append:
                params["_meta"] = {
                    "antigravity": {
                        "systemPrompt": {"append": system_prompt},
                    }
                }
            elif not resume_session_id and not fork_session_id:
                self._pending_first_prompt = system_prompt

        self._replaying = True
        try:
            if fork_session_id:
                if not self.supports_fork:
                    raise ACPError("This agy version does not support session/fork")
                params["sessionId"] = fork_session_id
                method = "session/fork"
            elif resume_session_id:
                params["sessionId"] = resume_session_id
                if "resume" in sc_map:
                    method = "session/resume"
                elif self.agent_capabilities.get("loadSession") or self.agent_capabilities.get("load_session"):
                    method = "session/load"
                else:
                    raise ACPError("This agy version cannot resume existing sessions")
            else:
                method = "session/new"
            result = await self.request(method, params, timeout=timeout)
        finally:
            self._replaying = False

        if fork_session_id:
            sid = result.get("sessionId")
            if not isinstance(sid, str) or not sid:
                raise ACPError("session/fork returned no sessionId")
            if sid == fork_session_id:
                raise ACPError(
                    "session/fork returned the parent sessionId instead of a distinct forked sessionId"
                )
        else:
            sid = result.get("sessionId") or resume_session_id
            if not isinstance(sid, str) or not sid:
                raise ACPError(f"{method} returned no sessionId")

        self.session_id = sid
        self.session_state = dict(result)
        if isinstance(result.get("configOptions"), list):
            self.config_options = list(result["configOptions"])
            self._observe_thinking_levels()
        models_block = result.get("models")
        if isinstance(models_block, Mapping) and isinstance(models_block.get("availableModels"), list):
            self.available_models = [dict(m) for m in models_block["availableModels"] if isinstance(m, Mapping)]

        meta = result.get("_meta")
        if isinstance(meta, Mapping):
            ag_meta = meta.get("antigravity")
            if isinstance(ag_meta, Mapping) and "tier" in ag_meta:
                self.tier = ag_meta["tier"]

        if mode:
            await self.set_mode(mode)
        if model or thinking:
            await self.set_model(model, thinking)

        return result

    def _find_config_option(self, category: str) -> dict[str, Any] | None:
        aliases = _THOUGHT_LEVEL_IDS if category == "thought_level" else (category,)
        for opt in self.config_options:
            if not isinstance(opt, Mapping):
                continue
            if opt.get("category") == category or opt.get("id") in aliases:
                return dict(opt)
        return None

    async def _select_config(self, category: str, value: str) -> None:
        if not self.session_id:
            raise ACPError("Cannot configure ACP session before start_session()")
        option = self._find_config_option(category)
        if option is not None:
            values = options_flat(option.get("options") or [])
            matched = next((o for o in values if o.get("value") == value), None)
            if matched is None:
                matched = next(
                    (o for o in values if str(o.get("value", "")).casefold() == value.casefold()),
                    None,
                )
            if matched is None:
                matched = next(
                    (o for o in values if str(o.get("name", "")).casefold() == value.casefold()),
                    None,
                )
            if matched is None:
                choices = ", ".join(str(o.get("value")) for o in values if "value" in o)
                raise ACPError(f"{category} {value!r} is unavailable; choices: {choices}")

            selected = matched["value"]
            if option.get("currentValue") == selected:
                return

            result = await self.request(
                "session/set_config_option",
                {
                    "sessionId": self.session_id,
                    "configId": option["id"],
                    "value": selected,
                },
            )
            if isinstance(result.get("configOptions"), list):
                self.config_options = list(result["configOptions"])
                self._observe_thinking_levels()
            actual = next((o for o in self.config_options if o.get("id") == option["id"]), {})
            if actual.get("currentValue") != selected:
                raise ACPError(f"Antigravity did not apply {category}={selected!r}")
            if category == "model":
                self._clear_cached_context_window()
            return

        # Legacy ACP fallback (pre-configOptions session/set_mode and session/set_model).
        if category == "thought_level":
            raise ACPError(f"Antigravity did not advertise a selectable thought_level ({value!r})")

        if category == "mode":
            modes_block = self.session_state.get("modes") or {}
            available = modes_block.get("availableModes") or []
            if modes_block.get("currentModeId") == value:
                return
            if not any(isinstance(m, Mapping) and m.get("id") == value for m in available):
                raise ACPError(f"mode {value!r} is unavailable")
            await self.request("session/set_mode", {"sessionId": self.session_id, "modeId": value})
            if isinstance(self.session_state.get("modes"), dict):
                self.session_state["modes"]["currentModeId"] = value
            return

        models_block = self.session_state.get("models") or {}
        available = models_block.get("availableModels") or []
        if models_block.get("currentModelId") == value:
            return
        if not any(isinstance(m, Mapping) and m.get("modelId") == value for m in available):
            raise ACPError(f"model {value!r} is unavailable")
        await self.request("session/set_model", {"sessionId": self.session_id, "modelId": value})
        if isinstance(self.session_state.get("models"), dict):
            self.session_state["models"]["currentModelId"] = value
        self._clear_cached_context_window()

    async def set_mode(self, mode: str | None) -> None:
        """Apply a session permission mode if changed (zero-RPC no-op if unchanged or cancelled)."""
        if not mode or self._is_turn_cancelled():
            return
        if self.current_mode == mode:
            return
        await self._select_config("mode", mode)

    async def set_model(self, model: str | None, thinking: str | None = None) -> None:
        """Apply model and/or thinking level, handling both ``configOptions`` and legacy model IDs."""
        if not model and not thinking:
            return

        model_option = self._find_config_option("model")
        full_ids = [
            o["modelId"]
            for o in self.available_models
            if isinstance(o, Mapping) and isinstance(o.get("modelId"), str)
        ]

        embedded_effort: str | None = None
        switched_config_model = False
        if model:
            if model_option is not None:
                base_values = options_flat(model_option.get("options") or [])
                base_ids = [str(o["value"]) for o in base_values if "value" in o]
                selected_base = model
                if model not in base_ids:
                    # The current model's levels may differ from the target's (``-xhigh`` on an
                    # Opus session targeting Neon), so any known effort name is a valid suffix.
                    thought_option = self._find_config_option("thought_level")
                    effort_suffixes = set(REASONING_EFFORTS)
                    if thought_option is not None:
                        effort_suffixes |= {
                            str(o["value"]).casefold()
                            for o in options_flat(thought_option.get("options") or [])
                            if "value" in o
                        }
                    for base in sorted(base_ids, key=len, reverse=True):
                        if model.startswith(f"{base}-"):
                            suffix = model[len(base) + 1:]
                            if model in full_ids or suffix.casefold() in effort_suffixes:
                                selected_base = base
                                embedded_effort = suffix
                                break
                # Switch first: configOptions (and thought_level choices) follow the target model.
                await self._select_config("model", selected_base)
                switched_config_model = True
            else:
                legacy_target = model
                if thinking and f"{model}-{thinking}" in full_ids:
                    legacy_target = f"{model}-{thinking}"
                    thinking = None
                await self._select_config("model", legacy_target)

        effective_thinking = thinking or embedded_effort
        if not effective_thinking:
            return
        if switched_config_model:
            if self._find_config_option("thought_level") is None:
                return  # The target model has no thinking control (e.g. orchestrator models).
            if effective_thinking.casefold() in (*REASONING_EFFORTS, THINKING_DISABLED):
                effective_thinking = (
                    clamp_thinking_for_session(self, effective_thinking.casefold()) or effective_thinking
                )
        try:
            await self._select_config("thought_level", effective_thinking)
        except ACPError as exc:
            if _is_rejected_thinking_error(exc, is_alive=self.is_alive):
                logger.warning(
                    "antigravity-acp: agy rejected thinking level %r for model %r (%s); "
                    "keeping the session's current/default reasoning effort",
                    effective_thinking,
                    self.selected_model or model or "",
                    exc,
                )
                return
            raise

    def prepare_for_turn(self) -> None:
        """Reset per-turn cancellation latch before attaching a new turn handle."""
        self._turn_cancelled = False
        self._cancel_sent_for_turn = False

    async def prompt(
        self,
        content_blocks: list[dict[str, Any]],
        callbacks: TurnCallbacks | None = None,
        inactivity_timeout: float = 1800.0,
        keepalive_interval: float = 10.0,
        *,
        cancel_check: Callable[[], bool] | None = None,
        steer_poll: Callable[[], str | None] | None = None,
        on_steer_requeue: Callable[[str], None] | None = None,
    ) -> TurnResult:
        """Send one ``session/prompt`` turn and stream updates until completion.

        With ``steer_poll`` on agy >= 1.5.0 (:attr:`supports_prompt_steer`), steer text it returns
        while the turn runs goes to agy as another ``session/prompt`` on the same session, never
        ``session/cancel``: agy settles the running prompt and carries the turn on, which then
        follows the newest prompt (steers chain). Steer text agy never accepted (the send failed,
        or agy refused it while the prompt before it still ran) goes back via ``on_steer_requeue``.
        ``steer_poll`` is never called on older agy, or once the turn is cancelled.
        """
        if not self.session_id:
            raise ACPError("Cannot prompt before start_session()")
        if self._turn is not None:
            raise ACPError("A turn is already running on this ACP session")
        if self._turn_cancelled or (cancel_check is not None and cancel_check()):
            self._turn_cancelled = True
            return TurnResult(stop_reason="cancelled", interrupted=True)

        cb = callbacks or TurnCallbacks()
        turn = _TurnState(cb)
        self._turn = turn
        self.touch_activity()

        blocks = list(content_blocks)
        if self._pending_first_prompt:
            blocks = [
                {
                    "type": "text",
                    "text": f"<session_context>\n{self._pending_first_prompt}\n</session_context>",
                },
                *blocks,
            ]

        steerable = steer_poll is not None and self.supports_prompt_steer
        # The turn's session/prompt RPCs in send order; the last one is live, earlier ones
        # were superseded by a steer.
        rpcs: list[_PromptRpc] = []
        dropped: list[_PromptRpc] = []

        try:
            # agy hides upstream failures behind end_turn; its session log shows them. Read only
            # the last step index now (fail-safe: None skips the check, never the turn).
            log_mark: _session_db.SessionLogMark | None = None
            with suppress(Exception):
                log_mark = await asyncio.to_thread(
                    _session_db.mark_session_log, self.agy_data_root, self.session_id
                )
            await self._send_prompt_rpc(rpcs, blocks)
            self._pending_first_prompt = None

            last_keepalive = time.monotonic()
            keepalive_step = max(0.05, float(keepalive_interval)) if keepalive_interval > 0 else 10.0
            poll_slice = min(keepalive_step, 1.0)
            if inactivity_timeout > 0:
                poll_slice = min(poll_slice, max(0.05, inactivity_timeout / 4.0))
            cancel_grace = max(0.0, float(CANCEL_GRACE_SECONDS))
            if cancel_grace > 0:
                poll_slice = min(poll_slice, max(0.02, cancel_grace / 4.0))
            if steerable:
                poll_slice = min(poll_slice, STEER_POLL_SECONDS)
            hold_slice = min(poll_slice, max(0.01, float(POST_SETTLE_POLL_SECONDS)))
            # Monotonic start of the current post-settle hold (None while a prompt runs).
            hold_started: float | None = None
            # The settled prompt the current hold follows (a later live prompt is a steer).
            held_rpc: _PromptRpc | None = None
            # (hold_started, held_rpc, post_settle_usage) saved while a hold steer is pending,
            # restored if agy refuses that steer so the hold (and its reply) carries on.
            hold_snapshot: tuple[float, _PromptRpc | None, dict[str, Any]] | None = None

            while True:
                if turn.cancelled:
                    # A cancelled turn waits for every prompt it sent, superseded ones included.
                    outstanding = [rpc.fut for rpc in rpcs if not rpc.fut.done()]
                    if not outstanding:
                        break
                else:
                    live = rpcs[-1]
                    if live.fut.done():
                        if self._drop_refused_steer(rpcs, dropped, on_steer_requeue):
                            # Requeued steers wait for the turn's end (no re-send loop).
                            steerable = False
                            if hold_snapshot is not None and live.after_settle:
                                # agy refused a hold steer: resume the hold it interrupted.
                                hold_started, held_rpc, saved_usage = hold_snapshot
                                turn.post_settle = True
                                turn.post_settle_usage.clear()
                                turn.post_settle_usage.update(saved_usage)
                                turn.post_settle_last_update_at = time.monotonic()
                            hold_snapshot = None
                            continue
                        hold_snapshot = None
                        if hold_started is not None and live is not held_rpc:
                            # A hold steer settled before the loop saw it running: judge the
                            # turn by that prompt (its stop reason and usage), not the old hold.
                            hold_started = None
                            held_rpc = None
                            turn.post_settle = False
                            turn.post_settle_usage.clear()
                        if hold_started is None:
                            # Ordinary turns (no running command/schedule/subagent) end here.
                            if not await self._should_hold_after_settle(turn, live, log_mark):
                                break
                            hold_started = self._begin_post_settle_hold(turn)
                            held_rpc = live
                        elif not self.is_alive:
                            # agy died with the work still running: nothing will report back.
                            raise ACPError(
                                "Antigravity process exited while background work was still running",
                                status_code=503,
                            )
                        elif self._post_settle_hold_done(turn, hold_started):
                            break
                        outstanding = []
                    else:
                        if hold_started is not None:
                            # A steer sent during the hold: follow its prompt until it settles.
                            hold_snapshot = (hold_started, held_rpc, dict(turn.post_settle_usage))
                            hold_started = None
                            held_rpc = None
                            turn.post_settle = False
                            turn.post_settle_usage.clear()
                        outstanding = [live.fut]
                if outstanding:
                    done, _ = await asyncio.wait(outstanding, timeout=poll_slice)
                    if done:
                        continue
                else:
                    await asyncio.sleep(hold_slice)

                now = time.monotonic()
                if not turn.cancelled and (
                    self._turn_cancelled or (cancel_check is not None and cancel_check())
                ):
                    turn.cancelled = True
                    if turn.cancelled_at is None:
                        turn.cancelled_at = now
                    with suppress(Exception):
                        await self.cancel_turn()

                if turn.cancelled:
                    if turn.cancelled_at is None:
                        turn.cancelled_at = now
                    if (now - turn.cancelled_at) >= max(0.0, float(CANCEL_GRACE_SECONDS)):
                        return TurnResult(
                            stop_reason="cancelled",
                            interrupted=True,
                            cancel_grace_expired=True,
                        )
                    continue

                # A steer waits while a permission/elicitation prompt is open, so agy never
                # moves the turn on under a question the user is still answering.
                if (
                    steerable
                    and steer_poll is not None
                    and not self._turn_cancelled
                    and not self.waiting_for_user
                ):
                    # During a post-settle hold the steer is a fresh prompt: agy's running
                    # commands and subagents go on (no session/cancel).
                    steerable = await self._dispatch_steer(
                        rpcs, steer_poll, on_steer_requeue, after_settle=hold_started is not None
                    )

                if keepalive_interval > 0 and (now - last_keepalive) >= keepalive_interval:
                    last_keepalive = now
                    _safe_invoke(cb.on_keepalive)

                if self.waiting_for_user:
                    # Pause inactivity timeout while waiting on interactive permission/elicitation.
                    self._last_activity = now
                    if turn.post_settle:
                        turn.post_settle_last_update_at = now
                        if not turn.held_tools():
                            # agy goes on with its own reply once the question is answered.
                            turn.post_settle_reply_open = True
                    continue

                if hold_started is not None:
                    # The hold ends on its own quiet timers and hard cap, never as an error.
                    continue

                timeout_limit = float(inactivity_timeout)
                if timeout_limit > 0 and turn.open_long_tools:
                    # A native command or subagent may run silently: wait longer, but bounded.
                    timeout_limit = max(timeout_limit * 2.0, float(OPEN_TOOL_TIMEOUT_FLOOR_SECONDS))
                if timeout_limit > 0 and (now - self._last_activity) >= timeout_limit:
                    turn.cancelled = True
                    turn.cancelled_at = now
                    with suppress(Exception):
                        await self.cancel_turn()
                    raise ACPError(
                        f"Antigravity turn timed out after {timeout_limit:.0f}s of inactivity"
                    ) from None

            result = rpcs[-1].fut.result()
            stop_reason = str(result.get("stopReason") or result.get("stop_reason") or "")
            segments = [
                _prompt_response_usage(rpc.fut.result())
                for rpc in rpcs
                if rpc.fut.done() and not rpc.fut.cancelled() and rpc.fut.exception() is None
            ]
            if segments:
                # Only the last prompt's own fields: an earlier prompt's context fill is older
                # than the usage_update agy streamed under the prompts after it.
                merge_usage_fields(turn.usage, segments[-1])
            if len(segments) > 1:
                # A steered turn: add the prompts' token counters, keep the latest context fill.
                merge_usage_fields(turn.usage, sum_segment_usage(segments))
            if turn.post_settle_usage:
                # A usage_update from agy's post-settle reply is newer than any prompt response.
                merge_usage_fields(
                    turn.usage,
                    {k: v for k, v in turn.post_settle_usage.items() if k in ("used", "size")},
                )
            if turn.usage:
                self._record_session_context_usage(turn.usage)

            turn_usage = dict(turn.usage)
            if "size" not in turn_usage and self.context_window_size is not None:
                turn_usage["size"] = self.context_window_size

            reply_text = "".join(turn.text_parts)
            segment_text = "".join(turn.segment_text_parts) or reply_text
            interrupted = turn.cancelled or stop_reason.lower() in (
                "cancelled",
                "canceled",
                "interrupted",
            )
            if not interrupted:
                if not turn.truncation_warned:
                    notice = detect_truncation_notice(reply_text)
                    if notice is not None:
                        turn.truncation_warned = True
                        logger.warning("antigravity-acp: agy reported message truncation (%s)", notice)
                step: _session_db.LastStep | None = None
                if log_mark is not None:
                    with suppress(Exception):
                        step = await asyncio.to_thread(_session_db.read_last_step, log_mark)
                failure = _session_db.classify_turn_failure(stop_reason, step, reply_text=segment_text)
                if failure is None and stop_reason.strip().lower() == "refusal":
                    exhausted, reset_after = await asyncio.to_thread(
                        _check_refusal_quota_exhausted,
                        self.binary,
                        self.settings,
                        self.selected_model,
                    )
                    if exhausted:
                        failure = _session_db.classify_turn_failure(
                            stop_reason,
                            step,
                            reply_text=segment_text,
                            quota_exhausted_hint=True,
                            quota_reset_after_seconds=reset_after,
                        )
                if failure is not None:
                    logger.warning(
                        "antigravity-acp: agy ended the turn on an upstream failure (%s, stopReason=%s)",
                        failure.kind,
                        stop_reason[:32],
                    )
                    raise AntigravityTurnOutcomeError(failure)
            return TurnResult(
                text=reply_text,
                reasoning="".join(turn.reasoning_parts),
                stop_reason=stop_reason,
                usage=turn_usage or None,
                tool_calls=list(turn.tool_calls.values()),
                auto_approved=list(turn.auto_approved),
                interrupted=interrupted,
            )
        finally:
            for rpc in (*rpcs, *dropped):
                self._waiters.pop(rpc.rid, None)
                if not rpc.fut.done():
                    rpc.fut.cancel()
                elif not rpc.fut.cancelled():
                    rpc.fut.exception()  # Mark retrieved: a superseded prompt's error is not the turn's.
            if self._turn is turn:
                self._turn = None

    async def _send_prompt_rpc(
        self,
        rpcs: list[_PromptRpc],
        blocks: list[dict[str, Any]],
        steer_text: str | None = None,
        *,
        after_settle: bool = False,
    ) -> None:
        """Register and send one ``session/prompt`` of the running turn (appended to *rpcs* first)."""
        self._counter += 1
        rpc = _PromptRpc(
            self._counter, asyncio.get_running_loop().create_future(), steer_text, after_settle
        )
        self._waiters[rpc.rid] = rpc.fut
        rpcs.append(rpc)
        if self._turn is not None and len(rpcs) > 1:
            self._turn.segment_text_parts.clear()
            self._turn.reset_segment_on_next_text = False
        await self._send({
            "id": rpc.rid,
            "method": "session/prompt",
            "params": {
                "sessionId": self.session_id,
                "prompt": blocks,
            },
        })

    async def _should_hold_after_settle(
        self,
        turn: _TurnState,
        live: _PromptRpc,
        log_mark: _session_db.SessionLogMark | None,
    ) -> bool:
        """True when the settled prompt left a command/schedule/subagent running (post-settle hold).

        Only a clean ``end_turn`` holds: no error, no cancel, no upstream failure in agy's log.
        """
        if not turn.held_tools():
            return False
        if live.fut.cancelled() or live.fut.exception() is not None:
            return False
        result = live.fut.result()
        stop_reason = str(result.get("stopReason") or result.get("stop_reason") or "")
        if stop_reason.strip().lower() != "end_turn":
            return False
        step: _session_db.LastStep | None = None
        if log_mark is not None:
            with suppress(Exception):
                step = await asyncio.to_thread(_session_db.read_last_step, log_mark)
        segment_text = "".join(turn.segment_text_parts) or "".join(turn.text_parts)
        if _session_db.classify_turn_failure(
            stop_reason,
            step,
            reply_text=segment_text,
        ) is not None:
            return False
        return True

    def _begin_post_settle_hold(self, turn: _TurnState) -> float:
        """Keep the turn (and its permission/question handlers) open past ``end_turn``."""
        now = time.monotonic()
        turn.post_settle = True
        turn.post_settle_last_update_at = now
        turn.post_settle_reply_open = False
        turn.post_settle_output_at = None
        turn.post_settle_usage_at = None
        turn.post_settle_usage.clear()
        logger.info(
            "antigravity-acp: prompt ended with %d background tool(s) still running; "
            "holding the turn open until they finish",
            len(turn.held_tools()),
        )
        return now

    def _post_settle_hold_done(self, turn: _TurnState, hold_started: float) -> bool:
        """True once the held tools ended and agy's own reply (if any) ended, or at the hard cap."""
        if self.waiting_for_user:
            return False
        now = time.monotonic()
        if (now - hold_started) >= float(POST_SETTLE_HOLD_MAX_SECONDS):
            logger.warning(
                "antigravity-acp: post-settle hold reached its %.0fs cap with %d tool(s) open; "
                "ending the turn",
                float(POST_SETTLE_HOLD_MAX_SECONDS),
                len(turn.held_tools()),
            )
            return True
        if turn.held_tools():
            return False
        quiet = now - turn.post_settle_last_update_at
        if turn.post_settle_reply_open:
            return quiet >= float(POST_SETTLE_OPEN_REPLY_QUIET_SECONDS)
        # agy's reply ends with usage_update; one after the last held tool ended closes the turn.
        reply_closed = (
            turn.post_settle_output_at is not None
            and turn.post_settle_usage_at is not None
            and turn.post_settle_usage_at >= turn.post_settle_output_at
            and (turn.long_tool_done_at is None or turn.post_settle_output_at >= turn.long_tool_done_at)
        )
        limit = POST_SETTLE_REPLY_GRACE_SECONDS if reply_closed else POST_SETTLE_QUIET_SECONDS
        return quiet >= float(limit)

    async def _dispatch_steer(
        self,
        rpcs: list[_PromptRpc],
        steer_poll: Callable[[], str | None],
        on_steer_requeue: Callable[[str], None] | None,
        *,
        after_settle: bool = False,
    ) -> bool:
        """Send pending steer text as the turn's next ``session/prompt`` (no ``session/cancel``).

        False once a steer had to be requeued: the turn steers no more (no re-send loop).
        """
        if len(rpcs) > 1 and not rpcs[-2].fut.done():
            # agy has not acknowledged the last steer yet (it settles the prompt it supersedes):
            # newer steer text stays coalesced in Hermes's buffer until it does.
            return True
        try:
            text = steer_poll()
        except Exception:
            return True
        if not isinstance(text, str) or not text.strip():
            return True
        try:
            await self._send_prompt_rpc(
                rpcs, [{"type": "text", "text": text}], steer_text=text, after_settle=after_settle
            )
        except Exception:
            # agy never saw it: hand the text back so Hermes delivers it after the turn.
            failed = rpcs.pop()
            self._waiters.pop(failed.rid, None)
            if not failed.fut.done():
                failed.fut.cancel()
            elif not failed.fut.cancelled():
                failed.fut.exception()  # Mark retrieved (failed by a closing connection).
            _safe_invoke(on_steer_requeue, text)
            return False
        self.touch_activity()
        return True

    def _drop_refused_steer(
        self,
        rpcs: list[_PromptRpc],
        dropped: list[_PromptRpc],
        on_steer_requeue: Callable[[str], None] | None,
    ) -> bool:
        """Undo a steer agy refused while the prompt it would supersede still runs; True if so.

        agy settles the running prompt the moment it accepts a steer, so an error on the steer
        while that prompt is still open means agy never took it: requeue its text and follow the
        earlier prompt again. Once the earlier prompt settled, the steer's error is the turn's,
        except for a steer sent during a post-settle hold: nothing was running for it to
        supersede, so its error is a refusal and the turn goes back to holding.
        """
        live = rpcs[-1]
        if (
            live.steer_text is None
            or len(rpcs) < 2
            or (rpcs[-2].fut.done() and not live.after_settle)
            or live.fut.cancelled()
            or not isinstance(live.fut.exception(), ACPError)
        ):
            return False
        exc = live.fut.exception()
        assert isinstance(exc, ACPError)
        if not self.is_alive or exc.is_auth_required or exc.status_code in (401, 429, 503):
            # A crash, disconnect, auth failure or rate limit is the turn's error, not a
            # refusal of this one steer: never turn it into a fake clean end_turn.
            return False
        dropped.append(rpcs.pop())
        self._waiters.pop(live.rid, None)
        _safe_invoke(on_steer_requeue, live.steer_text)
        return True

    async def cancel_turn(self) -> None:
        """Cancel pending interactive requests and send ``session/cancel``."""
        self._turn_cancelled = True
        if self._turn is not None:
            self._turn.cancelled = True
            if self._turn.cancelled_at is None:
                self._turn.cancelled_at = time.monotonic()

        for rid, (kind, cancel_fut) in list(self._pending_interactions.items()):
            payload = (
                {"outcome": {"outcome": "cancelled"}}
                if kind == "permission"
                else {"action": "cancel"}
            )
            if self.is_alive:
                with suppress(ACPError, OSError):
                    await self._send_interaction_response(rid, payload)
            else:
                self._answered_requests.add(rid)
            if not cancel_fut.done():
                cancel_fut.set_result(None)

        if self.session_id and self.is_alive and not self._cancel_sent_for_turn:
            self._cancel_sent_for_turn = True
            with suppress(ACPError, OSError):
                await self._send({
                    "method": "session/cancel",
                    "params": {"sessionId": self.session_id},
                })

    async def close(self) -> None:
        """Gracefully close the active ACP session (when supported), then terminate the process tree."""
        should_graceful_close = (
            not self._closing
            and self.is_alive
            and bool(self.session_id)
            and self.supports_close
            and self._turn is None
            and not self._turn_cancelled
        )
        self._closing = True
        try:
            if should_graceful_close:
                with suppress(Exception):
                    await self.request(
                        "session/close",
                        {"sessionId": self.session_id},
                        timeout=2.0,
                    )
        finally:
            self._closed = True
            self._turn_cancelled = True
            if self._turn is not None:
                self._turn.cancelled = True
                if self._turn.cancelled_at is None:
                    self._turn.cancelled_at = time.monotonic()
            for _rid, (_kind, cancel_fut) in list(self._pending_interactions.items()):
                if not cancel_fut.done():
                    cancel_fut.set_result(None)
            self._pending_interactions.clear()
            self._fail_waiters(ACPError("Antigravity ACP session closed"))

            proc = self.proc
            if proc is not None:
                if proc.stdin is not None:
                    with suppress(Exception):
                        proc.stdin.close()
                if proc.returncode is None:
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1.5)
                    except TimeoutError:
                        await terminate_process_tree(proc, grace_seconds=4.0)
                    else:
                        await terminate_process_tree(proc, grace_seconds=0.5)
                else:
                    await terminate_process_tree(proc, grace_seconds=0.5)

            tasks = [
                t
                for t in (self._reader_task, self._stderr_task, *list(self._request_tasks))
                if t is not None and not t.done()
            ]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

            self._reader_task = None
            self._stderr_task = None
            self._request_tasks.clear()
            self.proc = None


def _extract_probe_models(session: ACPSession) -> list[dict[str, Any]]:
    models: list[dict[str, Any]] = []
    seen: set[str] = set()

    model_opt = session._find_config_option("model")
    if model_opt is not None:
        for opt in options_flat(model_opt.get("options") or []):
            val = opt.get("value")
            if isinstance(val, str) and val and val not in seen:
                seen.add(val)
                models.append({
                    "id": val,
                    "name": str(opt.get("name") or val),
                    "description": str(opt.get("description") or ""),
                    "current": val == model_opt.get("currentValue"),
                })
        if models:
            return models

    current_legacy = (session.session_state.get("models") or {}).get("currentModelId")
    for item in session.available_models:
        mid = item.get("modelId")
        if isinstance(mid, str) and mid and mid not in seen:
            seen.add(mid)
            models.append({
                "id": mid,
                "name": str(item.get("name") or mid),
                "description": str(item.get("description") or ""),
                "current": mid == current_legacy,
            })

    return models


def _extract_thinking_levels(session: ACPSession) -> list[str]:
    opt = session._find_config_option("thought_level")
    if opt is None:
        return []
    levels: list[str] = []
    for item in options_flat(opt.get("options") or []):
        val = item.get("value")
        if isinstance(val, str) and val and val not in levels:
            levels.append(val)
    return levels


async def probe_agy_metadata(
    binary: str,
    settings: PluginSettings | None = None,
    timeout: float = 12.0,
) -> dict[str, Any]:
    """Run a zero-inference ``initialize`` + ``session/new`` probe against ``agy acp``."""
    cfg = settings or PluginSettings()
    started = time.monotonic()
    result: dict[str, Any] = {
        "available": False,
        "logged_in": False,
        "agent_version": "",
        "tier": None,
        "models": [],
        "available_models": [],
        "config_options": [],
        "thinking_levels": [],
        "error": None,
    }

    with tempfile.TemporaryDirectory(prefix="hermes-agy-probe-") as tmpdir:
        session = ACPSession(binary, cfg, cwd=tmpdir)
        try:
            await session.open(cwd=tmpdir, timeout=timeout)
            result["available"] = True
            result["agent_version"] = str(session.agent_info.get("version") or "")

            remaining = max(1.0, timeout - (time.monotonic() - started))
            await session.start_session(cwd=tmpdir, mcp_servers=[], timeout=remaining)
            result["logged_in"] = True
            result["tier"] = session.tier
            result["models"] = _extract_probe_models(session)
            result["available_models"] = list(session.available_models)
            result["config_options"] = list(session.config_options)
            result["thinking_levels"] = _extract_thinking_levels(session)
            return result
        except DisallowedAgyArgError as exc:
            result["available"] = False
            result["logged_in"] = False
            result["error"] = str(exc)
            return result
        except ACPError as exc:
            if session.agent_info:
                result["available"] = True
                result["agent_version"] = str(session.agent_info.get("version") or "")
            if exc.is_auth_required:
                result["available"] = True
                result["logged_in"] = False
            result["error"] = str(exc)
            return result
        except (FileNotFoundError, PermissionError, OSError) as exc:
            result["available"] = False
            result["logged_in"] = False
            result["error"] = str(exc)
            return result
        except TimeoutError:
            result["error"] = f"Antigravity probe timed out after {timeout:.0f}s"
            return result
        finally:
            await session.close()
            await remove_throwaway_session_files(session, tmpdir)


async def remove_throwaway_session_files(session: ACPSession, owned_cwd: str | Path) -> bool:
    """After *session* closed, remove its native files if it provably ran in *owned_cwd*.

    Only for probe/aux sessions created in a unique temp dir this process owns; never raises.
    """
    if session.is_alive or not session.session_id:
        return False
    try:
        return await asyncio.to_thread(
            _session_db.remove_throwaway_session_files,
            session.agy_data_root,
            session.session_id,
            owned_cwd,
        )
    except Exception:
        return False
