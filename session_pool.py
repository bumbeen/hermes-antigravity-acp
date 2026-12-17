"""Persistent per-profile ACP session pool and dedicated background asyncio loop.

Owns the background event-loop thread, strict ``(hermes_home_key, session_id)``
isolation, history-continuity / system-prompt divergence detection, concurrency
caps with LRU idle eviction, idle TTL reaping, ephemeral auxiliary turns, and
``atexit`` teardown.
"""
from __future__ import annotations

import asyncio
import atexit
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import Future
from contextlib import asynccontextmanager, suppress
import contextvars
from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import tempfile
import threading
import time
from typing import Any

# Dual top-level imports: Hermes loads plugins as a dynamic package, whereas
# standalone tests import flat modules directly. Resolved once at import time
# so plugin re-discovery never breaks relative imports inside methods.
try:
    from . import acp_protocol as _acp_protocol
    from . import config as _config
    from . import hermes_bridge_tools as _bridge_tools
    from . import mcp_bridge as _mcp_bridge
    from . import session_store as _session_store
except ImportError:
    import acp_protocol as _acp_protocol
    import config as _config
    import hermes_bridge_tools as _bridge_tools
    import mcp_bridge as _mcp_bridge
    import session_store as _session_store

ACPError = _acp_protocol.ACPError
ACPSession = _acp_protocol.ACPSession
ElicitationHandler = _acp_protocol.ElicitationHandler
PermissionHandler = _acp_protocol.PermissionHandler
QuestionHandler = _acp_protocol.QuestionHandler
TurnCallbacks = _acp_protocol.TurnCallbacks
TurnResult = _acp_protocol.TurnResult
PluginSettings = _config.PluginSettings
LoopbackMCPBridge = _mcp_bridge.LoopbackMCPBridge

logger = logging.getLogger(__name__)


def resolve_home_key(hermes_home: Path | str | None = None) -> str:
    """Return a canonical profile-isolation key for *hermes_home*."""
    resolved = _config.resolve_hermes_home(hermes_home)
    try:
        from hermes_constants import hermes_home_key
        return str(hermes_home_key(resolved))
    except Exception:
        try:
            return str(resolved.resolve())
        except OSError:
            return str(resolved)


def fingerprint_text(text: str | None) -> str:
    """Return a stable SHA-256 hex digest for text comparison."""
    normalized = (text or "").strip()
    return hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()


def _normalize_content_for_fp(content: Any) -> str:
    return _session_store.normalize_content_for_fp(content)


def fingerprint_assistant_text(content: Any) -> str:
    """Return a storage-normalized fingerprint for an assistant reply."""
    normalized = _normalize_content_for_fp(content)
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8", errors="replace")).hexdigest()


def last_assistant_fingerprint(messages: Sequence[Mapping[str, Any]]) -> str:
    """Return the fingerprint of the most recent assistant message in *messages*, or ``""``."""
    for msg in reversed(messages):
        if isinstance(msg, Mapping) and msg.get("role") == "assistant":
            return fingerprint_assistant_text(msg.get("content"))
    return ""


# Hermes's hidden interrupt placeholder ``api_content`` (current and pre-#132949 spelling),
# substituted into ``content`` on the wire copy of an interrupted turn with no visible output.
_HERMES_INTERRUPT_PLACEHOLDERS: frozenset[str] = frozenset({
    "[interrupt: no assistant output for this turn]",
    "[response interrupted]",
})
# In-memory only bound on the streamed partial reply kept for prefix matching.
MAX_INTERRUPTED_PARTIAL_CHARS = 256 * 1024
# Hermes appends at most one assistant row (partial reply or hidden placeholder) per interrupt.
_MAX_INTERRUPTED_ASSISTANT_ROWS = 1


def message_fingerprint(message: Mapping[str, Any]) -> str:
    """Return the transcript-normalized fingerprint of one message."""
    return _session_store.transcript_fingerprint([message])


def is_interrupted_assistant_row(
    msg: Any,
    *,
    partial_fp: str = "",
    partial_text: str = "",
) -> bool:
    """Return True iff *msg* is Hermes's record of the interrupted assistant reply.

    Accepts the visible partial reply (``finish_reason="interrupted"``, or text equal to /
    a prefix of what this session streamed before the cancel), the hidden placeholder row,
    or an empty assistant row. Rejects tool calls and any other completed assistant turn.
    """
    if not isinstance(msg, Mapping):
        return False
    if str(msg.get("role") or "").strip().lower() != "assistant":
        return False
    if msg.get("tool_calls"):
        return False
    if msg.get("finish_reason") == "interrupted":
        return True
    display_meta = msg.get("display_metadata")
    if isinstance(display_meta, Mapping) and display_meta.get("interrupted") is True:
        return True
    norm = _normalize_content_for_fp(msg.get("content"))
    if not norm or norm in _HERMES_INTERRUPT_PLACEHOLDERS:
        return True
    if partial_fp and fingerprint_assistant_text(msg.get("content")) == partial_fp:
        return True
    partial_norm = (partial_text or "").strip()
    return bool(partial_norm) and partial_norm.startswith(norm)


def is_unsent_turn_placeholder_row(msg: Any) -> bool:
    """Return True iff *msg* is an empty or hidden-placeholder assistant row.

    This is the only assistant row Hermes can record for a turn that was cancelled before
    ``session/prompt`` was sent: agy never ran it, so any real text (a full or partial
    reply, or tool calls) means some other run produced it and the row is rejected.
    """
    if not isinstance(msg, Mapping):
        return False
    if str(msg.get("role") or "").strip().lower() != "assistant":
        return False
    if msg.get("tool_calls"):
        return False
    norm = _normalize_content_for_fp(msg.get("content"))
    return not norm or norm in _HERMES_INTERRUPT_PLACEHOLDERS


def unsent_redirect_messages(
    prior_messages: Sequence[Mapping[str, Any]],
    *,
    committed_count: int,
    committed_transcript_fp: str,
    committed_last_assistant_fp: str,
) -> list[Mapping[str, Any]] | None:
    """Return the user messages agy never saw when *prior_messages* only add unsent turns.

    Matches the committed prefix (``committed_count`` messages, checked against the given
    fingerprints when set) followed by one or more ``[user, empty-or-placeholder assistant]``
    pairs: Hermes's record of turns cancelled before dispatch (mid-turn redirect during
    ``set_mode``/``set_model``/block building). Returns those user messages in order, or
    ``None`` when the history has no such tail or anything else after the prefix.
    """
    if committed_count < 0:
        return None
    tail = list(prior_messages[committed_count:])
    if not tail or len(tail) % 2:
        return None
    if committed_count > 0:
        prefix = prior_messages[:committed_count]
        if committed_last_assistant_fp and (
            last_assistant_fingerprint(prefix) != committed_last_assistant_fp
        ):
            return None
        if committed_transcript_fp and (
            _session_store.transcript_fingerprint(prefix) != committed_transcript_fp
        ):
            return None
    unsent: list[Mapping[str, Any]] = []
    for user_msg, reply in zip(tail[0::2], tail[1::2]):
        if not isinstance(user_msg, Mapping):
            return None
        if str(user_msg.get("role") or "").strip().lower() != "user":
            return None
        if not is_unsent_turn_placeholder_row(reply):
            return None
        unsent.append(user_msg)
    return unsent


def pending_interrupt_matches(
    prior_messages: Sequence[Mapping[str, Any]],
    *,
    prefix_count: int,
    prefix_fp: str,
    user_fp: str,
    partial_fp: str = "",
    partial_text: str = "",
) -> bool:
    """Return True iff *prior_messages* continue a cleanly interrupted turn.

    The first ``prefix_count`` messages (committed history plus any earlier interrupted
    exchanges, ending with the latest interrupted user message) must hash to
    ``prefix_fp``; the only messages after them may be Hermes's interrupted assistant
    row(s). The new trailing user message is the current turn and is not in
    *prior_messages*.
    """
    if prefix_count <= 0 or not prefix_fp:
        return False
    if len(prior_messages) < prefix_count:
        return False
    prefix = prior_messages[:prefix_count]
    if _session_store.transcript_fingerprint(prefix) != prefix_fp:
        return False
    if user_fp and message_fingerprint(prefix[-1]) != user_fp:
        return False
    tail = prior_messages[prefix_count:]
    if len(tail) > _MAX_INTERRUPTED_ASSISTANT_ROWS:
        return False
    return all(
        is_interrupted_assistant_row(msg, partial_fp=partial_fp, partial_text=partial_text)
        for msg in tail
    )


def _settings_session_fingerprint(
    settings: PluginSettings,
    binary: str,
    cwd: Path,
    extra_mcp_entries: Sequence[Mapping[str, Any]],
) -> str:
    payload = {
        "binary": str(binary),
        "cwd": str(cwd),
        "gemini_dir": settings.gemini_dir,
        "include_default_customizations": settings.include_default_customizations,
        "hermes_tools": list(settings.resolved_hermes_tools()),
        "bridge_all_hermes_mcp": settings.bridge_all_hermes_mcp,
        "bridged_mcp_servers": list(settings.bridged_mcp_servers),
        "extra_mcp_entries": list(extra_mcp_entries),
        "auto_approve_mcp": settings.auto_approve_mcp,
        "auto_approve_servers": list(settings.auto_approve_servers),
        "ask_tools": list(settings.ask_tools),
        "share_hermes_attachment_dirs": settings.share_hermes_attachment_dirs,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _load_hermes_config(hermes_home: Path | None = None) -> Mapping[str, Any]:
    use_readonly = hermes_home is None
    if not use_readonly:
        try:
            from hermes_constants import get_hermes_home
            active_home = Path(get_hermes_home()).expanduser().resolve()
            target_home = Path(hermes_home).expanduser().resolve()
            use_readonly = target_home == active_home
        except Exception:
            use_readonly = False
    if use_readonly:
        try:
            from hermes_cli.config import load_config_readonly
            cfg = load_config_readonly()
            if isinstance(cfg, Mapping):
                return cfg
        except Exception:
            pass
    home = _config.resolve_hermes_home(hermes_home)
    cfg = _config._load_yaml_file(home / "config.yaml")
    return cfg if isinstance(cfg, Mapping) else {}


def _nonempty_str(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return None


def _parse_model_config(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, str) and raw.strip():
        with suppress(Exception):
            parsed = json.loads(raw)
            if isinstance(parsed, Mapping):
                return parsed
    return {}


def _extract_branch_parent_from_row(row: Any, session_id: str) -> str | None:
    """Return the branch parent session ID ONLY when *row* explicitly represents a branch.

    Never returns ``parent_session_id`` for compression continuations, ``/new``
    resets, or subagent delegations.
    """
    if row is None:
        return None

    if isinstance(row, Mapping):
        raw_branched = row.get("branched_from") or row.get("_branched_from")
        raw_model_config = row.get("model_config")
        raw_lineage = row.get("lineage_kind")
        raw_parent = row.get("parent_session_id")
    else:
        raw_branched = getattr(row, "branched_from", None) or getattr(row, "_branched_from", None)
        raw_model_config = getattr(row, "model_config", None)
        raw_lineage = getattr(row, "lineage_kind", None)
        raw_parent = getattr(row, "parent_session_id", None)

    lineage_val = getattr(raw_lineage, "value", raw_lineage)
    lineage_str = str(lineage_val).strip().lower() if lineage_val is not None else ""
    if lineage_str in ("reset", "delegate"):
        return None

    mc = _parse_model_config(raw_model_config)
    branched_from = _nonempty_str(raw_branched) or _nonempty_str(mc.get("_branched_from"))
    parent_sid = _nonempty_str(raw_parent)

    candidate: str | None = None
    if branched_from:
        # Guard against a compression continuation of a previously branched
        # session, which inherits `_branched_from` from the original branch
        # root while its direct `parent_session_id` points to the compressed
        # intermediate session.
        if parent_sid and parent_sid != branched_from:
            return None
        candidate = branched_from
    elif lineage_str == "branch" and parent_sid:
        candidate = parent_sid

    if not candidate or candidate == session_id:
        return None
    return candidate


def _lookup_branch_parent_session_id(
    agent: Any,
    hermes_home: Path | str | None,
    session_id: str,
) -> str | None:
    """Read-only lookup of a branched session's parent Hermes session ID.

    Checks ``agent.persistence``, ``agent._session_db``, and finally a read-only
    ``persistence_assembly.open_persistence_reader(hermes_home)`` handle. All
    errors degrade gracefully to ``None``.
    """
    if not session_id:
        return None

    # 1. Active agent persistence handle (v1.0.0+)
    persistence = getattr(agent, "persistence", None)
    if persistence is not None:
        sessions_repo = getattr(persistence, "sessions", None)
        get_fn = getattr(sessions_repo, "get", None)
        if callable(get_fn):
            try:
                row = get_fn(session_id)
                if row is not None:
                    return _extract_branch_parent_from_row(row, session_id)
            except Exception as exc:
                logger.debug(
                    "antigravity-acp: branch lookup via agent.persistence failed for %s: %s",
                    session_id,
                    exc,
                )

    # 2. Legacy/wrapper agent._session_db handle
    session_db = getattr(agent, "_session_db", None)
    if session_db is not None:
        get_session_fn = getattr(session_db, "get_session", None)
        if callable(get_session_fn):
            try:
                row = get_session_fn(session_id)
                if row is not None:
                    return _extract_branch_parent_from_row(row, session_id)
            except Exception as exc:
                logger.debug(
                    "antigravity-acp: branch lookup via agent._session_db failed for %s: %s",
                    session_id,
                    exc,
                )

    # 3. Read-only fallback via persistence_assembly.open_persistence_reader
    try:
        from persistence_assembly import open_persistence_reader
    except Exception:
        return None

    resolved_home = _config.resolve_hermes_home(hermes_home)
    try:
        reader_cm = open_persistence_reader(resolved_home)
        if hasattr(reader_cm, "__enter__") and hasattr(reader_cm, "__exit__"):
            with reader_cm as reader:
                row = reader.sessions.get(session_id)
        else:
            try:
                row = reader_cm.sessions.get(session_id)
            finally:
                close_fn = getattr(reader_cm, "close", None)
                if callable(close_fn):
                    with suppress(Exception):
                        close_fn()
        if row is not None:
            return _extract_branch_parent_from_row(row, session_id)
    except Exception as exc:
        logger.debug(
            "antigravity-acp: branch lookup via open_persistence_reader failed for %s: %s",
            session_id,
            exc,
        )
    return None


def _record_matches_session(
    candidate: _session_store.SessionRecord,
    *,
    binary: str,
    gemini_dir: str,
    cwd: Path,
    config_fp: str,
    system_prompt_fp: str,
    prior_messages: Sequence[Mapping[str, Any]],
    prior_transcript_fp: str,
) -> bool:
    """Return True iff *candidate* matches all 6 session fields and the history.

    History matches the exact committed transcript or, when a clean user interrupt is
    pending, that transcript continued by the interrupted exchange (see
    :func:`pending_interrupt_matches`). A pending record never matches the bare committed
    transcript: without the interrupted text on disk a ``/undo`` cannot be told apart
    from Hermes merging the interrupted message into the new one, so start fresh.
    Without a pending interrupt, the committed transcript followed only by turns that
    were cancelled before dispatch (see :func:`unsent_redirect_messages`) also matches.
    """
    if not (
        bool(candidate.acp_session_id)
        and candidate.binary == str(binary)
        and candidate.gemini_dir == gemini_dir
        and candidate.cwd == str(cwd)
        and candidate.config_fp == config_fp
        and candidate.system_prompt_fp == system_prompt_fp
    ):
        return False
    if candidate.interrupted_prefix_count > 0:
        return pending_interrupt_matches(
            prior_messages,
            prefix_count=candidate.interrupted_prefix_count,
            prefix_fp=candidate.interrupted_prefix_fp,
            user_fp=candidate.interrupted_user_fp,
            partial_fp=candidate.interrupted_partial_fp,
        )
    if candidate.committed_history_count <= 0 or not candidate.committed_transcript_fp:
        return False
    if candidate.committed_history_count != len(prior_messages):
        return (
            unsent_redirect_messages(
                prior_messages,
                committed_count=candidate.committed_history_count,
                committed_transcript_fp=candidate.committed_transcript_fp,
                committed_last_assistant_fp=candidate.committed_last_assistant_fp,
            )
            is not None
        )
    return candidate.committed_transcript_fp == prior_transcript_fp and (
        not candidate.committed_last_assistant_fp
        or last_assistant_fingerprint(prior_messages) == candidate.committed_last_assistant_fp
    )


class _AsyncLoopThread:
    """Lazy-started dedicated daemon thread hosting an asyncio event loop."""

    def __init__(self, name: str = "hermes-antigravity-acp-loop") -> None:
        self._name = name
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stopped = False

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ready.set()
        try:
            loop.run_forever()
        finally:
            with suppress(Exception):
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                loop.run_until_complete(loop.shutdown_asyncgens())
            with suppress(Exception):
                loop.close()

    def ensure_started(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if (
                self._loop is not None
                and not self._loop.is_closed()
                and self._thread is not None
                and self._thread.is_alive()
            ):
                return self._loop
            self._stopped = False
            self._ready.clear()
            self._loop = None
            thread = threading.Thread(target=self._run_loop, name=self._name, daemon=True)
            self._thread = thread
            thread.start()
            self._ready.wait(timeout=10.0)
            loop = self._loop
            if loop is None or loop.is_closed():
                raise RuntimeError("Failed to start Antigravity ACP background event loop")
            return loop

    @property
    def is_running(self) -> bool:
        with self._lock:
            return (
                self._loop is not None
                and not self._loop.is_closed()
                and self._thread is not None
                and self._thread.is_alive()
            )

    def submit(self, coro: Awaitable[Any]) -> Future[Any]:
        loop = self.ensure_started()
        return asyncio.run_coroutine_threadsafe(coro, loop)  # type: ignore[arg-type]

    def run_sync(self, coro: Awaitable[Any], timeout: float | None = None) -> Any:
        fut = self.submit(coro)
        return fut.result(timeout=timeout)

    def stop(self, timeout: float = 5.0) -> None:
        with self._lock:
            loop = self._loop
            thread = self._thread
            self._loop = None
            self._thread = None
            self._stopped = True
        if loop is not None and not loop.is_closed():
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(loop.stop)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)


@dataclass
class PooledACPSession:
    """One live persistent ``agy acp`` session bound to ``(hermes_home_key, session_id)``."""

    key: tuple[str, str]
    acp: ACPSession
    bridge: LoopbackMCPBridge
    settings: PluginSettings
    cwd: Path
    extra_servers: tuple[str, ...]
    turn_lock: asyncio.Lock
    system_prompt_fp: str
    config_fp: str = ""
    binary: str = ""
    committed_history_count: int = 0
    committed_last_assistant_fp: str = ""
    committed_transcript_fp: str = ""
    last_used_monotonic: float = field(default_factory=time.monotonic)
    acp_session_id: str | None = None
    catalog_cache: dict[str, dict[str, Any]] = field(default_factory=dict)
    in_use: bool = False
    needs_reset: bool = False
    # Pending clean user interrupt on top of the committed boundary (see
    # ``pending_interrupt_matches``); ``interrupted_prefix_count == 0`` means none.
    interrupted_prefix_count: int = 0
    interrupted_prefix_fp: str = ""
    interrupted_user_fp: str = ""
    interrupted_partial_fp: str = ""
    interrupted_partial_text: str = field(default="", repr=False)
    # In-memory only: transcript fp of the history before the interrupted user message
    # and that message's normalized text, to recognise Hermes merging it into the next one.
    interrupted_base_fp: str = field(default="", repr=False)
    interrupted_user_text: str = field(default="", repr=False)
    # True when the current acquisition reused this session across a pending interrupt.
    resumed_after_interrupt: bool = False
    # User messages of turns cancelled before dispatch that the current acquisition's
    # history adds after the committed boundary: agy never saw them, so the next prompt
    # must carry them (see ``unsent_redirect_messages``). Reset on every acquisition.
    unsent_redirect_messages: tuple[Mapping[str, Any], ...] = field(default=(), repr=False)
    _catalog_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    _auto_permission_fn: PermissionHandler | None = field(default=None, repr=False)
    _interactive_permission_fn: PermissionHandler | None = field(default=None, repr=False)
    _elicitation_fn: ElicitationHandler | None = field(default=None, repr=False)
    _question_fn: QuestionHandler | None = field(default=None, repr=False)

    def touch(self) -> None:
        self.last_used_monotonic = time.monotonic()

    def refresh_catalog(self, agent: Any = None) -> dict[str, dict[str, Any]]:
        """Rebuild and cache the Hermes tool catalog for this session."""
        fresh = _bridge_tools.build_catalog(self.settings, agent)
        with self._catalog_lock:
            self.catalog_cache = fresh
            return dict(fresh)

    async def arefresh_catalog(
        self,
        agent: Any = None,
        turn_ctx: contextvars.Context | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Offload ``build_catalog`` onto an executor thread so the shared loop stays responsive."""
        loop = asyncio.get_running_loop()
        if turn_ctx is not None:
            ctx_copy = turn_ctx.copy()
            return await loop.run_in_executor(
                None,
                lambda: ctx_copy.run(self.refresh_catalog, agent),
            )
        return await loop.run_in_executor(None, self.refresh_catalog, agent)

    def get_catalog_snapshot(self, agent: Any = None) -> dict[str, dict[str, Any]]:
        """Return a thread-safe snapshot of the cached catalog, building if empty."""
        with self._catalog_lock:
            if self.catalog_cache:
                return dict(self.catalog_cache)
        return self.refresh_catalog(agent)

    def bind_turn_handlers(
        self,
        *,
        auto_permission: PermissionHandler | None,
        interactive_permission: PermissionHandler | None,
        elicitation_handler: ElicitationHandler | None,
        question_handler: QuestionHandler | None = None,
    ) -> None:
        self._auto_permission_fn = auto_permission
        self._interactive_permission_fn = interactive_permission
        self._elicitation_fn = elicitation_handler
        self._question_fn = question_handler

    def clear_turn_handlers(self) -> None:
        self._auto_permission_fn = None
        self._interactive_permission_fn = None
        self._elicitation_fn = None
        self._question_fn = None

    def mark_committed(
        self,
        prior_message_count: int,
        assistant_text: str,
        *,
        transcript_fp: str = "",
    ) -> None:
        """Advance delta tracking after a successful turn completes.

        Records the history size Hermes will pass on the *next* turn (all prior
        non-system messages + the user turn just sent + the assistant reply).
        """
        self.committed_history_count = prior_message_count + 2
        self.committed_last_assistant_fp = fingerprint_assistant_text(assistant_text)
        if transcript_fp:
            self.committed_transcript_fp = transcript_fp
        self.clear_pending_interrupt()
        self.touch()

    @property
    def has_pending_interrupt(self) -> bool:
        return self.interrupted_prefix_count > 0 and bool(self.interrupted_prefix_fp)

    def mark_interrupted(
        self,
        *,
        prior_messages: Sequence[Mapping[str, Any]],
        user_message: Mapping[str, Any],
        partial_text: str = "",
    ) -> None:
        """Record a clean user interrupt without touching the committed boundary.

        The pending prefix covers *prior_messages* plus the interrupted *user_message*;
        a later interrupt simply replaces it, so chained interrupts advance the pending
        state while the committed fields stay at the last completed turn.
        """
        prefix = [*prior_messages, user_message]
        self.interrupted_prefix_count = len(prefix)
        self.interrupted_prefix_fp = _session_store.transcript_fingerprint(prefix)
        self.interrupted_user_fp = message_fingerprint(user_message)
        self.interrupted_partial_fp = fingerprint_assistant_text(partial_text)
        self.interrupted_partial_text = (partial_text or "")[:MAX_INTERRUPTED_PARTIAL_CHARS]
        self.interrupted_base_fp = _session_store.transcript_fingerprint(prior_messages)
        self.interrupted_user_text = _normalize_content_for_fp(user_message.get("content"))[
            :MAX_INTERRUPTED_PARTIAL_CHARS
        ]
        self.needs_reset = False
        self.touch()

    def clear_pending_interrupt(self) -> None:
        self.interrupted_prefix_count = 0
        self.interrupted_prefix_fp = ""
        self.interrupted_user_fp = ""
        self.interrupted_partial_fp = ""
        self.interrupted_partial_text = ""
        self.interrupted_base_fp = ""
        self.interrupted_user_text = ""
        self.resumed_after_interrupt = False

    def pending_interrupt_matches(
        self,
        prior_messages: Sequence[Mapping[str, Any]],
        current_message: Mapping[str, Any] | None = None,
    ) -> bool:
        """Return True iff the new request continues this session's pending interrupt."""
        if not self.has_pending_interrupt:
            return False
        if pending_interrupt_matches(
            prior_messages,
            prefix_count=self.interrupted_prefix_count,
            prefix_fp=self.interrupted_prefix_fp,
            user_fp=self.interrupted_user_fp,
            partial_fp=self.interrupted_partial_fp,
            partial_text=self.interrupted_partial_text,
        ):
            return True
        # No assistant row was recorded, so Hermes merged the interrupted user message
        # into the new one (``_merge_consecutive_users``: ``prev + "\n\n" + new``, plain
        # strings only): history is back at the base and the new message is the
        # interrupted text, the "\n\n" separator, then non-empty new text. A ``/undo`` +
        # ``/retry`` or a new prompt that merely starts with the same text does not match.
        if current_message is None or not self.interrupted_user_text:
            return False
        if self.interrupted_partial_fp:
            # Hermes keeps a reply row after partial output, so it never merges users.
            return False
        if len(prior_messages) != self.interrupted_prefix_count - 1:
            return False
        if _session_store.transcript_fingerprint(prior_messages) != self.interrupted_base_fp:
            return False
        content = current_message.get("content")
        if not isinstance(content, str):
            return False
        current = content.lstrip()
        if not current.startswith(self.interrupted_user_text):
            return False
        # The stored text is stripped; the raw interrupted message may have ended in spaces/tabs.
        rest = current[len(self.interrupted_user_text):].lstrip(" \t")
        return rest.startswith("\n\n") and bool(rest[2:].strip())

    def unsent_after_committed(
        self,
        prior_messages: Sequence[Mapping[str, Any]],
    ) -> list[Mapping[str, Any]] | None:
        """Return the never-dispatched user messages *prior_messages* add after the committed
        boundary, or ``None``. Never matches while a dispatched interrupt is pending."""
        if self.has_pending_interrupt:
            return None
        return unsent_redirect_messages(
            prior_messages,
            committed_count=self.committed_history_count,
            committed_transcript_fp=self.committed_transcript_fp,
            committed_last_assistant_fp=self.committed_last_assistant_fp,
        )

    def to_session_record(
        self,
        *,
        home_key: str,
        session_id: str,
        gemini_dir: str,
    ) -> _session_store.SessionRecord | None:
        """Return the persisted resume record for this session's current state."""
        if not self.acp_session_id:
            return None
        now = time.time()
        return _session_store.SessionRecord(
            home_key=home_key,
            session_id=session_id,
            acp_session_id=self.acp_session_id,
            binary=self.binary,
            gemini_dir=gemini_dir,
            cwd=str(self.cwd),
            config_fp=self.config_fp,
            system_prompt_fp=self.system_prompt_fp,
            committed_history_count=self.committed_history_count,
            committed_transcript_fp=self.committed_transcript_fp,
            committed_last_assistant_fp=self.committed_last_assistant_fp,
            created_at=now,
            last_used_at=now,
            interrupted_prefix_count=self.interrupted_prefix_count,
            interrupted_prefix_fp=self.interrupted_prefix_fp,
            interrupted_user_fp=self.interrupted_user_fp,
            interrupted_partial_fp=self.interrupted_partial_fp,
        )

    def hydrate_from_record(self, record: _session_store.SessionRecord) -> None:
        """Restore delta-tracking (committed + pending interrupt) state from *record*."""
        self.committed_history_count = record.committed_history_count
        self.committed_last_assistant_fp = record.committed_last_assistant_fp
        self.committed_transcript_fp = record.committed_transcript_fp
        self.system_prompt_fp = record.system_prompt_fp
        self.interrupted_prefix_count = max(0, int(record.interrupted_prefix_count))
        self.interrupted_prefix_fp = record.interrupted_prefix_fp
        self.interrupted_user_fp = record.interrupted_user_fp
        self.interrupted_partial_fp = record.interrupted_partial_fp
        self.interrupted_partial_text = ""
        self.interrupted_base_fp = ""
        self.interrupted_user_text = ""

    async def close(self) -> None:
        """Tear down both the ``ACPSession`` subprocess and the loopback MCP bridge."""
        self.clear_turn_handlers()
        with suppress(Exception):
            await self.acp.close()
        with suppress(Exception):
            self.bridge.stop()


class ACPSessionPool:
    """Process-wide pool of persistent per-profile ``agy acp`` sessions."""

    def __init__(self, *, reaper_interval: float = 15.0) -> None:
        self._loop_thread = _AsyncLoopThread()
        self._lock = threading.Lock()
        self._sessions: dict[tuple[str, str], PooledACPSession] = {}
        self._creating_keys: set[tuple[str, str]] = set()
        self._key_locks: dict[tuple[str, str], asyncio.Lock] = {}
        self._lock_refs: dict[tuple[str, str], int] = {}
        self._reaper_interval = max(0.2, float(reaper_interval))
        self._reaper_task: asyncio.Task[None] | None = None
        self._total_turns: int = 0
        self._process_starts: int = 0
        self._process_restarts: int = 0
        self._failures_by_category: dict[str, int] = {}
        self._active_aux_pids: set[int] = set()

    def record_turn(self) -> None:
        """Increment the pool's read-only total turn counter."""
        with self._lock:
            self._total_turns += 1

    def record_restart(self) -> None:
        """Increment the pool's process restart counter."""
        with self._lock:
            self._process_restarts += 1

    def record_failure(self, category: str) -> None:
        """Increment the count for a normalized failure *category* (no prompts/IDs/paths)."""
        key = str(category or "other").strip().lower() or "other"
        with self._lock:
            self._failures_by_category[key] = self._failures_by_category.get(key, 0) + 1

    def diagnostics_summary(self) -> dict[str, Any]:
        """Return a read-only, count-only diagnostics snapshot (zero session IDs, prompts, or secrets)."""
        with self._lock:
            sessions = list(self._sessions.values())
            live_sessions = len(sessions)
            busy_sessions = sum(1 for s in sessions if s.in_use or s.turn_lock.locked())
            pids: set[int] = set(self._active_aux_pids)
            for s in sessions:
                proc = getattr(s.acp, "proc", None)
                pid = getattr(proc, "pid", None)
                if s.acp.is_alive and isinstance(pid, int) and pid > 0:
                    pids.add(pid)
            sorted_pids = sorted(pids)
            return {
                "live_sessions": live_sessions,
                "busy_sessions": busy_sessions,
                "active_processes": len(sorted_pids),
                "active_pids": sorted_pids,
                "total_turns": self._total_turns,
                "process_starts": self._process_starts,
                "process_restarts": self._process_restarts,
                "failures_by_category": dict(sorted(self._failures_by_category.items())),
            }

    def format_diagnostics_summary(self) -> str:
        """Format :meth:`diagnostics_summary` as a compact one-line troubleshooting string."""
        return format_diagnostics_summary_dict(self.diagnostics_summary())

    @property
    def loop_thread(self) -> _AsyncLoopThread:
        return self._loop_thread

    def submit(self, coro: Awaitable[Any]) -> Future[Any]:
        return self._loop_thread.submit(coro)

    def run_sync(self, coro: Awaitable[Any], timeout: float | None = None) -> Any:
        return self._loop_thread.run_sync(coro, timeout=timeout)

    def _drop_unused_key_lock_locked(self, key: tuple[str, str]) -> None:
        """Delete per-key lock only when no caller currently holds or awaits it."""
        if (
            self._lock_refs.get(key, 0) <= 0
            and key not in self._sessions
            and key not in self._creating_keys
        ):
            self._key_locks.pop(key, None)
            self._lock_refs.pop(key, None)

    @asynccontextmanager
    async def _acquire_key_lock(self, key: tuple[str, str]) -> AsyncIterator[None]:
        # Called on the pool's event loop. Refcounting guarantees reaper/eviction
        # never drops a lock while another coroutine holds or awaits it.
        with self._lock:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = asyncio.Lock()
                self._key_locks[key] = lock
            self._lock_refs[key] = self._lock_refs.get(key, 0) + 1
        try:
            async with lock:
                yield
        finally:
            with self._lock:
                remaining = self._lock_refs.get(key, 1) - 1
                if remaining <= 0:
                    self._lock_refs.pop(key, None)
                    self._drop_unused_key_lock_locked(key)
                else:
                    self._lock_refs[key] = remaining

    def _ensure_reaper_running(self) -> None:
        # Must be called on the pool's event loop.
        if self._reaper_task is not None and not self._reaper_task.done():
            return
        self._reaper_task = asyncio.create_task(self._reaper_loop(), name="acp-session-reaper")

    async def _reaper_loop(self) -> None:
        try:
            while True:
                await asyncio.sleep(self._reaper_interval)
                await self._reap_idle_sessions()
        except asyncio.CancelledError:
            raise

    async def _reap_idle_sessions(self) -> None:
        now = time.monotonic()
        expired: list[PooledACPSession] = []
        with self._lock:
            for key, sess in list(self._sessions.items()):
                ttl = sess.settings.session_idle_ttl_seconds
                if not sess.in_use and not sess.turn_lock.locked():
                    if sess.needs_reset or not sess.acp.is_alive or (now - sess.last_used_monotonic) >= ttl:
                        expired.append(self._sessions.pop(key))
                        self._drop_unused_key_lock_locked(key)
        for sess in expired:
            logger.debug("antigravity-acp: reaping idle session %s", sess.key)
            await sess.close()

    def _is_reusable(
        self,
        pooled: PooledACPSession,
        *,
        binary: str,
        cwd: Path,
        system_prompt_fp: str,
        config_fp: str,
        prior_messages: Sequence[Mapping[str, Any]],
        current_message: Mapping[str, Any] | None = None,
    ) -> bool:
        if pooled.needs_reset:
            return False
        if not pooled.acp.is_alive or not pooled.bridge.is_running:
            return False
        if pooled.binary != binary or pooled.cwd != cwd or pooled.config_fp != config_fp:
            return False
        if pooled.system_prompt_fp != system_prompt_fp:
            return False

        if pooled.has_pending_interrupt:
            # Only a continuation of the interrupted exchange may reuse the session; the
            # bare committed history after an interrupt means /undo or a rewrite.
            return pooled.pending_interrupt_matches(prior_messages, current_message)

        prior_count = len(prior_messages)
        if prior_count != pooled.committed_history_count:
            # Turns cancelled before dispatch (agy never saw them) may follow the boundary.
            return pooled.unsent_after_committed(prior_messages) is not None
        if pooled.committed_history_count == 0:
            return True
        if pooled.committed_last_assistant_fp:
            if last_assistant_fingerprint(prior_messages) != pooled.committed_last_assistant_fp:
                return False
        if pooled.committed_transcript_fp:
            if _session_store.transcript_fingerprint(prior_messages) != pooled.committed_transcript_fp:
                return False
        return True

    async def _reserve_creation_slot(
        self,
        max_concurrent: int,
        *,
        key: tuple[str, str],
    ) -> None:
        """Atomically enforce ``max_concurrent_sessions`` and reserve ``key`` in ``_creating_keys``."""
        evict_list: list[PooledACPSession] = []
        with self._lock:
            other_sessions = [
                (k, s)
                for k, s in self._sessions.items()
                if k != key
            ]
            other_creating = {k for k in self._creating_keys if k != key}
            # Count unique occupied/in-flight slots outside `key`.
            occupied_other_keys = {k for k, _ in other_sessions} | other_creating
            overflow = len(occupied_other_keys) - (max_concurrent - 1)
            if overflow > 0:
                idle_candidates = sorted(
                    (
                        (s.last_used_monotonic, k, s)
                        for k, s in other_sessions
                        if k not in other_creating and not s.in_use and not s.turn_lock.locked()
                    ),
                    key=lambda item: item[0],
                )
                if len(idle_candidates) < overflow:
                    self._failures_by_category["pool_full"] = (
                        self._failures_by_category.get("pool_full", 0) + 1
                    )
                    pool_err = ACPError(
                        f"Antigravity ACP session pool is full ({max_concurrent} active sessions); "
                        "wait for an active turn to finish or raise max_concurrent_sessions."
                    )
                    pool_err._pool_failure_recorded = True  # type: ignore[attr-defined]
                    raise pool_err
                for _, evict_key, evict_sess in idle_candidates[:overflow]:
                    self._sessions.pop(evict_key, None)
                    self._drop_unused_key_lock_locked(evict_key)
                    evict_list.append(evict_sess)
            self._creating_keys.add(key)

        for sess in evict_list:
            logger.debug("antigravity-acp: evicting oldest idle session %s for capacity", sess.key)
            await sess.close()

    async def ensure_session(
        self,
        *,
        home_key: str,
        session_id: str,
        settings: PluginSettings,
        binary: str,
        cwd: Path,
        system_prompt: str,
        prior_messages: Sequence[Mapping[str, Any]],
        model: str | None = None,
        thinking: str | None = None,
        mode: str | None = None,
        extra_args: tuple[str, ...] | None = None,
        agent: Any = None,
        hermes_home: Path | None = None,
        turn_ctx: contextvars.Context | None = None,
        current_message: Mapping[str, Any] | None = None,
    ) -> tuple[PooledACPSession, bool]:
        """Return ``(pooled_session, needs_history_seed)`` on the pool's event loop.

        Reuses a healthy matching session, or cleanly replaces a dead/diverged
        session while signaling ``needs_history_seed=True`` when prior turns
        must be condensed into the fresh session's opening prompt.
        """
        return await self._ensure_session(
            home_key=home_key,
            session_id=session_id,
            settings=settings,
            binary=binary,
            cwd=cwd,
            system_prompt=system_prompt,
            prior_messages=prior_messages,
            model=model,
            thinking=thinking,
            mode=mode,
            extra_args=extra_args,
            agent=agent,
            hermes_home=hermes_home,
            turn_ctx=turn_ctx,
            current_message=current_message,
            acquire_turn_lock=False,
        )

    @asynccontextmanager
    async def acquire_session(
        self,
        *,
        home_key: str,
        session_id: str,
        settings: PluginSettings,
        binary: str,
        cwd: Path,
        system_prompt: str,
        prior_messages: Sequence[Mapping[str, Any]],
        model: str | None = None,
        thinking: str | None = None,
        mode: str | None = None,
        extra_args: tuple[str, ...] | None = None,
        agent: Any = None,
        hermes_home: Path | None = None,
        turn_ctx: contextvars.Context | None = None,
        current_message: Mapping[str, Any] | None = None,
    ) -> AsyncIterator[tuple[PooledACPSession, bool]]:
        """Atomically ensure a session and hold its ``turn_lock`` with ``in_use=True``."""
        pooled, needs_history_seed = await self._ensure_session(
            home_key=home_key,
            session_id=session_id,
            settings=settings,
            binary=binary,
            cwd=cwd,
            system_prompt=system_prompt,
            prior_messages=prior_messages,
            model=model,
            thinking=thinking,
            mode=mode,
            extra_args=extra_args,
            agent=agent,
            hermes_home=hermes_home,
            turn_ctx=turn_ctx,
            current_message=current_message,
            acquire_turn_lock=True,
        )
        try:
            yield pooled, needs_history_seed
        finally:
            pooled.in_use = False
            pooled.touch()
            pooled.turn_lock.release()

    async def _ensure_session(
        self,
        *,
        home_key: str,
        session_id: str,
        settings: PluginSettings,
        binary: str,
        cwd: Path,
        system_prompt: str,
        prior_messages: Sequence[Mapping[str, Any]],
        model: str | None = None,
        thinking: str | None = None,
        mode: str | None = None,
        extra_args: tuple[str, ...] | None = None,
        agent: Any = None,
        hermes_home: Path | None = None,
        turn_ctx: contextvars.Context | None = None,
        current_message: Mapping[str, Any] | None = None,
        acquire_turn_lock: bool = False,
    ) -> tuple[PooledACPSession, bool]:
        key = (home_key, session_id)
        system_fp = fingerprint_text(system_prompt)

        extra_mcp_entries: list[dict[str, Any]] = []
        if settings.extra_mcp_servers:
            hermes_cfg = _load_hermes_config(hermes_home)
            extra_mcp_entries = _bridge_tools.build_extra_mcp_servers(
                hermes_cfg,
                settings.extra_mcp_servers,
            )
        extra_server_names = tuple(
            str(entry["name"])
            for entry in extra_mcp_entries
            if isinstance(entry, Mapping) and entry.get("name")
        )
        config_fp = _settings_session_fingerprint(settings, binary, cwd, extra_mcp_entries)

        async with self._acquire_key_lock(key):
            had_needs_reset = False
            replacing_existing = False
            replaced_acp_session_id: str | None = None
            existing: PooledACPSession | None
            with self._lock:
                existing = self._sessions.get(key)

            if existing is not None:
                locked_existing = existing
                await locked_existing.turn_lock.acquire()
                keep_lock = False
                try:
                    with self._lock:
                        still_present = self._sessions.get(key) is locked_existing
                    if still_present:
                        if self._is_reusable(
                            locked_existing,
                            binary=binary,
                            cwd=cwd,
                            system_prompt_fp=system_fp,
                            config_fp=config_fp,
                            prior_messages=prior_messages,
                            current_message=current_message,
                        ):
                            locked_existing.settings = settings
                            locked_existing.resumed_after_interrupt = locked_existing.has_pending_interrupt
                            locked_existing.unsent_redirect_messages = tuple(
                                locked_existing.unsent_after_committed(prior_messages) or ()
                            )
                            locked_existing.touch()
                            if acquire_turn_lock:
                                locked_existing.in_use = True
                                keep_lock = True
                            return locked_existing, False
                        had_needs_reset = bool(locked_existing.needs_reset)
                        replacing_existing = True
                        replaced_acp_session_id = locked_existing.acp_session_id
                        with self._lock:
                            if self._sessions.get(key) is locked_existing:
                                self._sessions.pop(key, None)
                        await locked_existing.close()
                    else:
                        existing = None
                finally:
                    if not keep_lock:
                        locked_existing.turn_lock.release()

            resolved_home = _config.resolve_hermes_home(hermes_home)
            additional_dirs = _config.resolve_attachment_dirs(settings, resolved_home, cwd)

            store: _session_store.SessionStore | None = None
            resume_record: _session_store.SessionRecord | None = None
            fork_record: _session_store.SessionRecord | None = None
            branch_parent_id: str | None = None
            if settings.persist_sessions:
                store = _session_store.SessionStore(resolved_home)
                if had_needs_reset or not prior_messages:
                    if had_needs_reset and replaced_acp_session_id and prior_messages:
                        await asyncio.to_thread(
                            store.delete,
                            home_key,
                            session_id,
                            expected_acp_session_id=replaced_acp_session_id,
                        )
                    else:
                        await asyncio.to_thread(store.delete, home_key, session_id)
                else:
                    prior_transcript_fp = _session_store.transcript_fingerprint(prior_messages)
                    candidate = await asyncio.to_thread(store.load, home_key, session_id)
                    if candidate is not None:
                        if _record_matches_session(
                            candidate,
                            binary=str(binary),
                            gemini_dir=settings.gemini_dir,
                            cwd=cwd,
                            config_fp=config_fp,
                            system_prompt_fp=system_fp,
                            prior_messages=prior_messages,
                            prior_transcript_fp=prior_transcript_fp,
                        ):
                            resume_record = candidate
                        else:
                            logger.debug(
                                "antigravity-acp: persisted session %s diverged from history/settings; "
                                "deleting stale row and starting fresh",
                                key,
                            )
                            await asyncio.to_thread(
                                store.delete,
                                home_key,
                                session_id,
                                expected_acp_session_id=candidate.acp_session_id,
                                expected_last_used_at=candidate.last_used_at,
                            )

                    if existing is None and resume_record is None:
                        branch_parent_id = await asyncio.to_thread(
                            _lookup_branch_parent_session_id,
                            agent,
                            resolved_home,
                            session_id,
                        )
                        if branch_parent_id and branch_parent_id != session_id:
                            parent_key = (home_key, branch_parent_id)
                            live_parent_busy = False
                            live_parent_snapshot: _session_store.SessionRecord | None = None
                            with self._lock:
                                live_parent = self._sessions.get(parent_key)
                                if live_parent is not None:
                                    if (
                                        live_parent.in_use
                                        or live_parent.needs_reset
                                        or live_parent.turn_lock.locked()
                                    ):
                                        live_parent_busy = True
                                    elif live_parent.acp_session_id and (
                                        live_parent.committed_history_count > 0
                                        or live_parent.has_pending_interrupt
                                    ):
                                        live_parent_snapshot = live_parent.to_session_record(
                                            home_key=home_key,
                                            session_id=branch_parent_id,
                                            gemini_dir=live_parent.settings.gemini_dir,
                                        )
                            if not live_parent_busy:
                                parent_candidate = await asyncio.to_thread(
                                    store.load,
                                    home_key,
                                    branch_parent_id,
                                )
                                if parent_candidate is None:
                                    parent_candidate = live_parent_snapshot
                                if parent_candidate is not None and _record_matches_session(
                                    parent_candidate,
                                    binary=str(binary),
                                    gemini_dir=settings.gemini_dir,
                                    cwd=cwd,
                                    config_fp=config_fp,
                                    system_prompt_fp=system_fp,
                                    prior_messages=prior_messages,
                                    prior_transcript_fp=prior_transcript_fp,
                                ):
                                    fork_record = parent_candidate

            await self._reserve_creation_slot(settings.max_concurrent_sessions, key=key)
            displaced: PooledACPSession | None = None
            hydrated = False
            try:
                pooled: PooledACPSession | None = None
                fallback_restart = False
                if resume_record is not None:
                    try:
                        pooled = await self._create_session(
                            key=key,
                            settings=settings,
                            binary=binary,
                            cwd=cwd,
                            system_prompt=system_prompt,
                            system_prompt_fp=system_fp,
                            config_fp=config_fp,
                            extra_mcp_entries=extra_mcp_entries,
                            extra_server_names=extra_server_names,
                            model=model,
                            thinking=thinking,
                            mode=mode,
                            extra_args=extra_args,
                            agent=agent,
                            turn_ctx=turn_ctx,
                            resume_session_id=resume_record.acp_session_id,
                            additional_directories=additional_dirs,
                            is_restart=replacing_existing,
                        )
                        pooled.hydrate_from_record(resume_record)
                        pooled.resumed_after_interrupt = pooled.has_pending_interrupt
                        pooled.unsent_redirect_messages = tuple(
                            pooled.unsent_after_committed(prior_messages) or ()
                        )
                        hydrated = True
                    except (ACPError, TimeoutError, OSError) as exc:
                        if isinstance(exc, ACPError) and exc.is_auth_required:
                            raise
                        logger.debug(
                            "antigravity-acp: session/resume failed for %s (%s); "
                            "falling back to fresh session/new",
                            key,
                            exc,
                        )
                        if store is not None:
                            await asyncio.to_thread(
                                store.delete,
                                home_key,
                                session_id,
                                expected_acp_session_id=resume_record.acp_session_id,
                                expected_last_used_at=resume_record.last_used_at,
                            )
                        pooled = None
                        fallback_restart = True
                elif fork_record is not None:
                    try:
                        pooled = await self._create_session(
                            key=key,
                            settings=settings,
                            binary=binary,
                            cwd=cwd,
                            system_prompt=system_prompt,
                            system_prompt_fp=system_fp,
                            config_fp=config_fp,
                            extra_mcp_entries=extra_mcp_entries,
                            extra_server_names=extra_server_names,
                            model=model,
                            thinking=thinking,
                            mode=mode,
                            extra_args=extra_args,
                            agent=agent,
                            turn_ctx=turn_ctx,
                            fork_session_id=fork_record.acp_session_id,
                            additional_directories=additional_dirs,
                            is_restart=replacing_existing,
                        )
                        pooled.hydrate_from_record(fork_record)
                        pooled.resumed_after_interrupt = pooled.has_pending_interrupt
                        pooled.unsent_redirect_messages = tuple(
                            pooled.unsent_after_committed(prior_messages) or ()
                        )
                        hydrated = True
                    except (ACPError, TimeoutError, OSError) as exc:
                        if isinstance(exc, ACPError) and exc.is_auth_required:
                            raise
                        logger.debug(
                            "antigravity-acp: session/fork failed for %s from parent %s (%s); "
                            "falling back to fresh session/new",
                            key,
                            branch_parent_id,
                            exc,
                        )
                        pooled = None
                        fallback_restart = True

                if pooled is None:
                    pooled = await self._create_session(
                        key=key,
                        settings=settings,
                        binary=binary,
                        cwd=cwd,
                        system_prompt=system_prompt,
                        system_prompt_fp=system_fp,
                        config_fp=config_fp,
                        extra_mcp_entries=extra_mcp_entries,
                        extra_server_names=extra_server_names,
                        model=model,
                        thinking=thinking,
                        mode=mode,
                        extra_args=extra_args,
                        agent=agent,
                        turn_ctx=turn_ctx,
                        additional_directories=additional_dirs,
                        is_restart=replacing_existing or fallback_restart,
                    )

                lock_acquired = False
                try:
                    if acquire_turn_lock:
                        await pooled.turn_lock.acquire()
                        pooled.in_use = True
                        lock_acquired = True
                    with self._lock:
                        prev = self._sessions.get(key)
                        if prev is not None and prev is not pooled:
                            displaced = prev
                        self._sessions[key] = pooled
                        self._creating_keys.discard(key)
                except BaseException:
                    if lock_acquired:
                        pooled.in_use = False
                        pooled.turn_lock.release()
                    raise
            except BaseException:
                with self._lock:
                    self._creating_keys.discard(key)
                    self._drop_unused_key_lock_locked(key)
                raise

            if displaced is not None:
                with suppress(Exception):
                    await displaced.close()

            try:
                self._ensure_reaper_running()
            except BaseException:
                if acquire_turn_lock:
                    pooled.in_use = False
                    pooled.turn_lock.release()
                raise
            return pooled, (False if hydrated else bool(prior_messages))

    async def _create_session(
        self,
        *,
        key: tuple[str, str],
        settings: PluginSettings,
        binary: str,
        cwd: Path,
        system_prompt: str,
        system_prompt_fp: str,
        config_fp: str,
        extra_mcp_entries: list[dict[str, Any]],
        extra_server_names: tuple[str, ...],
        model: str | None,
        thinking: str | None,
        mode: str | None,
        extra_args: tuple[str, ...] | None,
        agent: Any,
        turn_ctx: contextvars.Context | None = None,
        resume_session_id: str | None = None,
        fork_session_id: str | None = None,
        additional_directories: Sequence[str] | None = None,
        is_restart: bool = False,
    ) -> PooledACPSession:
        holder: dict[str, PooledACPSession | None] = {"pooled": None}

        def _catalog_provider(active_agent: Any) -> list[dict[str, Any]]:
            pooled_ref = holder["pooled"]
            if pooled_ref is None:
                return []
            if active_agent is not None:
                catalog = pooled_ref.refresh_catalog(active_agent)
            else:
                catalog = pooled_ref.get_catalog_snapshot()
            return _bridge_tools.public_catalog(catalog)

        def _tool_dispatcher(
            name: str,
            arguments: dict[str, Any],
            active_agent: Any,
            session_meta: dict[str, Any],
        ) -> dict[str, Any]:
            pooled_ref = holder["pooled"]
            if pooled_ref is None:
                return {
                    "content": [{"type": "text", "text": '{"error": "ACP session not initialized"}'}],
                    "isError": True,
                }
            catalog = pooled_ref.get_catalog_snapshot(active_agent)
            return _bridge_tools.dispatch_tool(
                name,
                arguments,
                catalog,
                settings=pooled_ref.settings,
                agent=active_agent,
                session_meta=session_meta,
            )

        async def _auto_permission_router(
            call: dict[str, Any],
            options: list[dict[str, Any]],
        ) -> str | None:
            pooled_ref = holder["pooled"]
            handler = pooled_ref._auto_permission_fn if pooled_ref is not None else None
            if handler is None:
                return None
            result = handler(call, options)
            if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
                return await result  # type: ignore[misc]
            return result

        async def _interactive_permission_router(
            call: dict[str, Any],
            options: list[dict[str, Any]],
        ) -> str | None:
            pooled_ref = holder["pooled"]
            handler = pooled_ref._interactive_permission_fn if pooled_ref is not None else None
            if handler is None:
                return None
            result = handler(call, options)
            if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
                return await result  # type: ignore[misc]
            return result

        async def _elicitation_router(params: dict[str, Any]) -> dict[str, Any]:
            pooled_ref = holder["pooled"]
            handler = pooled_ref._elicitation_fn if pooled_ref is not None else None
            if handler is None:
                return {"action": "decline"}
            result = handler(params)
            if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
                return await result  # type: ignore[misc]
            return result

        async def _question_router(question: dict[str, Any]) -> str | None:
            pooled_ref = holder["pooled"]
            handler = pooled_ref._question_fn if pooled_ref is not None else None
            if handler is None:
                return None
            result = handler(question)
            if asyncio.iscoroutine(result) or hasattr(result, "__await__"):
                return await result  # type: ignore[misc]
            return result

        bridge = LoopbackMCPBridge(
            catalog_provider=_catalog_provider,
            tool_dispatcher=_tool_dispatcher,
        )
        bridge.start()

        acp = ACPSession(
            binary,
            settings,
            cwd=cwd,
            extra_args=extra_args,
            auto_permission=_auto_permission_router,
            interactive_permission=_interactive_permission_router,
            elicitation_handler=_elicitation_router,
            question_handler=_question_router,
        )
        pooled = PooledACPSession(
            key=key,
            acp=acp,
            bridge=bridge,
            settings=settings,
            cwd=cwd,
            extra_servers=extra_server_names,
            turn_lock=asyncio.Lock(),
            system_prompt_fp=system_prompt_fp,
            config_fp=config_fp,
            binary=binary,
        )
        holder["pooled"] = pooled
        # Pre-populate catalog off the event loop before session/new so agy's
        # initial tools/list sees tools immediately without blocking other turns.
        with suppress(Exception):
            await pooled.arefresh_catalog(agent, turn_ctx)

        safe_extra_mcp_entries: list[dict[str, Any]] = []
        for entry in extra_mcp_entries:
            if not isinstance(entry, Mapping):
                continue
            violation = _bridge_tools.find_extra_mcp_credential_violation(entry)
            if violation:
                logger.warning(
                    "antigravity-acp: refusing to forward credential-bearing extra_mcp_servers "
                    "entry %r (%s); move it to bridged_mcp_servers instead.",
                    entry.get("name"),
                    violation,
                )
                continue
            safe_extra_mcp_entries.append(dict(entry))

        mcp_servers = [
            bridge.mcp_server_entry(_config.BRIDGE_SERVER_NAME),
            *safe_extra_mcp_entries,
        ]
        try:
            await acp.open(cwd=cwd)
            with self._lock:
                self._process_starts += 1
                if is_restart:
                    self._process_restarts += 1
            await acp.start_session(
                cwd=cwd,
                mcp_servers=mcp_servers,
                system_prompt=system_prompt,
                resume_session_id=resume_session_id,
                fork_session_id=fork_session_id,
                model=model,
                thinking=thinking,
                mode=mode or settings.default_mode,
                additional_directories=additional_directories,
            )
            pooled.acp_session_id = acp.session_id
            pooled.touch()
            return pooled
        except BaseException:
            await pooled.close()
            raise

    async def run_aux_turn(
        self,
        *,
        binary: str,
        settings: PluginSettings,
        content_blocks: list[dict[str, Any]],
        system_prompt: str = "",
        model: str | None = None,
        thinking: str | None = None,
        extra_args: tuple[str, ...] | None = None,
        callbacks: TurnCallbacks | None = None,
        inactivity_timeout: float | None = None,
        on_session_created: Callable[[ACPSession], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> TurnResult:
        """Run one lightweight ephemeral no-MCP ACP turn (permissions auto-declined)."""
        with tempfile.TemporaryDirectory(prefix="hermes-agy-aux-", ignore_cleanup_errors=True) as tmpdir:
            acp = ACPSession(
                binary,
                settings,
                cwd=tmpdir,
                extra_args=extra_args,
                auto_permission=None,
                interactive_permission=None,
                elicitation_handler=None,
            )
            acp.prepare_for_turn()
            if on_session_created is not None:
                on_session_created(acp)
            aux_pid: int | None = None
            try:
                if acp._turn_cancelled or (cancel_check is not None and cancel_check()):
                    return TurnResult(stop_reason="cancelled", interrupted=True)
                await acp.open(cwd=tmpdir)
                proc = getattr(acp, "proc", None)
                pid = getattr(proc, "pid", None)
                with self._lock:
                    self._process_starts += 1
                    if isinstance(pid, int) and pid > 0:
                        aux_pid = pid
                        self._active_aux_pids.add(pid)
                if acp._turn_cancelled or (cancel_check is not None and cancel_check()):
                    return TurnResult(stop_reason="cancelled", interrupted=True)
                await acp.start_session(
                    cwd=tmpdir,
                    mcp_servers=[],
                    system_prompt=system_prompt,
                    model=model,
                    thinking=None,
                    mode="default",
                )
                # Clamp against the live session (the default or unobserved model's real levels,
                # none at all on orchestrator models) so a requested level never raises.
                clamped_thinking = _acp_protocol.clamp_thinking_for_session(acp, thinking)
                if clamped_thinking:
                    await acp.set_model(None, clamped_thinking)
                if acp._turn_cancelled or (cancel_check is not None and cancel_check()):
                    return TurnResult(stop_reason="cancelled", interrupted=True)
                timeout = (
                    float(inactivity_timeout)
                    if inactivity_timeout is not None
                    else float(settings.turn_inactivity_timeout_seconds)
                )
                return await acp.prompt(
                    content_blocks,
                    callbacks=callbacks,
                    inactivity_timeout=timeout,
                    cancel_check=cancel_check,
                )
            finally:
                if aux_pid is not None:
                    with self._lock:
                        self._active_aux_pids.discard(aux_pid)
                await acp.close()
                # The aux session ran in this unique temp dir: drop its native agy files too.
                await _acp_protocol.remove_throwaway_session_files(acp, tmpdir)

    async def aclose_session(
        self,
        home_key: str,
        session_id: str,
        *,
        expected: PooledACPSession | None = None,
    ) -> None:
        key = (home_key, session_id)
        sess: PooledACPSession | None = None
        with self._lock:
            current = self._sessions.get(key)
            if current is not None and (expected is None or current is expected):
                sess = self._sessions.pop(key, None)
                self._drop_unused_key_lock_locked(key)
        if sess is not None:
            await sess.close()

    def close_session(self, home_key: str, session_id: str) -> None:
        if not self._loop_thread.is_running:
            with self._lock:
                key = (home_key, session_id)
                self._sessions.pop(key, None)
                self._drop_unused_key_lock_locked(key)
            return
        with suppress(Exception):
            self._loop_thread.run_sync(self.aclose_session(home_key, session_id), timeout=10.0)

    def list_session_keys(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._sessions.keys())

    async def shutdown_all(self) -> None:
        reaper = self._reaper_task
        self._reaper_task = None
        if reaper is not None and not reaper.done():
            reaper.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await reaper

        with self._lock:
            sessions = list(self._sessions.values())
            self._sessions.clear()
            self._creating_keys.clear()
            for key in list(self._key_locks):
                self._drop_unused_key_lock_locked(key)

        for sess in sessions:
            with suppress(Exception):
                await sess.close()

    def shutdown_all_sync(self) -> None:
        if self._loop_thread.is_running:
            with suppress(Exception):
                self._loop_thread.run_sync(self.shutdown_all(), timeout=10.0)
        else:
            with self._lock:
                sessions = list(self._sessions.values())
                self._sessions.clear()
                self._creating_keys.clear()
                self._key_locks.clear()
                self._lock_refs.clear()
            for sess in sessions:
                with suppress(Exception):
                    sess.bridge.stop()
        self._loop_thread.stop(timeout=5.0)


def format_diagnostics_summary_dict(summary: Mapping[str, Any]) -> str:
    """Format a read-only diagnostics dict as a compact one-line troubleshooting string."""
    live = int(summary.get("live_sessions") or 0)
    busy = int(summary.get("busy_sessions") or 0)
    procs = int(summary.get("active_processes") or 0)
    raw_pids = summary.get("active_pids") or ()
    pids = [int(p) for p in raw_pids if isinstance(p, int) and not isinstance(p, bool) and p > 0]
    turns = int(summary.get("total_turns") or 0)
    starts = int(summary.get("process_starts") or 0)
    restarts = int(summary.get("process_restarts") or 0)
    raw_failures = summary.get("failures_by_category")
    failures = (
        {
            str(k): int(v)
            for k, v in sorted(raw_failures.items())
            if isinstance(v, int) and not isinstance(v, bool) and v > 0
        }
        if isinstance(raw_failures, Mapping)
        else {}
    )

    live_part = f"{live} live ({busy} busy)" if busy else f"{live} live"
    pid_part = f" [pids: {', '.join(str(p) for p in pids)}]" if pids else ""
    parts = [
        live_part,
        f"{procs} {'proc' if procs == 1 else 'procs'}{pid_part}",
        f"{turns} {'turn' if turns == 1 else 'turns'}",
        f"{starts} {'start' if starts == 1 else 'starts'}",
        f"{restarts} {'restart' if restarts == 1 else 'restarts'}",
    ]
    if failures:
        fail_str = ", ".join(f"{k}={v}" for k, v in failures.items())
        parts.append(f"failures: {fail_str}")
    return "Pool: " + ", ".join(parts)


_POOL_LOCK = threading.Lock()
_SESSION_POOL: ACPSessionPool | None = None
_ATEXIT_REGISTERED = False


def peek_session_pool() -> ACPSessionPool | None:
    """Return the singleton :class:`ACPSessionPool` if already created, without starting one."""
    with _POOL_LOCK:
        return _SESSION_POOL


def get_diagnostics_summary() -> dict[str, Any]:
    """Return a read-only, count-only diagnostics summary for the active session pool."""
    pool = peek_session_pool()
    if pool is None:
        return {
            "live_sessions": 0,
            "busy_sessions": 0,
            "active_processes": 0,
            "active_pids": [],
            "total_turns": 0,
            "process_starts": 0,
            "process_restarts": 0,
            "failures_by_category": {},
        }
    return pool.diagnostics_summary()


def format_diagnostics_summary() -> str:
    """Return a compact one-line troubleshooting summary for the active session pool."""
    return format_diagnostics_summary_dict(get_diagnostics_summary())


def get_session_pool() -> ACPSessionPool:
    """Return the process-wide :class:`ACPSessionPool` singleton."""
    global _SESSION_POOL, _ATEXIT_REGISTERED
    with _POOL_LOCK:
        if _SESSION_POOL is None:
            _SESSION_POOL = ACPSessionPool()
        if not _ATEXIT_REGISTERED:
            atexit.register(shutdown_all_sync)
            _ATEXIT_REGISTERED = True
        return _SESSION_POOL


def shutdown_all_sync() -> None:
    """Tear down the singleton session pool cleanly (called on ``atexit``)."""
    with _POOL_LOCK:
        pool = _SESSION_POOL
    if pool is not None:
        pool.shutdown_all_sync()
