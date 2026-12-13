"""SQLite-backed opaque session mapping store for persistent ACP session resume.

Persists ``(home_key, session_id) -> acp_session_id`` metadata under
``<hermes_home>/cache/antigravity-acp/sessions.sqlite3`` using stdlib
``sqlite3`` in WAL mode so concurrent Hermes processes (Desktop, Gateway, CLI)
sharing one ``$HERMES_HOME`` can safely resume Antigravity sessions and reuse
server-side prompt caches across restarts.

Only opaque IDs, SHA-256 hashes, integer counts, and timestamps are stored —
never prompt text, message bodies, or credentials. All disk/SQLite errors
degrade gracefully to a debug-logged no-op so turns are never interrupted.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import sqlite3
import time
from typing import Any

logger = logging.getLogger(__name__)

MAX_AGE_SECONDS: float = 30 * 86400
MAX_ROWS_PER_HOME: int = 500

_STORE_RELATIVE_DIR = Path("cache") / "antigravity-acp"
_STORE_FILENAME = "sessions.sqlite3"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS acp_sessions (
    home_key TEXT NOT NULL,
    session_id TEXT NOT NULL,
    acp_session_id TEXT NOT NULL,
    binary TEXT NOT NULL,
    gemini_dir TEXT NOT NULL,
    cwd TEXT NOT NULL,
    config_fp TEXT NOT NULL,
    system_prompt_fp TEXT NOT NULL,
    committed_history_count INTEGER NOT NULL,
    committed_transcript_fp TEXT NOT NULL,
    committed_last_assistant_fp TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_used_at REAL NOT NULL,
    interrupted_prefix_count INTEGER NOT NULL DEFAULT 0,
    interrupted_prefix_fp TEXT NOT NULL DEFAULT '',
    interrupted_user_fp TEXT NOT NULL DEFAULT '',
    interrupted_partial_fp TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (home_key, session_id)
);
CREATE INDEX IF NOT EXISTS idx_acp_sessions_home_last_used
    ON acp_sessions (home_key, last_used_at);
"""

# Columns added after v0.3.1. Older store files are migrated in place with
# ``ALTER TABLE ... ADD COLUMN`` (each column carries a constant default).
_MIGRATION_COLUMNS: tuple[tuple[str, str], ...] = (
    ("interrupted_prefix_count", "INTEGER NOT NULL DEFAULT 0"),
    ("interrupted_prefix_fp", "TEXT NOT NULL DEFAULT ''"),
    ("interrupted_user_fp", "TEXT NOT NULL DEFAULT ''"),
    ("interrupted_partial_fp", "TEXT NOT NULL DEFAULT ''"),
)


@dataclass(frozen=True)
class SessionRecord:
    """Opaque persisted mapping from a Hermes session to an Antigravity ACP session."""

    home_key: str
    session_id: str
    acp_session_id: str
    binary: str
    gemini_dir: str
    cwd: str
    config_fp: str
    system_prompt_fp: str
    committed_history_count: int
    committed_transcript_fp: str
    committed_last_assistant_fp: str
    created_at: float
    last_used_at: float
    # Pending clean user interrupt (``/stop`` or mid-turn redirect) on top of the
    # committed boundary: the first ``interrupted_prefix_count`` messages (ending
    # with the interrupted user message) hash to ``interrupted_prefix_fp``.
    # ``interrupted_prefix_count == 0`` means no interrupt is pending.
    interrupted_prefix_count: int = 0
    interrupted_prefix_fp: str = ""
    interrupted_user_fp: str = ""
    interrupted_partial_fp: str = ""


def normalize_content_for_fp(content: Any) -> str:
    """Normalize OpenAI/Anthropic/plain message content into a canonical text representation.

    Raw image bytes/URLs are replaced by short SHA-256 hashes so large payloads
    are normalized deterministically without keeping binary data around.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                kind = item.get("type")
                if kind in ("text", "input_text"):
                    txt = str(item.get("text") or "").strip()
                    if txt:
                        parts.append(txt)
                elif kind == "image_url":
                    raw_url = item.get("image_url")
                    url = (
                        str(raw_url.get("url") or "")
                        if isinstance(raw_url, Mapping)
                        else str(raw_url or "")
                    )
                    digest = hashlib.sha256(url.encode("utf-8", errors="replace")).hexdigest()[:16]
                    parts.append(f"[img:{digest}]")
                elif kind == "image":
                    mime = str(item.get("mimeType") or item.get("mime_type") or "").strip().lower()
                    data = str(item.get("data") or "")
                    digest = hashlib.sha256(data.encode("utf-8", errors="replace")).hexdigest()[:16]
                    parts.append(f"[img:{mime}:{digest}]" if mime else f"[img:{digest}]")
                elif kind == "input_image":
                    raw_url = item.get("image_url")
                    if raw_url is None:
                        raw_url = item.get("url")
                    url = (
                        str(raw_url.get("url") or "")
                        if isinstance(raw_url, Mapping)
                        else str(raw_url or "")
                    )
                    mime = str(item.get("mimeType") or item.get("mime_type") or "").strip().lower()
                    payload = json.dumps(
                        {
                            "url": url,
                            "mime": mime,
                            "data": str(item.get("data") or ""),
                            "file_id": str(item.get("file_id") or ""),
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    digest = hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:16]
                    parts.append(f"[input_image:{mime}:{digest}]")
                elif kind in ("input_audio", "audio"):
                    inner = item.get("input_audio") if isinstance(item.get("input_audio"), Mapping) else item
                    mime_or_fmt = str(
                        inner.get("mimeType")
                        or inner.get("mime_type")
                        or item.get("mimeType")
                        or item.get("mime_type")
                        or inner.get("format")
                        or item.get("format")
                        or ""
                    ).strip().lower()
                    data = str(inner.get("data") or item.get("data") or "")
                    digest = hashlib.sha256(data.encode("utf-8", errors="replace")).hexdigest()[:16]
                    parts.append(f"[audio:{mime_or_fmt}:{digest}]")
                elif kind in ("file", "input_file"):
                    inner = item.get("file") if isinstance(item.get("file"), Mapping) else item
                    mime = str(
                        inner.get("mimeType")
                        or inner.get("mime_type")
                        or item.get("mimeType")
                        or item.get("mime_type")
                        or ""
                    ).strip().lower()
                    payload = json.dumps(
                        {
                            "filename": str(
                                inner.get("filename")
                                or inner.get("name")
                                or item.get("filename")
                                or item.get("name")
                                or ""
                            ),
                            "uri": str(
                                inner.get("uri")
                                or inner.get("file_url")
                                or item.get("uri")
                                or item.get("file_url")
                                or ""
                            ),
                            "file_id": str(inner.get("file_id") or item.get("file_id") or ""),
                            "text": str(
                                inner.get("text")
                                if isinstance(inner.get("text"), str)
                                else (item.get("text") if isinstance(item.get("text"), str) else "")
                            ),
                            "blob": str(
                                inner.get("blob")
                                or inner.get("file_data")
                                or inner.get("data")
                                or item.get("blob")
                                or item.get("file_data")
                                or item.get("data")
                                or ""
                            ),
                        },
                        sort_keys=True,
                        ensure_ascii=False,
                    )
                    digest = hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()[:16]
                    parts.append(f"[file:{mime}:{digest}]")
                elif kind == "tool_use":
                    tu_id = str(item.get("id") or "")
                    tu_name = str(item.get("name") or "")
                    tu_input = json.dumps(
                        item.get("input"),
                        sort_keys=True,
                        ensure_ascii=False,
                        default=str,
                    )
                    parts.append(f"[tool_use:{tu_id}:{tu_name}:{tu_input}]")
                elif kind == "tool_result":
                    tr_id = str(item.get("tool_use_id") or "")
                    tr_body = normalize_content_for_fp(item.get("content"))
                    parts.append(f"[tool_result:{tr_id}:{tr_body}]")
                elif isinstance(item.get("text"), str) and item["text"].strip():
                    parts.append(item["text"].strip())
            elif isinstance(item, str) and item.strip():
                parts.append(item.strip())
        return "\n".join(parts).strip()
    return str(content).strip()


def _normalize_message_for_fp(msg: Mapping[str, Any]) -> tuple[str, str]:
    role = str(msg.get("role") or "").strip().lower()
    parts: list[str] = []

    if role == "tool":
        tool_name = str(msg.get("name") or "").strip()
        tool_call_id = str(msg.get("tool_call_id") or "").strip()
        if tool_name or tool_call_id:
            parts.append(f"[tool:{tool_name}:{tool_call_id}]")

    content_norm = normalize_content_for_fp(msg.get("content"))
    if content_norm:
        parts.append(content_norm)

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        tc_parts: list[str] = []
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            fn = tc.get("function")
            fn_map = fn if isinstance(fn, Mapping) else {}
            tc_id = str(tc.get("id") or "")
            tc_name = str(fn_map.get("name") or tc.get("name") or "")
            tc_args = fn_map.get("arguments")
            if not isinstance(tc_args, str):
                tc_args = (
                    json.dumps(tc_args, sort_keys=True, ensure_ascii=False, default=str)
                    if tc_args is not None
                    else ""
                )
            tc_parts.append(f"{tc_id}:{tc_name}:{tc_args}")
        if tc_parts:
            parts.append("[tool_calls:" + "|".join(tc_parts) + "]")

    return role, "\n".join(parts)


def transcript_fingerprint(messages: Sequence[Mapping[str, Any]]) -> str:
    """Return a deterministic SHA-256 hex digest over all non-system messages.

    Hashes the ordered sequence of ``(role, normalized_content)`` with explicit
    length-prefixed framing so identical transcripts produce identical digests
    while ``/rewind``, ``/undo``, in-place ``/compact``, mid-history edits, or
    provider detours produce a distinct digest. Returns ``""`` when there are no
    non-system messages.
    """
    hasher = hashlib.sha256()
    count = 0
    for msg in messages:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role in ("system", "developer"):
            continue
        norm_role, norm_content = _normalize_message_for_fp(msg)
        role_bytes = norm_role.encode("utf-8", errors="replace")
        content_bytes = norm_content.encode("utf-8", errors="replace")
        hasher.update(f"{len(role_bytes)}:".encode("ascii"))
        hasher.update(role_bytes)
        hasher.update(f":{len(content_bytes)}:".encode("ascii"))
        hasher.update(content_bytes)
        hasher.update(b"\n")
        count += 1
    if count == 0:
        return ""
    return hasher.hexdigest()


class SessionStore:
    """WAL-mode SQLite store for opaque Antigravity ACP session resume metadata."""

    def __init__(
        self,
        hermes_home: Path | str,
        *,
        max_age_seconds: float = MAX_AGE_SECONDS,
        max_rows_per_home: int = MAX_ROWS_PER_HOME,
    ) -> None:
        self.hermes_home = Path(hermes_home).expanduser()
        self.db_dir = self.hermes_home / _STORE_RELATIVE_DIR
        self.db_path = self.db_dir / _STORE_FILENAME
        self.max_age_seconds = max(0.0, float(max_age_seconds))
        self.max_rows_per_home = max(1, int(max_rows_per_home))

    def _connect(self, *, create: bool) -> sqlite3.Connection | None:
        if not create and not self.db_path.is_file():
            return None

        if create:
            self.db_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                self.db_dir.chmod(0o700)
            except OSError as exc:
                logger.warning(
                    "antigravity-acp: could not enforce 0700 permissions on %s (%s); "
                    "refusing to use session store",
                    self.db_dir,
                    exc,
                )
                return None

        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        try:
            if os.name != "nt":
                try:
                    self.db_path.chmod(0o600)
                except OSError as exc:
                    logger.warning(
                        "antigravity-acp: could not enforce 0600 permissions on %s (%s); "
                        "refusing to persist session store",
                        self.db_path,
                        exc,
                    )
                    conn.close()
                    return None
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute("PRAGMA synchronous=NORMAL")
            if create:
                conn.executescript(_SCHEMA_SQL)
            self._migrate(conn)
            return conn
        except BaseException:
            with suppress(Exception):
                conn.close()
            raise

    @staticmethod
    def _migrate(conn: sqlite3.Connection) -> None:
        """Add columns missing from an older store file (no-op when current or absent)."""
        existing = {str(row[1]) for row in conn.execute("PRAGMA table_info(acp_sessions)")}
        if not existing:
            return
        for name, decl in _MIGRATION_COLUMNS:
            if name in existing:
                continue
            try:
                with conn:
                    conn.execute(f"ALTER TABLE acp_sessions ADD COLUMN {name} {decl}")
            except sqlite3.OperationalError as exc:
                # Another process sharing this HERMES_HOME migrated concurrently.
                if "duplicate column" not in str(exc).lower():
                    raise

    def load(self, home_key: str, session_id: str) -> SessionRecord | None:
        """Load one persisted :class:`SessionRecord`, or ``None`` if absent/expired/unreadable."""
        if not home_key or not session_id:
            return None
        try:
            conn = self._connect(create=False)
            if conn is None:
                return None
            try:
                row = conn.execute(
                    """
                    SELECT
                        home_key, session_id, acp_session_id, binary, gemini_dir, cwd,
                        config_fp, system_prompt_fp, committed_history_count,
                        committed_transcript_fp, committed_last_assistant_fp,
                        created_at, last_used_at,
                        interrupted_prefix_count, interrupted_prefix_fp,
                        interrupted_user_fp, interrupted_partial_fp
                    FROM acp_sessions
                    WHERE home_key = ? AND session_id = ?
                    """,
                    (home_key, session_id),
                ).fetchone()
                if row is None:
                    return None
                record = SessionRecord(
                    home_key=str(row[0]),
                    session_id=str(row[1]),
                    acp_session_id=str(row[2]),
                    binary=str(row[3]),
                    gemini_dir=str(row[4]),
                    cwd=str(row[5]),
                    config_fp=str(row[6]),
                    system_prompt_fp=str(row[7]),
                    committed_history_count=int(row[8]),
                    committed_transcript_fp=str(row[9]),
                    committed_last_assistant_fp=str(row[10]),
                    created_at=float(row[11]),
                    last_used_at=float(row[12]),
                    interrupted_prefix_count=int(row[13] or 0),
                    interrupted_prefix_fp=str(row[14] or ""),
                    interrupted_user_fp=str(row[15] or ""),
                    interrupted_partial_fp=str(row[16] or ""),
                )
                if self.max_age_seconds > 0 and (time.time() - record.last_used_at) > self.max_age_seconds:
                    with suppress(sqlite3.Error, OSError):
                        with conn:
                            conn.execute(
                                "DELETE FROM acp_sessions "
                                "WHERE home_key = ? AND session_id = ? "
                                "AND acp_session_id = ? AND last_used_at = ?",
                                (home_key, session_id, record.acp_session_id, record.last_used_at),
                            )
                    return None
                return record
            finally:
                conn.close()
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.debug("antigravity-acp: session store load failed (%s): %s", self.db_path, exc)
            return None

    def save(self, record: SessionRecord) -> None:
        """Upsert *record* and opportunistically prune expired and excess rows."""
        if not record.home_key or not record.session_id or not record.acp_session_id:
            return
        now = time.time()
        created_at = record.created_at if record.created_at > 0 else now
        last_used_at = record.last_used_at if record.last_used_at > 0 else now
        try:
            conn = self._connect(create=True)
            if conn is None:
                return
            try:
                with conn:
                    conn.execute(
                        """
                        INSERT INTO acp_sessions (
                            home_key, session_id, acp_session_id, binary, gemini_dir, cwd,
                            config_fp, system_prompt_fp, committed_history_count,
                            committed_transcript_fp, committed_last_assistant_fp,
                            created_at, last_used_at,
                            interrupted_prefix_count, interrupted_prefix_fp,
                            interrupted_user_fp, interrupted_partial_fp
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        ON CONFLICT(home_key, session_id) DO UPDATE SET
                            acp_session_id = excluded.acp_session_id,
                            binary = excluded.binary,
                            gemini_dir = excluded.gemini_dir,
                            cwd = excluded.cwd,
                            config_fp = excluded.config_fp,
                            system_prompt_fp = excluded.system_prompt_fp,
                            committed_history_count = excluded.committed_history_count,
                            committed_transcript_fp = excluded.committed_transcript_fp,
                            committed_last_assistant_fp = excluded.committed_last_assistant_fp,
                            created_at = CASE
                                WHEN acp_sessions.acp_session_id = excluded.acp_session_id
                                    THEN acp_sessions.created_at
                                ELSE excluded.created_at
                            END,
                            last_used_at = excluded.last_used_at,
                            interrupted_prefix_count = excluded.interrupted_prefix_count,
                            interrupted_prefix_fp = excluded.interrupted_prefix_fp,
                            interrupted_user_fp = excluded.interrupted_user_fp,
                            interrupted_partial_fp = excluded.interrupted_partial_fp
                        """,
                        (
                            record.home_key,
                            record.session_id,
                            record.acp_session_id,
                            record.binary,
                            record.gemini_dir,
                            record.cwd,
                            record.config_fp,
                            record.system_prompt_fp,
                            int(record.committed_history_count),
                            record.committed_transcript_fp,
                            record.committed_last_assistant_fp,
                            float(created_at),
                            float(last_used_at),
                            max(0, int(record.interrupted_prefix_count)),
                            record.interrupted_prefix_fp,
                            record.interrupted_user_fp,
                            record.interrupted_partial_fp,
                        ),
                    )
                    if self.max_age_seconds > 0:
                        cutoff = now - self.max_age_seconds
                        conn.execute(
                            "DELETE FROM acp_sessions WHERE last_used_at < ?",
                            (cutoff,),
                        )
                    conn.execute(
                        """
                        DELETE FROM acp_sessions
                        WHERE home_key = ?
                          AND session_id NOT IN (
                              SELECT session_id FROM acp_sessions
                              WHERE home_key = ?
                              ORDER BY last_used_at DESC, rowid DESC
                              LIMIT ?
                          )
                        """,
                        (record.home_key, record.home_key, self.max_rows_per_home),
                    )
            finally:
                conn.close()
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.debug("antigravity-acp: session store save failed (%s): %s", self.db_path, exc)

    def delete(
        self,
        home_key: str,
        session_id: str,
        *,
        expected_acp_session_id: str | None = None,
        expected_last_used_at: float | None = None,
    ) -> None:
        """Delete one persisted mapping if present (graceful no-op on error)."""
        if not home_key or not session_id:
            return
        try:
            conn = self._connect(create=False)
            if conn is None:
                return
            try:
                sql = "DELETE FROM acp_sessions WHERE home_key = ? AND session_id = ?"
                params: list[Any] = [home_key, session_id]
                if expected_acp_session_id is not None:
                    sql += " AND acp_session_id = ?"
                    params.append(expected_acp_session_id)
                if expected_last_used_at is not None:
                    sql += " AND last_used_at = ?"
                    params.append(float(expected_last_used_at))
                with conn:
                    conn.execute(sql, tuple(params))
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            logger.debug("antigravity-acp: session store delete failed (%s): %s", self.db_path, exc)
