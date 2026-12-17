"""Strictly read-only, fail-safe access to ``agy``'s native per-session SQLite log.

``agy`` reports upstream API failures (``QUOTA_EXHAUSTED``, 429/``RESOURCE_EXHAUSTED``, 5xx, a
mid-reply 404, Claude's ``INVALID_THINKING_SIGNATURE``) as a normal ``end_turn`` reply; only its
session log shows the turn ended on an error step. Verified live on agy 1.5.30: the log is
``<gemini_dir or ~/.gemini>/antigravity-cli/conversations/<sessionId>.db`` with
``steps(idx, step_type, status, ..., error_details, ..., step_payload, ...)`` and no ``.meta``
sidecar; workspace ownership lives in ``trajectory_metadata_blob``.

Every reader here returns ``None`` (never raises) when the file is missing, locked, a link,
unreadable or of an unknown schema, so a normal turn is never broken by it. Error patterns
follow T3 Code's verified ``AntigravityTurnOutcome.ts``.
"""
from __future__ import annotations

from contextlib import closing, suppress
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sqlite3
import stat
from typing import Any
from urllib import parse as urllib_parse

logger = logging.getLogger(__name__)

# CORTEX_STEP_TYPE_ERROR_MESSAGE in the native trajectory.
ERROR_STEP_TYPE = 17
# CORTEX_STEP_TYPE_PLANNER_RESPONSE: the model answered within this turn.
PLANNER_RESPONSE_STEP_TYPE = 15
# The harness error text leads the payload; a Go stack trace follows it.
MAX_ERROR_PAYLOAD_BYTES = 16_384
_MAX_METADATA_BLOB_BYTES = 1024 * 1024
_BUSY_TIMEOUT_MS = 100

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_UUID4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$", re.IGNORECASE
)

# The Go harness's rendering of a Google API error. Status is a gRPC code or an HTTP status line.
_API_ERROR_RE = re.compile(
    r"Error (\d{3}), Message: ((?:(?!, Status: |Error \d{3}, Message: ).)+), "
    r"Status: ([A-Z_]+|\d{3}[^\x00-\x1f\x7f-\x9f,\n]*)",
    re.DOTALL,
)
# Antigravity 1.5 with a Google account writes "STATUS (code NNN): message".
_STATUS_ERROR_RE = re.compile(r"(?<![A-Z_])([A-Z_]+) \(code (\d{3})\): ([^\x00-\x1f\x7f-\x9f]+)")
_QUOTA_EXHAUSTED_RE = re.compile(
    r"\breason:QUOTA_EXHAUSTED\b|third[- ]party quota reached|"
    r"(?:\b\d+-hour\s+|\bweekly\s+|\bdaily\s+)?(?:third[- ]party\s+)?usage limit reached\b",
    re.IGNORECASE,
)
_QUOTA_STEP_TEXT_RE = re.compile(
    r"\b(?:usage limit reached|you have reached your (?:current quota|usage limit)|"
    r"quota (?:limit reached|exhausted))\b",
    re.IGNORECASE,
)
# Quota refusal messages emitted by live agy (including 1.5.32's "5-hour usage limit reached"
# and "5-hour third-party usage limit reached", which may follow partial text on refusal).
_QUOTA_REPLY_RE = re.compile(
    r"(?:\b(?:\d+-hour|weekly|daily)\s+(?:third[- ]party\s+)?usage limit reached\b"
    r"|\bthird[- ]party quota reached\b"
    r"|\byou have reached your (?:current quota|usage limit)\b"
    r"|(?:^|\n)\s*(?:(?:#+\s*|\*\*?)?(?:error:\s*)?(?:usage limit reached\b|quota (?:limit reached|exhausted)\b)))",
    re.IGNORECASE,
)
_CONNECTION_LOST_REPLY_RE = re.compile(
    r"^\s*Agent connection was lost and could not be re-established(?::\s*(.*)|\.\s*$|\s*$)",
    re.IGNORECASE | re.DOTALL,
)
# Claude rejects a saved thinking block without a valid signature; it sits in the native
# history, so every later prompt to that session fails the same way.
_INVALID_THINKING_SIGNATURE_RE = re.compile(
    r"\bmessages\.\d+\.content\.\d+(?:\.thinking\.signature: Field required"
    r"|: Invalid `signature` in `thinking` block)"
)
_GO_DURATION = r"(?:\d+(?:\.\d+)?(?:ns|us|µs|μs|ms|h|m|s))+"
_RESET_DELAY_RE = re.compile(r"\bquotaResetDelay:(" + _GO_DURATION + r")(?=[\s\]])")
_RETRY_DELAY_RE = re.compile(r"\bretryDelay:(" + _GO_DURATION + r")(?=[\s\]])")
_RESETS_IN_RE = re.compile(r"\bResets in (" + _GO_DURATION + r")(?!\w|\.\d)")
_GO_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)(ns|us|µs|μs|ms|h|m|s)")
_GO_DURATION_UNIT_SECONDS: dict[str, float] = {
    "ns": 1e-9,
    "us": 1e-6,
    "µs": 1e-6,
    "μs": 1e-6,
    "ms": 1e-3,
    "s": 1.0,
    "m": 60.0,
    "h": 3600.0,
}
_PATHLIKE_RE = re.compile(r"(?:[A-Za-z]:)?(?:[/\\][^\s/\\'\"]+){2,}")
_MAX_PUBLIC_MESSAGE_CHARS = 200
_MAX_STATUS_NAME_CHARS = 64
# ``/c:/…`` (or the legacy ``/c|/…``) after percent-decoding a Windows ``file://`` URI path.
_WINDOWS_DRIVE_URI_RE = re.compile(r"^/([A-Za-z])[:|](?=[/\\]|$)")

# Native trajectory metadata proto field numbers (``trajectory_metadata_blob.data``).
_TRAJECTORY_WORKSPACES = 1
_WORKSPACE_URI = 1
_TRAJECTORY_SESSION_ID = 6
_TRAJECTORY_WORKSPACE_URIS = 7


@dataclass(frozen=True)
class SessionLogMark:
    """The session log's state just before ``session/prompt`` (see :func:`mark_session_log`)."""

    path: Path
    identity: tuple[int, int] | None
    start_index: int


@dataclass(frozen=True)
class LastStep:
    step_type: int
    payload_text: str
    reached_model: bool


@dataclass(frozen=True)
class TurnFailure:
    """An upstream failure ``agy`` reported as a normal turn end.

    ``kind`` is one of ``quota_exhausted``, ``rate_limited``, ``server_error``,
    ``connection_lost``, ``invalid_thinking_signature``, ``transient_not_found`` or
    ``provider_error``.
    """

    kind: str
    message: str
    status_code: int | None
    retryable: bool
    code: str | None = None
    reset_after_seconds: float | None = None
    needs_fresh_session: bool = False


def resolve_agy_data_root(gemini_dir: str = "") -> Path:
    """``agy``'s data dir: ``<gemini_dir>/antigravity-cli``, else the OS account's ``~/.gemini``.

    Mirrors how the plugin launches ``agy``: ``--gemini-dir`` when configured, otherwise the
    passwd home directory (the environment ``HOME`` only with
    ``HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME=1``).
    """
    if gemini_dir:
        base = Path(os.path.expandvars(os.path.expanduser(str(gemini_dir))))
    else:
        base = Path.home() / ".gemini"
        if os.name != "nt" and os.environ.get("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME") != "1":
            with suppress(Exception):
                import pwd

                base = Path(pwd.getpwuid(os.getuid()).pw_dir) / ".gemini"
    return base / "antigravity-cli"


def _managed_path(root: Path, segments: tuple[str, ...], kind: str) -> tuple[Path, os.stat_result] | None:
    """Prove an entry sits at its literal path below *root*: every component exists with the
    expected type and none is a link (a link could point at another session's database)."""
    try:
        real_root = Path(os.path.realpath(root))
        if not real_root.is_dir():
            return None
        current = real_root
        info: os.stat_result | None = None
        for index, segment in enumerate(segments):
            current = current / segment
            info = os.lstat(current)
            expect_file = kind == "file" and index == len(segments) - 1
            if stat.S_ISLNK(info.st_mode):
                return None
            if expect_file and not stat.S_ISREG(info.st_mode):
                return None
            if not expect_file and not stat.S_ISDIR(info.st_mode):
                return None
        if info is None or os.path.realpath(current) != str(current):
            return None
        return current, info
    except (OSError, ValueError):
        return None


def _connect_read_only(path: Path) -> sqlite3.Connection:
    uri = "file:" + urllib_parse.quote(str(path)) + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT_MS / 1000.0)
    try:
        conn.execute(f"PRAGMA busy_timeout = {_BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA query_only = 1")
    except BaseException:
        conn.close()
        raise
    return conn


def _has_table(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
    ).fetchone()
    return row is not None


def mark_session_log(data_root: Path | None, session_id: str | None) -> SessionLogMark | None:
    """Record the log's last step index before a prompt (``-1`` when the file does not exist yet).

    ``None`` when the log cannot be read safely: then no outcome check runs for the turn.
    """
    if data_root is None or not isinstance(session_id, str) or not _SESSION_ID_RE.match(session_id):
        return None
    segments = ("conversations", f"{session_id}.db")
    if _managed_path(data_root, ("conversations",), "directory") is None:
        return None
    managed = _managed_path(data_root, segments, "file")
    if managed is None:
        candidate = Path(os.path.realpath(data_root)).joinpath(*segments)
        try:
            os.lstat(candidate)
        except FileNotFoundError:
            return SessionLogMark(path=candidate, identity=None, start_index=-1)
        except OSError:
            return None
        return None  # Present but not provably this session's own regular file.
    path, info = managed
    try:
        with closing(_connect_read_only(path)) as conn:
            if not _has_table(conn, "steps"):
                return None
            row = conn.execute("SELECT max(idx) FROM steps").fetchone()
    except (sqlite3.Error, OSError, ValueError):
        return None
    index = row[0] if row else None
    start = index if isinstance(index, int) and not isinstance(index, bool) else -1
    return SessionLogMark(path=path, identity=(info.st_dev, info.st_ino), start_index=start)


def _decode(value: Any) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    return ""


def read_last_step(mark: SessionLogMark | None) -> LastStep | None:
    """The last step this prompt added (``idx > mark.start_index``) from the same file, or ``None``."""
    if mark is None:
        return None
    try:
        info = os.lstat(mark.path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            return None
        if os.path.realpath(mark.path) != str(mark.path):
            return None
        if mark.identity is not None and (info.st_dev, info.st_ino) != mark.identity:
            return None
        with closing(_connect_read_only(mark.path)) as conn:
            if not _has_table(conn, "steps"):
                return None
            row = conn.execute(
                "SELECT step_type, substr(error_details, 1, ?), substr(step_payload, 1, ?) "
                "FROM steps WHERE idx > ? ORDER BY idx DESC LIMIT 1",
                (MAX_ERROR_PAYLOAD_BYTES, MAX_ERROR_PAYLOAD_BYTES, mark.start_index),
            ).fetchone()
            if row is None or not isinstance(row[0], int) or isinstance(row[0], bool):
                return None
            reached = conn.execute(
                "SELECT 1 FROM steps WHERE idx > ? AND step_type = ? LIMIT 1",
                (mark.start_index, PLANNER_RESPONSE_STEP_TYPE),
            ).fetchone()
    except (sqlite3.Error, OSError, ValueError):
        return None
    step_type = row[0]
    text = ""
    if step_type == ERROR_STEP_TYPE:
        text = "\n".join(part for part in (_decode(row[2]), _decode(row[1])) if part)
    return LastStep(step_type=step_type, payload_text=text, reached_model=reached is not None)


def _go_duration_seconds(text: str) -> float | None:
    total = 0.0
    for amount, unit in _GO_DURATION_PART_RE.findall(text):
        total += float(amount) * _GO_DURATION_UNIT_SECONDS.get(unit, 0.0)
    return total if total > 0 else None


def _reset_after_seconds(text: str) -> float | None:
    for pattern in (_RESET_DELAY_RE, _RETRY_DELAY_RE, _RESETS_IN_RE):
        match = pattern.search(text)
        if match:
            seconds = _go_duration_seconds(match.group(1))
            if seconds is not None:
                return seconds
    return None


def format_reset_delay(seconds: float | None) -> str:
    """``"4m42s"``-style text for a reset delay (``""`` when unknown)."""
    if seconds is None or seconds <= 0:
        return ""
    total = int(round(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    parts = [f"{hours}h" if hours else "", f"{minutes}m" if minutes else "", f"{secs}s" if secs else ""]
    return "".join(parts) or "1s"


def _public_message(text: str) -> str:
    """An upstream API message made safe to show: one line, no paths, bounded."""
    cleaned = " ".join(_PATHLIKE_RE.sub("[path]", text).split())
    if len(cleaned) > _MAX_PUBLIC_MESSAGE_CHARS:
        cleaned = cleaned[: _MAX_PUBLIC_MESSAGE_CHARS - 1].rstrip() + "…"
    return cleaned


def _api_error(text: str) -> tuple[str, str, str] | None:
    """``(http_status, message, status_name)`` of the first API error in *text*."""
    match = _API_ERROR_RE.search(text)
    if match:
        return match.group(1), match.group(2), match.group(3)
    match = _STATUS_ERROR_RE.search(text)
    if match:
        return match.group(2), match.group(3), match.group(1)
    return None


def _connection_lost_failure(reply_text: str) -> TurnFailure | None:
    if not reply_text:
        return None
    match = _CONNECTION_LOST_REPLY_RE.match(reply_text)
    if not match:
        return None
    detail = _public_message(match.group(1) or "")
    msg = "Antigravity agent connection was lost and could not be re-established" + (
        f": {detail}" if detail else ""
    )
    return TurnFailure(
        kind="connection_lost",
        message=msg,
        status_code=503,
        retryable=True,
        code="CONNECTION_LOST",
        needs_fresh_session=True,
    )


def _quota_failure(
    *,
    reset_after: float | None,
    refusal: bool,
    code: str | None = None,
) -> TurnFailure:
    reset = format_reset_delay(reset_after)
    return TurnFailure(
        kind="quota_exhausted",
        message="Antigravity quota exhausted for this period"
        + (f" (resets in {reset})" if reset else "")
        + (" (stopReason=refusal)" if refusal else " (QUOTA_EXHAUSTED)"),
        status_code=429,
        retryable=False,
        code=code or "QUOTA_EXHAUSTED",
        reset_after_seconds=reset_after,
    )


def classify_turn_failure(
    stop_reason: str,
    step: LastStep | None,
    reply_text: str = "",
    *,
    quota_exhausted_hint: bool = False,
    quota_reset_after_seconds: float | None = None,
) -> TurnFailure | None:
    """The failure a settled turn hides, from its stop reason, last log step, and reply text.

    Distinguishes quota refusals (step-17 quota/429 errors, quota refusal text, or a confirmed
    exhausted quota hint) from ordinary content/safety ``refusal`` stops, and catches silent
    connection-loss replies anchored at the start of the assistant text.
    """
    refusal = (stop_reason or "").strip().lower() == "refusal"
    reply = reply_text if isinstance(reply_text, str) else ""
    error_text = step.payload_text if step is not None and step.step_type == ERROR_STEP_TYPE else None

    if error_text is None:
        if refusal and (_QUOTA_REPLY_RE.search(reply) or quota_exhausted_hint):
            return _quota_failure(
                reset_after=_reset_after_seconds(reply) or quota_reset_after_seconds,
                refusal=True,
            )
        return _connection_lost_failure(reply)

    api_error = _api_error(error_text)
    reset_after = (
        _reset_after_seconds(error_text)
        or _reset_after_seconds(reply)
        or quota_reset_after_seconds
    )
    if _QUOTA_EXHAUSTED_RE.search(error_text) or _QUOTA_STEP_TEXT_RE.search(error_text):
        return _quota_failure(
            reset_after=reset_after,
            refusal=refusal,
            code=(api_error[2] if api_error else None) or "QUOTA_EXHAUSTED",
        )
    if _INVALID_THINKING_SIGNATURE_RE.search(error_text):
        return TurnFailure(
            kind="invalid_thinking_signature",
            message=(
                "Antigravity's saved conversation can no longer be sent to the model "
                "(INVALID_THINKING_SIGNATURE); the next message starts a fresh Antigravity session"
            ),
            status_code=500,
            retryable=True,
            code="INVALID_THINKING_SIGNATURE",
            needs_fresh_session=True,
        )
    if api_error is None:
        if refusal and (_QUOTA_REPLY_RE.search(reply) or quota_exhausted_hint):
            return _quota_failure(reset_after=reset_after, refusal=True)
        conn_lost = _connection_lost_failure(reply)
        if conn_lost is not None:
            return conn_lost
        return TurnFailure(
            kind="provider_error",
            message="Antigravity stopped this turn because of an upstream error",
            status_code=None,
            retryable=False,
        )
    http_status, raw_message, status_name = api_error
    status_name = _public_message(status_name)[:_MAX_STATUS_NAME_CHARS].strip()
    public = _public_message(raw_message)
    if http_status == "429" or status_name == "RESOURCE_EXHAUSTED":
        if refusal:
            return _quota_failure(
                reset_after=reset_after,
                refusal=True,
                code=status_name or "QUOTA_EXHAUSTED",
            )
        reset = format_reset_delay(reset_after)
        return TurnFailure(
            kind="rate_limited",
            message=f"Antigravity rate limited (429 {status_name or 'RESOURCE_EXHAUSTED'}): {public}"
            + (f" (retry in {reset})" if reset else ""),
            status_code=429,
            retryable=True,
            code=status_name or None,
            reset_after_seconds=reset_after,
        )
    status_num = int(http_status)
    if status_num >= 500:
        return TurnFailure(
            kind="server_error",
            message=f"Antigravity upstream server error ({http_status} {status_name}): {public}",
            status_code=status_num,
            retryable=True,
            code=status_name or None,
        )
    if http_status == "404" and step is not None and step.reached_model:
        # After the model already answered this turn, a 404 is a transient edge error.
        return TurnFailure(
            kind="transient_not_found",
            message=f"Antigravity transient upstream error after the reply started (404 {status_name})",
            status_code=503,
            retryable=True,
            code=status_name or None,
        )
    return TurnFailure(
        kind="provider_error",
        message=f"Antigravity upstream error ({http_status} {status_name}): {public}",
        status_code=status_num,
        retryable=False,
        code=status_name or None,
    )


# --- Throwaway session cleanup (T3 Code AntigravitySessionFiles.ts rule) -----------------------


def _proto_length_fields(blob: bytes) -> list[tuple[int, bytes]]:
    """Length-delimited ``(field, bytes)`` pairs of a protobuf message (raises on bad input)."""
    fields: list[tuple[int, bytes]] = []
    offset = 0
    size = len(blob)

    def varint() -> int:
        nonlocal offset
        value = 0
        for shift in range(0, 64, 7):
            if offset >= size:
                raise ValueError("truncated varint")
            byte = blob[offset]
            offset += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value
        raise ValueError("overlong varint")

    while offset < size:
        key = varint()
        wire, field_no = key & 7, key >> 3
        if wire == 0:
            varint()
        elif wire == 1:
            offset += 8
        elif wire == 5:
            offset += 4
        elif wire == 2:
            length = varint()
            if offset + length > size:
                raise ValueError("truncated field")
            fields.append((field_no, blob[offset : offset + length]))
            offset += length
        else:
            raise ValueError("unsupported wire type")
    if offset > size:
        raise ValueError("truncated field")
    return fields


def _file_uri_to_path(uri: str, *, windows: bool | None = None) -> str | None:
    """A local path from a ``file://`` URI; *windows* defaults to ``os.name == "nt"``.

    The path is percent-decoded first, so ``file:///c%3A/Users/x`` maps to ``c:\\Users\\x``.
    """
    parsed = urllib_parse.urlsplit(uri)
    if parsed.scheme != "file" or parsed.netloc not in ("", "localhost"):
        return None
    path = urllib_parse.unquote(parsed.path)
    if windows is None:
        windows = os.name == "nt"
    if windows and path:
        drive = _WINDOWS_DRIVE_URI_RE.match(path)
        if drive:
            path = f"{drive.group(1)}:{path[drive.end():]}"
        path = path.replace("/", "\\")
    return path or None


def _database_workspace_paths(db_path: Path, session_id: str) -> list[str] | None:
    try:
        with closing(_connect_read_only(db_path)) as conn:
            if not _has_table(conn, "trajectory_metadata_blob"):
                return None
            rows = conn.execute(
                "SELECT data FROM trajectory_metadata_blob WHERE length(data) <= ? LIMIT 2",
                (_MAX_METADATA_BLOB_BYTES,),
            ).fetchall()
    except (sqlite3.Error, OSError, ValueError):
        return None
    if len(rows) != 1 or not isinstance(rows[0][0], (bytes, bytearray, memoryview)):
        return None
    try:
        recorded_sid: str | None = None
        uris: list[str] = []
        for field_no, value in _proto_length_fields(bytes(rows[0][0])):
            if field_no == _TRAJECTORY_SESSION_ID and recorded_sid is None:
                recorded_sid = value.decode("utf-8").strip() or None
            elif field_no == _TRAJECTORY_WORKSPACES:
                for nested_no, nested in _proto_length_fields(value):
                    if nested_no == _WORKSPACE_URI and nested.decode("utf-8").strip():
                        uris.append(nested.decode("utf-8").strip())
            elif field_no == _TRAJECTORY_WORKSPACE_URIS and value.decode("utf-8").strip():
                uris.append(value.decode("utf-8").strip())
    except (ValueError, UnicodeDecodeError):
        return None
    if not uris or (recorded_sid is not None and recorded_sid != session_id):
        return None
    paths: list[str] = []
    for uri in uris:
        path = _file_uri_to_path(uri)
        if path is None:
            return None
        paths.append(path)
    return paths


def _path_key(path: str) -> str:
    resolved = os.path.realpath(path)
    return resolved.lower() if os.name == "nt" else resolved


def _remove_regular_file(path: Path) -> None:
    with suppress(FileNotFoundError):
        info = os.lstat(path)
        if stat.S_ISREG(info.st_mode):
            os.unlink(path)


def remove_throwaway_session_files(data_root: Path | None, session_id: str | None, cwd: str | Path) -> bool:
    """Remove a closed throwaway session's native files; True when they were removed.

    Call only after the ``agy`` process exited, for a session created in a unique temp dir the
    caller owns (*cwd*). Removes nothing unless the session's recorded workspace provably is
    exactly *cwd* (the ``.meta`` sidecar's ``cwd``, or every workspace URI in the session DB's
    trajectory metadata), and never follows links. Never raises.
    """
    try:
        if data_root is None or not isinstance(session_id, str) or not _UUID4_RE.match(session_id):
            return False
        conversations = _managed_path(data_root, ("conversations",), "directory")
        if conversations is None:
            return False
        conv_dir = conversations[0]
        base_name = session_id
        cwd_key = _path_key(str(cwd))
        meta = _managed_path(data_root, ("conversations", f"{base_name}.meta"), "file")
        if meta is not None:
            try:
                recorded = json.loads(meta[0].read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            if not isinstance(recorded, dict) or not isinstance(recorded.get("cwd"), str):
                return False
            if _path_key(recorded["cwd"]) != cwd_key:
                return False
        else:
            db = _managed_path(data_root, ("conversations", f"{base_name}.db"), "file")
            if db is None:
                return False
            workspaces = _database_workspace_paths(db[0], session_id)
            if not workspaces or any(_path_key(ws) != cwd_key for ws in workspaces):
                return False
        for suffix in (".db", ".db-wal", ".db-shm", ".db-journal", ".meta"):
            _remove_regular_file(conv_dir / f"{base_name}{suffix}")
        brain = _managed_path(data_root, ("brain", base_name), "directory")
        if brain is not None:
            shutil.rmtree(brain[0], ignore_errors=True)
        annotation = _managed_path(data_root, ("annotations", f"{base_name}.pbtxt"), "file")
        if annotation is not None:
            _remove_regular_file(annotation[0])
        return True
    except Exception as exc:
        logger.debug("antigravity-acp: throwaway session cleanup failed: %s", type(exc).__name__)
        return False
