"""OpenAI-compatible streaming and non-streaming client backed by ``agy acp``.

Translates Hermes chat-completions calls into persistent stateful ACP sessions
(or lightweight ephemeral sessions for auxiliary tasks) without proxying
credentials or faking stateless completions.
"""
from __future__ import annotations

import asyncio
import base64
from collections.abc import Iterator, Mapping, Sequence
from contextlib import suppress
import contextvars
import copy
from dataclasses import dataclass
import hashlib
import inspect
import json
import logging
import mimetypes
import os
from pathlib import Path
import queue
import re
import shlex
import stat
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any
from urllib import parse as urllib_parse
import uuid

try:
    from . import acp_protocol as _acp_protocol
    from . import config as _config
    from . import hermes_bridge_tools as _bridge_tools
    from . import permissions as _permissions
    from . import session_pool as _session_pool
    from . import session_store as _session_store
except ImportError:
    import acp_protocol as _acp_protocol
    import config as _config
    import hermes_bridge_tools as _bridge_tools
    import permissions as _permissions
    import session_pool as _session_pool
    import session_store as _session_store

ACPError = _acp_protocol.ACPError
AntigravityTurnOutcomeError = _acp_protocol.AntigravityTurnOutcomeError
ACPSession = _acp_protocol.ACPSession
TurnCallbacks = _acp_protocol.TurnCallbacks
TurnResult = _acp_protocol.TurnResult
ACPSessionPool = _session_pool.ACPSessionPool

logger = logging.getLogger(__name__)

_DATA_IMAGE_URL_RE = re.compile(r"^data:(image/[\w.+-]+);base64,(.+)$", re.DOTALL)
_DATA_URL_RE = re.compile(r"^data:([^;,]+)(?:;[^,]*)?;base64,(.+)$", re.DOTALL)
_MAX_LOCAL_IMAGE_BYTES = 15 * 1024 * 1024

_IMAGE_EXT_MIME: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".avif": "image/avif",
    ".svg": "image/svg+xml",
}

_AUDIO_FORMAT_MIME: dict[str, str] = {
    "wav": "audio/wav",
    "wave": "audio/wav",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "ogg": "audio/ogg",
    "oga": "audio/ogg",
    "opus": "audio/opus",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
    "aac": "audio/aac",
    "webm": "audio/webm",
    "pcm": "audio/pcm",
    "pcm16": "audio/pcm",
}
_THINKING_ALIASES: dict[str, str] = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "xhigh",
}
# Explicitly disabled reasoning: lowered to the model's lowest advertised thought_level.
THINKING_DISABLED = _acp_protocol.THINKING_DISABLED
_DISABLED_EFFORTS: frozenset[str] = frozenset({"none", "off", "false", "disabled"})
# Hermes surfaces where an auto-appended MEDIA: tag is not turned into an attachment: terminals
# print it as literal text (agent/prompt_builder.py PLATFORM_HINTS), and API/automation/agent
# surfaces would leak a raw host filesystem path. An unset platform is the bare CLI
# (agent_init.py: ``agent.platform or "cli"``). Messaging platforms, cron and desktop render it.
_NON_RENDERING_MEDIA_PLATFORMS: frozenset[str] = frozenset({
    "cli",
    "tui",
    "api_server",
    "acp",
    "batch",
    "subagent",
    "local",
    "webhook",
    "msgraph_webhook",
    "a2a",
})

INSTALL_HINT = (
    "Antigravity CLI (`agy`) was not found on PATH. Install Google Antigravity CLI, "
    "run `agy login`, or set HERMES_ANTIGRAVITY_ACP_COMMAND / AGY_COMMAND."
)

# Prefixed to the delta prompt when a session is reused right after a clean user interrupt.
INTERRUPTED_PIVOT_NOTE = "[Previous request was interrupted by the user.]"
UNSENT_REQUEST_HEADER = "[Earlier user request, interrupted before you could answer it:]"


class AntigravityBinaryMissing(RuntimeError):
    """Raised when the official ``agy`` binary cannot be located."""

    status_code = 503

    def __init__(self, message: str = "") -> None:
        text = str(message).strip() if message else ""
        if not text:
            text = INSTALL_HINT
        elif "agy" not in text.lower() or "install" not in text.lower():
            text = f"{text} — {INSTALL_HINT}"
        super().__init__(text)


class AntigravityAuxDisabled(RuntimeError):
    """Raised when Hermes makes an auxiliary call while ``allow_aux_calls`` is False."""


class AntigravityTurnCancelled(RuntimeError):
    """Raised when an active Antigravity ACP turn is cancelled."""


class AntigravityMidTurnError(RuntimeError):
    """Raised when a non-auth ACP error occurs after output was already emitted."""


class _Obj(SimpleNamespace):
    """Minimal OpenAI SDK-compatible attribute container with ``model_dump()``."""

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def model_dump(self, **_kwargs: Any) -> dict[str, Any]:
        def _unpack(value: Any) -> Any:
            if isinstance(value, _Obj):
                return {k: _unpack(v) for k, v in vars(value).items() if not k.startswith("_")}
            if isinstance(value, list):
                return [_unpack(item) for item in value]
            if isinstance(value, dict):
                return {k: _unpack(v) for k, v in value.items()}
            return copy.deepcopy(value)

        return _unpack(self)


def _to_obj(value: Any) -> Any:
    if isinstance(value, dict):
        return _Obj(**{k: _to_obj(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_to_obj(item) for item in value]
    return value


@dataclass
class TurnPayload:
    """Extracted system prompt, prior history, and ACP content blocks for one turn."""

    system_prompt: str
    prior_messages: list[dict[str, Any]]
    content_blocks: list[dict[str, Any]]


def _flatten_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping):
                kind = item.get("type")
                if kind in ("text", "input_text") and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif kind in ("image_url", "image", "input_image"):
                    parts.append("[image]")
                elif kind in ("input_audio", "audio"):
                    parts.append("[audio]")
                elif kind in ("file", "input_file"):
                    parts.append("[file]")
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(p for p in parts if p)
    return str(content)


def _guess_image_mime(path_str: str) -> str | None:
    ext = Path(path_str).suffix.lower()
    if ext in _IMAGE_EXT_MIME:
        return _IMAGE_EXT_MIME[ext]
    guessed, _ = mimetypes.guess_type(path_str)
    if guessed and guessed.startswith("image/"):
        return guessed
    return None


def _is_unc_or_network_path(path_str: str) -> bool:
    """Return True if *path_str* looks like a Windows UNC or network share path."""
    cleaned = str(path_str or "").strip()
    if not cleaned:
        return False
    lower = cleaned.lower()
    return (
        cleaned.startswith("\\\\")
        or cleaned.startswith("//")
        or lower.startswith(("\\\\?\\unc\\", "//?/unc/"))
    )


def _sniff_image_mime(data: bytes) -> str | None:
    """Validate actual image file magic bytes (PNG, JPEG, GIF, WebP)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def _sanitize_remote_url_for_prompt(url: str) -> str:
    """Strip userinfo, query string, and fragment from a remote URL for safe prompt fallback."""
    parsed = urllib_parse.urlsplit(url)
    if not parsed.scheme or not parsed.netloc:
        stripped = url.split("?", 1)[0].split("#", 1)[0]
        return _redact_text_for_display(stripped)
    host_port = parsed.netloc.rsplit("@", 1)[-1]
    sanitized = urllib_parse.urlunsplit((parsed.scheme, host_port, parsed.path, "", ""))
    return _redact_text_for_display(sanitized)


def _extract_local_path_from_url(url: str) -> tuple[str | None, bool]:
    """Return ``(local_path, is_local_candidate)`` for an image URL/path string.

    Distinguishes ``file://`` URIs and local filesystem paths from remote URLs
    (``http://``, ``https://``, etc.). Remote ``file://otherhost/...`` URIs and
    Windows UNC/network paths (``\\\\server\\share``, ``//server/share``) are
    rejected as unsafe local candidates (returns ``(None, True)``).
    """
    lower = url.lower()
    if lower.startswith("file://"):
        parsed = urllib_parse.urlsplit(url)
        if parsed.netloc and parsed.netloc.lower() not in ("localhost",):
            return None, True
        raw_path = urllib_parse.unquote(parsed.path or "")
        # On Windows, file:///C:/foo yields /C:/foo -> strip leading slash.
        if (
            os.name == "nt"
            and len(raw_path) >= 3
            and raw_path[0] == "/"
            and raw_path[1].isalpha()
            and raw_path[2] == ":"
        ):
            raw_path = raw_path[1:]
        if not raw_path or _is_unc_or_network_path(raw_path):
            return None, True
        return raw_path, True

    if _is_unc_or_network_path(url):
        return None, True

    # Any other URI scheme (http://, https://, data:, s3://, etc.) is not a local path.
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url) or lower.startswith("data:"):
        return None, False

    return url, True


def _load_local_image_block(url: str, *, supports_images: bool) -> dict[str, Any]:
    """Safely convert a local image path or ``file://`` URI into an ACP image block."""
    if _is_unc_or_network_path(url):
        return {
            "type": "text",
            "text": "[Image omitted: network/UNC image paths are not allowed]",
        }
    raw_path, _ = _extract_local_path_from_url(url)
    if not raw_path or _is_unc_or_network_path(raw_path):
        return {
            "type": "text",
            "text": "[Image omitted: invalid or network local file URI]",
        }

    label = _redact_text_for_display(Path(raw_path).name or raw_path)

    # Check Hermes's file-safety guard on the raw path BEFORE any resolve/stat/open.
    # Always fail CLOSED if agent.file_safety cannot be imported or raises unexpectedly.
    try:
        from agent.file_safety import raise_if_read_blocked
    except Exception:
        return {
            "type": "text",
            "text": f"[Image omitted: local file safety checker unavailable ({label})]",
        }
    if not callable(raise_if_read_blocked):
        return {
            "type": "text",
            "text": f"[Image omitted: local file safety checker unavailable ({label})]",
        }
    try:
        raise_if_read_blocked(raw_path)
    except ValueError:
        return {
            "type": "text",
            "text": f"[Image omitted: local file read blocked ({label})]",
        }
    except Exception:
        return {
            "type": "text",
            "text": f"[Image omitted: local file safety check failed ({label})]",
        }

    if not supports_images:
        return {
            "type": "text",
            "text": "[Image omitted: active Antigravity session does not advertise image input]",
        }

    expanded = Path(os.path.expanduser(raw_path))
    try:
        st = expanded.stat()
    except OSError:
        return {
            "type": "text",
            "text": f"[Image omitted: local file not found ({label})]",
        }

    if not stat.S_ISREG(st.st_mode):
        return {
            "type": "text",
            "text": f"[Image omitted: path is not a regular file ({label})]",
        }

    mime_type = _guess_image_mime(str(expanded))
    if not mime_type:
        return {
            "type": "text",
            "text": f"[Image omitted: unsupported non-image file ({label})]",
        }

    if st.st_size <= 0:
        return {
            "type": "text",
            "text": f"[Image omitted: local image file is empty ({label})]",
        }
    if st.st_size > _MAX_LOCAL_IMAGE_BYTES:
        return {
            "type": "text",
            "text": f"[Image omitted: local image exceeds 15 MB limit ({label})]",
        }

    try:
        with expanded.open("rb") as fh:
            raw_bytes = fh.read(_MAX_LOCAL_IMAGE_BYTES + 1)
    except OSError:
        return {
            "type": "text",
            "text": f"[Image omitted: could not read local image ({label})]",
        }

    if not raw_bytes or len(raw_bytes) > _MAX_LOCAL_IMAGE_BYTES:
        return {
            "type": "text",
            "text": f"[Image omitted: local image exceeds 15 MB limit ({label})]",
        }

    detected_mime = _sniff_image_mime(raw_bytes)
    if not detected_mime:
        return {
            "type": "text",
            "text": f"[Image omitted: file content is not a supported image ({label})]",
        }

    return {
        "type": "image",
        "mimeType": detected_mime,
        "data": base64.b64encode(raw_bytes).decode("ascii"),
    }


_NATIVE_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".gif", ".webp"})


def validate_native_image_path(raw_path: Any) -> str | None:
    """A native ``generate_image`` ``imagePath`` safe to auto-attach as ``MEDIA:``, else None.

    Fails closed: the path must be absolute and local, pass Hermes's read guard, be a regular
    (non-link) file within the 15 MB image limit with an image extension, and its magic bytes
    must be PNG/JPEG/GIF/WebP.
    """
    if not isinstance(raw_path, str) or not raw_path or _is_unc_or_network_path(raw_path):
        return None
    if not os.path.isabs(raw_path) or not _bridge_tools._is_json_media_path(raw_path):
        return None
    if Path(raw_path).suffix.lower() not in _NATIVE_IMAGE_EXTS:
        return None
    try:
        from agent.file_safety import raise_if_read_blocked
    except Exception:
        return None
    if not callable(raise_if_read_blocked):
        return None
    try:
        raise_if_read_blocked(raw_path)
        # One descriptor for the type/size check and the header read (no lstat-then-open race);
        # O_NOFOLLOW refuses a final-component symlink, O_NONBLOCK never hangs on a FIFO.
        flags = (
            os.O_RDONLY
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_BINARY", 0)
        )
        if not hasattr(os, "O_NOFOLLOW") and os.path.islink(raw_path):
            return None  # Windows: no O_NOFOLLOW, so refuse a link up front.
        fd = os.open(raw_path, flags)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or not (1 <= info.st_size <= _MAX_LOCAL_IMAGE_BYTES):
                return None
            head = os.read(fd, 16)
        finally:
            os.close(fd)
    except Exception:
        return None
    return raw_path if _sniff_image_mime(head) else None


def _convert_image_url_or_path(url: str, *, supports_images: bool) -> dict[str, Any]:
    match = _DATA_IMAGE_URL_RE.fullmatch(url)
    if match:
        if supports_images:
            return {
                "type": "image",
                "mimeType": match.group(1),
                "data": match.group(2),
            }
        return {
            "type": "text",
            "text": "[Image omitted: active Antigravity session does not advertise image input]",
        }

    _local_path, is_local = _extract_local_path_from_url(url)
    if is_local:
        return _load_local_image_block(url, supports_images=supports_images)

    return {
        "type": "text",
        "text": f"[Image referenced by URL: {_sanitize_remote_url_for_prompt(url)}]",
    }


def _convert_audio_part(
    part: Mapping[str, Any],
    *,
    supports_audio: bool,
) -> dict[str, Any] | None:
    inner = part.get("input_audio") if isinstance(part.get("input_audio"), Mapping) else part
    raw_data = inner.get("data")
    if not isinstance(raw_data, str) or not raw_data.strip():
        return None
    data = raw_data.strip()

    raw_mime = inner.get("mimeType") or inner.get("mime_type") or part.get("mimeType") or part.get("mime_type")
    raw_fmt = inner.get("format") or part.get("format")

    mime_type = str(raw_mime).strip() if isinstance(raw_mime, str) and raw_mime.strip() else ""
    data_match = _DATA_URL_RE.fullmatch(data)
    if data_match:
        if not mime_type:
            mime_type = data_match.group(1).strip()
        data = data_match.group(2).strip()

    if not mime_type and isinstance(raw_fmt, str) and raw_fmt.strip():
        fmt = raw_fmt.strip().lower().lstrip(".")
        mime_type = _AUDIO_FORMAT_MIME.get(fmt) or (fmt if "/" in fmt else f"audio/{fmt}")
    if not mime_type:
        mime_type = "audio/wav"

    if supports_audio:
        return {
            "type": "audio",
            "mimeType": mime_type,
            "data": data,
        }
    return {
        "type": "text",
        "text": "[Audio omitted: active Antigravity session does not advertise audio input]",
    }


def _filename_to_file_uri(filename: str) -> str:
    """Convert a local/relative path (including Windows drive paths) into a ``file://`` URI."""
    cleaned = filename.strip()
    if not cleaned:
        return "file:///attachment"
    if cleaned.lower().startswith("file://"):
        return cleaned
    if os.path.isabs(cleaned):
        try:
            return Path(cleaned).resolve().as_uri()
        except (OSError, ValueError):
            pass
    normalized = cleaned.replace("\\", "/").lstrip("/")
    return f"file:///{urllib_parse.quote(normalized, safe='/:')}"


def _convert_file_part(
    part: Mapping[str, Any],
    *,
    supports_embedded_context: bool,
) -> dict[str, Any]:
    inner = part.get("file") if isinstance(part.get("file"), Mapping) else part
    filename = str(
        inner.get("filename") or inner.get("name") or part.get("filename") or part.get("name") or ""
    ).strip()
    raw_uri = str(
        inner.get("uri") or inner.get("file_url") or part.get("uri") or part.get("file_url") or ""
    ).strip()
    file_id = str(inner.get("file_id") or part.get("file_id") or "").strip()
    mime_type = str(
        inner.get("mimeType")
        or inner.get("mime_type")
        or part.get("mimeType")
        or part.get("mime_type")
        or ""
    ).strip()

    inline_text: str | None = None
    if isinstance(inner.get("text"), str):
        inline_text = inner["text"]
    elif isinstance(part.get("text"), str):
        inline_text = part["text"]

    raw_blob = (
        inner.get("blob")
        or inner.get("file_data")
        or inner.get("data")
        or part.get("blob")
        or part.get("file_data")
        or part.get("data")
    )
    blob_data: str | None = None
    if isinstance(raw_blob, str) and raw_blob.strip():
        candidate = raw_blob.strip()
        data_match = _DATA_URL_RE.fullmatch(candidate)
        if data_match:
            if not mime_type:
                mime_type = data_match.group(1).strip()
            blob_data = data_match.group(2).strip()
        else:
            blob_data = candidate

    if not mime_type:
        guessed, _ = mimetypes.guess_type(filename or raw_uri)
        mime_type = guessed or ("text/plain" if inline_text is not None else "application/octet-stream")

    if raw_uri:
        uri = raw_uri
    elif filename:
        uri = _filename_to_file_uri(filename)
    elif file_id:
        uri = f"file:///{urllib_parse.quote(file_id)}"
    else:
        uri = "file:///attachment"

    label = filename or raw_uri or file_id or "attachment"
    if supports_embedded_context and (inline_text is not None or blob_data is not None):
        resource: dict[str, Any] = {
            "uri": uri,
            "mimeType": mime_type,
        }
        if inline_text is not None:
            resource["text"] = inline_text
        elif blob_data is not None:
            resource["blob"] = blob_data
        return {
            "type": "resource",
            "resource": resource,
        }

    if not supports_embedded_context and (inline_text is not None or blob_data is not None):
        return {
            "type": "text",
            "text": f"[File omitted: active Antigravity session does not advertise embedded context ({label})]",
        }
    return {
        "type": "text",
        "text": f"[File referenced: {label}]",
    }


def message_to_acp_blocks(
    content: Any,
    *,
    supports_images: bool = True,
    supports_audio: bool = False,
    supports_embedded_context: bool = False,
) -> list[dict[str, Any]]:
    """Convert an OpenAI message ``content`` field into ACP prompt content blocks."""
    if content is None:
        return [{"type": "text", "text": ""}]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return [{"type": "text", "text": str(content)}]

    blocks: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            if part:
                blocks.append({"type": "text", "text": part})
            continue
        if not isinstance(part, Mapping):
            continue
        kind = part.get("type")
        if kind in ("text", "input_text"):
            text = part.get("text")
            if isinstance(text, str):
                blocks.append({"type": "text", "text": text})
        elif kind in ("image_url", "input_image"):
            raw_url = part.get("image_url")
            if raw_url is None and kind == "input_image":
                raw_url = part.get("url")
            url = raw_url.get("url") if isinstance(raw_url, Mapping) else raw_url
            if isinstance(url, str) and url.strip():
                blocks.append(_convert_image_url_or_path(url.strip(), supports_images=supports_images))
            elif (
                kind == "input_image"
                and isinstance(part.get("data"), str)
                and isinstance(part.get("mimeType"), str)
            ):
                if supports_images:
                    blocks.append({
                        "type": "image",
                        "mimeType": part["mimeType"],
                        "data": part["data"],
                    })
                else:
                    blocks.append({
                        "type": "text",
                        "text": "[Image omitted: active Antigravity session does not advertise image input]",
                    })
        elif kind == "image" and isinstance(part.get("data"), str) and isinstance(part.get("mimeType"), str):
            if supports_images:
                blocks.append({
                    "type": "image",
                    "mimeType": part["mimeType"],
                    "data": part["data"],
                })
            else:
                blocks.append({
                    "type": "text",
                    "text": "[Image omitted: active Antigravity session does not advertise image input]",
                })
        elif kind in ("input_audio", "audio"):
            converted_audio = _convert_audio_part(part, supports_audio=supports_audio)
            if converted_audio is not None:
                blocks.append(converted_audio)
        elif kind in ("file", "input_file"):
            blocks.append(_convert_file_part(part, supports_embedded_context=supports_embedded_context))
        elif isinstance(part.get("text"), str):
            blocks.append({"type": "text", "text": part["text"]})

    return blocks or [{"type": "text", "text": ""}]


def build_unsent_redirect_blocks(
    unsent_messages: Sequence[Mapping[str, Any]],
    *,
    supports_images: bool = True,
    supports_audio: bool = False,
    supports_embedded_context: bool = False,
) -> list[dict[str, Any]]:
    """Return ACP blocks replaying user requests agy never received, before the pivot note.

    Used when a turn was cancelled before ``session/prompt`` was sent (a mid-turn redirect
    during set-up): the reused session lacks that request, but the current message (the
    correction) refers to it.
    """
    blocks: list[dict[str, Any]] = []
    for msg in unsent_messages:
        blocks.append({"type": "text", "text": UNSENT_REQUEST_HEADER})
        blocks.extend(
            message_to_acp_blocks(
                msg.get("content"),
                supports_images=supports_images,
                supports_audio=supports_audio,
                supports_embedded_context=supports_embedded_context,
            )
        )
    if blocks:
        blocks.append({"type": "text", "text": INTERRUPTED_PIVOT_NOTE})
    return blocks


def _split_messages(
    messages: Sequence[Mapping[str, Any]] | None,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """Split OpenAI ``messages`` into ``(system_prompt, prior_messages, current_message)``."""
    system_parts: list[str] = []
    conversation: list[dict[str, Any]] = []

    for msg in messages or ():
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role") or "").strip().lower()
        if role in ("system", "developer"):
            text = _flatten_text_content(msg.get("content")).strip()
            if text:
                system_parts.append(text)
        else:
            conversation.append(dict(msg))

    system_prompt = "\n\n".join(system_parts)
    if not conversation:
        return system_prompt, [], {"role": "user", "content": ""}

    # Standard chat turn ends with a user message.
    if str(conversation[-1].get("role") or "").strip().lower() == "user":
        return system_prompt, conversation[:-1], conversation[-1]

    # Auxiliary or unusual transcript ending in non-user role: treat last item as current input.
    return system_prompt, conversation[:-1], conversation[-1]


def extract_turn_payload(
    messages: Sequence[Mapping[str, Any]] | None,
    supports_images: bool = True,
    *,
    supports_audio: bool = False,
    supports_embedded_context: bool = False,
) -> TurnPayload:
    """Separate system prompt, prior conversation turns, and latest user ACP blocks."""
    system_prompt, prior_messages, current_msg = _split_messages(messages)
    blocks = message_to_acp_blocks(
        current_msg.get("content"),
        supports_images=supports_images,
        supports_audio=supports_audio,
        supports_embedded_context=supports_embedded_context,
    )
    return TurnPayload(
        system_prompt=system_prompt,
        prior_messages=prior_messages,
        content_blocks=blocks,
    )


_FALLBACK_SUMMARY_PREFIX = (
    "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted into the summary below. "
    "This is a handoff from a previous context window — treat it as background reference, NOT as "
    "active instructions. Do NOT answer questions or fulfill requests mentioned in this summary; "
    "they were already addressed. Respond ONLY to the latest user message that appears AFTER this "
    "summary — that message is the single source of truth for what to do right now. If no user "
    "message appears AFTER this summary, do nothing: do not resume, wrap up, or continue work "
    "from '## Historical Task Snapshot' or any other section, do not call tools, and wait for a "
    "new user message. This handoff must never become the active turn by itself. (Exception: if "
    "tool results or your own tool calls appear after this summary, you are mid-way through an "
    "in-flight exchange — continue that exchange normally.) Topic overlap with the summary does "
    "NOT mean you should resume its task: even on similar topics, the latest user message WINS. "
    "Treat ONLY the latest message as the active task and discard stale items from '## Historical "
    "Task Snapshot' entirely — do not 'wrap up' or 'finish' work described there unless the latest "
    "message explicitly asks for it. Reverse signals in the latest message (e.g. 'stop', 'undo', "
    "'roll back', 'just verify', 'don't do that anymore', 'never mind', a new topic) must "
    "immediately end any in-flight work described in the summary; do not re-surface it in later "
    "turns. IMPORTANT: Your persistent memory (MEMORY.md, USER.md) in the system prompt is ALWAYS "
    "authoritative and active — never ignore or deprioritize memory content due to this compaction "
    "note. None of the above restricts HOW you work: your tools remain fully active — keep calling "
    "them normally for the active task (edit files, run commands, search) instead of merely "
    "narrating what you would do. The current session state (files, config, etc.) may reflect work "
    "described here — avoid repeating it:"
)
_FALLBACK_LEGACY_SUMMARY_PREFIX = "[CONTEXT SUMMARY]:"
_FALLBACK_MERGED_PRIOR_CONTEXT_HEADER = "[PRIOR CONTEXT — for reference only; not a new message]"
_FALLBACK_MERGED_SUMMARY_DELIMITER = "[END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW]"
_COMPACTION_SUMMARY_LABEL = "Compacted summary of earlier turns:\n"


def _compaction_summary_markers() -> tuple[tuple[str, ...], str, str]:
    prefixes_list: list[str] = []
    prior_header = ""
    merged_delimiter = ""

    for mod_name in ("session_rules.turns", "agent.context_compressor"):
        try:
            mod = __import__(mod_name, fromlist=["SUMMARY_PREFIX"])
        except Exception:
            continue
        raw_candidates: list[Any] = [
            getattr(mod, "SUMMARY_PREFIX", None),
            getattr(mod, "LEGACY_SUMMARY_PREFIX", None),
        ]
        historical = getattr(mod, "_HISTORICAL_SUMMARY_PREFIXES", None)
        if isinstance(historical, (tuple, list)):
            raw_candidates.extend(historical)
        for item in raw_candidates:
            if isinstance(item, str) and item and item not in prefixes_list:
                prefixes_list.append(item)
        if not prior_header:
            candidate_header = getattr(mod, "_MERGED_PRIOR_CONTEXT_HEADER", None)
            if isinstance(candidate_header, str) and candidate_header:
                prior_header = candidate_header
        if not merged_delimiter:
            candidate_delim = getattr(mod, "_MERGED_SUMMARY_DELIMITER", None)
            if isinstance(candidate_delim, str) and candidate_delim:
                merged_delimiter = candidate_delim
        if prefixes_list and prior_header and merged_delimiter:
            break

    if not prefixes_list:
        prefixes_list = [_FALLBACK_SUMMARY_PREFIX, _FALLBACK_LEGACY_SUMMARY_PREFIX]
    if not prior_header:
        prior_header = _FALLBACK_MERGED_PRIOR_CONTEXT_HEADER
    if not merged_delimiter:
        merged_delimiter = _FALLBACK_MERGED_SUMMARY_DELIMITER
    return tuple(prefixes_list), prior_header, merged_delimiter


def _compaction_summary_prefixes() -> tuple[str, ...]:
    prefixes, _, _ = _compaction_summary_markers()
    return prefixes


def _extract_compaction_summary(
    text: str,
    prefixes: tuple[str, ...],
    *,
    merged_delimiter: str = _FALLBACK_MERGED_SUMMARY_DELIMITER,
    prior_header: str = _FALLBACK_MERGED_PRIOR_CONTEXT_HEADER,
) -> tuple[str, str] | None:
    for prefix in prefixes:
        if text.startswith(prefix):
            return text[len(prefix):].lstrip(), ""
    if merged_delimiter and merged_delimiter in text:
        before, after = text.split(merged_delimiter, 1)
        after_stripped = after.lstrip()
        for prefix in prefixes:
            if after_stripped.startswith(prefix):
                summary_body = after_stripped[len(prefix):].lstrip()
                carried_prior = before.strip()
                if prior_header and carried_prior.startswith(prior_header):
                    carried_prior = carried_prior[len(prior_header):].lstrip()
                return summary_body, carried_prior
    return None


def format_condensed_history(
    prior_messages: Sequence[Mapping[str, Any]],
    *,
    max_turns: int = 24,
    max_chars: int = 24000,
    max_entry_chars: int = 2000,
) -> str:
    """Format recent prior conversation turns for seeding a fresh ACP session."""
    if not prior_messages:
        return ""

    prefixes, prior_header, merged_delimiter = _compaction_summary_markers()
    all_msgs = list(prior_messages)
    summary_entry: str | None = None
    extracted_by_index: dict[int, tuple[str, str]] = {}

    for idx, msg in enumerate(all_msgs):
        if not isinstance(msg, Mapping):
            continue
        text = _flatten_text_content(msg.get("content")).strip()
        if not text:
            continue
        extracted = _extract_compaction_summary(
            text,
            prefixes,
            merged_delimiter=merged_delimiter,
            prior_header=prior_header,
        )
        if extracted is not None:
            extracted_by_index[idx] = extracted
            stripped_summary, _carried_prior = extracted
            summary_entry = (
                f"{_COMPACTION_SUMMARY_LABEL}{stripped_summary}"
                if stripped_summary
                else _COMPACTION_SUMMARY_LABEL.rstrip()
            )

    window_start = max(0, len(all_msgs) - max_turns)
    entries: list[str] = []
    for offset, msg in enumerate(all_msgs[window_start:]):
        if not isinstance(msg, Mapping):
            continue
        idx = window_start + offset
        role = str(msg.get("role") or "user").strip().lower()
        extracted = extracted_by_index.get(idx)
        if extracted is not None:
            _summary_body, carried_prior = extracted
            if not carried_prior:
                continue
            text = carried_prior
        else:
            text = _flatten_text_content(msg.get("content")).strip()
        if not text:
            tool_calls = msg.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                names = [
                    str((tc.get("function") or {}).get("name") or "tool")
                    for tc in tool_calls
                    if isinstance(tc, Mapping)
                ]
                text = f"[Called tools: {', '.join(names)}]"
            else:
                continue
        if len(text) > max_entry_chars:
            text = text[: max_entry_chars - 24].rstrip() + "\n... [truncated]"
        label = {
            "user": "User",
            "assistant": "Assistant",
            "tool": f"Tool ({msg.get('name') or 'result'})",
        }.get(role, role.capitalize())
        entries.append(f"{label}: {text}")

    if summary_entry is None and not entries:
        return ""

    def _joined_len(pinned: str | None, regular: list[str]) -> int:
        count = len(regular) + (1 if pinned is not None else 0)
        if count == 0:
            return 0
        return (
            (len(pinned) if pinned is not None else 0)
            + sum(len(e) for e in regular)
            + 2 * (count - 1)
        )

    def _truncate_text(text: str, budget: int) -> str:
        if budget <= 0:
            return ""
        if len(text) <= budget:
            return text
        suffix = "\n... [truncated]"
        if budget > len(suffix):
            return text[: budget - len(suffix)].rstrip() + suffix
        return text[:budget]

    if summary_entry is not None:
        if entries:
            recent_reserve = min(_joined_len(None, entries) + 2, max_chars // 4)
            summary_budget = max(0, max_chars - recent_reserve)
            if len(summary_entry) > summary_budget:
                summary_entry = _truncate_text(summary_entry, summary_budget)
            while len(entries) > 1 and _joined_len(summary_entry, entries) > max_chars:
                entries.pop(0)
            if _joined_len(summary_entry, entries) > max_chars:
                entry_budget = max(0, max_chars - len(summary_entry) - 2)
                if entry_budget > 0:
                    entries[0] = _truncate_text(entries[0], entry_budget)
                else:
                    entries.clear()
        elif len(summary_entry) > max_chars:
            summary_entry = _truncate_text(summary_entry, max_chars)
        body = "\n\n".join([summary_entry, *entries])
    else:
        while len(entries) > 1 and _joined_len(None, entries) > max_chars:
            entries.pop(0)
        body = "\n\n".join(entries)
        if len(body) > max_chars:
            body = body[-max_chars:]

    return (
        "<prior_conversation_context>\n"
        "The following recent turns occurred earlier in this conversation (before session "
        "resume, compaction, or provider switch). Continue seamlessly without repeating them:\n\n"
        f"{body}\n"
        "</prior_conversation_context>"
    )


def _fallback_session_id(
    system_prompt: str,
    prior_messages: Sequence[Mapping[str, Any]],
    current_msg: Mapping[str, Any],
) -> str:
    """Derive a deterministic session ID when Hermes did not forward ``_acp_session_id``."""
    first = prior_messages[0] if prior_messages else current_msg
    seed = json.dumps(
        [
            system_prompt,
            str(first.get("role") or ""),
            _flatten_text_content(first.get("content")),
        ],
        ensure_ascii=False,
    )
    return "acp-" + hashlib.sha256(seed.encode("utf-8", errors="replace")).hexdigest()[:24]


def _get_active_agent() -> Any:
    try:
        from agent.subagent_lifecycle import get_active_subagent_parent
        return get_active_subagent_parent()
    except ImportError:
        return None
    except Exception:
        return None


def _extract_requested_thinking(
    kwargs: Mapping[str, Any],
    default_thinking: str,
) -> str | None:
    """Requested thinking level, ``THINKING_DISABLED`` for an explicit off, ``None`` when unspecified.

    ``/reasoning none`` reaches the provider as ``{"enabled": False}`` (Hermes
    ``parse_reasoning_effort``); it must lower a live session's level, while an omitted reasoning
    config leaves the session as it is.
    """
    reasoning_cfg = kwargs.get("_acp_reasoning_config")
    if not isinstance(reasoning_cfg, Mapping):
        extra = kwargs.get("extra_body")
        if isinstance(extra, Mapping) and isinstance(extra.get("reasoning"), Mapping):
            reasoning_cfg = extra["reasoning"]

    effort: str | None = None
    if isinstance(reasoning_cfg, Mapping):
        if reasoning_cfg.get("enabled") is False:
            return THINKING_DISABLED
        raw_effort = reasoning_cfg.get("effort")
        if isinstance(raw_effort, str) and raw_effort.strip():
            effort = raw_effort.strip().lower()
    if effort is None and isinstance(kwargs.get("reasoning_effort"), str):
        raw_top = kwargs["reasoning_effort"].strip().lower()
        if raw_top:
            effort = raw_top
    if effort in _DISABLED_EFFORTS:
        return THINKING_DISABLED
    if effort is None and default_thinking:
        effort = default_thinking.strip().lower()

    if not effort or effort in _DISABLED_EFFORTS:
        return None
    return _THINKING_ALIASES.get(effort, effort)


def _agent_platform(agent: Any) -> str | None:
    """The agent's normalized Hermes platform name, or ``None`` when unset."""
    platform = getattr(agent, "platform", None)
    if not isinstance(platform, str) or not platform.strip():
        return None
    return platform.strip().lower()


def _renders_media_tags(agent: Any) -> bool:
    """Whether the agent's surface turns ``MEDIA:`` tags into attachments (messaging, cron, desktop)."""
    platform = _agent_platform(agent)
    return platform is not None and platform not in _NON_RENDERING_MEDIA_PLATFORMS


_clamp_thinking_to_levels = _acp_protocol.clamp_thinking_to_levels
_clamp_thinking_for_session = _acp_protocol.clamp_thinking_for_session


def _map_finish_reason(stop_reason: str) -> str:
    lower = (stop_reason or "").strip().lower()
    if lower in ("max_tokens", "length", "max_turn_requests"):
        return "length"
    # Quota refusals raise AntigravityTurnOutcomeError before reaching here; ordinary
    # content/safety refusals settle normally and map to OpenAI's ``content_filter``.
    if lower in ("content_filter", "safety", "refusal"):
        return "content_filter"
    return "stop"


def _first_nonneg_int(u: Mapping[str, Any], *keys: str) -> tuple[str | None, int | None]:
    for key in keys:
        val = u.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return key, int(val)
    return None, None


def _is_context_length_pinned(agent: Any, compressor: Any) -> bool:
    for obj in (compressor, agent):
        if obj is None:
            continue
        for attr in ("_config_context_length", "config_context_length"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return True
    return False


def _sync_live_context_window(
    *,
    model_ids: tuple[str, ...],
    size: Any,
    agent: Any,
    is_aux: bool,
) -> None:
    if isinstance(size, bool) or not isinstance(size, (int, float)):
        return
    size_int = int(size)
    if size_int <= 0:
        return
    for model_id in model_ids:
        if model_id:
            _config.record_observed_context_length(model_id, size_int)
    if is_aux or agent is None:
        return
    compressor = getattr(agent, "context_compressor", None)
    if compressor is None or _is_context_length_pinned(agent, compressor):
        return
    with suppress(Exception):
        compressor.context_length = size_int


def _build_usage_obj(
    raw_usage: Mapping[str, Any] | None,
    *,
    emitted_text: str,
    emitted_reasoning: str,
) -> _Obj:
    u = raw_usage if isinstance(raw_usage, Mapping) else {}

    cached_read_key, raw_cached_read = _first_nonneg_int(
        u,
        "cachedReadTokens",
        "cached_read_tokens",
        "cacheReadInputTokens",
        "cache_read_input_tokens",
        "cachedTokens",
        "cached_tokens",
    )
    cached_write_key, raw_cached_write = _first_nonneg_int(
        u,
        "cachedWriteTokens",
        "cached_write_tokens",
        "cacheWriteTokens",
        "cache_write_tokens",
        "cacheCreationInputTokens",
        "cache_creation_input_tokens",
    )
    input_key, raw_input = _first_nonneg_int(u, "inputTokens", "input_tokens", "prompt_tokens")
    _, raw_output = _first_nonneg_int(u, "outputTokens", "output_tokens", "completion_tokens")
    _, raw_reasoning = _first_nonneg_int(
        u,
        "thoughtTokens",
        "thought_tokens",
        "reasoningTokens",
        "reasoning_tokens",
    )
    _, raw_total = _first_nonneg_int(u, "totalTokens", "total_tokens")
    _, raw_used = _first_nonneg_int(u, "used")
    _, raw_size = _first_nonneg_int(u, "size")

    cached_read = raw_cached_read or 0
    cached_write = raw_cached_write or 0
    cached_total = cached_read + cached_write
    reasoning_tokens = raw_reasoning or 0

    if raw_output is not None:
        completion_tokens = raw_output
    elif emitted_text or emitted_reasoning:
        completion_tokens = max(1, (len(emitted_text) + len(emitted_reasoning)) // 4)
    else:
        completion_tokens = 0

    prompt_tokens = 0
    if raw_input is not None:
        if cached_total > 0:
            out_for_check = raw_output or 0
            ref_total = (
                raw_total
                if (raw_total is not None and raw_total > 0)
                else (raw_used if (raw_used is not None and raw_used > 0) else None)
            )
            if ref_total is not None:
                inc_err = min(
                    abs((raw_input + out_for_check) - ref_total),
                    abs((raw_input + out_for_check + reasoning_tokens) - ref_total),
                )
                exc_err = min(
                    abs((raw_input + cached_total + out_for_check) - ref_total),
                    abs((raw_input + cached_total + out_for_check + reasoning_tokens) - ref_total),
                )
                if exc_err <= 2 and exc_err < inc_err:
                    is_exclusive = True
                elif inc_err <= 2 and inc_err < exc_err:
                    is_exclusive = False
                elif raw_input < cached_total:
                    is_exclusive = True
                else:
                    is_exclusive = (raw_input + cached_total + out_for_check) <= ref_total
            else:
                acp_split_keys = input_key != "prompt_tokens" and (
                    cached_read_key
                    in (
                        "cachedReadTokens",
                        "cached_read_tokens",
                        "cacheReadInputTokens",
                        "cache_read_input_tokens",
                    )
                    or cached_write_key is not None
                )
                is_exclusive = raw_input < cached_total or acp_split_keys
            prompt_tokens = (
                raw_input + cached_total if is_exclusive else max(raw_input, cached_total)
            )
        else:
            prompt_tokens = raw_input
    elif raw_used is not None:
        prompt_tokens = max(0, raw_used - (raw_output or 0), cached_total)
    elif cached_total > 0:
        prompt_tokens = cached_total

    # On multi-tool-call turns, agy's turnUsage sums input/cached tokens across
    # internal model steps while `used` reflects the true context fill. Keep
    # aggregate totals intact for Hermes session/cost accounting, and expose
    # true context fill via `initial_prompt_tokens` / `initial_cached_tokens`
    # so ContextCompressor and context meters never trigger spurious compaction.
    initial_prompt_tokens: int | None = None
    initial_cached_tokens: int | None = None
    if raw_used is not None and raw_used > 0:
        context_fill = max(0, int(raw_used) - completion_tokens)
        if prompt_tokens > context_fill:
            initial_prompt_tokens = min(prompt_tokens, max(1, context_fill))
            initial_cached_tokens = min(cached_read, initial_prompt_tokens)

    if raw_total is not None:
        total_tokens = raw_total
    else:
        total_tokens = prompt_tokens + completion_tokens

    payload: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
    }
    if initial_prompt_tokens is not None:
        payload["initial_prompt_tokens"] = initial_prompt_tokens
        payload["initial_cached_tokens"] = initial_cached_tokens
    prompt_details: dict[str, int] = {}
    if cached_read > 0:
        prompt_details["cached_tokens"] = cached_read
    if cached_write > 0:
        prompt_details["cache_write_tokens"] = cached_write
    if prompt_details:
        payload["prompt_tokens_details"] = prompt_details
    if reasoning_tokens > 0:
        payload["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    if raw_size is not None and raw_size > 0:
        payload["context_window"] = raw_size
    return _to_obj(payload)


def _make_chunk(
    *,
    chunk_id: str,
    created: int,
    model: str,
    delta: Mapping[str, Any] | None = None,
    finish_reason: str | None = None,
    usage: _Obj | None = None,
) -> _Obj:
    delta_fields: dict[str, Any] = {
        "content": None,
        "reasoning_content": None,
        "tool_calls": None,
    }
    if delta:
        delta_fields.update(delta)
    return _Obj(
        id=chunk_id,
        object="chat.completion.chunk",
        created=created,
        model=model,
        choices=[
            _Obj(
                index=0,
                delta=_Obj(**delta_fields),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def _make_completion(
    *,
    chunk_id: str,
    created: int,
    model: str,
    content: str,
    reasoning_content: str | None,
    finish_reason: str,
    usage: _Obj,
) -> _Obj:
    return _Obj(
        id=chunk_id,
        object="chat.completion",
        created=created,
        model=model,
        choices=[
            _Obj(
                index=0,
                message=_Obj(
                    role="assistant",
                    content=content,
                    reasoning_content=reasoning_content or None,
                    tool_calls=None,
                ),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


_ACP_PLAN_STATUS_MAP: dict[str, str] = {
    "pending": "pending",
    "todo": "pending",
    "queued": "pending",
    "not_started": "pending",
    "in_progress": "in_progress",
    "in-progress": "in_progress",
    "running": "in_progress",
    "active": "in_progress",
    "working": "in_progress",
    "completed": "completed",
    "complete": "completed",
    "done": "completed",
    "finished": "completed",
    "succeeded": "completed",
    "cancelled": "cancelled",
    "canceled": "cancelled",
    "skipped": "cancelled",
    "failed": "cancelled",
    "aborted": "cancelled",
}

_KEY_TOKEN_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z]|[^a-zA-Z]|$)|[A-Z]?[a-z]+|[0-9]+")
_SECRET_EXACT_TOKENS: frozenset[str] = frozenset({
    "password",
    "passwd",
    "passphrase",
    "passcode",
    "secret",
    "secrets",
    "authorization",
    "cookie",
    "cookies",
    "credential",
    "credentials",
    "bearer",
    "apikey",
    "authtoken",
    "passkey",
})
_SECRET_KEY_PAIRS: frozenset[tuple[str, str]] = frozenset({
    ("api", "key"),
    ("access", "key"),
    ("secret", "key"),
    ("private", "key"),
    ("signing", "key"),
    ("auth", "key"),
    ("auth", "header"),
    ("session", "key"),
    ("client", "key"),
    ("encryption", "key"),
    ("master", "key"),
})
_FALLBACK_SECRET_VALUE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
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
)
_BEARER_STANDALONE_RE = re.compile(
    r"(?<![A-Za-z0-9_])Bearer\s+(?:\[[^\]]+\]|[A-Za-z0-9._~+/-]{12,}=*)",
    re.IGNORECASE,
)
_HERMES_PRIMARY_PREVIEW_KEYS: dict[str, tuple[str, ...]] = {
    "terminal": ("command",),
    "web_search": ("query",),
    "web_extract": ("urls",),
    "read_file": ("path", "file", "filepath"),
    "write_file": ("path",),
    "patch": ("path",),
    "search_files": ("pattern",),
    "browser_navigate": ("url",),
    "browser_click": ("ref",),
    "browser_type": ("text",),
    "image_generate": ("prompt",),
    "text_to_speech": ("text",),
    "vision_analyze": ("question",),
    "skill_view": ("name", "file_path"),
    "skills_list": ("category",),
    "cronjob_manage": ("action",),
    "execute_code": ("code",),
    "browser_exec": ("code",),
    "delegate_task": ("goal", "tasks", "action"),
    "skill_manage": ("name",),
    "memory": ("action", "operations"),
    "process_manage": ("action", "session_id"),
    "todo_list": ("todos",),
}
_HERMES_FALLBACK_PREVIEW_KEYS: tuple[str, ...] = (
    "query",
    "text",
    "command",
    "path",
    "name",
    "prompt",
    "code",
    "goal",
)


def map_acp_plan_entries(entries: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Map ACP ``plan`` entries into Hermes ``TodoStore.write(...)`` item dicts."""
    mapped: list[dict[str, str]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            continue
        raw_content = entry.get("content")
        content = raw_content.strip() if isinstance(raw_content, str) else ""
        if not content:
            continue
        raw_status = str(entry.get("status") or "pending").strip().lower()
        status = _ACP_PLAN_STATUS_MAP.get(raw_status, "pending")
        mapped.append({
            "id": f"plan-{len(mapped) + 1}",
            "content": content,
            "status": status,
        })
    return mapped


def _format_plan_progress_summary(items: Sequence[Mapping[str, str]]) -> str:
    if not items:
        return "Plan cleared"
    total = len(items)
    done = sum(1 for item in items if item.get("status") == "completed")
    active = next((item for item in items if item.get("status") == "in_progress"), None)
    if active is None:
        active = next((item for item in items if item.get("status") == "pending"), None)
    if active and active.get("content"):
        label = " ".join(str(active["content"]).split())
        if len(label) > 80:
            label = label[:79] + "…"
        return f"Plan ({done}/{total} done): {label}"
    return f"Plan ({done}/{total} done)"


def _is_secret_arg_key(key: str) -> bool:
    tokens = [tok.lower() for tok in _KEY_TOKEN_RE.findall(key)]
    if not tokens:
        return False
    if any(tok in _SECRET_EXACT_TOKENS for tok in tokens):
        return True
    if tokens[-1] == "token":
        return True
    return any(
        (tokens[i], tokens[i + 1]) in _SECRET_KEY_PAIRS
        for i in range(len(tokens) - 1)
    )


def _redact_text_for_display(text: str, *, code_file: bool = False) -> str:
    if not isinstance(text, str) or not text:
        return "" if text is None else str(text)
    redacted = text
    used_hermes = False
    try:
        from agent.redact import redact_sensitive_text
        redacted = redact_sensitive_text(text, force=True, code_file=code_file)
        used_hermes = True
    except Exception:
        pass
    if used_hermes:
        if "earer" in redacted.lower():
            redacted = _BEARER_STANDALONE_RE.sub("Bearer [REDACTED]", redacted)
        return redacted
    for pattern, repl in _FALLBACK_SECRET_VALUE_PATTERNS:
        redacted = pattern.sub(repl, redacted)
    return redacted


def _apply_hermes_tool_arg_redaction(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    for mod_name in ("agent.display", "agent.redact"):
        try:
            mod = __import__(mod_name, fromlist=["redact_tool_args_for_display"])
            fn = getattr(mod, "redact_tool_args_for_display", None)
        except Exception:
            fn = None
        if callable(fn):
            try:
                res = fn(tool_name, dict(args))
                if isinstance(res, Mapping):
                    return dict(res)
            except Exception:
                pass
    return dict(args)


_NATIVE_EDIT_TOOL_NAMES: frozenset[str] = frozenset({
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
})

_CONFIG_DIFF_EXTS: frozenset[str] = frozenset({
    ".env",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".ini",
    ".conf",
    ".cfg",
    ".properties",
})


def _is_config_or_secret_file_path(path: str) -> bool:
    """Return True when *path* looks like a config, env, or secrets/credentials file."""
    cleaned = str(path or "").strip().replace("\\", "/")
    if not cleaned:
        return False
    basename = cleaned.rsplit("/", 1)[-1].lower()
    if not basename:
        return False
    if basename == ".env" or basename.startswith(".env.") or basename.endswith(".env"):
        return True
    if "secrets" in basename or "credentials" in basename:
        return True
    return Path(basename).suffix.lower() in _CONFIG_DIFF_EXTS


def _is_mcp_tool_name(tool_name: str, meta: Mapping[str, Any] | None = None) -> bool:
    lower = (tool_name or "").strip().lower()
    if not lower:
        return False
    if lower in ("call_mcp_tool", "mcp_call", "mcp_list") or lower.startswith(("mcp_", "mcp:")):
        return True
    if isinstance(meta, Mapping):
        raw_input = meta.get("raw_input")
        if (
            isinstance(raw_input, Mapping)
            and isinstance(raw_input.get("ServerName"), str)
            and isinstance(raw_input.get("ToolName"), str)
        ):
            return True
    return False


def _resolve_display_tool_name(
    tool_name: str,
    meta: Mapping[str, Any] | None = None,
    *,
    has_diffs: bool = False,
) -> str:
    """Map native ``agy`` edit tools onto Hermes's ``patch`` display name and redact fallback titles."""
    cleaned = _redact_text_for_display((tool_name or "").strip()) or "tool"
    if _is_mcp_tool_name(cleaned, meta):
        return cleaned
    lower = cleaned.lower()
    kind = (
        str(meta.get("kind") or "").strip().lower()
        if isinstance(meta, Mapping)
        else ""
    )
    if lower in _NATIVE_EDIT_TOOL_NAMES or kind == "edit" or has_diffs:
        return "patch"
    return cleaned


def _failure_category(exc: BaseException) -> str:
    """Map an exception onto a fixed, PII-free failure category for pool diagnostics."""
    if isinstance(exc, AntigravityTurnOutcomeError):
        return str(exc.agy_outcome or "provider_error").strip().lower() or "provider_error"
    if isinstance(exc, _config.DisallowedAgyArgError):
        return "disallowed_arg"
    if isinstance(exc, AntigravityBinaryMissing):
        return "binary_missing"
    if isinstance(exc, AntigravityAuxDisabled):
        return "aux_disabled"
    if isinstance(exc, AntigravityMidTurnError):
        return "transport_crash"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, ACPError):
        if exc.is_auth_required or exc.status_code == 401:
            return "auth_required"
        lower = str(exc).lower()
        if "session pool is full" in lower:
            return "pool_full"
        if (
            exc.status_code == 429
            or exc.code == 429
            or "rate limit" in lower
            or "too many requests" in lower
            or "resource_exhausted" in lower
            or "quota" in lower
        ):
            return "rate_limited"
        if "timed out" in lower:
            return "timeout"
        if _is_transient_transport_crash(exc):
            return "transport_crash"
        if "model " in lower and "is unavailable" in lower:
            return "model_not_found"
        return "provider_error"
    return "other"


def _is_transient_transport_crash(exc: BaseException) -> bool:
    """Return True if *exc* represents a transient ACP transport crash eligible for 1-shot retry."""
    if not isinstance(exc, ACPError) or exc.is_auth_required:
        return False
    if isinstance(exc, AntigravityTurnOutcomeError):
        return False  # agy answered: an upstream failure, not a transport crash.
    if getattr(exc, "status_code", None) == 503:
        return True
    lower = str(exc).lower()
    return any(
        token in lower
        for token in (
            "connection closed",
            "acp stream failed",
            "process is not running",
            "exited unexpectedly",
        )
    )


def _pretruncate_for_display(
    value: Any,
    *,
    depth: int = 0,
    pre_limit: int = 4000,
) -> Any:
    """Bound raw string lengths BEFORE running regex-heavy redaction over huge tool args."""
    if isinstance(value, str):
        if pre_limit > 0 and len(value) > pre_limit:
            return value[:pre_limit]
        return value
    if depth >= 4:
        return "[...]" if isinstance(value, (Mapping, list, tuple)) else value
    if isinstance(value, Mapping):
        return {
            str(k): _pretruncate_for_display(v, depth=depth + 1, pre_limit=pre_limit)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [
            _pretruncate_for_display(item, depth=depth + 1, pre_limit=pre_limit)
            for item in value[:20]
        ]
    return value


def _redact_value_for_display(
    value: Any,
    *,
    depth: int = 0,
    max_str_len: int = 1000,
) -> Any:
    if isinstance(value, str):
        raw = value
        if max_str_len > 0:
            pre_limit = max_str_len * 4
            if len(raw) > pre_limit:
                raw = raw[:pre_limit]
        redacted = _redact_text_for_display(raw)
        if max_str_len > 0 and len(redacted) > max_str_len:
            return redacted[: max_str_len - 1] + "…"
        return redacted
    if depth >= 4:
        return "[...]" if isinstance(value, (Mapping, list, tuple)) else value
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            ks = str(k)
            if _is_secret_arg_key(ks):
                out[ks] = "[REDACTED]"
            else:
                out[ks] = _redact_value_for_display(v, depth=depth + 1, max_str_len=max_str_len)
        return out
    if isinstance(value, list):
        return [
            _redact_value_for_display(item, depth=depth + 1, max_str_len=max_str_len)
            for item in value[:20]
        ]
    return value


def _first_nonempty_str(mapping: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def build_display_tool_args(
    tool_name: str,
    summary: str = "",
    meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build redacted, Hermes ``build_tool_preview()``-compatible args for UI tool cards."""
    raw_input = meta.get("raw_input") if isinstance(meta, Mapping) else None
    locations = meta.get("locations") if isinstance(meta, Mapping) else None
    title = meta.get("title") if isinstance(meta, Mapping) and isinstance(meta.get("title"), str) else ""

    base: dict[str, Any] = {}
    if isinstance(raw_input, Mapping) and raw_input:
        bounded_input = _pretruncate_for_display(raw_input, pre_limit=4000)
        pre_redacted = _apply_hermes_tool_arg_redaction(
            tool_name,
            bounded_input if isinstance(bounded_input, dict) else dict(raw_input),
        )
        scrubbed = _redact_value_for_display(pre_redacted)
        if isinstance(scrubbed, dict):
            base = scrubbed

    if isinstance(locations, list) and locations and "locations" not in base:
        base["locations"] = _redact_value_for_display(locations, depth=1)

    if not base.get("command"):
        cmd = _first_nonempty_str(base, "CommandLine", "command", "cmd", "Cmd")
        if cmd:
            base["command"] = cmd

    if not base.get("path"):
        path = _first_nonempty_str(
            base,
            "Path",
            "path",
            "TargetFile",
            "AbsolutePath",
            "file_path",
            "FilePath",
            "file",
            "File",
            "DirectoryPath",
            "SearchPath",
            "TargetPath",
            "uri",
        )
        if not path and isinstance(base.get("locations"), list):
            for loc in base["locations"]:
                if isinstance(loc, Mapping) and isinstance(loc.get("path"), str) and loc["path"].strip():
                    path = loc["path"].strip()
                    break
        if path:
            base["path"] = path

    if not base.get("pattern"):
        pat = _first_nonempty_str(base, "Pattern", "pattern", "Regex", "regex", "Glob", "glob")
        if pat:
            base["pattern"] = pat

    if not base.get("query"):
        query = _first_nonempty_str(
            base,
            "Query",
            "query",
            "SearchTerm",
            "search_query",
            "pattern",
            "Pattern",
        )
        if query:
            base["query"] = query

    if tool_name == "search_files" and not base.get("pattern") and base.get("query"):
        base["pattern"] = base["query"]

    if not base.get("url"):
        url = _first_nonempty_str(base, "Url", "url", "URL")
        if url:
            base["url"] = url
    if not base.get("urls"):
        raw_urls = base.get("Urls")
        if isinstance(raw_urls, list) and raw_urls:
            base["urls"] = raw_urls
        elif tool_name == "web_extract" and isinstance(base.get("url"), str) and base["url"]:
            base["urls"] = [base["url"]]

    if not base.get("name"):
        if tool_name == "call_mcp_tool":
            srv = _first_nonempty_str(base, "ServerName", "server_name", "server")
            tn = _first_nonempty_str(base, "ToolName", "tool_name", "tool")
            if srv and tn:
                base["name"] = f"{srv}.{tn}"
            elif tn:
                base["name"] = tn
        else:
            name_val = _first_nonempty_str(base, "ToolName", "tool_name", "name", "Name", "SkillName")
            if name_val:
                base["name"] = name_val

    if not base.get("text"):
        txt = _first_nonempty_str(base, "Text", "text", "Message", "message")
        if txt:
            base["text"] = txt
    if not base.get("prompt"):
        prompt_val = _first_nonempty_str(base, "Prompt", "prompt")
        if prompt_val:
            base["prompt"] = prompt_val
    if not base.get("goal"):
        goal_val = _first_nonempty_str(base, "Goal", "goal")
        if goal_val:
            base["goal"] = goal_val
    if not base.get("code"):
        code_val = _first_nonempty_str(base, "Code", "code")
        if code_val:
            base["code"] = code_val

    primary_keys = _HERMES_PRIMARY_PREVIEW_KEYS.get(tool_name, _HERMES_FALLBACK_PREVIEW_KEYS)
    has_primary = any(bool(base.get(k)) for k in primary_keys)
    if not has_primary:
        fallback_raw = summary or title
        if fallback_raw and len(fallback_raw) > 4000:
            fallback_raw = fallback_raw[:4000]
        fallback_text = _redact_text_for_display(fallback_raw) if fallback_raw else ""
        if fallback_text:
            base["text"] = fallback_text

    return base


def _invoke_agent_callback(
    turn_ctx: contextvars.Context,
    agent: Any,
    attr: str,
    *args: Any,
    **kwargs: Any,
) -> None:
    if agent is None:
        return
    cb = getattr(agent, attr, None)
    if not callable(cb):
        return
    try:
        turn_ctx.copy().run(lambda: cb(*args, **kwargs))
    except Exception:
        logger.debug("antigravity-acp: agent.%s raised", attr, exc_info=True)


def _invoke_tool_progress_callback(
    turn_ctx: contextvars.Context,
    agent: Any,
    event_type: str,
    tool_name: str,
    preview: str | None = None,
    display_args: dict[str, Any] | None = None,
    **extra_kwargs: Any,
) -> None:
    """Invoke ``agent.tool_progress_callback`` while adapting to simpler signatures."""
    if agent is None:
        return
    cb = getattr(agent, "tool_progress_callback", None)
    if not callable(cb):
        return

    all_pos = (event_type, tool_name, preview, display_args)
    pos_args: tuple[Any, ...] = all_pos
    kw_args: dict[str, Any] = dict(extra_kwargs)

    try:
        sig = inspect.signature(cb)
    except (TypeError, ValueError):
        sig = None

    if sig is not None:
        has_var_pos = False
        has_var_kw = False
        pos_count = 0
        accepted_kw: set[str] = set()
        for param in sig.parameters.values():
            if param.kind == inspect.Parameter.VAR_POSITIONAL:
                has_var_pos = True
            elif param.kind == inspect.Parameter.VAR_KEYWORD:
                has_var_kw = True
            elif param.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
            ):
                pos_count += 1
                if param.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD:
                    accepted_kw.add(param.name)
            elif param.kind == inspect.Parameter.KEYWORD_ONLY:
                accepted_kw.add(param.name)
        if not has_var_pos:
            pos_args = all_pos[:pos_count]
        if not has_var_kw:
            kw_args = {k: v for k, v in extra_kwargs.items() if k in accepted_kw}

    try:
        turn_ctx.copy().run(lambda: cb(*pos_args, **kw_args))
    except Exception:
        logger.debug("antigravity-acp: agent.tool_progress_callback raised", exc_info=True)


class _ActiveTurn:
    """Thread-safe handle tracking one in-flight ACP turn for cancellation."""

    def __init__(self, pool: ACPSessionPool) -> None:
        self.pool = pool
        self.cancelled = threading.Event()
        self.completed = threading.Event()
        self.queue: queue.Queue[tuple[str, Any]] = queue.Queue()
        self._lock = threading.Lock()
        self._acp: ACPSession | None = None
        self._cancel_sent = False
        self._future: Any = None

    def set_acp(self, acp: ACPSession | None) -> None:
        should_cancel = False
        with self._lock:
            self._acp = acp
            if (
                self.cancelled.is_set()
                and not self.completed.is_set()
                and not self._cancel_sent
                and acp is not None
            ):
                self._cancel_sent = True
                should_cancel = True
        if should_cancel and acp is not None:
            self._schedule_acp_cancel(acp)

    attach_session = set_acp

    def set_future(self, fut: Any) -> None:
        with self._lock:
            self._future = fut

    def mark_completed(self) -> None:
        self.completed.set()

    def _schedule_acp_cancel(self, acp: ACPSession) -> None:
        if not self.pool.loop_thread.is_running:
            return

        async def _cancel_if_still_attached() -> None:
            # A cleanly interrupted turn detaches before releasing the (kept-alive)
            # session, so a late cancel never lands on the next turn's prompt.
            if self._acp is acp:
                await acp.cancel_turn()

        with suppress(Exception):
            self.pool.submit(_cancel_if_still_attached())

    def cancel(self) -> None:
        if self.completed.is_set():
            return
        self.cancelled.set()
        acp_to_cancel: ACPSession | None = None
        with self._lock:
            if self.completed.is_set():
                return
            if not self._cancel_sent and self._acp is not None:
                self._cancel_sent = True
                acp_to_cancel = self._acp
        if acp_to_cancel is not None:
            self._schedule_acp_cancel(acp_to_cancel)
        self.queue.put(("cancelled", None))


class _ACPStream:
    """OpenAI-compatible synchronous chunk iterator with thread-safe ``close()``."""

    def __init__(
        self,
        iterator: Iterator[_Obj],
        turn: _ActiveTurn,
        client: AntigravityACPClient,
    ) -> None:
        self._iterator = iterator
        self._turn = turn
        self._client = client
        self._advancing = threading.Lock()
        self._closed = False

    def __iter__(self) -> _ACPStream:
        return self

    def __next__(self) -> _Obj:
        with self._advancing:
            if self._closed:
                raise StopIteration
            return next(self._iterator)

    def close(self) -> None:
        self._closed = True
        if not self._turn.completed.is_set():
            self._turn.cancel()
        if self._advancing.acquire(blocking=False):
            try:
                if hasattr(self._iterator, "close"):
                    with suppress(Exception):
                        self._iterator.close()  # type: ignore[attr-defined]
                self._client._unregister_turn(self._turn)
            finally:
                self._advancing.release()

    def __enter__(self) -> _ACPStream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class _AsyncACPStream:
    """Async iterator wrapper around :class:`_ACPStream` for async Hermes callers."""

    def __init__(self, stream: _ACPStream) -> None:
        self._stream = stream

    def __aiter__(self) -> _AsyncACPStream:
        return self

    async def __anext__(self) -> _Obj:
        def _advance() -> tuple[bool, Any]:
            try:
                return True, next(self._stream)
            except StopIteration:
                return False, None

        try:
            present, item = await asyncio.to_thread(_advance)
        except asyncio.CancelledError:
            self._stream.close()
            raise
        if not present:
            raise StopAsyncIteration
        return item

    async def aclose(self) -> None:
        self._stream.close()

    async def __aenter__(self) -> _AsyncACPStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()


class AntigravityACPClient:
    """Hermes ``external_process`` client driving persistent ``agy acp`` sessions."""

    HERMES_SKIP_TRANSPORT_WRAP = True
    HERMES_SKIP_ASYNC_WRAP = True
    SUPPORTS_HERMES_TOOL_CALLS = False

    def __init__(
        self,
        command: str | Sequence[str] | None = None,
        args: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
        timeout: float | Any = 1800.0,
        api_key: str | None = None,
        base_url: str | None = None,
        *,
        pool: ACPSessionPool | None = None,
        **_extra_kwargs: Any,
    ) -> None:
        self.api_key = str(api_key or "external-process")
        self.base_url = str(base_url or "process://antigravity-acp")
        self._env_override = dict(env) if env is not None else None
        self._timeout = timeout
        self._pool = pool

        if isinstance(command, str):
            self._command_override: str | None = command.strip() or None
            extra_from_cmd: tuple[str, ...] = ()
        elif isinstance(command, Sequence) and command:
            self._command_override = str(command[0]).strip() or None
            extra_from_cmd = tuple(str(a) for a in command[1:] if str(a))
        else:
            self._command_override = None
            extra_from_cmd = ()

        explicit_args = tuple(str(a) for a in (args or ()) if str(a))
        _config.validate_extra_args((*extra_from_cmd, *explicit_args))
        if not extra_from_cmd and _config._is_windows():
            raw_env_args = os.environ.get("HERMES_ANTIGRAVITY_ACP_ARGS", "").strip()
            if raw_env_args:
                with suppress(ValueError):
                    if explicit_args == tuple(shlex.split(raw_env_args, posix=True)):
                        explicit_args = ()
        combined_args = (*extra_from_cmd, *explicit_args)
        # Treat bare ("acp",) from ProviderProfile.process_args as default so
        # HERMES_ANTIGRAVITY_ACP_ARGS still applies when no custom args were given.
        self._extra_args: tuple[str, ...] | None = (
            combined_args if combined_args and combined_args != ("acp",) else None
        )

        self._lock = threading.Lock()
        self._active_turns: set[_ActiveTurn] = set()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def _get_pool(self) -> ACPSessionPool:
        return self._pool if self._pool is not None else _session_pool.get_session_pool()

    def _register_turn(self, turn: _ActiveTurn) -> None:
        with self._lock:
            self._active_turns.add(turn)

    def _unregister_turn(self, turn: _ActiveTurn) -> None:
        with self._lock:
            self._active_turns.discard(turn)

    def cancel(self) -> None:
        """Thread-safe cancellation: send ``session/cancel`` and wake stream queues."""
        with self._lock:
            turns = tuple(self._active_turns)
        for turn in turns:
            turn.cancel()

    def close(self) -> None:
        """Release per-request client state without destroying pooled live sessions."""
        with self._lock:
            self._active_turns.clear()

    def create(self, **kwargs: Any) -> Any:
        """OpenAI ``chat.completions.create`` entrypoint (sync or async)."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            caller_flags = sys._getframe(1).f_code.co_flags
            if caller_flags & (
                inspect.CO_COROUTINE
                | inspect.CO_ASYNC_GENERATOR
                | inspect.CO_ITERABLE_COROUTINE
            ):
                return self._acreate(**kwargs)
        return self._create(**kwargs)

    async def _acreate(self, **kwargs: Any) -> Any:
        pool = self._get_pool()
        turn = _ActiveTurn(pool)
        self._register_turn(turn)
        try:
            result = await asyncio.to_thread(self._create, turn, **kwargs)
            return _AsyncACPStream(result) if kwargs.get("stream") else result
        except asyncio.CancelledError:
            turn.cancel()
            self._unregister_turn(turn)
            raise

    def _create(self, turn: _ActiveTurn | None = None, **kwargs: Any) -> Any:
        pool = self._get_pool()
        active_turn = turn or _ActiveTurn(pool)
        self._register_turn(active_turn)

        try:
            stream_flag = bool(kwargs.get("stream", False))
            gen = self._run_turn_generator(active_turn, kwargs)
            stream = _ACPStream(gen, active_turn, self)
        except BaseException:
            self._unregister_turn(active_turn)
            raise

        if stream_flag:
            return stream

        try:
            final_response: _Obj | None = None
            for chunk in stream:
                resp = getattr(chunk, "_response", None)
                if resp is not None:
                    final_response = resp
            if final_response is None:
                raise ACPError("Antigravity ACP stream ended without a final response")
            return final_response
        finally:
            stream.close()

    def _run_turn_generator(
        self,
        turn: _ActiveTurn,
        kwargs: Mapping[str, Any],
    ) -> Iterator[_Obj]:
        pool = self._get_pool()
        turn_ctx = contextvars.copy_context()
        agent = _get_active_agent()
        settings = _config.load_settings()

        binary = _config.resolve_agy_binary(settings, command_override=self._command_override)
        if not binary:
            self._unregister_turn(turn)
            raise AntigravityBinaryMissing(INSTALL_HINT)

        is_aux = bool(kwargs.get("_acp_is_aux") or kwargs.get("hermes_auxiliary"))
        if is_aux and not settings.allow_aux_calls:
            self._unregister_turn(turn)
            raise AntigravityAuxDisabled(
                "Antigravity ACP auxiliary calls are disabled "
                "(plugins.entries.antigravity-acp.settings.allow_aux_calls=false)"
            )

        requested_model = str(kwargs.get("model") or "").strip()
        if is_aux:
            raw_effective = settings.aux_model or requested_model or settings.default_model or ""
        else:
            raw_effective = requested_model or settings.default_model or ""
        effective_model = (
            (_config.normalize_model_id_value(raw_effective) or raw_effective)
            if raw_effective
            else None
        )
        display_model = effective_model or requested_model or "antigravity-acp"

        thinking = _extract_requested_thinking(kwargs, settings.default_thinking)
        messages = kwargs.get("messages") or []
        system_prompt, prior_messages, current_msg = _split_messages(messages)

        hermes_home = _config.resolve_hermes_home()
        home_key = _session_pool.resolve_home_key(hermes_home)
        raw_sid = kwargs.get("_acp_session_id") or getattr(agent, "session_id", None)
        session_id = (
            str(raw_sid).strip()
            if isinstance(raw_sid, str) and raw_sid.strip()
            else _fallback_session_id(system_prompt, prior_messages, current_msg)
        )
        session_cwd = (
            kwargs.get("_acp_cwd")
            or getattr(agent, "session_cwd", None)
            or getattr(agent, "cwd", None)
            or getattr(agent, "workspace_dir", None)
        )
        cwd = _config.resolve_workspace_dir(settings, hermes_home, session_cwd=session_cwd)

        chunk_id = f"agy-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        def _is_cancelled() -> bool:
            return turn.cancelled.is_set() or bool(getattr(agent, "_interrupt_requested", False))

        def _make_cancel_exc() -> BaseException:
            if getattr(agent, "_interrupt_requested", False):
                return InterruptedError("Antigravity turn interrupted")
            return AntigravityTurnCancelled("Antigravity ACP turn cancelled")

        # Steer text drained during the current attempt and not requeued: a pre-output crash
        # retry hands it back to Hermes so the retry delivers it (agy's dead session lost it).
        attempt_steers: list[str] = []

        def _steer_poll() -> str | None:
            """Drain Hermes's pending ``/steer`` text for the running turn (None when idle/cancelled)."""
            if _is_cancelled() or not getattr(agent, "_pending_steer", None):
                return None
            drain = getattr(agent, "_drain_pending_steer", None)
            if not callable(drain):
                return None
            text = drain()
            if not isinstance(text, str) or not text.strip():
                return None
            attempt_steers.append(text)
            return text

        def _requeue_steer(text: str) -> None:
            """Put steer text agy never accepted back, so Hermes delivers it after the turn."""
            with suppress(ValueError):
                attempt_steers.remove(text)
            try:
                from agent.interrupt_control import requeue_drained_steer
            except ImportError:
                requeue_drained_steer = None
            try:
                if requeue_drained_steer is not None:
                    requeue_drained_steer(agent, text)
                    return
            except Exception:
                logger.debug("antigravity-acp: requeue_drained_steer failed", exc_info=True)
            steer = getattr(agent, "steer", None)
            if callable(steer):
                steer(text)
            else:
                logger.warning("antigravity-acp: could not requeue a steer agy never accepted")

        async def _producer() -> None:
            emitted_text_parts: list[str] = []
            emitted_reasoning_parts: list[str] = []
            latest_usage: dict[str, Any] = {}
            tool_ran_since_text = False
            emitted_any_text = False
            emitted_any_output = False
            last_text_char = ""
            tool_started_at: dict[str, float] = {}
            tool_display_names: dict[str, str] = {}
            plan_seq = 0
            last_plan_state: tuple[int, list[dict[str, str]]] | None = None
            # (path, is_voice) from successful bridged producer tools this turn.
            turn_media: list[tuple[str, bool]] = []
            # Closing MEDIA: lines, computed once at clean completion (committed and streamed).
            media_suffix = ""

            def _emit_text(text: str) -> None:
                nonlocal tool_ran_since_text, emitted_any_text, emitted_any_output, last_text_char
                if not text or _is_cancelled():
                    return
                if tool_ran_since_text:
                    tool_ran_since_text = False
                    if last_text_char and not last_text_char.isspace() and not text[0].isspace():
                        emitted_text_parts.append("\n\n")
                        turn.queue.put((
                            "chunk",
                            _make_chunk(
                                chunk_id=chunk_id,
                                created=created,
                                model=display_model,
                                delta={"content": "\n\n"},
                            ),
                        ))
                    elif last_text_char == "\n" and not text.startswith("\n"):
                        emitted_text_parts.append("\n")
                        turn.queue.put((
                            "chunk",
                            _make_chunk(
                                chunk_id=chunk_id,
                                created=created,
                                model=display_model,
                                delta={"content": "\n"},
                            ),
                        ))
                emitted_any_text = True
                emitted_any_output = True
                last_text_char = text[-1]
                emitted_text_parts.append(text)
                turn.queue.put((
                    "chunk",
                    _make_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=display_model,
                        delta={"content": text},
                    ),
                ))

            def _emit_reasoning(text: str) -> None:
                nonlocal emitted_any_output
                if not text or _is_cancelled():
                    return
                emitted_any_output = True
                emitted_reasoning_parts.append(text)
                turn.queue.put((
                    "chunk",
                    _make_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=display_model,
                        delta={"reasoning_content": text},
                    ),
                ))

            def _on_plan(entries: list[dict[str, Any]]) -> None:
                nonlocal plan_seq, last_plan_state, emitted_any_output
                if agent is None or _is_cancelled():
                    return
                emitted_any_output = True
                mapped_items = map_acp_plan_entries(entries)
                todo_store = getattr(agent, "_todo_store", None)
                write_fn = getattr(todo_store, "write", None)
                wrote_snapshot: dict[str, Any] | None = None

                if callable(write_fn):
                    try:
                        written_items = turn_ctx.copy().run(lambda: write_fn(mapped_items))
                        snapshot_fn = getattr(todo_store, "snapshot", None)
                        raw_snap = turn_ctx.copy().run(snapshot_fn) if callable(snapshot_fn) else None
                        if isinstance(raw_snap, Mapping) and isinstance(raw_snap.get("todos"), list):
                            rev = int(raw_snap.get("revision") or 0)
                            todos_list = list(raw_snap["todos"])
                        else:
                            plan_seq += 1
                            rev = plan_seq
                            todos_list = list(written_items) if isinstance(written_items, list) else mapped_items
                        if todos_list or rev > 0:
                            wrote_snapshot = {"todos": todos_list, "revision": rev}
                    except Exception:
                        logger.debug("antigravity-acp: agent._todo_store.write raised", exc_info=True)

                if wrote_snapshot is not None and callable(getattr(agent, "tool_complete_callback", None)):
                    rev = wrote_snapshot["revision"]
                    state_key = (rev, wrote_snapshot["todos"])
                    if state_key == last_plan_state:
                        return
                    last_plan_state = state_key
                    _invoke_agent_callback(
                        turn_ctx,
                        agent,
                        "tool_complete_callback",
                        f"acp-plan-{rev}",
                        "todo_list",
                        {"todos": wrote_snapshot["todos"]},
                        json.dumps(wrote_snapshot, ensure_ascii=False),
                    )
                    return

                plan_seq += 1
                summary_text = _format_plan_progress_summary(mapped_items)
                _invoke_tool_progress_callback(
                    turn_ctx,
                    agent,
                    "tool.progress",
                    "todo_list",
                    summary_text,
                    {"todos": mapped_items},
                    tool_call_id=f"acp-plan-{plan_seq}",
                )

            def _on_tool_start(
                call_id: str,
                tool_name: str,
                summary: str,
                meta: Mapping[str, Any] | None = None,
            ) -> None:
                nonlocal tool_ran_since_text, emitted_any_output
                emitted_any_output = True
                if emitted_any_text:
                    tool_ran_since_text = True
                tool_started_at[call_id] = time.monotonic()
                display_name = _resolve_display_tool_name(tool_name, meta)
                tool_display_names[call_id] = display_name
                display_args = build_display_tool_args(display_name, summary, meta)
                redacted_summary = _redact_text_for_display(summary) if summary else ""
                _invoke_tool_progress_callback(
                    turn_ctx,
                    agent,
                    "tool.started",
                    display_name,
                    redacted_summary or None,
                    display_args,
                )
                _invoke_agent_callback(
                    turn_ctx,
                    agent,
                    "tool_start_callback",
                    call_id,
                    display_name,
                    display_args,
                )

            def _on_tool_progress(
                call_id: str,
                tool_name: str,
                message: str,
                meta: Mapping[str, Any] | None = None,
            ) -> None:
                nonlocal emitted_any_output
                if _is_cancelled():
                    return
                redacted_message = _redact_text_for_display(message) if message else ""
                progress_kw: dict[str, Any] = {"tool_call_id": call_id}
                has_numeric = False
                if isinstance(meta, Mapping):
                    for key in ("progress", "total", "percent"):
                        if key in meta and meta[key] is not None:
                            progress_kw[key] = meta[key]
                            has_numeric = True
                if not redacted_message and not has_numeric:
                    return
                emitted_any_output = True
                display_name = tool_display_names.get(call_id) or _resolve_display_tool_name(tool_name, meta)
                tool_display_names[call_id] = display_name
                display_args = build_display_tool_args(display_name, redacted_message, meta)
                _invoke_tool_progress_callback(
                    turn_ctx,
                    agent,
                    "tool.progress",
                    display_name,
                    redacted_message or None,
                    display_args,
                    **progress_kw,
                )

            def _on_tool_complete(
                call_id: str,
                tool_name: str,
                summary: str,
                preview: str,
                status: str,
                meta: Mapping[str, Any] | None = None,
            ) -> None:
                nonlocal tool_ran_since_text, emitted_any_output
                emitted_any_output = True
                if emitted_any_text:
                    tool_ran_since_text = True
                started = tool_started_at.pop(call_id, None)
                duration = (time.monotonic() - started) if started is not None else None
                is_error = status.lower() in ("failed", "error", "cancelled", "canceled")

                native_image = meta.get("image_path") if isinstance(meta, Mapping) else None
                if native_image and not is_error and not _is_cancelled():
                    # agy's own generate_image: attach like a bridged image_generate result.
                    valid_image = validate_native_image_path(native_image)
                    if valid_image is not None:
                        turn_media.append((valid_image, False))
                    else:
                        logger.info("antigravity-acp: native imagePath failed validation; not attached")

                diffs = meta.get("diffs") if (not is_error and isinstance(meta, Mapping)) else None
                has_nonempty_diffs = bool(
                    isinstance(diffs, list)
                    and any(
                        isinstance(item, Mapping)
                        and isinstance(item.get("diff"), str)
                        and item["diff"].strip()
                        for item in diffs
                    )
                )
                prev_display_name = tool_display_names.pop(call_id, None)
                display_name = (
                    prev_display_name
                    if prev_display_name is not None
                    else _resolve_display_tool_name(tool_name, meta, has_diffs=has_nonempty_diffs)
                )
                if (
                    has_nonempty_diffs
                    and display_name != "patch"
                    and not _is_mcp_tool_name(tool_name, meta)
                ):
                    display_name = "patch"

                display_args = build_display_tool_args(display_name, summary, meta)

                if not is_error and isinstance(diffs, list) and diffs:
                    redacted_chunks: list[str] = []
                    diff_paths: list[str] = []
                    for item in diffs:
                        if not isinstance(item, Mapping):
                            continue
                        raw_path = item.get("path")
                        item_path = raw_path.strip() if isinstance(raw_path, str) else ""
                        use_code_file = not _is_config_or_secret_file_path(item_path)
                        raw_diff = item.get("diff")
                        if isinstance(raw_diff, str) and raw_diff.strip():
                            redacted_chunks.append(
                                _redact_text_for_display(raw_diff, code_file=use_code_file)
                            )
                        if item_path:
                            diff_paths.append(_redact_text_for_display(item_path))
                    if redacted_chunks:
                        combined_diff = "\n".join(redacted_chunks)
                        max_diff_chars = _acp_protocol._MAX_DIFF_CHARS
                        if len(combined_diff) > max_diff_chars:
                            suffix = "\n... [diff truncated]"
                            combined_diff = (
                                combined_diff[: max(0, max_diff_chars - len(suffix))].rstrip()
                                + suffix
                            )
                        result_obj: dict[str, Any] = {
                            "diff": combined_diff,
                            "success": True,
                        }
                        primary_path = diff_paths[0] if diff_paths else (
                            _redact_text_for_display(display_args["path"])
                            if isinstance(display_args.get("path"), str)
                            else ""
                        )
                        if primary_path:
                            result_obj["path"] = primary_path
                        if len(diff_paths) > 1:
                            result_obj["paths"] = diff_paths
                        complete_result = json.dumps(result_obj, ensure_ascii=False)
                    else:
                        complete_result = _redact_text_for_display(preview) if preview else ""
                else:
                    complete_result = _redact_text_for_display(preview) if preview else ""

                _invoke_tool_progress_callback(
                    turn_ctx,
                    agent,
                    "tool.completed",
                    display_name,
                    None,
                    None,
                    duration=duration,
                    is_error=is_error,
                    result=complete_result,
                    tool_call_id=call_id,
                )
                _invoke_agent_callback(
                    turn_ctx,
                    agent,
                    "tool_complete_callback",
                    call_id,
                    display_name,
                    display_args,
                    complete_result,
                )

            def _on_usage(usage_dict: dict[str, Any]) -> None:
                _acp_protocol.merge_usage_fields(latest_usage, usage_dict)

            def _on_keepalive() -> None:
                if _is_cancelled():
                    return
                turn.queue.put((
                    "chunk",
                    _make_chunk(
                        chunk_id=chunk_id,
                        created=created,
                        model=display_model,
                    ),
                ))

            callbacks = TurnCallbacks(
                on_text_delta=_emit_text,
                on_reasoning_delta=_emit_reasoning,
                on_tool_start=_on_tool_start,
                on_tool_progress=_on_tool_progress,
                on_tool_complete=_on_tool_complete,
                on_plan=_on_plan,
                on_usage=_on_usage,
                on_keepalive=_on_keepalive,
            )

            try:
                pool.record_turn()
                turn_result: TurnResult | None = None
                if is_aux:
                    aux_blocks = message_to_acp_blocks(
                        current_msg.get("content"),
                        supports_images=True,
                    )
                    if prior_messages:
                        seeded = format_condensed_history(prior_messages)
                        if seeded:
                            aux_blocks = [{"type": "text", "text": seeded}, *aux_blocks]
                    turn_result = await pool.run_aux_turn(
                        binary=binary,
                        settings=settings,
                        content_blocks=aux_blocks,
                        system_prompt=system_prompt,
                        model=effective_model,
                        # Clamped inside against the fresh session's live configOptions.
                        thinking=thinking,
                        extra_args=self._extra_args,
                        callbacks=callbacks,
                        inactivity_timeout=settings.turn_inactivity_timeout_seconds,
                        on_session_created=turn.attach_session,
                        cancel_check=_is_cancelled,
                    )
                else:
                    for attempt in range(2):
                        retrying_crash = False
                        attempt_steers.clear()
                        prompt_dispatched = False
                        committed = False
                        # Clean user interrupt: agy acknowledged session/cancel on a live
                        # session, so it stays pooled (no close, no resume-record delete).
                        kept_after_interrupt = False
                        acquired_pooled: _session_pool.PooledACPSession | None = None
                        try:
                            async with pool.acquire_session(
                                home_key=home_key,
                                session_id=session_id,
                                settings=settings,
                                binary=binary,
                                cwd=cwd,
                                system_prompt=system_prompt,
                                prior_messages=prior_messages,
                                model=effective_model,
                                thinking=None,  # Clamped below against live configOptions.
                                mode=settings.default_mode,
                                extra_args=self._extra_args,
                                agent=agent,
                                hermes_home=hermes_home,
                                turn_ctx=turn_ctx,
                                current_message=current_msg,
                            ) as (pooled, needs_history_seed):
                                acquired_pooled = pooled
                                pooled.acp.prepare_for_turn()
                                approved_ask_calls = _bridge_tools.TurnApprovalTracker()
                                session_meta: dict[str, Any] = {
                                    "session_id": session_id,
                                    "task_id": (
                                        getattr(agent, "_current_task_id", None)
                                        or getattr(agent, "task_id", None)
                                        or session_id
                                    ),
                                    "_approved_ask_calls": approved_ask_calls,
                                    # Shared by reference with the bridge (shallow-copied meta).
                                    _bridge_tools.TURN_MEDIA_KEY: turn_media,
                                }
                                pooled.bridge.set_turn_context(turn_ctx, agent, session_meta)
                                with suppress(Exception):
                                    await pooled.arefresh_catalog(agent, turn_ctx)

                                loop = asyncio.get_running_loop()
                                label_servers = (
                                    _config.BRIDGE_SERVER_NAME,
                                    *pooled.extra_servers,
                                    *settings.auto_approve_servers,
                                    *settings.bridged_mcp_servers,
                                )
                                # Pass extra_servers=() to make_permission_policy because it already
                                # reads settings.auto_approve_servers; extra_mcp_servers should NOT
                                # auto-approve unless explicitly listed in auto_approve_servers.
                                # Pass known_servers=label_servers to prevent legacy prefix collisions.
                                auto_policy = _permissions.make_permission_policy(
                                    settings,
                                    lambda: pooled.get_catalog_snapshot(agent),
                                    bridge_server_name=_config.BRIDGE_SERVER_NAME,
                                    extra_servers=(),
                                    known_servers=label_servers,
                                )

                                async def _interactive_perm(
                                    call: dict[str, Any],
                                    options: list[dict[str, Any]],
                                ) -> str | None:
                                    chosen = await loop.run_in_executor(
                                        None,
                                        lambda: turn_ctx.copy().run(
                                            _permissions.escalate_permission_sync,
                                            call,
                                            options,
                                            agent,
                                            allowed_servers=label_servers,
                                            cwd=pooled.cwd,
                                        ),
                                    )
                                    if isinstance(chosen, str) and chosen:
                                        flat_opts = _permissions._flatten_options(options)
                                        chosen_opt = next(
                                            (o for o in flat_opts if o.get("optionId") == chosen),
                                            None,
                                        )
                                        if chosen_opt is not None and chosen_opt.get("kind") == "allow_once":
                                            mcp = _permissions.extract_mcp_call(call, known_servers=label_servers)
                                            if mcp is not None and mcp[0] == _config.BRIDGE_SERVER_NAME:
                                                approved_ask_calls.record(mcp[0], mcp[1])
                                    return chosen

                                async def _elicit(params: dict[str, Any]) -> dict[str, Any]:
                                    return await loop.run_in_executor(
                                        None,
                                        lambda: turn_ctx.copy().run(
                                            _permissions.handle_elicitation_sync,
                                            params,
                                            agent,
                                        ),
                                    )

                                async def _ask_question(question: dict[str, Any]) -> str | None:
                                    return await loop.run_in_executor(
                                        None,
                                        lambda: turn_ctx.copy().run(
                                            _permissions.handle_interaction_question_sync,
                                            question,
                                            agent,
                                        ),
                                    )

                                pooled.bind_turn_handlers(
                                    auto_permission=auto_policy,
                                    interactive_permission=_interactive_perm,
                                    elicitation_handler=_elicit,
                                    question_handler=_ask_question,
                                )
                                # Paired with the unconditional detach in this try's finally.
                                turn.attach_session(pooled.acp)
                                try:
                                    if _is_cancelled() or pooled.acp._turn_cancelled:
                                        raise _make_cancel_exc()

                                    await pooled.acp.set_mode(settings.default_mode)

                                    if _is_cancelled() or pooled.acp._turn_cancelled:
                                        raise _make_cancel_exc()

                                    if effective_model:
                                        await pooled.acp.set_model(effective_model)
                                    if _is_cancelled() or pooled.acp._turn_cancelled:
                                        raise _make_cancel_exc()
                                    clamped_thinking = _clamp_thinking_for_session(pooled.acp, thinking)
                                    if clamped_thinking:
                                        await pooled.acp.set_model(None, clamped_thinking)

                                    if _is_cancelled() or pooled.acp._turn_cancelled:
                                        raise _make_cancel_exc()

                                    content_blocks = message_to_acp_blocks(
                                        current_msg.get("content"),
                                        supports_images=pooled.acp.supports_images,
                                        supports_audio=pooled.acp.supports_audio,
                                        supports_embedded_context=pooled.acp.supports_embedded_context,
                                    )
                                    if needs_history_seed and prior_messages:
                                        seeded = format_condensed_history(prior_messages)
                                        if seeded:
                                            content_blocks = [
                                                {"type": "text", "text": seeded},
                                                *content_blocks,
                                            ]
                                    elif pooled.resumed_after_interrupt:
                                        content_blocks = [
                                            {"type": "text", "text": INTERRUPTED_PIVOT_NOTE},
                                            *content_blocks,
                                        ]
                                    elif pooled.unsent_redirect_messages:
                                        content_blocks = [
                                            *build_unsent_redirect_blocks(
                                                pooled.unsent_redirect_messages,
                                                supports_images=pooled.acp.supports_images,
                                                supports_audio=pooled.acp.supports_audio,
                                                supports_embedded_context=pooled.acp.supports_embedded_context,
                                            ),
                                            *content_blocks,
                                        ]

                                    if _is_cancelled() or pooled.acp._turn_cancelled:
                                        raise _make_cancel_exc()

                                    committed_user_msg: dict[str, Any] = {
                                        "role": current_msg.get("role") or "user",
                                        "content": current_msg.get("content"),
                                    }
                                    if current_msg.get("tool_calls"):
                                        committed_user_msg["tool_calls"] = current_msg["tool_calls"]
                                    if current_msg.get("name"):
                                        committed_user_msg["name"] = current_msg["name"]
                                    if current_msg.get("tool_call_id"):
                                        committed_user_msg["tool_call_id"] = current_msg["tool_call_id"]

                                    prompt_dispatched = True
                                    pooled.needs_reset = True
                                    rpc_counter_before = pooled.acp._counter
                                    turn_result = await pooled.acp.prompt(
                                        content_blocks,
                                        callbacks=callbacks,
                                        inactivity_timeout=settings.turn_inactivity_timeout_seconds,
                                        keepalive_interval=10.0,
                                        cancel_check=_is_cancelled,
                                        # agy < 1.5.0 queues a second prompt as its own turn: leave
                                        # the steer buffered for Hermes's post-turn leftover_steer.
                                        steer_poll=(
                                            _steer_poll if pooled.acp.supports_prompt_steer else None
                                        ),
                                        on_steer_requeue=_requeue_steer,
                                    )
                                    if not _is_cancelled() and not turn_result.interrupted:
                                        full_text = "".join(emitted_text_parts) or turn_result.text
                                        if turn_media and _renders_media_tags(agent):
                                            media_suffix = _bridge_tools.build_turn_media_suffix(
                                                turn_media, full_text, platform=_agent_platform(agent)
                                            )
                                        # Hermes stores the reply with its MEDIA: suffix, so the
                                        # committed transcript must hash the same text.
                                        full_text += media_suffix
                                        next_transcript_fp = _session_store.transcript_fingerprint([
                                            *prior_messages,
                                            committed_user_msg,
                                            {"role": "assistant", "content": full_text},
                                        ])
                                        pooled.mark_committed(
                                            len(prior_messages),
                                            full_text,
                                            transcript_fp=next_transcript_fp,
                                        )
                                        pooled.needs_reset = False
                                        committed = True
                                        if settings.persist_sessions:
                                            record = pooled.to_session_record(
                                                home_key=home_key,
                                                session_id=session_id,
                                                gemini_dir=settings.gemini_dir,
                                            )
                                            if record is not None:
                                                await asyncio.to_thread(
                                                    _session_store.SessionStore(hermes_home).save,
                                                    record,
                                                )
                                    elif (
                                        _is_cancelled()
                                        and pooled.acp.is_alive
                                        and not turn_result.cancel_grace_expired
                                    ):
                                        # agy answered session/cancel in time and its session
                                        # stays coherent (verified live on agy 1.5.30): keep it.
                                        # Detach first so a late cancel cannot hit the next turn.
                                        turn.attach_session(None)
                                        # prompt() has returned, so clear this turn's cancel
                                        # latch: idle eviction/shutdown can close gracefully.
                                        pooled.acp.prepare_for_turn()
                                        kept_after_interrupt = True
                                        if pooled.acp._counter == rpc_counter_before:
                                            # prompt() bailed out before sending anything: agy
                                            # never saw this message, so nothing to record.
                                            pooled.needs_reset = False
                                        else:
                                            pooled.mark_interrupted(
                                                prior_messages=prior_messages,
                                                user_message=committed_user_msg,
                                                partial_text="".join(emitted_text_parts),
                                            )
                                            if settings.persist_sessions:
                                                record = pooled.to_session_record(
                                                    home_key=home_key,
                                                    session_id=session_id,
                                                    gemini_dir=settings.gemini_dir,
                                                )
                                                if record is not None:
                                                    await asyncio.to_thread(
                                                        _session_store.SessionStore(hermes_home).save,
                                                        record,
                                                    )
                                except BaseException as exc:
                                    if (
                                        attempt == 0
                                        and not emitted_any_output
                                        and not _is_cancelled()
                                        and _is_transient_transport_crash(exc)
                                    ):
                                        logger.warning(
                                            "antigravity-acp: transient ACP transport crash before first "
                                            "output on session %s (%s); closing dead session and retrying once",
                                            session_id,
                                            exc,
                                        )
                                        pool.record_failure("transport_crash")
                                        pool.record_restart()
                                        retrying_crash = True
                                    else:
                                        raise
                                finally:
                                    if prompt_dispatched and not committed and not kept_after_interrupt:
                                        pooled.needs_reset = True
                                        if settings.persist_sessions and not retrying_crash:
                                            await asyncio.to_thread(
                                                _session_store.SessionStore(hermes_home).delete,
                                                home_key,
                                                session_id,
                                                expected_acp_session_id=pooled.acp_session_id,
                                            )
                                    # Detach on every exit (pre-dispatch cancel or error, commit,
                                    # clean interrupt) before the turn lock is released, so a late
                                    # stream close() can never cancel the next turn on this session.
                                    turn.attach_session(None)
                                    pooled.clear_turn_handlers()
                                    pooled.bridge.clear_turn_context()
                        finally:
                            if acquired_pooled is not None and (
                                retrying_crash
                                or (prompt_dispatched and not committed and not kept_after_interrupt)
                            ):
                                turn.attach_session(None)
                                await pool.aclose_session(
                                    home_key,
                                    session_id,
                                    expected=acquired_pooled,
                                )

                        if retrying_crash:
                            latest_usage.clear()
                            turn_media.clear()
                            # Steers sent to the crashed session go back to Hermes; the retry
                            # drains them again. Newest first, so requeue_drained_steer can
                            # still match the last drain and restore its tickets.
                            for steer_text in reversed(list(attempt_steers)):
                                _requeue_steer(steer_text)
                            continue
                        break

                if turn_result is None or _is_cancelled() or turn_result.interrupted:
                    raise _make_cancel_exc()

                if isinstance(turn_result.usage, Mapping):
                    _acp_protocol.merge_usage_fields(latest_usage, turn_result.usage)

                served_model = effective_model or requested_model
                _sync_live_context_window(
                    model_ids=(served_model,) if served_model else (),
                    size=latest_usage.get("size"),
                    agent=agent,
                    is_aux=is_aux,
                )

                final_text = "".join(emitted_text_parts) or turn_result.text
                if media_suffix:
                    # Same text for streamed deltas and the final message.content.
                    final_text += media_suffix
                    turn.queue.put((
                        "chunk",
                        _make_chunk(
                            chunk_id=chunk_id,
                            created=created,
                            model=display_model,
                            delta={"content": media_suffix},
                        ),
                    ))
                final_reasoning = "".join(emitted_reasoning_parts) or turn_result.reasoning
                finish_reason = _map_finish_reason(turn_result.stop_reason)
                usage_obj = _build_usage_obj(
                    latest_usage,
                    emitted_text=final_text,
                    emitted_reasoning=final_reasoning,
                )
                completion = _make_completion(
                    chunk_id=chunk_id,
                    created=created,
                    model=display_model,
                    content=final_text,
                    reasoning_content=final_reasoning or None,
                    finish_reason=finish_reason,
                    usage=usage_obj,
                )
                final_chunk = _make_chunk(
                    chunk_id=chunk_id,
                    created=created,
                    model=display_model,
                    finish_reason=finish_reason,
                    usage=usage_obj,
                )
                final_chunk._response = completion
                turn.mark_completed()
                turn.queue.put(("chunk", final_chunk))
                turn.queue.put(("done", None))
            except BaseException as exc:
                if (
                    not _is_cancelled()
                    and not isinstance(exc, (AntigravityTurnCancelled, InterruptedError))
                    and not getattr(exc, "_pool_failure_recorded", False)
                ):
                    pool.record_failure(_failure_category(exc))
                if (
                    emitted_any_output
                    and isinstance(exc, ACPError)
                    # Quota/rate/5xx outcomes stay classifiable (plan-limit verdict, retries).
                    and not isinstance(exc, AntigravityTurnOutcomeError)
                    and not exc.is_auth_required
                    and not _is_cancelled()
                ):
                    mid_err = AntigravityMidTurnError(str(exc))
                    mid_err.__cause__ = None
                    mid_err.__context__ = None
                    mid_err.__suppress_context__ = True
                    turn.queue.put(("error", mid_err))
                else:
                    turn.queue.put(("error", exc))

        fut = pool.submit(_producer())
        turn.set_future(fut)

        try:
            while True:
                if getattr(agent, "_interrupt_requested", False) and not turn.completed.is_set():
                    turn.cancel()
                    raise InterruptedError("Antigravity turn interrupted")
                if turn.cancelled.is_set() and not turn.completed.is_set():
                    raise _make_cancel_exc()
                try:
                    kind, payload = turn.queue.get(timeout=0.2)
                except queue.Empty:
                    if not fut.done():
                        continue
                    # The producer may have queued its last items (final chunk, "done" or
                    # "error") between the timeout and this check: drain them first.
                    try:
                        kind, payload = turn.queue.get_nowait()
                    except queue.Empty:
                        exc = fut.exception()
                        if exc is not None:
                            raise exc
                        break

                if kind == "chunk":
                    yield payload
                elif kind == "done":
                    break
                elif kind == "cancelled":
                    raise _make_cancel_exc()
                elif kind == "error":
                    if getattr(agent, "_interrupt_requested", False):
                        if isinstance(payload, InterruptedError):
                            raise payload
                        raise InterruptedError("Antigravity turn interrupted") from payload
                    if turn.cancelled.is_set():
                        if isinstance(payload, AntigravityTurnCancelled):
                            raise payload
                        raise AntigravityTurnCancelled("Antigravity ACP turn cancelled") from payload
                    raise payload
        finally:
            self._unregister_turn(turn)
            if not turn.completed.is_set() and not fut.done():
                turn.cancel()
