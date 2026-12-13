"""Antigravity plan quota from the official ``agy usage --json`` command.

Runs only the documented, read-only ``agy usage --json`` subcommand of the user's installed CLI
(zero inference, no undocumented endpoints, no credential reads). Every failure — missing binary,
non-zero exit, timeout, invalid JSON, schema drift — degrades to ``None`` and never raises to
callers. Results (including failures) are cached for :data:`QUOTA_TTL_SECONDS` per
``(command, gemini_dir)``; :func:`peek_cached_quota` reads that cache without spawning anything.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
import json
import logging
import math
import os
import re
import subprocess
import threading
import time
from typing import Any

try:
    from . import config as _config
    from . import process_supervisor as _process_supervisor
except ImportError:
    import config as _config
    import process_supervisor as _process_supervisor

logger = logging.getLogger(__name__)

QUOTA_TTL_SECONDS = 60.0
DEFAULT_TIMEOUT_SECONDS = 5.5
USAGE_ARGS: tuple[str, ...] = ("usage", "--json")

_WINDOW_ORDER = {"5h": 0, "weekly": 1}
_WINDOW_LABELS = {"5h": "5h", "weekly": "Weekly"}
_WINDOW_PHRASES = {"5h": "5-hour", "weekly": "weekly"}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_EFFORT_SUFFIXES = ("-low", "-medium", "-high", "-xhigh", "-max", "-none")


@dataclass(frozen=True)
class QuotaBucket:
    """One limit inside a quota group (e.g. the Gemini weekly limit)."""

    id: str
    name: str
    window: str
    remaining_fraction: float
    reset_time: datetime | None = None
    description: str = ""

    @property
    def percent_used(self) -> float:
        return (1.0 - self.remaining_fraction) * 100.0

    @property
    def exhausted(self) -> bool:
        return self.remaining_fraction <= 0.0

    @property
    def window_label(self) -> str:
        return window_label(self.window)


@dataclass(frozen=True)
class QuotaGroup:
    """A set of models sharing the same limits (e.g. ``Gemini Models``)."""

    name: str
    buckets: tuple[QuotaBucket, ...]
    description: str = ""
    models: tuple[str, ...] = ()

    @property
    def short_name(self) -> str:
        return short_group_name(self.name)

    @property
    def exhausted(self) -> bool:
        return any(bucket.exhausted for bucket in self.buckets)

    def ordered_buckets(self) -> tuple[QuotaBucket, ...]:
        """5h first, then weekly, then any other windows in their reported order."""
        indexed = list(enumerate(self.buckets))
        indexed.sort(key=lambda item: (_WINDOW_ORDER.get(item[1].window, len(_WINDOW_ORDER)), item[0]))
        return tuple(bucket for _, bucket in indexed)

    def tightest_bucket(self) -> QuotaBucket | None:
        """The bucket with the least remaining headroom (first in display order on ties)."""
        ordered = self.ordered_buckets()
        return min(ordered, key=lambda bucket: bucket.remaining_fraction) if ordered else None

    def blocking_bucket(self) -> QuotaBucket | None:
        """The exhausted bucket that frees up last (the one that actually gates the group)."""
        exhausted = [bucket for bucket in self.ordered_buckets() if bucket.exhausted]
        if not exhausted:
            return None
        with_reset = [bucket for bucket in exhausted if bucket.reset_time is not None]
        if with_reset:
            return max(with_reset, key=lambda bucket: bucket.reset_time or datetime.min.replace(tzinfo=UTC))
        return exhausted[0]


@dataclass(frozen=True)
class QuotaSnapshot:
    groups: tuple[QuotaGroup, ...]
    fetched_at: datetime
    description: str = ""


# ── parsing ──────────────────────────────────────────────────────────────────


def window_label(window: str) -> str:
    key = (window or "").strip().lower()
    return _WINDOW_LABELS.get(key) or (window.strip().title() if window and window.strip() else "Limit")


def window_phrase(window: str) -> str:
    key = (window or "").strip().lower()
    return _WINDOW_PHRASES.get(key) or (window.strip().lower() if window and window.strip() else "usage")


def short_group_name(name: str) -> str:
    """``Gemini Models`` -> ``Gemini``; ``Claude and GPT models`` -> ``Claude & GPT``."""
    cleaned = re.sub(r"\s+models?\s*$", "", (name or "").strip(), flags=re.IGNORECASE).strip()
    cleaned = re.sub(r"\s+and\s+", " & ", cleaned, flags=re.IGNORECASE)
    return cleaned or (name or "").strip() or "Models"


def _parse_reset(value: Any) -> datetime | None:
    if not isinstance(value, str) or not (text := value.strip()):
        return None
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _parse_fraction(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return max(0.0, min(1.0, number))


def _parse_models(description: str) -> tuple[str, ...]:
    if ":" not in description:
        return ()
    tail = description.split(":", 1)[1]
    return tuple(part.strip().rstrip(".") for part in tail.split(",") if part.strip().rstrip("."))


def _parse_bucket(raw: Any) -> QuotaBucket | None:
    if not isinstance(raw, Mapping):
        return None
    fraction = _parse_fraction(raw.get("remaining_fraction"))
    if fraction is None:
        return None
    window = str(raw.get("window") or "").strip().lower()
    bucket_id = str(raw.get("id") or "").strip()
    name = str(raw.get("name") or "").strip()
    if not (window or bucket_id or name):
        return None
    return QuotaBucket(
        id=bucket_id,
        name=name,
        window=window or bucket_id or name.lower(),
        remaining_fraction=fraction,
        reset_time=_parse_reset(raw.get("reset_time")),
        description=str(raw.get("description") or "").strip(),
    )


def parse_quota_payload(payload: Any, *, now: datetime | None = None) -> QuotaSnapshot | None:
    """Parse the decoded ``agy usage --json`` document; ``None`` on any unusable shape."""
    if not isinstance(payload, Mapping):
        return None
    status = payload.get("status")
    if isinstance(status, str) and status.strip() and status.strip().upper() != "SUCCESS":
        return None
    data: Any = None
    command = payload.get("command")
    if isinstance(command, Mapping) and isinstance(command.get("data"), Mapping):
        data = command["data"]
    elif isinstance(payload.get("data"), Mapping):
        data = payload["data"]
    elif isinstance(payload.get("groups"), list):
        data = payload
    if not isinstance(data, Mapping) or not isinstance(data.get("groups"), list):
        return None

    groups: list[QuotaGroup] = []
    for raw_group in data["groups"]:
        if not isinstance(raw_group, Mapping):
            continue
        name = str(raw_group.get("name") or "").strip()
        raw_buckets = raw_group.get("buckets")
        if not name or not isinstance(raw_buckets, list):
            continue
        buckets = tuple(bucket for bucket in map(_parse_bucket, raw_buckets) if bucket is not None)
        if not buckets:
            continue
        description = str(raw_group.get("description") or "").strip()
        groups.append(QuotaGroup(name=name, buckets=buckets, description=description,
                                 models=_parse_models(description)))
    if not groups:
        return None
    return QuotaSnapshot(
        groups=tuple(groups),
        fetched_at=now or datetime.now(UTC),
        description=str(data.get("description") or "").strip(),
    )


def parse_quota_output(stdout: str, *, now: datetime | None = None) -> QuotaSnapshot | None:
    """Parse raw ``agy usage --json`` stdout (tolerates stray non-JSON log lines around it)."""
    text = (stdout or "").strip()
    if not text:
        return None
    candidates = [text, *(line.strip() for line in reversed(text.splitlines()) if line.strip().startswith("{"))]
    for candidate in candidates:
        try:
            payload = json.loads(candidate)
        except ValueError:
            continue
        snapshot = parse_quota_payload(payload, now=now)
        if snapshot is not None:
            return snapshot
    return None


# ── subprocess + cache ───────────────────────────────────────────────────────

_CACHE_LOCK = threading.Lock()
_CACHE: dict[tuple[str, str], tuple[float, QuotaSnapshot | None]] = {}


def clear_quota_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def _resolve(command: str | None, settings: Any) -> tuple[Any, str | None]:
    cfg = settings if settings is not None else _config.load_settings()
    return cfg, _config.resolve_agy_binary(cfg, command_override=command)


def _popen_kwargs() -> dict[str, Any]:
    if os.name == "nt":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": flags}
    return {"start_new_session": True}


def run_usage_command(binary: str, *, timeout: float = DEFAULT_TIMEOUT_SECONDS) -> QuotaSnapshot | None:
    """Run ``<binary> usage --json`` once (no cache); ``None`` on any failure."""
    try:
        cmd = _process_supervisor.prepare_subprocess_command(binary, USAGE_ARGS)
        proc = subprocess.Popen(  # noqa: S603 - argv list / quoted cmd.exe line, never shell=True
            cmd,
            shell=False,
            # A pipe that communicate() closes at once: a CLI that reads stdin sees EOF, not a hang.
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_process_supervisor.build_clean_agy_env(),
            text=True,
            encoding="utf-8",
            errors="replace",
            **_popen_kwargs(),
        )
    except (OSError, ValueError) as exc:
        logger.debug("antigravity-acp: `agy usage` could not start: %s", type(exc).__name__)
        return None
    try:
        stdout, _stderr = proc.communicate(timeout=max(0.1, float(timeout)))
    except subprocess.TimeoutExpired:
        logger.debug("antigravity-acp: `agy usage` timed out after %.1fs", timeout)
        with suppress(Exception):
            _process_supervisor.terminate_process_tree_sync(proc, grace_seconds=0.5)
        with suppress(Exception):
            proc.communicate(timeout=1.0)
        return None
    except Exception as exc:
        logger.debug("antigravity-acp: `agy usage` failed: %s", type(exc).__name__)
        with suppress(Exception):
            _process_supervisor.terminate_process_tree_sync(proc, grace_seconds=0.5)
        return None
    if proc.returncode != 0:
        logger.debug("antigravity-acp: `agy usage` exited with status %s", proc.returncode)
        return None
    snapshot = parse_quota_output(stdout)
    if snapshot is None:
        logger.debug("antigravity-acp: `agy usage --json` output was not a recognised quota document")
    return snapshot


def fetch_quota_snapshot(
    *,
    command: str | None = None,
    settings: Any = None,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    force_refresh: bool = False,
    max_age: float | None = None,
) -> QuotaSnapshot | None:
    """Cached quota snapshot; runs ``agy usage --json`` when the cache is cold, stale or bypassed.

    ``max_age`` tightens the TTL for callers that need fresher data (error classification).
    Never raises.
    """
    try:
        cfg, binary = _resolve(command, settings)
    except Exception as exc:
        logger.debug("antigravity-acp: quota settings unavailable: %s", type(exc).__name__)
        return None
    if not binary:
        return None
    gemini_dir = str(getattr(cfg, "gemini_dir", "") or "")
    key = (binary, gemini_dir)
    ttl = QUOTA_TTL_SECONDS if max_age is None else max(0.0, min(QUOTA_TTL_SECONDS, float(max_age)))
    if not force_refresh:
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
        if cached is not None and (time.monotonic() - cached[0]) < ttl:
            return cached[1]

    if gemini_dir:
        # `agy usage` (1.5.30) has no `--gemini-dir` flag (exit 2), so it would report the default
        # login's quota, not the configured state directory's. Report nothing rather than the wrong account.
        snapshot = None
    else:
        try:
            snapshot = run_usage_command(binary, timeout=timeout)
        except Exception as exc:  # defensive: never raise to callers
            logger.debug("antigravity-acp: quota fetch failed: %s", type(exc).__name__)
            snapshot = None
    with _CACHE_LOCK:
        _CACHE[key] = (time.monotonic(), snapshot)
    return snapshot


def peek_cached_quota(*, command: str | None = None, settings: Any = None) -> QuotaSnapshot | None:
    """Fresh cached snapshot or ``None``; never spawns a subprocess."""
    try:
        cfg, binary = _resolve(command, settings)
    except Exception:
        return None
    if not binary:
        return None
    key = (binary, str(getattr(cfg, "gemini_dir", "") or ""))
    with _CACHE_LOCK:
        cached = _CACHE.get(key)
    if cached is None or (time.monotonic() - cached[0]) >= QUOTA_TTL_SECONDS:
        return None
    return cached[1]


# ── model → group mapping ────────────────────────────────────────────────────


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN_RE.findall((text or "").lower()))


def _model_tokens(model: str) -> frozenset[str]:
    cleaned = (model or "").strip()
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1].strip()
    with suppress(Exception):
        resolved = _config.normalize_model_id_value(cleaned)
        if resolved:
            cleaned = resolved
    lower = cleaned.lower()
    for suffix in _EFFORT_SUFFIXES:
        if lower.endswith(suffix):
            lower = lower[: -len(suffix)]
            break
    return _tokens(lower)


def _family_match(snapshot: QuotaSnapshot, tokens: frozenset[str]) -> QuotaGroup | None:
    if "gemini" in tokens:
        families: tuple[str, ...] = ("gemini",)
    elif tokens & {"claude", "gpt", "opus", "sonnet"}:
        families = ("claude", "gpt")
    else:
        return None
    for group in snapshot.groups:
        if _tokens(group.name) & set(families):
            return group
    return None


def find_group_for_model(snapshot: QuotaSnapshot | None, model: str | None) -> QuotaGroup | None:
    """The quota group serving *model* (id, alias, alias+effort, or display name), else ``None``."""
    if snapshot is None or not isinstance(model, str) or not model.strip():
        return None
    tokens = _model_tokens(model)
    if not tokens:
        return None
    best: tuple[int, QuotaGroup] | None = None
    for group in snapshot.groups:
        for display_name in group.models:
            name_tokens = _tokens(display_name)
            if name_tokens and name_tokens <= tokens and (best is None or len(name_tokens) > best[0]):
                best = (len(name_tokens), group)
    if best is not None:
        return best[1]
    return _family_match(snapshot, tokens)


def find_group_in_text(snapshot: QuotaSnapshot | None, text: str) -> QuotaGroup | None:
    """A single group whose model names (or family) are mentioned in *text*; ``None`` if zero or several."""
    if snapshot is None or not text:
        return None
    tokens = _tokens(text)
    hits = []
    for group in snapshot.groups:
        if any((names := _tokens(name)) and names <= tokens for name in group.models):
            hits.append(group)
    if len(hits) == 1:
        return hits[0]
    if not hits and ("gemini" in tokens) != bool(tokens & {"claude", "gpt", "opus", "sonnet"}):
        return _family_match(snapshot, tokens)
    return None


# ── formatting ───────────────────────────────────────────────────────────────


def format_percent_left(fraction: float) -> str:
    pct = int(max(0.0, min(1.0, fraction)) * 100 + 1e-9)
    if pct == 0 and fraction > 0:
        return "<1%"
    return f"{pct}%"


def format_headroom(group: QuotaGroup) -> str:
    """``56% weekly left`` for the group's tightest bucket."""
    bucket = group.tightest_bucket()
    if bucket is None:
        return "quota unknown"
    return f"{format_percent_left(bucket.remaining_fraction)} {window_phrase(bucket.window)} left"


def format_group_headroom(group: QuotaGroup) -> str:
    """``Gemini group: 98% weekly left``."""
    return f"{group.short_name} group: {format_headroom(group)}"


def format_reset(reset_time: datetime | None, *, now: datetime | None = None) -> str:
    """``in 2h 26m (2026-12-13 03:37 UTC)``; ``""`` when unknown."""
    if reset_time is None:
        return ""
    current = now or datetime.now(UTC)
    stamp = reset_time.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    seconds = int((reset_time - current).total_seconds())
    if seconds <= 0:
        return f"now ({stamp})"
    minutes_total = max(1, seconds // 60)
    days, rem_minutes = divmod(minutes_total, 1440)
    hours, minutes = divmod(rem_minutes, 60)
    if days:
        relative = f"in {days}d {hours}h"
    elif hours:
        relative = f"in {hours}h {minutes}m"
    else:
        relative = f"in {minutes}m"
    return f"{relative} ({stamp})"


def describe_groups(groups: Sequence[QuotaGroup]) -> str:
    return ", ".join(group.short_name for group in groups)
