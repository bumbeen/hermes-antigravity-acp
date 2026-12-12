"""Antigravity ACP — standalone Google-ToS-safe Hermes v1.0.0 model-provider plugin.

Drives the official, unmodified ``agy acp`` CLI over persistent stateful Agent
Client Protocol (ACP) sessions using the OS user's normal Antigravity login and
bridges selected Hermes tools over an in-process loopback MCP server.
"""
from __future__ import annotations

from collections.abc import Mapping
import logging
import shutil
import threading
import time
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

# Dual imports resolved once at module load: Hermes loads user plugins as a
# dynamic package (and may evict sys.modules on reload), whereas flat test
# runners import sibling modules directly.
try:
    from . import acp_protocol as _acp_protocol
    from . import client as _client
    from . import config as _config
    from . import session_pool as _session_pool
except ImportError:
    import acp_protocol as _acp_protocol
    import client as _client
    import config as _config
    import session_pool as _session_pool

logger = logging.getLogger(__name__)

FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-4-neon",
    "gemini-4-hydrogen",
    "gemini-4-carbon",
    "gemini-pro-orchestrator-neon",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)

MODEL_ALIASES: dict[str, str] = {
    "neon": "gemini-4-neon",
    "hydrogen": "gemini-4-hydrogen",
    "carbon": "gemini-4-carbon",
    "opus": "claude-opus-5-5",
    "sonnet": "claude-sonnet-5-5",
}

REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")

MODEL_CAPABILITIES: dict[str, dict[str, Any]] = {
    model_id: {
        "supports_vision": True,
        "supports_reasoning": True,
    }
    for model_id in FALLBACK_MODELS
}

_PROBE_TTL_SECONDS = 300.0
_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

_LOGIN_HINT = (
    "Antigravity CLI (`agy`) is installed but not signed in. "
    "Run `agy login` in a terminal, then try again."
)


def _format_plan(tier: Any) -> str:
    if isinstance(tier, Mapping):
        name = tier.get("name") or tier.get("id") or ""
        return str(name).strip()
    if isinstance(tier, str):
        return tier.strip()
    return ""


def _probe_metadata_cached(
    *,
    command: str | None = None,
    timeout: float = 12.0,
    force_refresh: bool = False,
) -> tuple[str | None, dict[str, Any] | None]:
    """Run or reuse the 5-minute cached zero-inference ``agy acp`` probe."""
    settings = _config.load_settings()
    binary = _config.resolve_agy_binary(settings, command_override=command)
    if not binary:
        return None, None

    cache_key = (binary, settings.gemini_dir)
    now = time.monotonic()
    if not force_refresh:
        with _PROBE_LOCK:
            cached = _PROBE_CACHE.get(cache_key)
            if cached is not None and (now - cached[0]) < _PROBE_TTL_SECONDS:
                return binary, dict(cached[1])

    pool = _session_pool.get_session_pool()
    try:
        probe = pool.run_sync(
            _acp_protocol.probe_agy_metadata(binary, settings, timeout=timeout),
            timeout=timeout + 3.0,
        )
    except Exception as exc:
        logger.debug("antigravity-acp: metadata probe failed: %s", exc)
        return binary, {
            "available": True,
            "logged_in": False,
            "agent_version": "",
            "tier": None,
            "models": [],
            "available_models": [],
            "config_options": [],
            "thinking_levels": [],
            "error": str(exc),
        }

    # Only cache authenticated probes so an immediate re-check right after
    # `agy login` inside `hermes model` observes the new login state.
    if isinstance(probe, Mapping) and probe.get("logged_in"):
        with _PROBE_LOCK:
            _PROBE_CACHE[cache_key] = (time.monotonic(), dict(probe))

    return binary, dict(probe) if isinstance(probe, Mapping) else None


def clear_probe_cache() -> None:
    """Clear the cached zero-inference probe table."""
    with _PROBE_LOCK:
        _PROBE_CACHE.clear()


def _setup_reasoning_efforts(_model: str | None = None) -> tuple[str, ...]:
    return REASONING_EFFORTS


def classify_api_error(error: BaseException, **_kwargs: Any) -> dict[str, Any] | None:
    """Map Antigravity ACP errors onto Hermes :class:`FailoverReason` verdicts."""
    err_type = type(error).__name__
    msg = str(error)
    lower = msg.lower()

    if err_type == "AntigravityTurnCancelled":
        return {
            "reason": "format_error",
            "retryable": False,
            "should_fallback": False,
            "error_context": {"cancelled": True},
        }

    if err_type == "AntigravityBinaryMissing" or isinstance(error, FileNotFoundError):
        return {
            "reason": "format_error",
            "retryable": False,
            "should_fallback": False,
            "error_context": {"display_message": msg or _client.INSTALL_HINT},
        }

    if err_type == "AntigravityAuxDisabled":
        return {
            "reason": "provider_policy_blocked",
            "retryable": False,
            "should_fallback": True,
        }

    is_auth = bool(getattr(error, "is_auth_required", False)) or (
        getattr(error, "code", None) == -32000
    )
    if is_auth or "authentication required" in lower or "not logged in" in lower:
        return {
            "reason": "auth_permanent",
            "retryable": False,
            "should_fallback": False,
            "error_context": {"display_message": _LOGIN_HINT},
        }

    code = getattr(error, "code", None)
    if (
        code == 429
        or "rate limit" in lower
        or "too many requests" in lower
        or "resource_exhausted" in lower
        or "quota" in lower
    ):
        return {
            "reason": "rate_limit",
            "status_code": 429,
            "retryable": True,
            "should_fallback": True,
        }

    if "timed out" in lower:
        return {
            "reason": "timeout",
            "retryable": True,
        }

    if "model " in lower and "is unavailable" in lower:
        return {
            "reason": "model_not_found",
            "retryable": False,
            "should_fallback": True,
        }

    return None


class AntigravityACPProfile(ProviderProfile):
    """Hermes v1.0.0 external-process provider profile for Google Antigravity ACP."""

    strict_client: bool = True

    def get_model_context_length(self, model: str) -> int | None:
        normalized = (model or "").strip().lower()
        if normalized.startswith("gemini-"):
            return 1_000_000
        if normalized.startswith("claude-"):
            return 200_000
        return None

    def supported_reasoning_efforts(self, model: str | None = None) -> tuple[str, ...]:
        del model
        return REASONING_EFFORTS

    def invalidate_catalog_cache(self) -> None:
        clear_probe_cache()

    def missing_credentials_hint(self) -> str:
        return _LOGIN_HINT

    def create_client(self, **client_kwargs: Any) -> Any:
        settings = _config.load_settings()
        raw_cmd = client_kwargs.get("command")
        if settings.binary and isinstance(raw_cmd, str):
            cleaned = raw_cmd.strip()
            default_cmds = {"agy", self.process_command}
            path_agy = shutil.which("agy")
            if path_agy:
                default_cmds.add(path_agy)
            if cleaned in default_cmds:
                client_kwargs = dict(client_kwargs)
                client_kwargs["command"] = (
                    _config.resolve_agy_binary(settings) or settings.binary
                )
        return _client.AntigravityACPClient(**client_kwargs)

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        command = kwargs.get("command")
        timeout = float(kwargs.get("timeout", 12.0))
        force_refresh = bool(kwargs.get("force_refresh", False))
        binary, probe = _probe_metadata_cached(
            command=command if isinstance(command, str) else None,
            timeout=timeout,
            force_refresh=force_refresh,
        )
        if binary is None:
            return {
                "available": False,
                "logged_in": False,
                "plan": "",
                "detail": _client.INSTALL_HINT,
                "login_command": None,
            }

        login_command = [binary, "login"]
        if not probe:
            return {
                "available": True,
                "logged_in": False,
                "plan": "",
                "detail": _LOGIN_HINT,
                "login_command": login_command,
            }

        available = bool(probe.get("available"))
        logged_in = bool(probe.get("logged_in"))
        plan = _format_plan(probe.get("tier"))
        if not available:
            detail = str(probe.get("error") or _client.INSTALL_HINT)
            return {
                "available": False,
                "logged_in": False,
                "plan": "",
                "detail": detail,
                "login_command": None,
            }
        if not logged_in:
            return {
                "available": True,
                "logged_in": False,
                "plan": plan,
                "detail": _LOGIN_HINT,
                "login_command": login_command,
            }
        return {
            "available": True,
            "logged_in": True,
            "plan": plan,
            "detail": "",
            "login_command": login_command,
        }

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        command = kwargs.get("command")
        timeout = float(kwargs.get("timeout", 12.0))
        force_refresh = bool(kwargs.get("force_refresh", False))
        binary, probe = _probe_metadata_cached(
            command=command if isinstance(command, str) else None,
            timeout=timeout,
            force_refresh=force_refresh,
        )
        if binary is None or not probe or not probe.get("logged_in"):
            return None

        raw_models = probe.get("models")
        if not isinstance(raw_models, list) or not raw_models:
            return None

        rows: list[dict[str, Any]] = []
        for item in raw_models:
            if not isinstance(item, Mapping):
                continue
            mid = str(item.get("id") or "").strip()
            if not mid:
                continue
            label = str(item.get("name") or mid).strip()
            note = str(item.get("description") or "").strip()
            if not note and item.get("current"):
                note = "current"
            rows.append({"id": mid, "label": label, "note": note})
            if mid not in self.model_capabilities:
                self.model_capabilities[mid] = {
                    "supports_vision": True,
                    "supports_reasoning": True,
                }
        return rows or None

    def fetch_models(self, **kwargs: Any) -> list[str] | None:
        rows = self.discover_models(**kwargs)
        return [row["id"] for row in rows] if rows else None

    def build_api_kwargs_extras(
        self,
        *,
        reasoning_config: dict[str, Any] | None = None,
        **context: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        is_aux = context.get("task") is not None or "session_id" not in context
        top_level: dict[str, Any] = {"_acp_is_aux": is_aux}
        session_id = context.get("session_id")
        if isinstance(session_id, str) and session_id.strip():
            top_level["_acp_session_id"] = session_id.strip()
        if reasoning_config is not None:
            top_level["_acp_reasoning_config"] = dict(reasoning_config)
        cwd = context.get("cwd")
        if isinstance(cwd, str) and cwd.strip():
            top_level["_acp_cwd"] = cwd.strip()
        return {}, top_level


# Honor configured settings.binary at load time; otherwise keep bare "agy" when
# present on PATH so PATH updates are followed naturally, falling back to the
# resolved shim path only when core's PATH-only lookup misses it.
_initial_settings = _config.load_settings()
_found_binary = _config.resolve_agy_binary(_initial_settings)
_process_command = (
    _initial_settings.binary
    or ("agy" if (_found_binary is None or shutil.which("agy")) else _found_binary)
)

profile = AntigravityACPProfile(
    name=_config.PROVIDER_ID,
    display_name="Antigravity ACP",
    description=(
        "Google Antigravity ACP (official `agy acp` persistent sessions via your "
        "OS user login; bridged Hermes tools over local MCP)"
    ),
    api_mode="chat_completions",
    auth_type="external_process",
    supports_streaming=True,
    supports_health_check=False,
    supports_vision=True,
    base_url="process://antigravity-acp",
    process_command=_process_command,
    process_args=("acp",),
    process_command_env_vars=("HERMES_ANTIGRAVITY_ACP_COMMAND", "AGY_COMMAND"),
    process_args_env_var="HERMES_ANTIGRAVITY_ACP_ARGS",
    login_args=("login",),
    fallback_models=FALLBACK_MODELS,
    model_aliases=dict(MODEL_ALIASES),
    model_capabilities={k: dict(v) for k, v in MODEL_CAPABILITIES.items()},
    classify_api_error=classify_api_error,
    setup_reasoning_efforts=_setup_reasoning_efforts,
    account_card={
        "name": "Antigravity ACP",
        "flow": "external",
        "cli_command": "agy login",
        "docs_url": "https://antigravity.google/",
    },
)
profile.strict_client = True

register_provider(profile)

if _found_binary is None:
    logger.warning("%s: %s", profile.display_name, _client.INSTALL_HINT)
