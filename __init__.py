"""Antigravity ACP — standalone Google-ToS-safe Hermes v1.0.0 model-provider plugin.

Drives the official, unmodified ``agy acp`` CLI over persistent stateful Agent
Client Protocol (ACP) sessions using the OS user's normal Antigravity login and
bridges selected Hermes tools over an in-process loopback MCP server.
"""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
from datetime import UTC, datetime
from decimal import Decimal
import logging
import os
from pathlib import Path
import shutil
import subprocess
import sys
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
    from . import process_supervisor as _process_supervisor
    from . import session_pool as _session_pool
except ImportError:
    import acp_protocol as _acp_protocol
    import client as _client
    import config as _config
    import process_supervisor as _process_supervisor
    import session_pool as _session_pool

logger = logging.getLogger(__name__)

PLUGIN_VERSION = _config.PLUGIN_VERSION
DEFAULT_AUX_MODEL = "gemini-4-hydrogen"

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
_PROBE_NEGATIVE_TTL_SECONDS = 60.0
_PROBE_LOCK = threading.Lock()
_PROBE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

_LOGIN_HINT = (
    "Antigravity CLI (`agy`) is installed but not signed in. "
    "Run `hermes auth login antigravity-acp` (or `agy login`) in a terminal, then try again."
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
            if (
                cached is not None
                and cached[1].get("logged_in")
                and (now - cached[0]) < _PROBE_TTL_SECONDS
            ):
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

    # Cache authenticated probes (300s) and short-lived explicit logged-out probes (60s).
    # Note: _probe_metadata_cached itself only reuses logged_in=True entries so an immediate
    # re-check right after `agy login` inside `hermes model` observes the new login state,
    # while subprocess-free readers (external_auth_evidence / account_status) honor the 60s
    # negative cache instead of falling back to filesystem heuristics.
    if isinstance(probe, Mapping) and (probe.get("logged_in") or probe.get("available")):
        with _PROBE_LOCK:
            _PROBE_CACHE[cache_key] = (time.monotonic(), dict(probe))

    return binary, dict(probe) if isinstance(probe, Mapping) else None


def _record_logged_out_probe(binary: str, gemini_dir: str) -> None:
    """Record a short-lived explicit ``logged_in=False`` entry in the probe cache."""
    cache_key = (binary, gemini_dir)
    with _PROBE_LOCK:
        _PROBE_CACHE[cache_key] = (
            time.monotonic(),
            {
                "available": True,
                "logged_in": False,
                "agent_version": "",
                "tier": None,
                "models": [],
                "available_models": [],
                "config_options": [],
                "thinking_levels": [],
                "error": "logged out",
            },
        )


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

    is_auth = (
        bool(getattr(error, "is_auth_required", False))
        or getattr(error, "code", None) == -32000
        or getattr(error, "status_code", None) == 401
    )
    if is_auth or "authentication required" in lower or "not logged in" in lower:
        return {
            "reason": "auth_permanent",
            "status_code": 401,
            "retryable": False,
            "should_fallback": False,
            "error_context": {"display_message": _LOGIN_HINT},
        }

    code = getattr(error, "code", None)
    status_code = getattr(error, "status_code", None)
    if (
        code == 429
        or status_code == 429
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

    if (
        "connection closed" in lower
        or "acp stream failed" in lower
        or "process is not running" in lower
        or "exited unexpectedly" in lower
        or (err_type == "ACPError" and status_code == 503)
    ):
        return {
            "reason": "server_error",
            "status_code": 503,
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


def _resolve_gemini_dir(settings: _config.PluginSettings) -> Path:
    """Resolve the active Antigravity/Gemini state directory without spawning ``agy``."""
    if settings.gemini_dir:
        return _config.expand_path(settings.gemini_dir)
    if os.name != "nt" and os.environ.get("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME") != "1":
        with suppress(Exception):
            import pwd

            return Path(pwd.getpwuid(os.getuid()).pw_dir) / ".gemini"
    return Path.home() / ".gemini"


def _local_gemini_auth_evidence(settings: _config.PluginSettings) -> tuple[bool, str | None]:
    """Subprocess-free, read-only existence check for local Antigravity CLI state.

    Never reads credential/token contents and never treats Gemini CLI files
    (``oauth_creds.json``, ``google_accounts.json``, ``settings.json``) or an
    empty/log-only directory as Antigravity login evidence.
    """
    gemini_dir = _resolve_gemini_dir(settings)
    agy_cli_dir = gemini_dir / "antigravity-cli"
    with suppress(OSError):
        if agy_cli_dir.is_dir():
            markers = (
                "installation_id",
                "jetski_state.pbtxt",
                "conversations",
                "history.jsonl",
            )
            if any((agy_cli_dir / name).exists() for name in markers):
                return True, f"gemini_dir: {agy_cli_dir}"

    return False, None


def _get_cached_probe(binary: str, gemini_dir: str) -> dict[str, Any] | None:
    cache_key = (binary, gemini_dir)
    now = time.monotonic()
    with _PROBE_LOCK:
        cached = _PROBE_CACHE.get(cache_key)
        if cached is None:
            return None
        ttl = _PROBE_TTL_SECONDS if cached[1].get("logged_in") else _PROBE_NEGATIVE_TTL_SECONDS
        if (now - cached[0]) < ttl:
            return dict(cached[1])
    return None


def _fast_external_auth_evidence(
    settings: _config.PluginSettings | None = None,
    binary: str | None = None,
) -> tuple[bool, str | None]:
    """Fast, subprocess-free ``(verified, source)`` check for Antigravity CLI auth."""
    cfg = settings if settings is not None else _config.load_settings()
    resolved_bin = binary if binary is not None else _config.resolve_agy_binary(cfg)
    if not resolved_bin:
        return False, None

    cached = _get_cached_probe(resolved_bin, cfg.gemini_dir)
    if cached is not None:
        if cached.get("logged_in"):
            plan = _format_plan(cached.get("tier"))
            source = f"antigravity ({plan})" if plan else "antigravity"
            return True, source
        return False, None

    return _local_gemini_auth_evidence(cfg)


def _normalize_model_id_value(
    model: str,
    *,
    aliases: Mapping[str, str] = MODEL_ALIASES,
    known_models: tuple[str, ...] = FALLBACK_MODELS,
) -> str | None:
    cleaned = (model or "").strip()
    if not cleaned:
        return None
    lower = cleaned.lower()

    for alias_key, target in aliases.items():
        if alias_key.lower() == lower:
            return target

    for effort in REASONING_EFFORTS:
        suffix = f"-{effort}"
        if lower.endswith(suffix):
            stem = lower[: -len(suffix)]
            for alias_key, target in aliases.items():
                if alias_key.lower() == stem:
                    return f"{target}-{effort}"

    for known in known_models:
        if known.lower() == lower:
            return known

    return None


class _DynamicModelCapabilities(dict[str, dict[str, Any]]):
    """Per-model capabilities map that dynamically includes configured ``default_model``/``aux_model``.

    Ensures Hermes's ``_lookup_supports_vision()`` sees ``supports_vision: True`` for a
    user-configured Antigravity ``default_model`` even before ``discover_models()`` runs.
    """

    @staticmethod
    def _default_caps() -> dict[str, Any]:
        return {
            "supports_vision": True,
            "supports_reasoning": True,
        }

    def _dynamic_lookup(self, key: Any) -> dict[str, Any] | None:
        if not isinstance(key, str):
            return None
        cleaned = key.strip()
        if not cleaned:
            return None

        normalized = _normalize_model_id_value(cleaned)
        if normalized and super().__contains__(normalized):
            return super().__getitem__(normalized)

        try:
            settings = _config.load_settings()
        except Exception:
            return None

        configured: set[str] = set()
        for candidate in (settings.default_model, settings.aux_model):
            if candidate:
                configured.add(candidate.strip().lower())
                norm_cand = _normalize_model_id_value(candidate)
                if norm_cand:
                    configured.add(norm_cand.lower())

        if cleaned.lower() in configured or (normalized and normalized.lower() in configured):
            return self._default_caps()
        return None

    def __contains__(self, key: object) -> bool:
        if super().__contains__(key):
            return True
        return self._dynamic_lookup(key) is not None

    def get(self, key: str, default: Any = None) -> Any:
        if super().__contains__(key):
            return super().__getitem__(key)
        dynamic = self._dynamic_lookup(key)
        return dynamic if dynamic is not None else default

    def __getitem__(self, key: str) -> dict[str, Any]:
        if super().__contains__(key):
            return super().__getitem__(key)
        dynamic = self._dynamic_lookup(key)
        if dynamic is not None:
            return dynamic
        raise KeyError(key)


def _is_interactive_tty() -> bool:
    try:
        return bool(sys.stdin.isatty() and sys.stdout.isatty())
    except Exception:
        return False


def antigravity_account_status() -> dict[str, Any]:
    """Subprocess-free status snapshot for Hermes Desktop's Settings -> Accounts card."""
    settings = _config.load_settings()
    binary = _config.resolve_agy_binary(settings)
    if not binary:
        return {
            "logged_in": False,
            "source": "antigravity_cli",
            "source_label": "Antigravity CLI (`agy`) not found",
            "token_preview": None,
            "expires_at": None,
            "has_refresh_token": False,
        }
    verified, source = _fast_external_auth_evidence(settings, binary)
    if verified:
        return {
            "logged_in": True,
            "source": "antigravity_cli",
            "source_label": source or binary,
            "token_preview": None,
            "expires_at": None,
            "has_refresh_token": False,
        }
    return {
        "logged_in": False,
        "source": "antigravity_cli",
        "source_label": f"Antigravity CLI ({binary}) — run `agy login`",
        "token_preview": None,
        "expires_at": None,
        "has_refresh_token": False,
    }


def antigravity_auth_handler(action: str, args: Any) -> bool:
    """Handle ``hermes auth status|add|login|logout|disconnect|refresh antigravity-acp``."""
    verb = (action or "").strip().lower()
    settings = _config.load_settings()
    binary = _config.resolve_agy_binary(settings)

    if verb == "status":
        status = profile.setup_status(force_refresh=True)
        if not status.get("available"):
            print(f"{_config.PROVIDER_ID}: unavailable ({status.get('detail') or _client.INSTALL_HINT})")
            return True
        if status.get("logged_in"):
            print(f"{_config.PROVIDER_ID}: logged in")
            print("  auth_type: external_process (agy)")
            if status.get("plan"):
                print(f"  plan: {status['plan']}")
            if binary:
                print(f"  command: {binary}")
            return True
        print(f"{_config.PROVIDER_ID}: logged out")
        print(f"  {status.get('detail') or _LOGIN_HINT}")
        return True

    if verb in ("add", "login"):
        if not binary:
            print(_client.INSTALL_HINT)
            raise SystemExit(_client.INSTALL_HINT)
        if not _is_interactive_tty():
            print(
                f"Interactive terminal required to sign in to {_config.PROVIDER_ID}. "
                f"Run `{binary} login` in a terminal, then check `hermes auth status {_config.PROVIDER_ID}`."
            )
            return True
        login_args = ["login"]
        if getattr(args, "no_browser", False):
            login_args.append("--no-browser")
        cmd = _process_supervisor.prepare_subprocess_command(binary, login_args)
        proc = subprocess.run(
            cmd,
            shell=False,
            env=_process_supervisor.build_clean_agy_env(),
            check=False,
        )
        clear_probe_cache()
        if proc.returncode != 0:
            raise SystemExit(
                f"{_config.PROVIDER_ID}: `{binary} login` exited with status {proc.returncode}."
            )
        print(f"Signed in to {_config.PROVIDER_ID}.")
        return True

    if verb in ("logout", "disconnect"):
        clear_probe_cache()
        if not binary:
            print(f"{_config.PROVIDER_ID}: `agy` binary not found; nothing to log out.")
            return True
        if not _is_interactive_tty():
            print(
                f"Interactive terminal required to sign out of {_config.PROVIDER_ID}. "
                f"Run `{binary} logout` in a terminal."
            )
            return True
        cmd = _process_supervisor.prepare_subprocess_command(binary, ["logout"])
        proc = subprocess.run(
            cmd,
            shell=False,
            env=_process_supervisor.build_clean_agy_env(),
            check=False,
        )
        clear_probe_cache()
        if proc.returncode != 0:
            raise SystemExit(
                f"{_config.PROVIDER_ID}: `{binary} logout` exited with status {proc.returncode}."
            )
        _record_logged_out_probe(binary, settings.gemini_dir)
        print(f"Logged out of {_config.PROVIDER_ID}.")
        return True

    if verb == "refresh":
        clear_probe_cache()
        print(
            f"{_config.PROVIDER_ID}: authentication is managed by `agy`; "
            "cached probe state has been refreshed."
        )
        return True

    return False


class AntigravityACPProfile(ProviderProfile):
    """Hermes v1.0.0 external-process provider profile for Google Antigravity ACP."""

    strict_client: bool = True

    def external_auth_evidence(self) -> tuple[bool, str | None]:
        return _fast_external_auth_evidence()

    def resolve_aux_model(self, *, vision: bool = False) -> str:
        del vision
        try:
            settings = _config.load_settings()
            if settings.aux_model:
                return self.normalize_model_id(settings.aux_model) or settings.aux_model
        except Exception:
            pass
        return DEFAULT_AUX_MODEL

    def default_reasoning_config(self, model: str | None = None) -> dict[str, Any] | None:
        del model
        try:
            settings = _config.load_settings()
            if settings.default_thinking:
                return {"effort": settings.default_thinking}
        except Exception:
            pass
        return None

    def normalize_model_id(self, model: str, *, api_key: str = "") -> str | None:
        del api_key
        known = tuple(dict.fromkeys((*self.static_models, *self.fallback_models, *FALLBACK_MODELS)))
        return _normalize_model_id_value(
            model,
            aliases=self.model_aliases or MODEL_ALIASES,
            known_models=known,
        )

    def get_model_context_length(self, model: str) -> int | None:
        raw = (model or "").strip()
        observed = _config.get_observed_context_length(raw)
        if observed is not None:
            return observed
        normalized = self.normalize_model_id(raw) if raw else None
        if normalized:
            observed_norm = _config.get_observed_context_length(normalized)
            if observed_norm is not None:
                return observed_norm
        candidate = (normalized or raw).strip().lower()
        if "/" in candidate:
            candidate = candidate.rsplit("/", 1)[-1].strip()
        if candidate.startswith("gemini-"):
            return 1_048_576
        if candidate.startswith("claude-"):
            return 200_000
        return None

    def get_usage_cost(self, model: str, usage: Any) -> Any | None:
        del model, usage
        try:
            from agent.usage_pricing import CostResult
        except ImportError:
            return None
        return CostResult(
            amount_usd=Decimal(0),
            status="included",
            source="none",
            label="included",
            pricing_version="included-route",
            notes=("subscription-included; no provider invoice for usage",),
        )

    def implicit_max_output_tokens(
        self,
        model: str | None = None,
        *,
        base_url: str = "",
    ) -> int | None:
        del base_url
        raw = (model or "").strip()
        resolved = self.normalize_model_id(raw) if raw else None
        candidate = (resolved or raw).strip().lower()
        if "/" in candidate:
            candidate = candidate.rsplit("/", 1)[-1].strip()
        if candidate.startswith("gemini-"):
            return 65_536
        if candidate.startswith("claude-"):
            return 32_768
        return 32_768

    def fetch_account_usage(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> Any | None:
        del base_url, api_key
        try:
            from agent.account_usage import AccountUsageSnapshot
        except ImportError:
            return None

        now = datetime.now(UTC)
        binary, probe = _probe_metadata_cached(timeout=8.0)
        if binary is None:
            return AccountUsageSnapshot(
                provider=_config.PROVIDER_ID,
                source="antigravity_cli",
                fetched_at=now,
                title="Antigravity Account",
                unavailable_reason=_client.INSTALL_HINT,
            )

        if not probe:
            return AccountUsageSnapshot(
                provider=_config.PROVIDER_ID,
                source="antigravity_cli",
                fetched_at=now,
                title="Antigravity Account",
                unavailable_reason=_LOGIN_HINT,
            )

        plan = _format_plan(probe.get("tier")) or None
        if not probe.get("available"):
            return AccountUsageSnapshot(
                provider=_config.PROVIDER_ID,
                source="antigravity_cli",
                fetched_at=now,
                title="Antigravity Account",
                plan=plan,
                unavailable_reason=str(probe.get("error") or _client.INSTALL_HINT),
            )

        if not probe.get("logged_in"):
            return AccountUsageSnapshot(
                provider=_config.PROVIDER_ID,
                source="antigravity_cli",
                fetched_at=now,
                title="Antigravity Account",
                plan=plan,
                unavailable_reason=_LOGIN_HINT,
            )

        details: list[str] = []
        version = str(probe.get("agent_version") or "").strip()
        if version:
            details.append(f"CLI: agy {version}")
        raw_models = probe.get("models")
        if not isinstance(raw_models, list) or not raw_models:
            raw_models = probe.get("available_models")
        if isinstance(raw_models, list) and raw_models:
            model_count = sum(
                1
                for item in raw_models
                if (isinstance(item, Mapping) and str(item.get("id") or item.get("modelId") or "").strip())
                or (isinstance(item, str) and item.strip())
            )
            if model_count > 0:
                details.append(f"Models: {model_count} available")
        details.append("Billing: subscription-included")
        return AccountUsageSnapshot(
            provider=_config.PROVIDER_ID,
            source="antigravity_cli",
            fetched_at=now,
            title="Antigravity Account",
            plan=plan,
            details=tuple(details),
        )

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
                "login_hint": "",
            }

        if not probe:
            return {
                "available": True,
                "logged_in": False,
                "plan": "",
                "detail": _LOGIN_HINT,
                "login_command": None,
                "login_hint": _LOGIN_HINT,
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
                "login_hint": "",
            }
        if not logged_in:
            return {
                "available": True,
                "logged_in": False,
                "plan": plan,
                "detail": _LOGIN_HINT,
                "login_command": None,
                "login_hint": _LOGIN_HINT,
            }
        return {
            "available": True,
            "logged_in": True,
            "plan": plan,
            "detail": "",
            "login_command": None,
            "login_hint": "",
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

_initial_model_capabilities = _DynamicModelCapabilities(
    {k: dict(v) for k, v in MODEL_CAPABILITIES.items()}
)
for _configured_model in (_initial_settings.default_model, _initial_settings.aux_model):
    if _configured_model and _configured_model not in _initial_model_capabilities:
        _initial_model_capabilities[_configured_model] = {
            "supports_vision": True,
            "supports_reasoning": True,
        }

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
    static_models=FALLBACK_MODELS,
    default_aux_model=DEFAULT_AUX_MODEL,
    model_aliases=dict(MODEL_ALIASES),
    model_capabilities=_initial_model_capabilities,
    classify_api_error=classify_api_error,
    setup_reasoning_efforts=_setup_reasoning_efforts,
    auth_handler=antigravity_auth_handler,
    account_status=antigravity_account_status,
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
