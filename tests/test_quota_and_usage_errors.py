"""`agy usage --json` quota: parser, cache, `/usage` bars, model-note headroom, and plan-limit classification.

Every subprocess here is real: a small bash wrapper stands in for `agy`, serving `usage --json`
from a captured-shape payload file and handing every other subcommand to ``tests/fake_agy.py``.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import shlex
import shutil
import stat
import sys
import time
from typing import Any

import pytest

from agent.account_usage import AccountUsageSnapshot, fetch_account_usage, render_account_usage_lines
from agent.error_classifier import FailoverReason
from agent.error_classifier import classify_api_error as hermes_classify_api_error
import config as plugin_config
import providers
import quota

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
GEMINI_MODELS = (
    "Models within this group: Gemini 4 Neon, Gemini 4 Carbon, Gemini 4 Hydrogen, "
    "Orchestrator (Neon), Orchestrator (Carbon), Orchestrator (Argon)"
)
CLAUDE_MODELS = "Models within this group: Claude Opus 5.5, Claude Sonnet 5.5"


def _iso(dt: datetime) -> str:
    return dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _usage_payload(
    *,
    gemini_5h: float = 0.9804682731628418,
    gemini_weekly: float = 0.984467089176178,
    claude_5h: float = 1,
    claude_weekly: float = 0.5637396574020386,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The `agy 1.5.30` `usage --json` document shape, as captured live (Claude 5h has no reset_time)."""
    base = now or datetime.now(UTC)
    return {
        "conversation_id": "",
        "status": "SUCCESS",
        "response": "Gemini Models\tWeekly Limit Remaining\t98%\t...\n",
        "duration_seconds": 0,
        "num_turns": 0,
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "command": {
            "name": "usage",
            "data": {
                "description": "Within each group, models share a weekly limit and a 5-hour limit.",
                "groups": [
                    {
                        "name": "Gemini Models",
                        "description": GEMINI_MODELS,
                        "buckets": [
                            {
                                "id": "gemini-weekly",
                                "name": "Weekly Limit Remaining",
                                "description": "You have used some of your weekly limit.",
                                "window": "weekly",
                                "remaining_fraction": gemini_weekly,
                                "reset_time": _iso(base + timedelta(days=6, hours=20, minutes=30)),
                            },
                            {
                                "id": "gemini-5h",
                                "name": "Five Hour Limit Remaining",
                                "description": "You have used some of your 5-hour limit.",
                                "window": "5h",
                                "remaining_fraction": gemini_5h,
                                "reset_time": _iso(base + timedelta(hours=2, minutes=26, seconds=30)),
                            },
                        ],
                    },
                    {
                        "name": "Claude and GPT models",
                        "description": CLAUDE_MODELS,
                        "buckets": [
                            {
                                "id": "3p-weekly",
                                "name": "Weekly Limit Remaining",
                                "description": "You have used some of your weekly limit.",
                                "window": "weekly",
                                "remaining_fraction": claude_weekly,
                                "reset_time": _iso(base + timedelta(days=6, hours=16, minutes=30)),
                            },
                            {"id": "3p-5h", "name": "Five Hour Limit Remaining", "window": "5h",
                             "remaining_fraction": claude_5h},
                        ],
                    },
                ],
            },
        },
    }


@pytest.fixture(autouse=True)
def _clear_quota_caches() -> Any:
    def _clear() -> None:
        for name, mod in list(sys.modules.items()):
            if mod is not None and (name == "quota" or name.endswith(".quota")) and hasattr(mod, "clear_quota_cache"):
                mod.clear_quota_cache()

    _clear()
    yield
    _clear()


@pytest.fixture
def make_agy(tmp_path: Path, make_fake_agy: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """Bash `agy` stand-in: `usage ...` prints a payload (or fails/sleeps); anything else execs fake_agy."""
    counter = [0]

    def _factory(
        payload: Any = None,
        *,
        raw_stdout: str | None = None,
        exit_code: int = 0,
        sleep_seconds: float = 0.0,
    ) -> dict[str, Any]:
        counter[0] += 1
        root = tmp_path / f"agy-quota-{counter[0]}"
        root.mkdir()
        payload_file = root / "usage.json"
        payload_file.write_text(raw_stdout if raw_stdout is not None else json.dumps(payload or {}), encoding="utf-8")
        calls = root / "calls.log"
        fake = make_fake_agy(name=f"fake-agy-quota-{counter[0]}")
        sleep_line = f"  sleep {sleep_seconds}\n" if sleep_seconds else ""
        script = (
            "#!/usr/bin/env bash\n"
            f"echo \"$*\" >> {shlex.quote(str(calls))}\n"
            "if [ \"$1\" = \"usage\" ]; then\n"
            f"{sleep_line}"
            f"  cat {shlex.quote(str(payload_file))}\n"
            f"  exit {int(exit_code)}\n"
            "fi\n"
            f"exec {shlex.quote(str(fake['binary']))} \"$@\"\n"
        )
        binary = root / "agy"
        binary.write_text(script, encoding="utf-8")
        binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        def _usage_calls() -> int:
            if not calls.is_file():
                return 0
            return sum(1 for line in calls.read_text(encoding="utf-8").splitlines() if line.startswith("usage"))

        return {"binary": str(binary), "payload_file": payload_file, "usage_calls": _usage_calls}

    return _factory


def _install_profile(hermes_home: Path) -> tuple[Any, Any]:
    dest = hermes_home / "plugins" / "model-providers" / "antigravity-acp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(PLUGIN_ROOT)
    providers.refresh_bound_home()
    profile = providers.get_provider_profile("antigravity-acp")
    assert profile is not None
    profile.invalidate_catalog_cache()
    return profile, sys.modules[type(profile).__module__]


def _settings(**overrides: Any) -> plugin_config.PluginSettings:
    return plugin_config.PluginSettings(**overrides)


class _QuotaError(Exception):
    """An ACP-shaped error that carries a JSON-RPC code, like the client's ACPError."""

    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


# ── parser ───────────────────────────────────────────────────────────────────


class TestQuotaParser:
    def test_live_shape_groups_buckets_and_missing_reset(self) -> None:
        now = datetime(2026, 12, 13, 1, 11, 11, tzinfo=UTC)
        snap = quota.parse_quota_output(json.dumps(_usage_payload(now=now)))
        assert snap is not None
        gemini, claude = snap.groups
        assert (gemini.short_name, claude.short_name) == ("Gemini", "Claude & GPT")
        assert gemini.models[0] == "Gemini 4 Neon" and gemini.models[-1] == "Orchestrator (Argon)"
        assert claude.models == ("Claude Opus 5.5", "Claude Sonnet 5.5")
        # Display order is 5h before weekly whatever order agy reports them in.
        assert [b.window for b in gemini.ordered_buckets()] == ["5h", "weekly"]
        assert [b.window_label for b in claude.ordered_buckets()] == ["5h", "Weekly"]
        five_h = gemini.ordered_buckets()[0]
        assert five_h.reset_time == datetime(2026, 12, 13, 3, 37, 41, tzinfo=UTC)
        assert five_h.percent_used == pytest.approx((1 - 0.9804682731628418) * 100)
        claude_5h = claude.ordered_buckets()[0]
        assert claude_5h.reset_time is None and claude_5h.remaining_fraction == 1.0
        assert not gemini.exhausted and not claude.exhausted
        assert quota.format_group_headroom(claude) == "Claude & GPT group: 56% weekly left"
        assert quota.format_group_headroom(gemini) == "Gemini group: 98% 5-hour left"

    def test_zero_remaining_marks_group_exhausted_and_latest_reset_blocks(self) -> None:
        now = datetime(2026, 12, 13, 1, 0, tzinfo=UTC)
        snap = quota.parse_quota_payload(_usage_payload(gemini_5h=0, gemini_weekly=0.0, now=now))
        assert snap is not None
        gemini = snap.groups[0]
        assert gemini.exhausted
        blocking = gemini.blocking_bucket()
        assert blocking is not None and blocking.window == "weekly"  # frees up last
        assert quota.format_headroom(gemini) == "0% 5-hour left"
        assert quota.format_reset(blocking.reset_time, now=now) == "in 6d 20h (2026-12-19 21:30 UTC)"
        assert quota.format_reset(gemini.ordered_buckets()[0].reset_time, now=now) == "in 2h 26m (2026-12-13 03:26 UTC)"
        assert quota.format_reset(None) == ""

    def test_schema_drift_clamps_and_rejects_unusable_shapes(self) -> None:
        payload = _usage_payload()
        buckets = payload["command"]["data"]["groups"][0]["buckets"]
        buckets[0]["remaining_fraction"] = 1.7
        buckets[1]["remaining_fraction"] = -0.25
        buckets.append({"id": "x", "window": "daily", "remaining_fraction": "0.5"})  # string: skipped
        buckets.append({"id": "y", "window": "daily", "remaining_fraction": True})  # bool: skipped
        buckets.append({"id": "z", "window": "monthly", "remaining_fraction": 0.4, "reset_time": "not-a-date"})
        payload["command"]["data"]["groups"].append({"name": "Empty", "buckets": []})
        payload["command"]["data"]["groups"].append({"buckets": [{"window": "5h", "remaining_fraction": 1}]})
        snap = quota.parse_quota_payload(payload)
        assert snap is not None
        assert [g.name for g in snap.groups] == ["Gemini Models", "Claude and GPT models"]
        gemini = snap.groups[0]
        fractions = {b.window: b.remaining_fraction for b in gemini.buckets}
        assert fractions == {"weekly": 1.0, "5h": 0.0, "monthly": 0.4}
        assert next(b for b in gemini.buckets if b.window == "monthly").reset_time is None
        assert gemini.ordered_buckets()[-1].window_label == "Monthly"

        assert quota.parse_quota_payload({"status": "ERROR", "command": payload["command"]}) is None
        assert quota.parse_quota_payload({"status": "SUCCESS", "command": {"name": "usage"}}) is None
        assert quota.parse_quota_payload({"command": {"data": {"groups": "nope"}}}) is None
        assert quota.parse_quota_payload({"command": {"data": {"groups": [{"name": "G", "buckets": [{}]}]}}}) is None
        assert quota.parse_quota_payload([1, 2]) is None
        assert quota.parse_quota_output("") is None
        assert quota.parse_quota_output("{not json") is None
        assert quota.parse_quota_output("Show account quota usage\n") is None
        # A stray log line before the document still parses.
        assert quota.parse_quota_output("warning: update available\n" + json.dumps(_usage_payload())) is not None

    @pytest.mark.parametrize(
        ("model", "group"),
        [
            ("gemini-4-neon", "Gemini"),
            ("neon", "Gemini"),
            ("hydrogen", "Gemini"),
            ("carbon-high", "Gemini"),
            ("gemini-4-hydrogen-xhigh", "Gemini"),
            ("gemini-pro-orchestrator-neon", "Gemini"),
            ("gemini-pro-orchestrator", "Gemini"),
            ("Orchestrator (Argon)", "Gemini"),
            ("antigravity-acp/gemini-4-carbon", "Gemini"),
            ("opus", "Claude & GPT"),
            ("sonnet", "Claude & GPT"),
            ("claude-opus-5-5-high", "Claude & GPT"),
            ("Claude Sonnet 5.5 (Low)", "Claude & GPT"),
            ("gpt-6", "Claude & GPT"),
            ("orchestrator", None),
            ("mystery-model", None),
            ("", None),
        ],
    )
    def test_model_to_group_mapping(self, model: str, group: str | None) -> None:
        snap = quota.parse_quota_payload(_usage_payload())
        found = quota.find_group_for_model(snap, model)
        assert (found.short_name if found else None) == group


# ── subprocess + cache ───────────────────────────────────────────────────────


class TestQuotaFetchAndCache:
    def test_cache_ttl_peek_force_refresh_and_clear(
        self, make_agy: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        agy = make_agy(_usage_payload())
        settings = _settings(binary=agy["binary"])
        assert quota.peek_cached_quota(settings=settings) is None  # cold: no spawn
        assert agy["usage_calls"]() == 0

        first = quota.fetch_quota_snapshot(settings=settings)
        assert first is not None and agy["usage_calls"]() == 1
        assert quota.fetch_quota_snapshot(settings=settings) is first
        assert quota.peek_cached_quota(settings=settings) is first
        assert agy["usage_calls"]() == 1

        assert quota.fetch_quota_snapshot(settings=settings, force_refresh=True) is not first
        assert agy["usage_calls"]() == 2
        quota.fetch_quota_snapshot(settings=settings, max_age=0)
        assert agy["usage_calls"]() == 3

        monkeypatch.setattr(quota, "QUOTA_TTL_SECONDS", 0.0)  # everything cached is now stale
        assert quota.peek_cached_quota(settings=settings) is None
        quota.fetch_quota_snapshot(settings=settings)
        assert agy["usage_calls"]() == 4
        monkeypatch.setattr(quota, "QUOTA_TTL_SECONDS", 60.0)

        quota.clear_quota_cache()
        assert quota.peek_cached_quota(settings=settings) is None
        assert agy["usage_calls"]() == 4

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"exit_code": 1},
            {"raw_stdout": "{definitely not json"},
            {"raw_stdout": json.dumps({"status": "SUCCESS", "command": {"name": "usage", "data": {}}})},
        ],
        ids=["nonzero-exit", "malformed-json", "schema-drift"],
    )
    def test_failures_degrade_to_none_and_are_negatively_cached(
        self, make_agy: Callable[..., dict[str, Any]], kwargs: dict[str, Any]
    ) -> None:
        agy = make_agy(_usage_payload(), **kwargs)
        settings = _settings(binary=agy["binary"])
        assert quota.fetch_quota_snapshot(settings=settings) is None
        assert quota.fetch_quota_snapshot(settings=settings) is None
        assert agy["usage_calls"]() == 1

    def test_timeout_kills_the_process_group_and_returns_none(self, make_agy: Callable[..., dict[str, Any]]) -> None:
        agy = make_agy(_usage_payload(), sleep_seconds=20)
        started = time.monotonic()
        assert quota.fetch_quota_snapshot(settings=_settings(binary=agy["binary"]), timeout=0.5) is None
        assert time.monotonic() - started < 5.0

    def test_missing_binary_and_custom_gemini_dir_report_nothing(
        self, make_agy: Callable[..., dict[str, Any]], tmp_path: Path
    ) -> None:
        assert quota.fetch_quota_snapshot(settings=_settings(binary=str(tmp_path / "no-such-agy"))) is None
        agy = make_agy(_usage_payload())
        # `agy usage` has no --gemini-dir: it would report the default login, so nothing is reported.
        settings = _settings(binary=agy["binary"], gemini_dir=str(tmp_path / "other-gemini"))
        assert quota.fetch_quota_snapshot(settings=settings) is None
        assert agy["usage_calls"]() == 0


# ── plugin: /usage bars and model notes ──────────────────────────────────────


class TestAccountUsageAndModelNotes:
    def test_fetch_account_usage_renders_stacked_quota_bars(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(_usage_payload())
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _install_profile(isolated_hermes_env["hermes_home"])

        errors: list[BaseException] = []
        snap = fetch_account_usage("antigravity-acp", on_error=errors.append)
        assert not errors
        assert isinstance(snap, AccountUsageSnapshot) and snap.available
        assert snap.usage_window is True
        assert snap.plan == "Antigravity Pro"
        assert [w.label for w in snap.windows] == [
            "Gemini · 5h", "Gemini · Weekly", "Claude & GPT · 5h", "Claude & GPT · Weekly",
        ]
        assert all(w.scope == "model" for w in snap.windows)
        assert snap.windows[3].used_percent == pytest.approx((1 - 0.5637396574020386) * 100)
        assert snap.windows[2].used_percent == 0.0 and snap.windows[2].reset_at is None
        assert snap.windows[2].detail == "full"
        assert snap.windows[0].reset_at is not None
        assert "Billing: subscription-included" in snap.details

        lines = render_account_usage_lines(snap)
        assert lines[0] == "Antigravity Pro"
        weekly = next(line for line in lines if line.startswith("Claude & GPT · Weekly"))
        assert "[" in weekly and "43% used" in weekly and "resets in 6d" in weekly
        five_h = next(line for line in lines if line.startswith("Gemini · 5h"))
        assert "1% used" in five_h and "resets in 2h" in five_h
        assert next(line for line in lines if line.startswith("Claude & GPT · 5h")).endswith("0% used  ·  full")
        assert agy["usage_calls"]() == 1

    def test_fetch_account_usage_falls_back_when_usage_fails(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(exit_code=2, raw_stdout="Usage: agy usage [flags]\n")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _install_profile(isolated_hermes_env["hermes_home"])

        snap = fetch_account_usage("antigravity-acp")
        assert isinstance(snap, AccountUsageSnapshot) and snap.available
        assert snap.windows == () and snap.usage_window is False
        lines = render_account_usage_lines(snap)
        assert any("Antigravity Account" in line for line in lines)
        assert any("Antigravity Pro" in line for line in lines)
        assert agy["usage_calls"]() == 1

    def test_fetch_account_usage_quota_thread_keeps_the_profile_home_override(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        """A profile scoped by ``set_hermes_home_override`` with its own ``gemini_dir`` must not
        get the process-default profile's quota bars from the background quota thread."""
        from hermes_constants import reset_hermes_home_override, set_hermes_home_override

        agy = make_agy(_usage_payload())
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        profile, _ = _install_profile(isolated_hermes_env["hermes_home"])
        other_home = tmp_path / "profile-custom-gemini"
        other_home.mkdir()
        gemini_dir = tmp_path / "custom-gemini-state"
        (other_home / "config.yaml").write_text(
            "plugins:\n  entries:\n    antigravity-acp:\n      settings:\n"
            f"        gemini_dir: {json.dumps(str(gemini_dir))}\n",
            encoding="utf-8",
        )

        token = set_hermes_home_override(other_home)
        try:
            assert plugin_config.load_settings().gemini_dir  # the override is what this thread sees
            snap = profile.fetch_account_usage()
        finally:
            reset_hermes_home_override(token)
        assert isinstance(snap, AccountUsageSnapshot) and snap.available
        assert snap.windows == () and snap.usage_window is False
        assert agy["usage_calls"]() == 0

    def test_discover_models_peeks_quota_cache_without_spawning(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(_usage_payload())
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        profile, mod = _install_profile(isolated_hermes_env["hermes_home"])

        cold = profile.discover_models(timeout=10.0)
        assert cold and agy["usage_calls"]() == 0
        assert not any("group:" in row["note"] for row in cold)

        assert mod._quota.fetch_quota_snapshot() is not None  # warm the cache (one spawn)
        warm = profile.discover_models(timeout=10.0)
        assert agy["usage_calls"]() == 1
        notes = {row["id"]: row["note"] for row in warm}
        assert notes["gemini-4-neon"].endswith("Gemini group: 98% 5-hour left")
        assert notes["claude-opus-5-5"].endswith("Claude & GPT group: 56% weekly left")


# ── plugin: plan-limit classification ────────────────────────────────────────


class TestPlanLimitClassification:
    def test_exhausted_group_is_a_usage_window_plan_limit_through_hermes(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(_usage_payload(gemini_weekly=0.0))
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _install_profile(isolated_hermes_env["hermes_home"])

        verdict = hermes_classify_api_error(
            _QuotaError("RESOURCE_EXHAUSTED: quota exceeded", code=429),
            provider="antigravity-acp", model="gemini-4-neon",
        )
        assert verdict.reason is FailoverReason.billing
        assert verdict.retryable is False
        assert verdict.should_fallback is False
        assert verdict.error_context["usage_window"] is True
        message = verdict.error_context["display_message"]
        assert "Gemini group's weekly quota (serving gemini-4-neon) is used up" in message
        assert "resets in 6d" in message and "UTC" in message
        assert "Claude & GPT group still has 56% weekly left" in message
        assert "`/model claude-opus-5-5`" in message
        assert "skipped provider fallback" in message
        assert "/home/" not in message and "@" not in message

    def test_group_with_headroom_stays_a_transient_rate_limit(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(_usage_payload(claude_weekly=0.0))  # Claude is out; Gemini is not
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _install_profile(isolated_hermes_env["hermes_home"])

        verdict = hermes_classify_api_error(
            _QuotaError("429 Too Many Requests", code=429), provider="antigravity-acp", model="gemini-4-neon",
        )
        assert verdict.reason is FailoverReason.rate_limit
        assert verdict.retryable is True
        assert verdict.should_fallback is True
        assert not verdict.error_context.get("usage_window")

    def test_unavailable_quota_keeps_the_rate_limit_verdict(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(exit_code=1, raw_stdout="")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _, mod = _install_profile(isolated_hermes_env["hermes_home"])

        verdict = mod.classify_api_error(_QuotaError("resource_exhausted"), model="gemini-4-neon")
        assert verdict == {"reason": "rate_limit", "status_code": 429, "retryable": True, "should_fallback": True}
        assert agy["usage_calls"]() == 1

    @pytest.mark.parametrize(
        ("model", "exhausted_group", "expect_billing"),
        [
            ("neon", "gemini", True),
            ("hydrogen", "gemini", True),
            ("carbon", "gemini", True),
            ("gemini-pro-orchestrator-neon", "gemini", True),
            ("opus", "gemini", False),
            ("sonnet", "gemini", False),
            ("opus", "claude", True),
            ("sonnet", "claude", True),
            ("claude-opus-5-5-high", "claude", True),
            ("neon", "claude", False),
            ("gemini-pro-orchestrator-neon", "claude", False),
        ],
    )
    def test_alias_to_group_mapping_decides_the_verdict(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        exhausted_group: str,
        expect_billing: bool,
    ) -> None:
        payload = _usage_payload(gemini_5h=0.0) if exhausted_group == "gemini" else _usage_payload(claude_5h=0.0)
        agy = make_agy(payload)
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _, mod = _install_profile(isolated_hermes_env["hermes_home"])

        verdict = mod.classify_api_error(_QuotaError("rate limit exceeded"), model=model)
        assert verdict["reason"] == ("billing" if expect_billing else "rate_limit")
        assert verdict["should_fallback"] is (not expect_billing)
        assert verdict["retryable"] is (not expect_billing)

    def test_missing_model_uses_default_model_then_error_text(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(_usage_payload(claude_weekly=0.0, gemini_5h=0.0))  # both groups out
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _, mod = _install_profile(isolated_hermes_env["hermes_home"])
        orig_load_settings = mod._config.load_settings

        def _with_default(model: str) -> None:
            monkeypatch.setattr(
                mod._config, "load_settings",
                lambda *a, **kw: mod._config.PluginSettings(**{**vars(orig_load_settings(*a, **kw)), "default_model": model}),
            )

        _with_default("sonnet")
        verdict = mod.classify_api_error(_QuotaError("quota exhausted"))
        assert verdict["reason"] == "billing"
        message = verdict["error_context"]["display_message"]
        assert "Claude & GPT group's weekly quota (serving sonnet) is used up" in message
        assert "The Gemini group is also out of quota (resets in 2h" in message
        assert "/model" not in message

        _with_default("")
        named = mod.classify_api_error(_QuotaError("RESOURCE_EXHAUSTED for Claude Opus 5.5"))
        assert named["reason"] == "billing"
        assert "Claude & GPT group's weekly quota is used up" in named["error_context"]["display_message"]
        unnamed = mod.classify_api_error(_QuotaError("RESOURCE_EXHAUSTED"))
        assert unnamed["reason"] == "rate_limit"
        # One spawn: classification reuses a quota fetched within the last 15s.
        assert agy["usage_calls"]() == 1

    def test_explicit_unmapped_model_is_not_blamed_on_the_default_models_group(
        self,
        isolated_hermes_env: dict[str, Path],
        make_agy: Callable[..., dict[str, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        agy = make_agy(_usage_payload(gemini_5h=0.0))  # the default model's group is out
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", agy["binary"])
        _, mod = _install_profile(isolated_hermes_env["hermes_home"])
        orig_load_settings = mod._config.load_settings
        monkeypatch.setattr(
            mod._config, "load_settings",
            lambda *a, **kw: mod._config.PluginSettings(**{**vars(orig_load_settings(*a, **kw)), "default_model": "neon"}),
        )
        assert mod._quota.find_group_for_model(mod._quota.fetch_quota_snapshot(), "orchestrator") is None

        verdict = hermes_classify_api_error(
            _QuotaError("429 Too Many Requests", code=429), provider="antigravity-acp", model="orchestrator",
        )
        assert verdict.reason is FailoverReason.rate_limit
        assert verdict.retryable is True
        assert verdict.should_fallback is True
        assert not verdict.error_context.get("usage_window")
        # Without an explicit model the configured default still decides.
        assert mod.classify_api_error(_QuotaError("429 Too Many Requests"))["reason"] == "billing"


# ── live, zero-inference ─────────────────────────────────────────────────────


@pytest.mark.live_agy
class TestLiveAgyUsage:
    def test_live_agy_usage_snapshot_and_account_usage(
        self, isolated_hermes_env: dict[str, Path], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")
        # Real `agy` reads the OS user's login; HERMES_HOME stays isolated.
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)

        snap = quota.fetch_quota_snapshot(settings=_settings(), force_refresh=True)
        assert snap is not None, "`agy usage --json` returned no parsable quota"
        assert snap.groups and all(group.buckets for group in snap.groups)
        assert all(0.0 <= b.remaining_fraction <= 1.0 for g in snap.groups for b in g.buckets)
        assert quota.find_group_for_model(snap, "gemini-4-neon") is not None
        assert quota.find_group_for_model(snap, "claude-opus-5-5") is not None

        profile, _ = _install_profile(isolated_hermes_env["hermes_home"])
        usage = profile.fetch_account_usage()
        assert isinstance(usage, AccountUsageSnapshot) and usage.available
        assert usage.usage_window is True
        assert usage.windows and all(" · " in w.label for w in usage.windows)
        assert render_account_usage_lines(usage)
