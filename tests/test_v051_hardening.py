"""Regression tests for v0.5.1 hardening:

1. Hard-blocking ``--agent`` / ``--agent=...`` across all CLI arg entry points.
2. Refusal vs quota accuracy (ordinary content/safety refusals, quota prefixes, step-17,
   and ``agy 1.5.32`` ``third-party quota reached``) plus silent connection-loss catching.
3. Soft fallback on rejected thinking levels (``-32602`` / invalid param).
4. Truncation notice detection without noisy false positives on ordinary prose.
5. Compact, read-only, count-only pool diagnostics summary (zero session IDs, prompts, or secrets).
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
from pathlib import Path
import shlex
import stat
import sys
from types import SimpleNamespace
from typing import Any
import uuid

import pytest

import acp_protocol
import agy_session_db
import client as acp_client_mod
import config as plugin_config
import process_supervisor
import quota as quota_mod
import session_pool as pool_mod

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
MODEL = "gemini-4-neon"


def _load_plugin_init() -> Any:
    mod_name = "hermes_antigravity_acp_v051_test_init"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, PLUGIN_ROOT / "__init__.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_stream_turn(
    fake: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    prompt: str,
    *,
    session_id: str = "v051-sess",
    pool: pool_mod.ACPSessionPool | None = None,
    extra_create_kwargs: dict[str, Any] | None = None,
) -> Any:
    agent = SimpleNamespace(
        session_id=session_id,
        platform="cli",
        _memory_store=None,
        _memory_manager=None,
    )
    monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent)
    own_pool = pool is None
    pool = pool or pool_mod.ACPSessionPool()
    try:
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
        final: Any = None
        for chunk in client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            _acp_session_id=session_id,
            **(extra_create_kwargs or {}),
        ):
            if getattr(chunk, "_response", None) is not None:
                final = chunk._response
        assert final is not None
        return final
    finally:
        if own_pool:
            pool.shutdown_all_sync()


# ── 1. Hard-block --agent ────────────────────────────────────────────────────


class TestDisallowedAgentFlag:
    @pytest.mark.parametrize(
        "raw_env",
        [
            "--agent custom",
            "--agent=custom",
            "-agent custom",
            "-agent=custom",
            "--verbose --agent=foo --debug",
            "--AGENT=bar",
        ],
    )
    def test_resolve_extra_args_blocks_agent_flag(
        self,
        monkeypatch: pytest.MonkeyPatch,
        raw_env: str,
    ) -> None:
        monkeypatch.setattr(plugin_config, "_is_windows", lambda: False)
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ARGS", raw_env)
        with pytest.raises(plugin_config.DisallowedAgyArgError) as exc_info:
            plugin_config.resolve_extra_args()
        msg = str(exc_info.value).lower()
        assert "--agent" in msg and "4x" in msg and "terms" in msg

    def test_build_agy_argv_and_client_init_block_agent_flag(self) -> None:
        settings = plugin_config.PluginSettings()
        for bad in (("--agent", "foo"), ("--agent=foo",), ("-agent", "foo"), ("-agent=foo",)):
            with pytest.raises(plugin_config.DisallowedAgyArgError):
                process_supervisor.build_agy_argv("/usr/bin/agy", settings, extra_args=bad)
            with pytest.raises(plugin_config.DisallowedAgyArgError):
                acp_client_mod.AntigravityACPClient(command="/usr/bin/agy", args=bad)
            with pytest.raises(plugin_config.DisallowedAgyArgError):
                acp_client_mod.AntigravityACPClient(command=["/usr/bin/agy", *bad])

        # Non-agent flags (including --remote-agent or --agent-foo? Wait: only --agent / -agent) still pass.
        argv = process_supervisor.build_agy_argv("/usr/bin/agy", settings, extra_args=("--verbose",))
        assert "--verbose" in argv

    def test_env_agent_flag_blocks_probe_turn_and_classifier(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-agent-block")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_ARGS", "--agent=myagent")
        probe = asyncio.run(acp_protocol.probe_agy_metadata(str(fake["binary"]), plugin_config.PluginSettings()))
        assert probe["available"] is False
        assert probe["logged_in"] is False
        assert "--agent" in str(probe["error"])

        with pytest.raises(plugin_config.DisallowedAgyArgError) as exc_info:
            _run_stream_turn(fake, monkeypatch, "hello", session_id="agent-block-turn")
        verdict = _load_plugin_init().classify_api_error(exc_info.value, model=MODEL)
        assert verdict is not None
        assert verdict["reason"] == "format_error"
        assert verdict["retryable"] is False
        assert verdict["should_fallback"] is False
        assert "--agent" in verdict["error_context"]["display_message"]


# ── 2. Refusal vs quota & silent connection-loss accuracy ────────────────────


class TestRefusalAndSilentDisconnect:
    def test_safety_refusal_returns_content_filter_not_quota_error(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-safety-refusal")
        resp = _run_stream_turn(fake, monkeypatch, "@@safety_refusal", session_id="safety-ref")
        assert resp.choices[0].finish_reason == "content_filter"
        assert "cannot assist" in resp.choices[0].message.content

    @pytest.mark.parametrize(
        "reply_prefix",
        [
            "Usage Limit Reached: please try again later.",
            "5-hour usage limit reached",
            "5-hour third-party usage limit reached. Resets in 2h15m.",
            "Weekly third-party usage limit reached",
            "Partial answer before limit...\n\n5-hour usage limit reached",
            "You have reached your current quota for Claude models. Resets in 15m.",
            "Third-party quota reached for this period.",
            "  **Usage Limit Reached**\nTry later.",
        ],
    )
    def test_quota_refusal_prefixes_classify_as_quota_exhausted(self, reply_prefix: str) -> None:
        failure = agy_session_db.classify_turn_failure("refusal", None, reply_prefix)
        assert failure is not None
        assert failure.kind == "quota_exhausted"
        assert failure.status_code == 429
        assert failure.retryable is False

    def test_five_hour_quota_refusal_end_to_end_never_settles_as_content_filter(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-refusal-5h")
        with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as exc_info:
            _run_stream_turn(fake, monkeypatch, "@@refusal_5h", session_id="ref-5h")
        assert exc_info.value.agy_outcome == "quota_exhausted"
        assert exc_info.value.reset_after_seconds == 8100.0
        verdict = _load_plugin_init().classify_api_error(exc_info.value, model=MODEL)
        assert verdict is not None
        assert verdict["reason"] == "billing"
        assert verdict["should_fallback"] is False

    def test_partial_text_refusal_cross_checks_quota_and_blocks_fallback(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        quota_mod.clear_quota_cache()
        fake = make_fake_agy(name="agy-refusal-partial")

        def _wrap_with_quota(remaining: float) -> dict[str, Any]:
            root = tmp_path / f"agy-q-{uuid.uuid4().hex[:6]}"
            root.mkdir()
            payload = {
                "status": "SUCCESS",
                "command": {
                    "name": "usage",
                    "data": {
                        "groups": [
                            {
                                "name": "Gemini Models",
                                "description": "Models within this group: Gemini 4 Neon, Gemini 4 Hydrogen",
                                "buckets": [
                                    {
                                        "id": "gemini-5h",
                                        "name": "Five Hour Limit Remaining",
                                        "window": "5h",
                                        "remaining_fraction": remaining,
                                        "reset_time": "2099-01-01T00:00:00Z",
                                    }
                                ],
                            }
                        ]
                    },
                },
            }
            pf = root / "usage.json"
            pf.write_text(json.dumps(payload), encoding="utf-8")
            script = (
                "#!/usr/bin/env bash\n"
                'if [ "$1" = "usage" ]; then\n'
                f"  cat {shlex.quote(str(pf))}\n"
                "  exit 0\n"
                "fi\n"
                f'exec {shlex.quote(str(fake["binary"]))} "$@"\n'
            )
            wrapper = root / "agy"
            wrapper.write_text(script, encoding="utf-8")
            wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
            return {"binary": str(wrapper)}

        # Exhausted quota + partial text + stopReason=refusal -> quota_exhausted (no fallback).
        exhausted_agy = _wrap_with_quota(0.0)
        with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as exc_info:
            _run_stream_turn(exhausted_agy, monkeypatch, "@@refusal_partial", session_id="ref-part-0")
        assert exc_info.value.agy_outcome == "quota_exhausted"
        assert exc_info.value.retryable is False
        verdict = _load_plugin_init().classify_api_error(exc_info.value, model=MODEL)
        assert verdict is not None
        assert verdict["reason"] == "billing" and verdict["should_fallback"] is False

        # Healthy quota + genuine safety refusal -> settles as content_filter.
        quota_mod.clear_quota_cache()
        healthy_agy = _wrap_with_quota(0.75)
        resp = _run_stream_turn(healthy_agy, monkeypatch, "@@safety_refusal", session_id="ref-safe-ok")
        assert resp.choices[0].finish_reason == "content_filter"

    def test_non_quota_refusal_and_step17_variants(self) -> None:
        # Plain content/safety refusal without step-17 -> None (handled as content_filter).
        assert agy_session_db.classify_turn_failure("refusal", None, "Sorry, I can't do that.") is None
        assert agy_session_db.classify_turn_failure("refusal", None, "") is None

        # Step-17 1.5.32 unstructured "third-party quota reached" behind end_turn -> hard quota exhaustion.
        tp_step = agy_session_db.LastStep(
            step_type=agy_session_db.ERROR_STEP_TYPE,
            payload_text="third-party quota reached; Resets in 2h15m",
            reached_model=False,
        )
        tp_fail = agy_session_db.classify_turn_failure("end_turn", tp_step)
        assert tp_fail is not None and tp_fail.kind == "quota_exhausted"
        assert tp_fail.retryable is False and tp_fail.reset_after_seconds == 8100.0

        # Step-17 429 + stopReason=refusal -> quota_exhausted (whereas end_turn stays rate_limited).
        rl_step = agy_session_db.LastStep(
            step_type=agy_session_db.ERROR_STEP_TYPE,
            payload_text="RESOURCE_EXHAUSTED (code 429): Individual quota reached.",
            reached_model=False,
        )
        assert agy_session_db.classify_turn_failure("refusal", rl_step).kind == "quota_exhausted"
        assert agy_session_db.classify_turn_failure("end_turn", rl_step).kind == "rate_limited"

        # Step-17 502 + stopReason=refusal -> server_error, NOT falsely quota_exhausted.
        srv_step = agy_session_db.LastStep(
            step_type=agy_session_db.ERROR_STEP_TYPE,
            payload_text="Error 502, Message: Bad Gateway, Status: 502 Bad Gateway",
            reached_model=False,
        )
        srv_fail = agy_session_db.classify_turn_failure("refusal", srv_step)
        assert srv_fail is not None and srv_fail.kind == "server_error"

    def test_third_party_quota_step_end_to_end(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        (isolated_hermes_env["home"] / ".gemini" / "antigravity-cli" / "conversations").mkdir(parents=True)
        fake = make_fake_agy(name="agy-3p-quota")
        with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as exc_info:
            _run_stream_turn(fake, monkeypatch, "@@error_step third_party_quota", session_id="tp-quota")
        assert exc_info.value.agy_outcome == "quota_exhausted"
        assert exc_info.value.retryable is False

    def test_silent_connection_loss_reply_raises_retryable_error_and_drops_session(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        fake = make_fake_agy(name="agy-conn-lost")
        pool = pool_mod.ACPSessionPool()
        try:
            with pytest.raises(acp_protocol.AntigravityTurnOutcomeError) as exc_info:
                _run_stream_turn(fake, monkeypatch, "@@connection_lost", session_id="conn-lost", pool=pool)
            assert exc_info.value.agy_outcome == "connection_lost"
            assert exc_info.value.status_code == 503
            assert exc_info.value.retryable is True
            assert exc_info.value.needs_fresh_session is True
            # Dead session is closed and removed from the pool.
            assert pool.list_session_keys() == []
            verdict = _load_plugin_init().classify_api_error(exc_info.value, model=MODEL)
            assert verdict is not None
            assert verdict["reason"] == "server_error"
            assert verdict["status_code"] == 503
            assert verdict["retryable"] is True
        finally:
            pool.shutdown_all_sync()

    def test_connection_loss_phrase_in_ordinary_prose_does_not_false_positive(self) -> None:
        # Mid-sentence mentions or explanations do not match the start-anchored check.
        prose_samples = (
            'When agy drops a stream, it writes "Agent connection was lost and could not be re-established:" in chat.',
            "Note: Agent connection was lost and could not be re-established: is a known agy message.",
            "Agent connection was lost and could not be re-established is an error string in agy.",
        )
        for sample in prose_samples:
            assert agy_session_db.classify_turn_failure("end_turn", None, sample) is None

        # Start-anchored error message (with colon detail or standalone sentence) DOES match.
        hit = agy_session_db.classify_turn_failure(
            "end_turn",
            None,
            "  Agent connection was lost and could not be re-established: EOF /Users/alice/secret.go",
        )
        assert hit is not None and hit.kind == "connection_lost"
        assert "/Users/" not in hit.message and "EOF" in hit.message

        bare = agy_session_db.classify_turn_failure(
            "end_turn",
            None,
            "Agent connection was lost and could not be re-established.",
        )
        assert bare is not None and bare.kind == "connection_lost"


# ── 3. Soft fallback on rejected thinking levels ─────────────────────────────


class TestSoftFallbackRejectedThinking:
    def test_rejected_thinking_level_logs_warning_and_succeeds(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        fake = make_fake_agy(name="agy-reject-thinking", extra_flags=["--reject-thinking"])
        with caplog.at_level(logging.WARNING, logger=acp_protocol.logger.name):
            resp = _run_stream_turn(
                fake,
                monkeypatch,
                "say ok",
                session_id="reject-think",
                extra_create_kwargs={"_acp_reasoning_config": {"effort": "high"}},
            )
        assert resp.choices[0].finish_reason == "stop"
        assert "thinking=medium" in resp.choices[0].message.content
        assert ": say ok" in resp.choices[0].message.content
        assert any(
            "rejected thinking level" in rec.getMessage() and "current/default reasoning effort" in rec.getMessage()
            for rec in caplog.records
        )

    def test_auth_and_transport_errors_during_thinking_set_are_never_swallowed(self) -> None:
        assert acp_protocol._is_rejected_thinking_error(
            acp_protocol.ACPError("Invalid params", code=-32602),
            is_alive=True,
        ) is True
        assert acp_protocol._is_rejected_thinking_error(
            acp_protocol.ACPError("Authentication required", code=-32000),
            is_alive=True,
        ) is False
        assert acp_protocol._is_rejected_thinking_error(
            acp_protocol.ACPError("Antigravity ACP connection closed", status_code=503),
            is_alive=True,
        ) is False
        assert acp_protocol._is_rejected_thinking_error(
            acp_protocol.ACPError("Invalid params", code=-32602),
            is_alive=False,
        ) is False


# ── 4. Truncation notice detection ───────────────────────────────────────────


class TestTruncationNoticeDetection:
    @pytest.mark.parametrize(
        ("text", "include_tags", "expected_substr"),
        [
            ("Your message was truncated to fit context (4096 bytes removed).\nAnswer here.", False, "4096 bytes"),
            ("[Your message was truncated, omitting 12,345 bytes]", False, "12,345 bytes"),
            ("Note: your message was truncated by 512 bytes.", False, "512 bytes"),
            ("```inline``` code\nYour message was truncated (256 bytes)", False, "256 bytes"),
            ("<truncated 4096 bytes>", True, "4096 bytes"),
            ("Long output line\n<truncated 8,192 bytes>\n", True, "8,192 bytes"),
            ("partial output... <truncated 2048 bytes>", True, "2048 bytes"),
            ("partial output<truncated 1024 bytes>", True, "1024 bytes"),
        ],
    )
    def test_detects_genuine_truncation_notices(
        self,
        text: str,
        include_tags: bool,
        expected_substr: str,
    ) -> None:
        notice = acp_protocol.detect_truncation_notice(text, include_tag_markers=include_tags)
        assert notice is not None and expected_substr in notice

    @pytest.mark.parametrize(
        ("prose", "include_tags"),
        [
            ("Normal reply with no truncation at all.", True),
            ('The bug report said "your message was truncated by 4096 bytes" when pasting logs.', True),
            ("When output is huge, agy prints <truncated 4096 bytes> to signal clipping.", True),
            ("When output is huge, agy prints `<truncated 4096 bytes>`", True),
            ("When output is long, agy appends <truncated 4096 bytes>", True),
            ("Example:\n```\n<truncated 4096 bytes>\nYour message was truncated (100 bytes)\n```\nDone.", True),
            # Nested 4-backtick fence wrapping 3-backtick inner fence stays fenced.
            ("````md\n```\nYour message was truncated (100 bytes)\n```\nYour message was truncated (200 bytes)\n````", False),
            # Tilde fence does not close on backticks.
            ("~~~~\n```\nYour message was truncated (300 bytes)\n~~~~", False),
            # Assistant reply quoting a tool's standalone <truncated N bytes> line does not false-positive.
            ("The tool output had:\n<truncated 4096 bytes>\nSo I read the tail.", False),
        ],
    )
    def test_avoids_false_positives_on_ordinary_prose(self, prose: str, include_tags: bool) -> None:
        assert acp_protocol.detect_truncation_notice(prose, include_tag_markers=include_tags) is None

    def test_truncation_notice_logs_warning_once_during_turn_and_ignores_quoted_tool_tag(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        fake = make_fake_agy(name="agy-trunc")
        with caplog.at_level(logging.WARNING, logger=acp_protocol.logger.name):
            resp = _run_stream_turn(fake, monkeypatch, "@@truncation_notice", session_id="trunc-1")
        assert "Here is the answer." in resp.choices[0].message.content
        warnings = [r for r in caplog.records if "message truncation" in r.getMessage()]
        assert len(warnings) == 1
        assert "4096 bytes" in warnings[0].getMessage()

        # user_message_chunk carrying <truncated N bytes> warns cleanly.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=acp_protocol.logger.name):
            _run_stream_turn(fake, monkeypatch, "@@user_chunk_truncated", session_id="trunc-user")
        user_warnings = [r for r in caplog.records if "message truncation" in r.getMessage()]
        assert len(user_warnings) == 1
        assert "2048 bytes" in user_warnings[0].getMessage()

        # Assistant reply quoting a tool's <truncated N bytes> marker produces zero warnings.
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger=acp_protocol.logger.name):
            _run_stream_turn(fake, monkeypatch, "@@quote_truncated_tag", session_id="trunc-quote")
        assert not [r for r in caplog.records if "message truncation" in r.getMessage()]


# ── 5. Compact read-only pool diagnostics summary ────────────────────────────


class TestPoolDiagnosticsSummary:
    def test_diagnostics_counts_turns_starts_restarts_failures_and_leaks_zero_pii(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-diag")
        secret_session = "super-secret-session-id-999"
        secret_prompt = "TOP_SECRET_PROMPT_TOKEN_XYZ"
        pool = pool_mod.ACPSessionPool()
        try:
            initial = pool.diagnostics_summary()
            assert initial == {
                "live_sessions": 0,
                "busy_sessions": 0,
                "active_processes": 0,
                "active_pids": [],
                "total_turns": 0,
                "process_starts": 0,
                "process_restarts": 0,
                "failures_by_category": {},
            }

            # Turn 1: starts 1 session/process.
            _run_stream_turn(fake, monkeypatch, secret_prompt, session_id=secret_session, pool=pool)
            after_one = pool.diagnostics_summary()
            assert after_one["live_sessions"] == 1
            assert after_one["busy_sessions"] == 0
            assert after_one["active_processes"] == 1
            assert len(after_one["active_pids"]) == 1
            live_pid = after_one["active_pids"][0]
            assert after_one["total_turns"] == 1
            assert after_one["process_starts"] == 1
            assert after_one["process_restarts"] == 0
            assert after_one["failures_by_category"] == {}

            # Formatted /usage summary is strictly count-only (never prints host PIDs).
            formatted_live = pool.format_diagnostics_summary()
            assert "1 live" in formatted_live and "1 proc" in formatted_live
            assert "pids" not in formatted_live.lower()
            assert str(live_pid) not in formatted_live

            # Mutating returned snapshot cannot corrupt pool internals.
            after_one["active_pids"].append(999999)
            after_one["failures_by_category"]["injected"] = 42
            assert 999999 not in pool.diagnostics_summary()["active_pids"]
            assert "injected" not in pool.diagnostics_summary()["failures_by_category"]

            # Turn 2: diverged history forces session replacement (restart) + connection_lost failure.
            with pytest.raises(acp_protocol.AntigravityTurnOutcomeError):
                _run_stream_turn(fake, monkeypatch, "@@connection_lost", session_id=secret_session, pool=pool)
            after_fail = pool.diagnostics_summary()
            assert after_fail["live_sessions"] == 0
            assert after_fail["active_processes"] == 0
            assert after_fail["active_pids"] == []
            assert after_fail["total_turns"] == 2
            assert after_fail["process_starts"] == 2
            assert after_fail["process_restarts"] == 1
            assert after_fail["failures_by_category"] == {"connection_lost": 1}

            formatted = pool.format_diagnostics_summary()
            assert formatted.startswith("Pool: ")
            assert "2 turns" in formatted
            assert "2 starts" in formatted
            assert "1 restart" in formatted
            assert "connection_lost=1" in formatted
            # Strict privacy: zero session IDs, prompts, or paths in either representation.
            blob = f"{after_fail!r} {formatted}"
            assert secret_session not in blob
            assert secret_prompt not in blob
            assert str(fake["binary"]) not in blob
        finally:
            pool.shutdown_all_sync()

    def test_module_diagnostics_helpers_and_usage_surface(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        mod = _load_plugin_init()
        # Side-effect-free when singleton pool is absent.
        monkeypatch.setattr(pool_mod, "_SESSION_POOL", None)
        snap = mod.diagnostics_summary()
        assert snap["live_sessions"] == 0 and snap["total_turns"] == 0
        assert pool_mod.peek_session_pool() is None
        assert mod.format_diagnostics_summary().startswith("Pool: ")

        fake = make_fake_agy(name="agy-status-diag")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))
        mod.clear_probe_cache()
        usage = mod.profile.fetch_account_usage()
        assert usage is not None
        pool_lines = [line for line in usage.details if line.startswith("Pool: ")]
        assert len(pool_lines) == 1
        assert "pids" not in pool_lines[0].lower()

        # Short-lived CLI `hermes auth status` must NOT print a misleading always-zero pool line.
        assert mod.antigravity_auth_handler("status", SimpleNamespace()) is True
        out = capsys.readouterr().out
        assert "pool:" not in out.lower()
