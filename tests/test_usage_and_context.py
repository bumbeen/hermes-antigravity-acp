"""Focused tests for Wave 1: per-turn usage, cache/thinking tokens, cost, context window, and /usage."""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from agent.account_usage import (
    AccountUsageSnapshot,
    fetch_account_usage,
    render_account_usage_lines,
)
from agent.context_compressor import ContextCompressor
from agent.transports.chat_completions import ChatCompletionsTransport
from agent.usage_pricing import estimate_usage_cost, normalize_usage
import client as acp_client_mod
import config as plugin_config
import providers
import session_pool as pool_mod

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _install_plugin_symlink(hermes_home: Path) -> Path:
    dest = hermes_home / "plugins" / "model-providers" / "antigravity-acp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(PLUGIN_ROOT)
    providers.refresh_bound_home()
    return dest


class TestUsageMappingAndIsolation:
    def test_live_agy_exclusive_usage_and_turn_meta_normalized_by_hermes(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-usage-isolation")
        fake_agent = SimpleNamespace(session_id="sess-usage-iso", task_id="task-usage-iso")
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

            # Turn 1: intermediate usage_update overridden by PromptResponse.usage + _meta.antigravity.turnUsage
            chunks1 = list(
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "@@usage_turn_meta"}],
                    stream=True,
                    _acp_session_id="sess-usage-iso",
                )
            )
            usage1 = chunks1[-1].usage
            assert usage1 is not None
            assert usage1.prompt_tokens == 12133
            assert usage1.completion_tokens == 26
            assert usage1.total_tokens == 12159
            assert usage1.context_window == 1_048_576
            assert usage1.prompt_tokens_details.cached_tokens == 9665
            assert usage1.prompt_tokens_details.get("cached_tokens") == 9665
            assert getattr(usage1.prompt_tokens_details, "cache_write_tokens", None) is None
            assert usage1.completion_tokens_details.reasoning_tokens == 18
            assert usage1.completion_tokens_details.get("reasoning_tokens") == 18

            # Verify directly through real Hermes agent.usage_pricing.normalize_usage()
            canonical1 = normalize_usage(usage1, provider="antigravity-acp")
            assert canonical1.prompt_tokens == 12133
            assert canonical1.cache_read_tokens == 9665
            assert canonical1.cache_write_tokens == 0
            assert canonical1.input_tokens == 2468
            assert canonical1.output_tokens == 26
            assert canonical1.reasoning_tokens == 18
            cache_hit_pct = round((canonical1.cache_read_tokens / canonical1.prompt_tokens) * 100)
            assert cache_hit_pct == 80

            # Turn 2 on the SAME persistent ACP session emits no token counts:
            # MUST NOT inherit Turn 1's inputTokens/outputTokens/cachedReadTokens/thoughtTokens/used.
            chunks2 = list(
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[
                        {"role": "user", "content": "@@usage_turn_meta"},
                        {"role": "assistant", "content": "USAGE_META[turn=1]"},
                        {"role": "user", "content": "@@usage_none"},
                    ],
                    stream=True,
                    _acp_session_id="sess-usage-iso",
                )
            )
            usage2 = chunks2[-1].usage
            assert usage2 is not None
            assert usage2.prompt_tokens == 0
            assert getattr(usage2, "prompt_tokens_details", None) is None
            assert getattr(usage2, "completion_tokens_details", None) is None
            assert usage2.context_window == 1_048_576

            canonical2 = normalize_usage(usage2, provider="antigravity-acp")
            assert canonical2.input_tokens == 0
            assert canonical2.cache_read_tokens == 0
            assert canonical2.reasoning_tokens == 0
        finally:
            pool.shutdown_all_sync()

    def test_build_usage_obj_variants_with_real_normalize_usage(self) -> None:
        # 1. Exclusive inputTokens + cachedReadTokens + cachedWriteTokens + thoughtTokens
        u_write = acp_client_mod._build_usage_obj(
            {
                "input_tokens": 500,
                "cached_read_tokens": 2000,
                "cached_write_tokens": 300,
                "output_tokens": 50,
                "reasoning_tokens": 22,
                "total_tokens": 2850,
            },
            emitted_text="hello",
            emitted_reasoning="",
        )
        c_write = normalize_usage(u_write, provider="antigravity-acp")
        assert c_write.prompt_tokens == 2800
        assert c_write.input_tokens == 500
        assert c_write.cache_read_tokens == 2000
        assert c_write.cache_write_tokens == 300
        assert c_write.output_tokens == 50
        assert c_write.reasoning_tokens == 22

        cache_stats = ChatCompletionsTransport().extract_cache_stats(SimpleNamespace(usage=u_write))
        assert cache_stats == {"cached_tokens": 2000, "creation_tokens": 300}

        # 2. 100% cache hit (raw_input == 0)
        u_full_hit = acp_client_mod._build_usage_obj(
            {
                "inputTokens": 0,
                "cachedReadTokens": 9665,
                "outputTokens": 26,
                "totalTokens": 9691,
            },
            emitted_text="ok",
            emitted_reasoning="",
        )
        c_full_hit = normalize_usage(u_full_hit, provider="antigravity-acp")
        assert c_full_hit.prompt_tokens == 9665
        assert c_full_hit.input_tokens == 0
        assert c_full_hit.cache_read_tokens == 9665
        assert round((c_full_hit.cache_read_tokens / c_full_hit.prompt_tokens) * 100) == 100

        # 3. used-only fallback when inputTokens is absent
        u_used = acp_client_mod._build_usage_obj(
            {
                "used": 5000,
                "outputTokens": 100,
                "cachedReadTokens": 3000,
            },
            emitted_text="ok",
            emitted_reasoning="",
        )
        c_used = normalize_usage(u_used, provider="antigravity-acp")
        assert c_used.prompt_tokens == 4900
        assert c_used.input_tokens == 1900
        assert c_used.cache_read_tokens == 3000
        assert c_used.output_tokens == 100

        # 4. Inclusive OpenAI / fake_agy shape (inputTokens + outputTokens == totalTokens)
        u_inclusive = acp_client_mod._build_usage_obj(
            {
                "inputTokens": 42,
                "outputTokens": 12,
                "totalTokens": 54,
                "cachedTokens": 5,
                "thoughtTokens": 7,
            },
            emitted_text="ok",
            emitted_reasoning="",
        )
        c_inclusive = normalize_usage(u_inclusive, provider="antigravity-acp")
        assert c_inclusive.prompt_tokens == 42
        assert c_inclusive.input_tokens == 37
        assert c_inclusive.cache_read_tokens == 5
        assert c_inclusive.output_tokens == 12
        assert c_inclusive.reasoning_tokens == 7

    def test_multistep_turn_usage_preserves_totals_and_reports_true_context_fill(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from agent.turn_usage import record_response_usage
        from run_agent import AIAgent

        # 1. Single-step agy 1.5.30 fixture remains exact (no initial_prompt_tokens override needed)
        u_single = acp_client_mod._build_usage_obj(
            {
                "used": 12159,
                "size": 1_048_576,
                "inputTokens": 2468,
                "cachedReadTokens": 9665,
                "outputTokens": 26,
                "totalTokens": 12159,
            },
            emitted_text="ok",
            emitted_reasoning="",
        )
        assert getattr(u_single, "initial_prompt_tokens", None) is None
        c_single = normalize_usage(u_single, provider="antigravity-acp")
        assert c_single.prompt_tokens == 12133
        assert c_single.cache_read_tokens == 9665
        assert c_single.cache_write_tokens == 0
        assert c_single.input_tokens == 2468
        assert round((c_single.cache_read_tokens / c_single.prompt_tokens) * 100) == 80

        # 2. 5-step multi-tool turn: summed turnUsage exceeds context fill (`used`).
        #    prompt_tokens/cached_tokens stay UNCLAMPED for normalize_usage() & session totals,
        #    while initial_prompt_tokens/initial_cached_tokens carry true context fill (142,500)
        #    for Hermes record_response_usage() / ContextCompressor!
        u_multi = acp_client_mod._build_usage_obj(
            {
                "used": 145_000,
                "size": 200_000,
                "inputTokens": 10_000,
                "cachedReadTokens": 700_000,
                "outputTokens": 2_500,
                "totalTokens": 712_500,
            },
            emitted_text="done",
            emitted_reasoning="",
        )
        assert u_multi.prompt_tokens == 710_000
        assert u_multi.completion_tokens == 2_500
        assert u_multi.total_tokens == 712_500
        assert u_multi.prompt_tokens_details.cached_tokens == 700_000
        assert u_multi.initial_prompt_tokens == 142_500
        assert u_multi.initial_cached_tokens == 142_500

        c_multi = normalize_usage(u_multi, provider="antigravity-acp")
        assert c_multi.prompt_tokens == 710_000
        assert c_multi.cache_read_tokens == 700_000
        assert c_multi.cache_write_tokens == 0
        assert c_multi.input_tokens == 10_000
        assert c_multi.output_tokens == 2_500

        # Verify directly through real Hermes record_response_usage() + ContextCompressor
        fake = make_fake_agy(name="agy-turn-usage")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))
        _install_plugin_symlink(isolated_hermes_env["hermes_home"])
        agent = AIAgent(
            provider="antigravity-acp",
            model="claude-opus-5-5",
            session_id="sess-multistep-usage",
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            skip_background_review=True,
        )
        record_response_usage(
            agent,
            SimpleNamespace(usage=u_multi),
            messages=[{"role": "user", "content": "run 5 tools"}],
            api_call_count=1,
            api_duration=0.5,
            compression_attempts=0,
            max_compression_attempts=3,
        )
        # ContextCompressor & prompt-size meter see true context fill (142,500), NOT 710,000!
        assert agent.context_compressor.last_prompt_tokens == 142_500
        assert agent._last_prompt_size_tokens == 142_500
        assert agent._last_turn_usage["prompt_tokens"] == 142_500
        assert agent._last_turn_usage["cache_read_tokens"] == 142_500
        # Session totals preserve full aggregate multi-step accounting (710,000 prompt / 700,000 cached)!
        assert agent.session_prompt_tokens == 710_000
        assert agent.session_cache_read_tokens == 700_000
        assert agent.session_completion_tokens == 2_500

        # 3. Multi-step turn with both cached_read and cached_write: both aggregate buckets stay
        #    intact while initial_prompt_tokens/initial_cached_tokens reflect context fill.
        u_mixed_cache = acp_client_mod._build_usage_obj(
            {
                "used": 100_000,
                "inputTokens": 5_000,
                "cachedReadTokens": 80_000,
                "cachedWriteTokens": 30_000,
                "outputTokens": 1_000,
                "totalTokens": 116_000,
            },
            emitted_text="done",
            emitted_reasoning="",
        )
        assert u_mixed_cache.prompt_tokens == 115_000
        assert u_mixed_cache.prompt_tokens_details.cached_tokens == 80_000
        assert u_mixed_cache.prompt_tokens_details.cache_write_tokens == 30_000
        assert u_mixed_cache.initial_prompt_tokens == 99_000
        assert u_mixed_cache.initial_cached_tokens == 80_000
        c_mixed = normalize_usage(u_mixed_cache, provider="antigravity-acp")
        assert c_mixed.prompt_tokens == 115_000
        assert c_mixed.cache_read_tokens == 80_000
        assert c_mixed.cache_write_tokens == 30_000
        assert c_mixed.input_tokens == 5_000

    def test_model_switch_clears_cached_context_window_across_all_paths(
        self,
        make_fake_agy: Any,
    ) -> None:
        import asyncio

        import acp_protocol

        # 1. Live session: Turn 1 on gemini-4-neon observes size=1,048,576; Turn 2 switches to
        #    claude-opus-5-5 with no usage_update -> MUST NOT inherit 1,048,576 onto claude-opus-5-5!
        fake = make_fake_agy(name="agy-ctx-clear-switch")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@usage_turn_meta"}],
                stream=False,
                _acp_session_id="sess-ctx-switch",
            )
            assert r1.usage.context_window == 1_048_576
            r2 = client.chat.completions.create(
                model="claude-opus-5-5",
                messages=[
                    {"role": "user", "content": "@@usage_turn_meta"},
                    {"role": "assistant", "content": r1.choices[0].message.content},
                    {"role": "user", "content": "@@usage_none"},
                ],
                stream=False,
                _acp_session_id="sess-ctx-switch",
            )
            assert getattr(r2.usage, "context_window", None) is None
        finally:
            pool.shutdown_all_sync()

        # 2. Legacy session/set_model path & server-pushed config_option_update model switch
        async def _check_paths() -> None:
            sess = acp_protocol.ACPSession("agy")
            sess.session_id = "s-legacy"
            sess.session_state = {
                "models": {
                    "currentModelId": "gemini-4-neon",
                    "availableModels": [
                        {"modelId": "gemini-4-neon"},
                        {"modelId": "claude-opus-5-5"},
                    ],
                }
            }
            sess.context_window_size = 1_048_576
            sess.usage = {"used": 500, "size": 1_048_576}

            async def _fake_req(method: str, params: Any, timeout: Any = 60.0) -> dict[str, Any]:
                del method, params, timeout
                return {}

            sess.request = _fake_req  # type: ignore[method-assign]
            await sess._select_config("model", "claude-opus-5-5")
            assert sess.context_window_size is None
            assert sess.usage == {"used": 500}

            # config_option_update changing model currentValue also clears cached size
            sess.config_options = [
                {"id": "model", "category": "model", "currentValue": "claude-opus-5-5", "options": []},
            ]
            sess.context_window_size = 200_000
            sess.usage = {"size": 200_000}
            sess._handle_session_update({
                "sessionId": "s-legacy",
                "update": {
                    "sessionUpdate": "config_option_update",
                    "configOptions": [
                        {"id": "model", "category": "model", "currentValue": "gemini-4-neon", "options": []},
                    ],
                },
            })
            assert sess.context_window_size is None
            assert sess.usage is None

        asyncio.run(_check_paths())


class TestCostContextWindowAndAccountUsage:
    def test_subscription_cost_and_implicit_max_output_tokens(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-cost")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))
        _install_plugin_symlink(isolated_hermes_env["hermes_home"])

        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None

        usage_obj = acp_client_mod._build_usage_obj(
            {
                "inputTokens": 2468,
                "cachedReadTokens": 9665,
                "outputTokens": 26,
                "thoughtTokens": 18,
                "totalTokens": 12159,
            },
            emitted_text="ok",
            emitted_reasoning="",
        )
        canonical = normalize_usage(usage_obj, provider="antigravity-acp")
        cost = estimate_usage_cost("gemini-4-neon", canonical, provider="antigravity-acp")
        assert cost.status == "included"
        assert cost.amount_usd == Decimal(0)
        assert cost.source == "none"
        assert cost.label == "included"
        assert cost.pricing_version == "included-route"
        assert any("subscription-included" in n for n in cost.notes)

        assert profile.implicit_max_output_tokens("gemini-4-neon") == 65_536
        assert profile.implicit_max_output_tokens(model="neon", base_url="process://antigravity-acp") == 65_536
        assert profile.implicit_max_output_tokens(model="claude-opus-5-5") == 32_768
        assert profile.implicit_max_output_tokens(model="opus") == 32_768
        assert profile.implicit_max_output_tokens(model="other-model") == 32_768

    def test_observed_context_window_and_compressor_sync_unpinned_vs_pinned(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-ctx-sync")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))
        _install_plugin_symlink(isolated_hermes_env["hermes_home"])

        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None

        # Defaults before any live observation
        assert profile.get_model_context_length("gemini-4-neon") == 1_048_576
        assert profile.get_model_context_length("neon") == 1_048_576
        assert profile.get_model_context_length("claude-opus-5-5") == 200_000
        assert profile.get_model_context_length("unknown-family") is None

        # 1. Unpinned ContextCompressor syncs to live ACP window (524,288)
        unpinned_comp = ContextCompressor(
            model="gemini-4-neon",
            provider="antigravity-acp",
            quiet_mode=True,
        )
        assert unpinned_comp.context_length == 1_048_576

        unpinned_agent = SimpleNamespace(
            session_id="sess-ctx-unpinned",
            task_id="task-ctx-unpinned",
            context_compressor=unpinned_comp,
            _config_context_length=None,
        )
        client = profile.create_client(command=str(fake["binary"]))
        client_mod = type(client).__module__
        import sys

        monkeypatch.setattr(sys.modules[client_mod], "_get_active_agent", lambda: unpinned_agent)

        resp = client.chat.completions.create(
            model="gemini-4-neon",
            messages=[{"role": "user", "content": "@@usage_custom_window"}],
            stream=False,
            _acp_session_id="sess-ctx-unpinned",
        )
        assert resp.usage.context_window == 524_288
        assert unpinned_comp.context_length == 524_288
        assert profile.get_model_context_length("gemini-4-neon") == 524_288
        assert profile.get_model_context_length("neon") == 524_288

        # 2. User-pinned ContextCompressor MUST NOT be overwritten by live ACP window
        pinned_comp = ContextCompressor(
            model="gemini-4-neon",
            provider="antigravity-acp",
            config_context_length=128_000,
            quiet_mode=True,
        )
        assert pinned_comp.context_length == 128_000

        pinned_agent = SimpleNamespace(
            session_id="sess-ctx-pinned",
            task_id="task-ctx-pinned",
            context_compressor=pinned_comp,
            _config_context_length=128_000,
        )
        monkeypatch.setattr(sys.modules[client_mod], "_get_active_agent", lambda: pinned_agent)

        resp_pinned = client.chat.completions.create(
            model="gemini-4-neon",
            messages=[{"role": "user", "content": "@@usage_custom_window"}],
            stream=False,
            _acp_session_id="sess-ctx-pinned",
        )
        assert resp_pinned.usage.context_window == 524_288
        assert pinned_comp.context_length == 128_000

        # 3. Aux turns must not overwrite the main agent's compressor window OR
        #    the requested model's observed context window when aux_model differs.
        aux_comp = ContextCompressor(
            model="claude-opus-5-5",
            provider="antigravity-acp",
            quiet_mode=True,
        )
        assert aux_comp.context_length == 200_000
        aux_agent = SimpleNamespace(
            session_id="sess-ctx-aux",
            task_id="task-ctx-aux",
            context_compressor=aux_comp,
            _config_context_length=None,
        )
        monkeypatch.setattr(sys.modules[client_mod], "_get_active_agent", lambda: aux_agent)
        config_mod = sys.modules[client_mod]._config
        orig_load_settings = config_mod.load_settings
        monkeypatch.setattr(
            config_mod,
            "load_settings",
            lambda *a, **kw: plugin_config.PluginSettings(
                **{
                    **vars(orig_load_settings(*a, **kw)),
                    "aux_model": "claude-opus-5-5",
                    "allow_aux_calls": True,
                }
            ),
        )
        client.chat.completions.create(
            model="gemini-4-hydrogen",
            messages=[{"role": "user", "content": "@@usage_custom_window"}],
            stream=False,
            _acp_is_aux=True,
        )
        assert aux_comp.context_length == 200_000
        # Observed window (524,288) is recorded ONLY under the aux_model that served
        # the turn, NEVER overwriting requested_model ("gemini-4-hydrogen", 1M).
        assert profile.get_model_context_length("claude-opus-5-5") == 524_288
        assert profile.get_model_context_length("gemini-4-hydrogen") == 1_048_576
        assert config_mod.get_observed_context_length("gemini-4-hydrogen") is None

        # Direct helper sanity check on flat config module
        plugin_config.record_observed_context_length("gemini-custom-test", 2_097_152)
        assert plugin_config.get_observed_context_length("gemini-custom-test") == 2_097_152

    def test_fetch_account_usage_logged_in_logged_out_and_missing_binary(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        fake_in = make_fake_agy(name="agy-usage-in")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake_in["binary"]))
        _install_plugin_symlink(hermes_home)

        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None
        profile.invalidate_catalog_cache()

        # 1. Logged in via real agent.account_usage.fetch_account_usage()
        errors: list[BaseException] = []
        snap_in = fetch_account_usage("antigravity-acp", on_error=errors.append)
        assert not errors
        assert isinstance(snap_in, AccountUsageSnapshot)
        assert snap_in.available is True
        assert snap_in.provider == "antigravity-acp"
        assert snap_in.source == "antigravity_cli"
        assert snap_in.title == "Antigravity Account"
        assert snap_in.plan == "Antigravity Pro"
        assert any(line.startswith("CLI: agy ") for line in snap_in.details)
        assert any(line.startswith("Models: ") and "available" in line for line in snap_in.details)
        assert "Billing: subscription-included" in snap_in.details

        rendered = render_account_usage_lines(snap_in)
        assert any("Antigravity Account" in line for line in rendered)
        assert any("Antigravity Pro" in line for line in rendered)
        assert any("Billing: subscription-included" in line for line in rendered)

        # 2. Logged out -> graceful snapshot with unavailable_reason, no crash
        fake_out = make_fake_agy(
            name="agy-usage-out",
            extra_flags=("--auth-fail-session-new",),
        )
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake_out["binary"]))
        profile.invalidate_catalog_cache()
        snap_out = fetch_account_usage("antigravity-acp", on_error=errors.append)
        assert not errors
        assert isinstance(snap_out, AccountUsageSnapshot)
        assert snap_out.available is False
        assert snap_out.unavailable_reason and "agy login" in snap_out.unavailable_reason
        rendered_out = render_account_usage_lines(snap_out)
        assert any("Unavailable:" in line for line in rendered_out)

        # 3. Missing binary -> graceful snapshot with unavailable_reason, no crash
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", "/nonexistent/agy-missing-usage")
        profile.invalidate_catalog_cache()
        snap_missing = fetch_account_usage("antigravity-acp", on_error=errors.append)
        assert not errors
        assert isinstance(snap_missing, AccountUsageSnapshot)
        assert snap_missing.available is False
        assert snap_missing.unavailable_reason and "not found" in snap_missing.unavailable_reason
