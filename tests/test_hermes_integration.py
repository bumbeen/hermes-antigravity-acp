"""Real stock Hermes v1.0.0 integration tests (provider discovery, AIAgent E2E, and live agy probe)."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from agent.turn_api_call import _should_stream
import providers
from run_agent import AIAgent

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _install_plugin_symlink(hermes_home: Path) -> Path:
    dest = hermes_home / "plugins" / "model-providers" / "antigravity-acp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(PLUGIN_ROOT)
    providers.refresh_bound_home()
    return dest


class _RecordingMemoryProvider(MemoryProvider):
    """Mock external MemoryProvider exercising system prompt, prefetch, sync_turn, and on_memory_write."""

    def __init__(self) -> None:
        self.prefetch_calls: list[tuple[str, str]] = []
        self.sync_calls: list[tuple[str, str, str]] = []
        self.memory_writes: list[tuple[str, str, str, dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "recording-ext-memory"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        del session_id, kwargs

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return []

    def system_prompt_block(self) -> str:
        return "EXT_MEMORY_SYSTEM_PROMPT_MARKER: external provider active."

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self.prefetch_calls.append((query, session_id))
        return f"EXT_PREFETCH_MARKER for query={query[:40]}"

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.sync_calls.append((user_content, assistant_content, session_id))

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.memory_writes.append((action, target, content, dict(metadata or {})))


class TestStockHermesPluginIntegration:
    def test_provider_discovery_profile_and_streaming_gate(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        fake = make_fake_agy(name="agy-discovery")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))

        _install_plugin_symlink(hermes_home)
        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None
        assert profile.name == "antigravity-acp"
        assert profile.auth_type == "external_process"
        assert profile.supports_streaming is True
        assert profile.strict_client is True
        assert any(p.name == "antigravity-acp" for p in providers.list_providers())

        # Verify zero-inference metadata probe & model discovery through the loaded profile
        status = profile.setup_status(force_refresh=True)
        assert status["available"] is True
        assert status["logged_in"] is True
        assert status["plan"] == "Antigravity Pro"
        assert status["login_command"] is None

        discovered = profile.discover_models(force_refresh=True)
        assert discovered is not None
        assert any(row["id"] == "gemini-4-neon" for row in discovered)
        fetched = profile.fetch_models()
        assert fetched is not None
        assert "gemini-4-neon" in fetched

        # Verify AIAgent constructs the plugin client, _should_stream(agent) is True,
        # and SUPPORTS_HERMES_TOOL_CALLS is False on the client class & instance.
        agent = AIAgent(
            provider="antigravity-acp",
            model="gemini-4-neon",
            session_id="sess-stream-gate",
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            skip_background_review=True,
        )
        assert _should_stream(agent) is True
        assert getattr(agent.client, "SUPPORTS_HERMES_TOOL_CALLS", None) is False
        assert getattr(type(agent.client), "SUPPORTS_HERMES_TOOL_CALLS", None) is False

        # Verify build_api_kwargs_extras and classify_api_error on the registered profile
        _, top_main = profile.build_api_kwargs_extras(
            session_id="s-1",
            cwd="/tmp",
            reasoning_config={"effort": "high"},
        )
        assert top_main["_acp_is_aux"] is False
        assert top_main["_acp_session_id"] == "s-1"
        assert top_main["_acp_reasoning_config"] == {"effort": "high"}

        _, top_aux = profile.build_api_kwargs_extras(task="title")
        assert top_aux["_acp_is_aux"] is True

        assert profile.classify_api_error is not None
        assert profile.classify_api_error(RuntimeError("Authentication required"))["reason"] == "auth_permanent"
        assert profile.classify_api_error(RuntimeError("429 Too Many Requests"))["reason"] == "rate_limit"
        assert profile.classify_api_error(RuntimeError("Turn timed out after 30s"))["reason"] == "timeout"
        assert profile.classify_api_error(RuntimeError("model 'foo' is unavailable"))["reason"] == "model_not_found"

        import client as acp_client_mod
        assert acp_client_mod.AntigravityACPClient.SUPPORTS_HERMES_TOOL_CALLS is False

        aux_verdict = profile.classify_api_error(acp_client_mod.AntigravityAuxDisabled("aux disabled"))
        assert aux_verdict is not None
        assert aux_verdict["reason"] == "provider_policy_blocked"
        assert aux_verdict["should_fallback"] is True
        assert aux_verdict["retryable"] is False

        from agent.auxiliary_error_policy import Failure, classify_attempt, fallback_label, ladder_accepts
        aux_err = acp_client_mod.AntigravityAuxDisabled("aux disabled")
        aux_classified = classify_attempt(aux_err, "antigravity-acp", model="gemini-4-hydrogen")
        aux_failure = Failure(error=aux_err, verdict=aux_classified)
        assert fallback_label(aux_failure) == "provider policy blocked"
        assert ladder_accepts(aux_failure) is True

        cancel_verdict = profile.classify_api_error(acp_client_mod.AntigravityTurnCancelled("cancelled"))
        assert cancel_verdict is not None
        assert cancel_verdict["retryable"] is False
        assert cancel_verdict["should_fallback"] is False
        assert cancel_verdict["reason"] != "timeout"

        from agent.error_classifier import classify_api_error as hermes_classify
        classified = hermes_classify(
            acp_client_mod.AntigravityTurnCancelled("cancelled"),
            provider="antigravity-acp",
            model="gemini-4-neon",
        )
        assert classified.retryable is False
        assert classified.should_fallback is False

    def test_settings_binary_works_end_to_end_without_env_override(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        fake = make_fake_agy(name="agy-from-settings")
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            f"        binary: {json.dumps(str(fake['binary']))}\n",
            encoding="utf-8",
        )
        _install_plugin_symlink(hermes_home)
        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None
        assert profile.process_command == str(fake["binary"])

        status = profile.setup_status(force_refresh=True)
        assert status["available"] is True
        assert status["logged_in"] is True

        agent = AIAgent(
            provider="antigravity-acp",
            model="gemini-4-neon",
            session_id="sess-settings-bin",
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            skip_background_review=True,
        )
        res = agent.run_conversation("hello from settings.binary")
        assert "hello from settings.binary" in (res.get("final_response") or "")

    def test_real_aiagent_multi_turn_memory_bridge_and_desktop_callbacks(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        fake = make_fake_agy(name="agy-e2e")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))

        # Seed SOUL.md, MEMORY.md, USER.md in the isolated HERMES_HOME
        (hermes_home / "SOUL.md").write_text(
            "SOUL_MARKER_ALPHA: You are a calm, precise test assistant.\n",
            encoding="utf-8",
        )
        mem_dir = hermes_home / "memories"
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "MEMORY.md").write_text("MEMORY_MARKER_BETA: Repo uses pytest.\n", encoding="utf-8")
        (mem_dir / "USER.md").write_text("USER_MARKER_GAMMA: Likes brief answers.\n", encoding="utf-8")

        _install_plugin_symlink(hermes_home)

        ext_mem = _RecordingMemoryProvider()
        mem_manager = MemoryManager()
        mem_manager.add_provider(ext_mem)

        stream_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        tool_starts: list[tuple[str, str, Any]] = []
        tool_completes: list[tuple[str, str, Any, Any]] = []

        agent = AIAgent(
            provider="antigravity-acp",
            model="gemini-4-neon",
            session_id="sess-aiagent-e2e",
            quiet_mode=True,
            load_soul_identity=True,
            skip_memory=False,
            skip_context_files=False,
            skip_background_review=True,
            memory_manager=mem_manager,
            reasoning_callback=lambda text: reasoning_chunks.append(text),
            tool_start_callback=lambda cid, name, args: tool_starts.append((cid, name, args)),
            tool_complete_callback=lambda cid, name, args, res: tool_completes.append((cid, name, args, res)),
        )

        # Turn 1: invoke real mcp_stdio_shim -> LoopbackMCPBridge -> agent._memory_store + MemoryProvider.on_memory_write
        turn1_prompt = (
            '@@call_bridge memory {"action": "add", "target": "memory", '
            '"content": "BRIDGE_WRITTEN_FACT_123"}'
        )
        res1 = agent.run_conversation(
            turn1_prompt,
            stream_callback=lambda delta: stream_chunks.append(delta),
        )
        mem_manager.flush_pending()

        final1 = res1.get("final_response") or ""
        assert "BRIDGE_RESULT:" in final1
        bridge_json = json.loads(final1.split("BRIDGE_RESULT:", 1)[1])
        assert bridge_json["init_ok"] is True
        assert "memory" in bridge_json["listed_tools"]
        assert bridge_json["call_result"]["isError"] is False

        # Verify built-in memory store (live entries + on-disk MEMORY.md) AND external MemoryProvider.on_memory_write both received the write!
        assert any("BRIDGE_WRITTEN_FACT_123" in entry for entry in agent._memory_store.memory_entries)
        assert "BRIDGE_WRITTEN_FACT_123" in (mem_dir / "MEMORY.md").read_text(encoding="utf-8")
        assert any(
            action == "add" and target == "memory" and "BRIDGE_WRITTEN_FACT_123" in content
            for action, target, content, _ in ext_mem.memory_writes
        )

        # Verify Desktop/TUI hooks all fired cleanly
        assert "".join(stream_chunks)
        assert any("Calling bridged tool memory" in chunk for chunk in reasoning_chunks)
        assert any(name == "memory" for _, name, _ in tool_starts)
        assert any(name == "memory" for _, name, _, _ in tool_completes)

        # Verify SOUL.md + MEMORY.md + USER.md + external MemoryProvider.system_prompt_block in session/new append
        log_after_t1 = fake["read_log"]()
        session_news = [m for m in log_after_t1 if m.get("method") == "session/new"]
        assert len(session_news) == 1
        appended_sys = (
            session_news[0]["params"]
            .get("_meta", {})
            .get("antigravity", {})
            .get("systemPrompt", {})
            .get("append", "")
        )
        assert "SOUL_MARKER_ALPHA" in appended_sys
        assert "MEMORY_MARKER_BETA" in appended_sys
        assert "USER_MARKER_GAMMA" in appended_sys
        assert "EXT_MEMORY_SYSTEM_PROMPT_MARKER" in appended_sys

        # Verify prefetch flowed into the user prompt (<memory-context>) and sync_turn fired ONCE
        prompts_t1 = [m for m in log_after_t1 if m.get("method") == "session/prompt"]
        assert len(prompts_t1) == 1
        prompt1_text = " ".join(b.get("text", "") for b in prompts_t1[0]["params"]["prompt"])
        assert "<memory-context>" in prompt1_text
        assert "EXT_PREFETCH_MARKER" in prompt1_text
        assert len(ext_mem.sync_calls) == 1

        # Turn 2: reuse SAME ACP session, send ONLY Turn 2's prompt, sync_turn fires ONCE more
        res2 = agent.run_conversation(
            "Turn two follow-up QUESTION_OMEGA",
            conversation_history=res1.get("messages"),
            stream_callback=lambda delta: stream_chunks.append(delta),
        )
        mem_manager.flush_pending()

        final2 = res2.get("final_response") or ""
        assert "turn=2" in final2
        assert "QUESTION_OMEGA" in final2

        log_after_t2 = fake["read_log"]()
        session_news_t2 = [m for m in log_after_t2 if m.get("method") == "session/new"]
        prompts_t2 = [m for m in log_after_t2 if m.get("method") == "session/prompt"]
        assert len(session_news_t2) == 1  # Same persistent ACP session reused!
        assert len(prompts_t2) == 2
        prompt2_text = " ".join(b.get("text", "") for b in prompts_t2[1]["params"]["prompt"])
        assert "QUESTION_OMEGA" in prompt2_text
        assert "BRIDGE_WRITTEN_FACT_123" not in prompt2_text
        assert "<prior_conversation_context>" not in prompt2_text
        assert len(ext_mem.sync_calls) == 2  # Exactly once per turn, zero double-sync

    def test_real_aiagent_two_turn_cross_restart_resumes_persisted_session(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify predicted next_transcript_fp from Turn 1 matches real AIAgent Turn 2 prior_messages (including prefetch)."""
        hermes_home = isolated_hermes_env["hermes_home"]
        fake = make_fake_agy(name="agy-aiagent-resume")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))

        _install_plugin_symlink(hermes_home)

        ext_mem = _RecordingMemoryProvider()
        mem_manager = MemoryManager()
        mem_manager.add_provider(ext_mem)

        agent1 = AIAgent(
            provider="antigravity-acp",
            model="gemini-4-neon",
            session_id="sess-aiagent-restart",
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            skip_background_review=True,
            memory_manager=mem_manager,
        )
        res1 = agent1.run_conversation("Remember secret token COMPASS-88")
        mem_manager.flush_pending()
        assert "COMPASS-88" in (res1.get("final_response") or "")
        assert "sid=fake-sess-1" in (res1.get("final_response") or "")

        # Tear down all live pooled sessions (simulates Hermes restart / idle eviction).
        import sys
        for mod_name, mod in list(sys.modules.items()):
            if mod is not None and (mod_name == "session_pool" or mod_name.endswith(".session_pool")):
                if hasattr(mod, "shutdown_all_sync"):
                    mod.shutdown_all_sync()

        # Turn 2 on a brand-new AIAgent with Turn 1's conversation_history MUST resume fake-sess-1 via session/resume!
        agent2 = AIAgent(
            provider="antigravity-acp",
            model="gemini-4-neon",
            session_id="sess-aiagent-restart",
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            skip_background_review=True,
            memory_manager=mem_manager,
        )
        res2 = agent2.run_conversation(
            "What token did I give you?",
            conversation_history=res1.get("messages"),
        )
        mem_manager.flush_pending()
        final2 = res2.get("final_response") or ""
        assert "sid=fake-sess-1" in final2
        assert "<prior_conversation_context>" not in final2
        assert "COMPASS-88" not in final2  # Only Turn 2 delta was sent!

        log2 = fake["read_log"]()
        methods2 = [m.get("method") for m in log2 if "method" in m]
        assert "session/resume" in methods2
        assert "session/new" not in methods2

    def test_provider_profile_auth_handler_accounts_model_hooks_and_dynamic_vision(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        import subprocess
        from types import SimpleNamespace

        from agent.image_routing import _lookup_supports_vision
        from hermes_cli.auth import get_external_process_provider_status
        from hermes_cli.auth_plugin_providers import (
            dispatch_plugin_auth,
            plugin_missing_auth_handler_error,
        )
        from hermes_cli.web_routers.oauth import _resolve_provider_status

        home = isolated_hermes_env["home"]
        hermes_home = isolated_hermes_env["hermes_home"]
        fake = make_fake_agy(name="agy-hooks")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))

        _install_plugin_symlink(hermes_home)
        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None
        assert profile.auth_handler is not None
        assert profile.account_status is not None
        assert plugin_missing_auth_handler_error("antigravity-acp", "add") is None

        # 1. static_models, resolve_aux_model, default_reasoning_config, normalize_model_id
        assert "gemini-4-neon" in profile.static_models
        assert "gemini-4-hydrogen" in profile.static_models
        assert profile.resolve_aux_model(vision=False) == "gemini-4-hydrogen"
        assert profile.resolve_aux_model(vision=True) == "gemini-4-hydrogen"
        assert profile.default_reasoning_config() is None
        assert profile.normalize_model_id("neon") == "gemini-4-neon"
        assert profile.normalize_model_id("OPUS") == "claude-opus-5-5"
        assert profile.normalize_model_id("neon-high") == "gemini-4-neon-high"
        assert profile.normalize_model_id("Gemini-4-Carbon") == "gemini-4-carbon"
        assert profile.normalize_model_id("unrecognized-model") is None

        # Write custom default_model, aux_model, and default_thinking into config.yaml
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            "        default_model: gemini-next-custom-preview\n"
            "        aux_model: neon\n"
            "        default_thinking: high\n",
            encoding="utf-8",
        )
        assert profile.resolve_aux_model() == "gemini-4-neon"
        assert profile.default_reasoning_config("gemini-next-custom-preview") == {"effort": "high"}

        # Dynamic model_capabilities reports supports_vision=True for configured default_model
        # BEFORE discover_models() ever runs, so Hermes's _lookup_supports_vision() returns True!
        assert profile.model_capabilities.get("gemini-next-custom-preview", {}).get("supports_vision") is True
        assert _lookup_supports_vision("antigravity-acp", "gemini-next-custom-preview", {}) is True

        # 2. external_auth_evidence() & account_status() — strictly subprocess-free!
        profile.invalidate_catalog_cache()
        assert profile.external_auth_evidence() == (False, None)
        acct_out = _resolve_provider_status("antigravity-acp", profile.account_status)
        assert acct_out["logged_in"] is False
        assert acct_out["source"] == "antigravity_cli"

        # Gemini CLI files and empty/log-only antigravity-cli dirs MUST NOT false-positive!
        gemini_root = home / ".gemini"
        gemini_root.mkdir(parents=True, exist_ok=True)
        (gemini_root / "oauth_creds.json").write_text("{}", encoding="utf-8")
        (gemini_root / "google_accounts.json").write_text("{}", encoding="utf-8")
        (gemini_root / "settings.json").write_text("{}", encoding="utf-8")
        agy_cli_dir = gemini_root / "antigravity-cli"
        (agy_cli_dir / "log").mkdir(parents=True)
        (agy_cli_dir / "settings.json").write_text("{}", encoding="utf-8")
        assert profile.external_auth_evidence() == (False, None)
        assert _resolve_provider_status("antigravity-acp", profile.account_status)["logged_in"] is False

        # Positive Antigravity-specific marker produces evidence without spawning agy
        (agy_cli_dir / "installation_id").write_text("test-install-id\n", encoding="utf-8")
        verified, source = profile.external_auth_evidence()
        assert verified is True
        assert source and "gemini_dir" in source
        ext_status = get_external_process_provider_status("antigravity-acp")
        assert ext_status["auth_verified"] is True
        acct_in = _resolve_provider_status("antigravity-acp", profile.account_status)
        assert acct_in["logged_in"] is True
        assert "gemini_dir" in acct_in["source_label"]

        # Cached probe takes priority over local dir evidence
        setup = profile.setup_status(force_refresh=True)
        assert setup["logged_in"] is True
        verified_cached, source_cached = profile.external_auth_evidence()
        assert verified_cached is True
        assert source_cached == "antigravity (Antigravity Pro)"

        # 3. auth_handler via stock dispatch_plugin_auth (status / add / login / logout / refresh)
        assert dispatch_plugin_auth("status", SimpleNamespace(provider="antigravity-acp"), "antigravity-acp") is True
        status_out = capsys.readouterr().out
        assert "antigravity-acp: logged in" in status_out
        assert "Antigravity Pro" in status_out

        # Non-interactive add / logout print instructions and return True without raising SystemExit
        monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
        assert dispatch_plugin_auth("add", SimpleNamespace(provider="antigravity-acp"), "antigravity-acp") is True
        assert "login" in capsys.readouterr().out
        assert dispatch_plugin_auth("logout", SimpleNamespace(provider="antigravity-acp"), "antigravity-acp") is True
        assert "logout" in capsys.readouterr().out

        # Interactive add / logout invoke `agy login [--no-browser]` and `agy logout`
        invoked: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kw: Any) -> Any:
            invoked.append(list(cmd))
            return SimpleNamespace(returncode=0)

        monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
        monkeypatch.setattr("sys.stdout.isatty", lambda: True, raising=False)
        monkeypatch.setattr(subprocess, "run", _fake_run)
        assert dispatch_plugin_auth(
            "add",
            SimpleNamespace(provider="antigravity-acp", no_browser=True),
            "antigravity-acp",
        ) is True
        assert dispatch_plugin_auth(
            "logout",
            SimpleNamespace(provider="antigravity-acp"),
            "antigravity-acp",
        ) is True
        assert invoked == [
            [str(fake["binary"]), "login", "--no-browser"],
            [str(fake["binary"]), "logout"],
        ]

        # Immediately after logout, BOTH external_auth_evidence() and account_status() MUST report
        # logged out even though antigravity-cli/installation_id is still on disk!
        assert profile.external_auth_evidence() == (False, None)
        assert _resolve_provider_status("antigravity-acp", profile.account_status)["logged_in"] is False

        # setup_status() still probes live after a negative cache entry (so `hermes model` observes
        # a fresh sign-in right after `agy login` without needing force_refresh=True!)
        rechecked = profile.setup_status()
        assert rechecked["logged_in"] is True
        assert profile.external_auth_evidence() == (True, "antigravity (Antigravity Pro)")

        # A live probe returning logged_in=False caches the short-lived negative entry so
        # external_auth_evidence() and account_status() immediately agree with `hermes auth status`!
        fake_logged_out = make_fake_agy(
            name="agy-logged-out",
            extra_flags=("--auth-fail-session-new",),
        )
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake_logged_out["binary"]))
        out_probe = profile.setup_status(force_refresh=True)
        assert out_probe["available"] is True
        assert out_probe["logged_in"] is False
        assert out_probe["login_command"] is None
        assert "hermes auth add antigravity-acp" in out_probe["login_hint"]
        assert "hermes auth add antigravity-acp" in out_probe["detail"]
        assert "hermes auth login antigravity-acp" not in out_probe["login_hint"]
        assert "hermes auth add antigravity-acp" in profile.missing_credentials_hint()
        assert profile.external_auth_evidence() == (False, None)
        assert _resolve_provider_status("antigravity-acp", profile.account_status)["logged_in"] is False

        # Backwards-compat: "login" verb remains accepted by auth_handler alongside "add"
        monkeypatch.setattr("sys.stdin.isatty", lambda: False, raising=False)
        assert dispatch_plugin_auth("login", SimpleNamespace(provider="antigravity-acp"), "antigravity-acp") is True
        assert "login" in capsys.readouterr().out

        # `refresh` clears the negative cache entry
        assert dispatch_plugin_auth("refresh", SimpleNamespace(provider="antigravity-acp"), "antigravity-acp") is True
        assert profile.external_auth_evidence()[0] is True

        # Unknown binary fails cleanly in external_auth_evidence and account_status
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", "/nonexistent/agy-missing")
        assert profile.external_auth_evidence() == (False, None)
        acct_missing = profile.account_status()
        assert acct_missing["logged_in"] is False
        assert "not found" in acct_missing["source_label"]


@pytest.mark.live_agy
class TestLiveAgyZeroInferenceProbe:
    def test_live_agy_setup_status_and_model_discovery(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")

        # Let real `agy` read the OS user's normal Antigravity login while HERMES_HOME remains isolated.
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)
        _install_plugin_symlink(isolated_hermes_env["hermes_home"])

        profile = providers.get_provider_profile("antigravity-acp")
        assert profile is not None

        status = profile.setup_status(timeout=20.0, force_refresh=True)
        assert status["available"] is True
        assert status["logged_in"] is True, f"agy not logged in: {status}"

        models = profile.discover_models(timeout=20.0, force_refresh=False)
        assert isinstance(models, list) and len(models) > 0
        fetched = profile.fetch_models(timeout=20.0, force_refresh=False)
        assert isinstance(fetched, list) and len(fetched) == len(models)
        assert all(isinstance(mid, str) and mid for mid in fetched)

    def test_live_agy_multimodal_capabilities_and_additional_directories(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import asyncio

        import acp_protocol
        import config as plugin_config

        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")

        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)
        tmp_path = isolated_hermes_env["tmp_path"]
        cwd = tmp_path / "live-cwd"
        extra_dir = tmp_path / "live-extra-attachments"
        cwd.mkdir()
        extra_dir.mkdir()

        settings = plugin_config.PluginSettings()
        binary = plugin_config.resolve_agy_binary(settings)
        assert binary is not None

        async def _check() -> None:
            s1 = acp_protocol.ACPSession(binary, settings, cwd=cwd)
            try:
                await s1.open(cwd=cwd, timeout=20.0)
                assert s1.supports_images is True
                assert s1.supports_audio is True
                assert s1.supports_embedded_context is True
                assert s1.supports_additional_directories is True
                await s1.start_session(
                    cwd=cwd,
                    mcp_servers=[],
                    additional_directories=[str(extra_dir)],
                    timeout=20.0,
                )
                sid = s1.session_id
                assert sid
            finally:
                await s1.close()

            s2 = acp_protocol.ACPSession(binary, settings, cwd=cwd)
            try:
                await s2.open(cwd=cwd, timeout=20.0)
                await s2.start_session(
                    cwd=cwd,
                    mcp_servers=[],
                    resume_session_id=sid,
                    additional_directories=[str(extra_dir)],
                    timeout=20.0,
                )
                assert s2.session_id == sid
            finally:
                await s2.close()

        asyncio.run(_check())
