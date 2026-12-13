"""Tests for ACPSession, ACPSessionPool, and AntigravityACPClient end-to-end with fake_agy.py."""
from __future__ import annotations

import asyncio
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import acp_protocol
import client as acp_client_mod
import session_pool as pool_mod


class TestStreamingToolsUsageAndKeepalive:
    def test_streaming_reasoning_content_post_tool_break_callbacks_and_usage(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-stream")
        events: list[tuple[Any, ...]] = []
        fake_agent = SimpleNamespace(
            session_id="sess-stream-1",
            task_id="task-stream-1",
            tool_start_callback=lambda cid, name, args: events.append(("start", cid, name, args)),
            tool_complete_callback=lambda cid, name, args, preview: events.append(("complete", cid, name, args, preview)),
            tool_progress_callback=lambda kind, name, *_a, **kw: events.append(("progress", kind, name, kw.get("result"))),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "Be helpful."},
                    {"role": "user", "content": "@@tool"},
                ],
                stream=True,
                _acp_session_id="sess-stream-1",
            )
            chunks = list(stream)

            reasoning = "".join(c.choices[0].delta.reasoning_content or "" for c in chunks)
            content = "".join(c.choices[0].delta.content or "" for c in chunks)
            final = chunks[-1]

            assert reasoning == "Checking file via tool."
            # Post-tool \n\n break inserted automatically between "Before tool." and "After tool."
            assert content == "Before tool.\n\nAfter tool."
            assert final.choices[0].finish_reason == "stop"
            assert final.usage.prompt_tokens == 30
            assert final.usage.completion_tokens == 15
            assert final.usage.total_tokens == 45

            assert (
                "start",
                "tc-1",
                "read_file",
                {"AbsolutePath": "/tmp/example.py", "path": "/tmp/example.py"},
            ) in events
            assert (
                "complete",
                "tc-1",
                "read_file",
                {"AbsolutePath": "/tmp/example.py", "path": "/tmp/example.py"},
                "ok-tool-output",
            ) in events
            assert any(e[0] == "progress" and e[1] == "tool.started" and e[2] == "read_file" for e in events)
            assert any(e[0] == "progress" and e[1] == "tool.completed" and e[2] == "read_file" for e in events)
        finally:
            pool.shutdown_all_sync()

    def test_keepalive_chunks_and_cancel_during_slow_turn(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-slow")
        orig_prompt = acp_protocol.ACPSession.prompt

        # Use a short keepalive interval in test so keepalive chunks arrive quickly on a 0.35s slow turn.
        async def _fast_keepalive_prompt(self: Any, content_blocks: Any, **kw: Any) -> Any:
            kw["keepalive_interval"] = 0.08
            return await orig_prompt(self, content_blocks, **kw)

        monkeypatch.setattr(acp_protocol.ACPSession, "prompt", _fast_keepalive_prompt)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@slow 0.30"}],
                stream=True,
                _acp_session_id="sess-keepalive",
            )
            chunks = list(stream)
            keepalives = [
                c for c in chunks
                if c.choices[0].delta.content is None
                and c.choices[0].delta.reasoning_content is None
                and c.choices[0].finish_reason is None
            ]
            assert len(keepalives) >= 1
            text = "".join(c.choices[0].delta.content or "" for c in chunks)
            assert "SLOW_DONE:0.30" in text

            # Now test cancel() mid-turn during @@slow 0.8
            cancel_stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@slow 0.80"}],
                stream=True,
                _acp_session_id="sess-cancel",
            )
            timer = threading.Timer(0.15, client.cancel)
            timer.start()
            t0 = time.monotonic()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    list(cancel_stream)
            finally:
                timer.cancel()
            assert (time.monotonic() - t0) < 0.7
            # Confirm session/cancel was transmitted on the wire
            deadline = time.monotonic() + 1.0
            while time.monotonic() < deadline:
                if any(entry.get("method") == "session/cancel" for entry in fake["read_log"]()):
                    break
                time.sleep(0.02)
            assert any(entry.get("method") == "session/cancel" for entry in fake["read_log"]())
        finally:
            pool.shutdown_all_sync()


class TestPersistenceDeltaModelSwitchingAndRewind:
    def test_persistent_multi_turn_delta_and_live_model_reasoning_switching(
        self,
        make_fake_agy: Any,
    ) -> None:
        fake = make_fake_agy(name="agy-persist")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

            # Turn 1
            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "System instructions."},
                    {"role": "user", "content": "First user message ALPHA"},
                ],
                stream=False,
                _acp_session_id="sess-multi",
                _acp_reasoning_config={"effort": "low"},
            )
            t1 = r1.choices[0].message.content
            assert "turn=1" in t1
            assert "model=gemini-4-neon" in t1
            assert "thinking=low" in t1
            assert "First user message ALPHA" in t1

            # Turn 2: switch model & reasoning effort live on the SAME ACP session!
            r2 = client.chat.completions.create(
                model="claude-opus-5-5",
                messages=[
                    {"role": "system", "content": "System instructions."},
                    {"role": "user", "content": "First user message ALPHA"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Second user message BETA"},
                ],
                stream=False,
                _acp_session_id="sess-multi",
                _acp_reasoning_config={"effort": "high"},
            )
            t2 = r2.choices[0].message.content
            assert "turn=2" in t2
            assert "model=claude-opus-5-5" in t2
            assert "thinking=high" in t2
            assert "Second user message BETA" in t2
            # Turn 2 prompt MUST contain ONLY Turn 2 (no Turn 1 text or history seed!)
            assert "First user message ALPHA" not in t2
            assert "<prior_conversation_context>" not in t2

            log = fake["read_log"]()
            session_news = [m for m in log if m.get("method") == "session/new"]
            prompts = [m for m in log if m.get("method") == "session/prompt"]
            config_sets = [m for m in log if m.get("method") == "session/set_config_option"]

            assert len(session_news) == 1
            assert len(prompts) == 2
            prompt2_text = " ".join(b.get("text", "") for b in prompts[1]["params"]["prompt"])
            assert "Second user message BETA" in prompt2_text
            assert "First user message ALPHA" not in prompt2_text
            assert any(
                c["params"]["configId"] == "model" and c["params"]["value"] == "claude-opus-5-5"
                for c in config_sets
            )
            assert any(
                c["params"]["configId"] == "thought_level" and c["params"]["value"] == "high"
                for c in config_sets
            )

            # Turn 3 with rewound/compacted history (assistant reply altered) -> fresh session + condensed history seed
            r3 = client.chat.completions.create(
                model="claude-opus-5-5",
                messages=[
                    {"role": "system", "content": "System instructions."},
                    {"role": "user", "content": "Compacted summary"},
                    {"role": "assistant", "content": "Compacted assistant acknowledgment"},
                    {"role": "user", "content": "Third message GAMMA"},
                ],
                stream=False,
                _acp_session_id="sess-multi",
            )
            t3 = r3.choices[0].message.content
            assert "turn=1" in t3  # Fresh ACP session started
            assert "<prior_conversation_context>" in t3
            assert "Compacted summary" in t3
            assert "Third message GAMMA" in t3
        finally:
            pool.shutdown_all_sync()

    def test_base64_image_url_forwarded_as_acp_image_block(
        self,
        make_fake_agy: Any,
    ) -> None:
        fake = make_fake_agy(name="agy-vision")
        pool = pool_mod.ACPSessionPool()
        b64_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Describe this pixel"},
                            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
                        ],
                    }
                ],
                stream=False,
                _acp_session_id="sess-vision",
            )
            assert "images=1,mime=image/png" in resp.choices[0].message.content
            prompts = [m for m in fake["read_log"]() if m.get("method") == "session/prompt"]
            blocks = prompts[-1]["params"]["prompt"]
            assert any(
                b.get("type") == "image" and b.get("mimeType") == "image/png" and b.get("data") == b64_png
                for b in blocks
            )
        finally:
            pool.shutdown_all_sync()


class TestAuxCallsPoolLimitsProfileIsolationAndReaper:
    def test_aux_call_ephemeral_no_mcp_and_refusal_when_disabled(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        fake = make_fake_agy(name="agy-aux")
        hermes_home = isolated_hermes_env["hermes_home"]
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            # Default allow_aux_calls is False (opt-in) -> raises AntigravityAuxDisabled
            with pytest.raises(acp_client_mod.AntigravityAuxDisabled):
                client.chat.completions.create(
                    model="gemini-4-hydrogen",
                    messages=[{"role": "user", "content": "Default aux blocked"}],
                    stream=False,
                    _acp_is_aux=True,
                )

            # Opt in via config.yaml -> runs ephemeral no-MCP turn
            (hermes_home / "config.yaml").write_text(
                "plugins:\n"
                "  entries:\n"
                "    antigravity-acp:\n"
                "      settings:\n"
                "        allow_aux_calls: true\n",
                encoding="utf-8",
            )
            resp = client.chat.completions.create(
                model="gemini-4-hydrogen",
                messages=[{"role": "user", "content": "Generate a 3-word title"}],
                stream=False,
                _acp_is_aux=True,
            )
            assert "Generate a 3-word title" in resp.choices[0].message.content
            # Aux turns must NOT linger in the persistent session pool and must attach ZERO MCP servers
            assert pool.list_session_keys() == []
            session_news = [m for m in fake["read_log"]() if m.get("method") == "session/new"]
            assert len(session_news) == 1
            assert session_news[0]["params"]["mcpServers"] == []

            # Explicitly disabling aux calls in config.yaml refuses again
            (hermes_home / "config.yaml").write_text(
                "plugins:\n"
                "  entries:\n"
                "    antigravity-acp:\n"
                "      settings:\n"
                "        allow_aux_calls: false\n",
                encoding="utf-8",
            )
            with pytest.raises(acp_client_mod.AntigravityAuxDisabled):
                client.chat.completions.create(
                    model="gemini-4-hydrogen",
                    messages=[{"role": "user", "content": "Summarize"}],
                    stream=False,
                    _acp_is_aux=True,
                )
        finally:
            pool.shutdown_all_sync()

    def test_auth_error_propagates_with_code_32000(self, make_fake_agy: Any) -> None:
        fake = make_fake_agy(name="agy-auth-err")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            with pytest.raises(acp_protocol.ACPError) as exc_info:
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "@@auth_error"}],
                    stream=False,
                    _acp_session_id="sess-auth",
                )
            assert exc_info.value.code == -32000
            assert exc_info.value.is_auth_required is True
        finally:
            pool.shutdown_all_sync()

    def test_max_concurrent_sessions_lru_eviction_and_busy_error(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        fake = make_fake_agy(name="agy-cap")
        hermes_home = isolated_hermes_env["hermes_home"]
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            "        max_concurrent_sessions: 2\n",
            encoding="utf-8",
        )
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            home_key = pool_mod.resolve_home_key(hermes_home)

            # Open 2 idle sessions: s1 (oldest), s2 (newer)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "hi s1"}],
                stream=False,
                _acp_session_id="s1",
            )
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "hi s2"}],
                stream=False,
                _acp_session_id="s2",
            )
            assert set(pool.list_session_keys()) == {(home_key, "s1"), (home_key, "s2")}

            # Opening s3 evicts LRU idle session s1
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "hi s3"}],
                stream=False,
                _acp_session_id="s3",
            )
            assert set(pool.list_session_keys()) == {(home_key, "s2"), (home_key, "s3")}

            # Now occupy both slots with in-flight slow turns and verify a 3rd raises ACPError("session pool is full")
            errors: list[Exception] = []
            started_streams: list[Any] = []

            def _run_slow(sid: str) -> None:
                try:
                    s = client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "@@slow 0.50"}],
                        stream=True,
                        _acp_session_id=sid,
                    )
                    started_streams.append(s)
                    list(s)
                except Exception as exc:
                    errors.append(exc)

            t_a = threading.Thread(target=_run_slow, args=("busy-a",))
            t_b = threading.Thread(target=_run_slow, args=("busy-b",))
            t_a.start()
            t_b.start()

            # Wait until both busy sessions are marked in_use in the pool
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                with pool._lock:
                    in_use_count = sum(1 for s in pool._sessions.values() if s.in_use)
                if in_use_count == 2:
                    break
                time.sleep(0.02)
            assert in_use_count == 2

            with pytest.raises(acp_protocol.ACPError, match="session pool is full"):
                client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "hi busy-c"}],
                    stream=False,
                    _acp_session_id="busy-c",
                )

            t_a.join(timeout=5.0)
            t_b.join(timeout=5.0)
            assert errors == []
        finally:
            pool.shutdown_all_sync()

    def test_per_profile_isolation_and_idle_ttl_reaping(
        self,
        make_fake_agy: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-profile-reap")
        profile_a = tmp_path / "profile_a"
        profile_b = tmp_path / "profile_b"
        profile_a.mkdir()
        profile_b.mkdir()

        pool = pool_mod.ACPSessionPool(reaper_interval=0.2)
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

            # Same session_id across two different HERMES_HOME profiles MUST create two distinct pooled sessions
            monkeypatch.setenv("HERMES_HOME", str(profile_a))
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "from profile A"}],
                stream=False,
                _acp_session_id="shared-sid",
            )
            monkeypatch.setenv("HERMES_HOME", str(profile_b))
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "from profile B"}],
                stream=False,
                _acp_session_id="shared-sid",
            )

            key_a = (pool_mod.resolve_home_key(profile_a), "shared-sid")
            key_b = (pool_mod.resolve_home_key(profile_b), "shared-sid")
            assert key_a != key_b
            assert set(pool.list_session_keys()) == {key_a, key_b}

            # Age profile A's session past its TTL and trigger reaping
            with pool._lock:
                sess_a = pool._sessions[key_a]
                sess_a.last_used_monotonic = time.monotonic() - (sess_a.settings.session_idle_ttl_seconds + 60)

            pool.run_sync(pool._reap_idle_sessions(), timeout=5.0)
            assert pool.list_session_keys() == [key_b]
        finally:
            pool.shutdown_all_sync()

    def test_end_to_end_fake_agy_permission_and_elicitation_directives(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-perm-elicit")
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        fake_agent = SimpleNamespace(
            session_id="sess-perm-e2e",
            approval_callback=lambda *_a, **_kw: "deny",
            clarify_callback=lambda _qs: {
                "outcome": "submitted",
                "answers": {"q0": "prod", "q1": "Yes"},
            },
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

            # Native tool escalates to approval_callback -> denied -> reject_once
            r_native = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@perm_native"}],
                stream=False,
                _acp_session_id="sess-perm-e2e",
            )
            assert "PERM_NATIVE:selected:reject_once" in r_native.choices[0].message.content

            # Trusted bridge legacy & modern MCP calls auto-approve without invoking approval_callback
            r_legacy = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@perm_mcp_legacy"}],
                stream=False,
                _acp_session_id="sess-perm-legacy",
            )
            assert "PERM_MCP_LEGACY:selected:allow_once" in r_legacy.choices[0].message.content

            r_modern = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@perm_call_mcp_tool"}],
                stream=False,
                _acp_session_id="sess-perm-modern",
            )
            assert "PERM_CALL_MCP:selected:allow_once" in r_modern.choices[0].message.content

            # Elicitation non-secret -> accepted via clarify_callback; secret -> auto-declined
            r_elicit = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@elicit"}],
                stream=False,
                _acp_session_id="sess-elicit-ok",
            )
            assert '"action": "accept"' in r_elicit.choices[0].message.content
            assert '"environment": "prod"' in r_elicit.choices[0].message.content

            r_secret = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@elicit_secret"}],
                stream=False,
                _acp_session_id="sess-elicit-secret",
            )
            assert '"action": "decline"' in r_secret.choices[0].message.content
        finally:
            pool.shutdown_all_sync()

    def test_acp_session_resume_and_dump_log_directive(
        self,
        make_fake_agy: Any,
        tmp_path: Path,
    ) -> None:
        fake = make_fake_agy(name="agy-resume")

        async def _run() -> None:
            sess = acp_protocol.ACPSession(str(fake["binary"]), cwd=tmp_path)
            await sess.open(cwd=tmp_path)
            try:
                res = await sess.start_session(
                    cwd=tmp_path,
                    resume_session_id="prev-acp-session-42",
                )
                assert sess.session_id == "prev-acp-session-42"
                assert res["sessionId"] == "prev-acp-session-42"
                turn_res = await sess.prompt([{"type": "text", "text": "@@dump_log"}])
                assert f"DUMPED_LOG:{fake['log_path']}" in turn_res.text
            finally:
                await sess.close()

        asyncio.run(_run())
        methods = [m.get("method") for m in fake["read_log"]() if "method" in m]
        assert "session/resume" in methods

    def test_async_client_create_streaming_and_non_streaming(self, make_fake_agy: Any) -> None:
        fake = make_fake_agy(name="agy-async")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

            async def _exercise() -> tuple[str, str]:
                stream = await client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "Async stream hello"}],
                    stream=True,
                    _acp_session_id="sess-async-1",
                )
                parts: list[str] = []
                async with stream:
                    async for chunk in stream:
                        if chunk.choices[0].delta.content:
                            parts.append(chunk.choices[0].delta.content)

                non_stream = await client.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[{"role": "user", "content": "Async non-stream hello"}],
                    stream=False,
                    _acp_session_id="sess-async-2",
                )
                return "".join(parts), non_stream.choices[0].message.content

            streamed_text, non_stream_text = asyncio.run(_exercise())
            assert "Async stream hello" in streamed_text
            assert "Async non-stream hello" in non_stream_text
        finally:
            pool.shutdown_all_sync()


class TestAuditHardeningRegressions:
    def test_zero_spurious_session_cancel_on_normal_streamed_and_non_streamed_turns(
        self,
        make_fake_agy: Any,
    ) -> None:
        fake = make_fake_agy(name="agy-no-spurious-cancel")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

            # 1. Normal streamed turn with explicit close()
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "normal stream"}],
                stream=True,
                _acp_session_id="sess-clean-stream",
            )
            with stream:
                chunks = list(stream)
            assert any(c.choices[0].finish_reason == "stop" for c in chunks)

            # 2. Normal non-streamed turn
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "normal non-stream"}],
                stream=False,
                _acp_session_id="sess-clean-nonstream",
            )
            assert "normal non-stream" in resp.choices[0].message.content

            time.sleep(0.1)
            cancels = [m for m in fake["read_log"]() if m.get("method") == "session/cancel"]
            assert cancels == []
        finally:
            pool.shutdown_all_sync()

    def test_cancel_during_pending_permission_unwinds_and_rejects_late_requests(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-cancel-perm")
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)

        entered_gate = threading.Event()
        release_gate = threading.Event()

        def _blocking_approval(*_args: Any, **_kw: Any) -> str:
            entered_gate.set()
            release_gate.wait(timeout=5.0)
            return "once"

        fake_agent = SimpleNamespace(
            session_id="sess-cancel-perm",
            approval_callback=_blocking_approval,
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@perm_native"}],
                stream=True,
                _acp_session_id="sess-cancel-perm",
            )

            def _cancel_once_blocked() -> None:
                assert entered_gate.wait(timeout=3.0)
                client.cancel()

            canceller = threading.Thread(target=_cancel_once_blocked, daemon=True)
            canceller.start()

            t0 = time.monotonic()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    list(stream)
            finally:
                elapsed = time.monotonic() - t0
                release_gate.set()
                canceller.join(timeout=2.0)

            # Unwound promptly without waiting 5s for the blocked executor thread!
            assert elapsed < 2.0

            # Also verify an ACPSession with _turn_cancelled=True immediately cancels incoming permissions
            # without ever invoking auto_permission.
            auto_called = False

            def _auto(_call: Any, _opts: Any) -> str:
                nonlocal auto_called
                auto_called = True
                return "allow_once"

            async def _check_cancelled_guard() -> dict[str, Any]:
                sess = acp_protocol.ACPSession(str(fake["binary"]), auto_permission=_auto)
                sess._turn_cancelled = True
                return await sess._handle_permission_request(
                    99,
                    {
                        "toolCall": {"name": "call_mcp_tool", "rawInput": {"ServerName": "s", "ToolName": "t"}},
                        "options": [{"optionId": "allow_once", "kind": "allow_once"}],
                    },
                )

            out = asyncio.run(_check_cancelled_guard())
            assert out == {"outcome": {"outcome": "cancelled"}}
            assert auto_called is False
        finally:
            pool.shutdown_all_sync()

    def test_aborted_turn_then_unrelated_history_starts_fresh_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        fake = make_fake_agy(name="agy-needs-reset")
        pool = pool_mod.ACPSessionPool()
        key = (pool_mod.resolve_home_key(isolated_hermes_env["hermes_home"]), "sess-abort-reset")
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@slow 0.80"}],
                stream=True,
                _acp_session_id="sess-abort-reset",
            )

            captured_first: list[Any] = []

            # Wait until session/prompt has actually reached fake_agy before cancelling.
            def _cancel_after_prompt() -> None:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if any(m.get("method") == "session/prompt" for m in fake["read_log"]()):
                        break
                    time.sleep(0.02)
                with pool._lock:
                    if key in pool._sessions:
                        captured_first.append(pool._sessions[key])
                client.cancel()

            canceller = threading.Thread(target=_cancel_after_prompt, daemon=True)
            canceller.start()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    list(stream)
            finally:
                canceller.join(timeout=3.0)

            assert len(captured_first) == 1
            first_pooled = captured_first[0]

            # A clean cancel keeps the session alive, but this history drops the
            # interrupted message (like /undo), so it must not be reused.
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "fresh after abort"}],
                stream=False,
                _acp_session_id="sess-abort-reset",
            )
            assert "turn=1" in resp.choices[0].message.content
            assert "fresh after abort" in resp.choices[0].message.content

            with pool._lock:
                second_pooled = pool._sessions[key]
            assert second_pooled is not first_pooled
            assert second_pooled.acp is not first_pooled.acp
            assert first_pooled.acp.is_alive is False
            assert second_pooled.acp.is_alive is True
            assert second_pooled.needs_reset is False
        finally:
            pool.shutdown_all_sync()

    def test_concurrent_creation_hard_cap_and_build_catalog_offloaded_off_loop(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-race-offload")
        hermes_home = isolated_hermes_env["hermes_home"]
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            "        max_concurrent_sessions: 1\n",
            encoding="utf-8",
        )

        import hermes_bridge_tools
        orig_build = hermes_bridge_tools.build_catalog
        catalog_threads: list[str] = []

        def _spy_build_catalog(*args: Any, **kwargs: Any) -> dict[str, dict[str, Any]]:
            catalog_threads.append(threading.current_thread().name)
            return orig_build(*args, **kwargs)

        monkeypatch.setattr(hermes_bridge_tools, "build_catalog", _spy_build_catalog)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            outcomes: list[Any] = []
            barrier = threading.Barrier(2, timeout=5.0)

            def _worker(sid: str) -> None:
                barrier.wait()
                try:
                    res = client.chat.completions.create(
                        model="gemini-4-neon",
                        messages=[{"role": "user", "content": "@@slow 0.25"}],
                        stream=False,
                        _acp_session_id=sid,
                    )
                    outcomes.append(("ok", res.choices[0].message.content))
                except Exception as exc:
                    outcomes.append(("err", exc))

            t1 = threading.Thread(target=_worker, args=("cap-1",))
            t2 = threading.Thread(target=_worker, args=("cap-2",))
            t1.start()
            t2.start()
            t1.join(timeout=8.0)
            t2.join(timeout=8.0)

            assert len(outcomes) == 2
            ok_count = sum(1 for k, _ in outcomes if k == "ok")
            err_list = [v for k, v in outcomes if k == "err"]
            assert ok_count == 1
            assert len(err_list) == 1
            assert isinstance(err_list[0], acp_protocol.ACPError)
            assert "session pool is full" in str(err_list[0])
            assert len(pool.list_session_keys()) <= 1
            # build_catalog MUST have run off the shared asyncio loop thread
            assert catalog_threads
            assert all(name != "hermes-antigravity-acp-loop" for name in catalog_threads)
        finally:
            pool.shutdown_all_sync()

    def test_cancel_mid_set_model_blocks_prompt_and_releases_turn_lock(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-cancel-set-model-slow")
        orig_set_model = acp_protocol.ACPSession.set_model
        entered_set_model = threading.Event()
        release_set_model = threading.Event()

        async def _delayed_set_model(self_sess: Any, model: Any, thinking: Any = None) -> None:
            # Delay only the post-attach turn-level set_model (which passes clamped thinking).
            if thinking is not None and not entered_set_model.is_set():
                entered_set_model.set()
                await asyncio.to_thread(release_set_model.wait, 2.0)
            await orig_set_model(self_sess, model, thinking)

        monkeypatch.setattr(acp_protocol.ACPSession, "set_model", _delayed_set_model)

        pool = pool_mod.ACPSessionPool()
        key = (pool_mod.resolve_home_key(isolated_hermes_env["hermes_home"]), "sess-cancel-sm")
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@slow 2.0"}],
                stream=True,
                _acp_session_id="sess-cancel-sm",
                _acp_reasoning_config={"effort": "low"},
            )

            def _fire_cancel_mid_set_model() -> None:
                assert entered_set_model.wait(timeout=3.0)
                client.cancel()
                release_set_model.set()

            canceller = threading.Thread(target=_fire_cancel_mid_set_model, daemon=True)
            canceller.start()
            t0 = time.monotonic()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    list(stream)
            finally:
                elapsed = time.monotonic() - t0
                release_set_model.set()
                canceller.join(timeout=3.0)

            assert elapsed < 1.5
            # Wait briefly for producer cleanup to release turn_lock
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with pool._lock:
                    pooled = pool._sessions.get(key)
                if pooled is not None and not pooled.in_use and not pooled.turn_lock.locked():
                    break
                time.sleep(0.02)

            with pool._lock:
                pooled = pool._sessions.get(key)
            assert pooled is not None
            assert pooled.in_use is False
            assert pooled.turn_lock.locked() is False

            # Zero session/prompt RPCs may have been sent to fake_agy!
            prompts = [m for m in fake["read_log"]() if m.get("method") == "session/prompt"]
            assert prompts == [], f"cancelled turn must not dispatch session/prompt; saw {prompts}"
        finally:
            pool.shutdown_all_sync()

    def test_cancel_mid_set_model_prevents_post_cancel_mcp_auto_approval(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-cancel-set-model-perm")
        hermes_home = isolated_hermes_env["hermes_home"]
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            "        auto_approve_mcp: true\n"
            "        auto_approve_servers: [github]\n",
            encoding="utf-8",
        )

        orig_set_model = acp_protocol.ACPSession.set_model
        entered_set_model = threading.Event()
        release_set_model = threading.Event()

        async def _delayed_set_model(self_sess: Any, model: Any, thinking: Any = None) -> None:
            if thinking is not None and not entered_set_model.is_set():
                entered_set_model.set()
                await asyncio.to_thread(release_set_model.wait, 2.0)
            await orig_set_model(self_sess, model, thinking)

        monkeypatch.setattr(acp_protocol.ACPSession, "set_model", _delayed_set_model)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@perm_mcp_legacy"}],
                stream=True,
                _acp_session_id="sess-cancel-sm-perm",
                _acp_reasoning_config={"effort": "low"},
            )

            def _fire_cancel_mid_set_model() -> None:
                assert entered_set_model.wait(timeout=3.0)
                client.cancel()
                release_set_model.set()

            canceller = threading.Thread(target=_fire_cancel_mid_set_model, daemon=True)
            canceller.start()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    list(stream)
            finally:
                release_set_model.set()
                canceller.join(timeout=3.0)

            time.sleep(0.15)
            log = fake["read_log"]()
            prompts = [m for m in log if m.get("method") == "session/prompt"]
            perm_reqs = [m for m in log if m.get("method") == "session/request_permission"]
            assert prompts == [], f"cancelled turn must not send session/prompt; saw {prompts}"
            assert perm_reqs == [], f"cancelled turn must not trigger MCP approvals; saw {perm_reqs}"
        finally:
            pool.shutdown_all_sync()

    def test_default_mode_change_switches_live_without_restarting_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        import config as plugin_config

        # Changing default_mode or persist_sessions MUST NOT invalidate
        # _settings_session_fingerprint (modes switch live via set_mode()).
        fp_default = pool_mod._settings_session_fingerprint(
            plugin_config.PluginSettings(default_mode="default"),
            "/usr/bin/agy",
            Path("/tmp"),
            [],
        )
        fp_accept = pool_mod._settings_session_fingerprint(
            plugin_config.PluginSettings(default_mode="accept-edits"),
            "/usr/bin/agy",
            Path("/tmp"),
            [],
        )
        fp_auto = pool_mod._settings_session_fingerprint(
            plugin_config.PluginSettings(
                default_mode="auto",
                persist_sessions=False,
            ),
            "/usr/bin/agy",
            Path("/tmp"),
            [],
        )
        assert fp_default == fp_accept == fp_auto

        # Changing bridge_all_hermes_mcp MUST invalidate _settings_session_fingerprint,
        # while transient runtime MCP status changes MUST NOT.
        fp_bridge_off = pool_mod._settings_session_fingerprint(
            plugin_config.PluginSettings(bridge_all_hermes_mcp=False),
            "/usr/bin/agy",
            Path("/tmp"),
            [],
        )
        assert fp_bridge_off != fp_default

        fake = make_fake_agy(name="agy-mode-live")
        hermes_home = isolated_hermes_env["hermes_home"]
        key = (pool_mod.resolve_home_key(hermes_home), "sess-mode-switch")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "turn one"}],
                stream=False,
                _acp_session_id="sess-mode-switch",
            )
            with pool._lock:
                first_pooled = pool._sessions[key]
            assert first_pooled.acp.selected_mode == "default"
            assert first_pooled.acp.current_mode == "default"

            # Unchanged mode on Turn 2 emits zero mode set_config_option RPCs.
            r2 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "turn one"},
                    {"role": "assistant", "content": r1.choices[0].message.content},
                    {"role": "user", "content": "turn two same mode"},
                ],
                stream=False,
                _acp_session_id="sess-mode-switch",
            )
            assert "turn=2" in r2.choices[0].message.content
            assert "mode=default" in r2.choices[0].message.content
            mode_sets_before = [
                m for m in fake["read_log"]()
                if m.get("method") == "session/set_config_option"
                and m.get("params", {}).get("configId") == "mode"
            ]
            assert mode_sets_before == []

            # Change default_mode in config.yaml -> live mode switch on the SAME ACP session!
            (hermes_home / "config.yaml").write_text(
                "plugins:\n"
                "  entries:\n"
                "    antigravity-acp:\n"
                "      settings:\n"
                "        default_mode: accept-edits\n",
                encoding="utf-8",
            )
            r3 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "turn one"},
                    {"role": "assistant", "content": r1.choices[0].message.content},
                    {"role": "user", "content": "turn two same mode"},
                    {"role": "assistant", "content": r2.choices[0].message.content},
                    {"role": "user", "content": "turn three new mode"},
                ],
                stream=False,
                _acp_session_id="sess-mode-switch",
            )
            assert "turn=3" in r3.choices[0].message.content
            assert "mode=accept-edits" in r3.choices[0].message.content
            assert "<prior_conversation_context>" not in r3.choices[0].message.content

            with pool._lock:
                still_pooled = pool._sessions[key]
            assert still_pooled is first_pooled
            assert still_pooled.acp is first_pooled.acp
            assert still_pooled.acp.current_mode == "accept-edits"

            log = fake["read_log"]()
            session_news = [m for m in log if m.get("method") == "session/new"]
            mode_sets = [
                m for m in log
                if m.get("method") == "session/set_config_option"
                and m.get("params", {}).get("configId") == "mode"
            ]
            assert len(session_news) == 1
            assert len(mode_sets) == 1
            assert mode_sets[0]["params"]["value"] == "accept-edits"
        finally:
            pool.shutdown_all_sync()

    def test_async_loop_thread_ensure_started_serializes_concurrent_cold_callers(self) -> None:
        loop_thread = pool_mod._AsyncLoopThread(name="test-race-loop")
        orig_run_loop = loop_thread._run_loop
        started_loops = 0
        count_lock = threading.Lock()

        def _slow_run_loop() -> None:
            nonlocal started_loops
            with count_lock:
                started_loops += 1
            time.sleep(0.05)
            orig_run_loop()

        loop_thread._run_loop = _slow_run_loop  # type: ignore[method-assign]
        barrier = threading.Barrier(8, timeout=5.0)
        results: list[asyncio.AbstractEventLoop] = []
        res_lock = threading.Lock()

        def _caller() -> None:
            barrier.wait()
            lp = loop_thread.ensure_started()
            with res_lock:
                results.append(lp)

        threads = [threading.Thread(target=_caller) for _ in range(8)]
        try:
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=5.0)
            assert len(results) == 8
            assert len({id(lp) for lp in results}) == 1
            assert started_loops == 1
        finally:
            loop_thread.stop()

    def test_prompt_enforces_cancel_grace_deadline_when_server_ignores_cancel(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(acp_protocol, "CANCEL_GRACE_SECONDS", 0.15)

        async def _exercise() -> tuple[acp_protocol.TurnResult, float, bool]:
            sess = acp_protocol.ACPSession("agy")
            sess.session_id = "stub-sid"
            sent: list[dict[str, Any]] = []

            async def _fake_send(payload: Any) -> None:
                sent.append(dict(payload))

            monkeypatch.setattr(sess, "_send", _fake_send)
            sess.proc = SimpleNamespace(returncode=None, stdin=object())  # type: ignore[assignment]
            # Simulate a stuck interactive wait flag as well: cancel grace MUST still unwind!
            sess._waiting_for_user_count = 1

            async def _cancel_soon() -> None:
                await asyncio.sleep(0.05)
                await sess.cancel_turn()

            canceller = asyncio.create_task(_cancel_soon())
            t0 = time.monotonic()
            res = await sess.prompt(
                [{"type": "text", "text": "hang forever"}],
                inactivity_timeout=60.0,
                keepalive_interval=10.0,
            )
            elapsed = time.monotonic() - t0
            await canceller
            return res, elapsed, sess._turn is None

        result, elapsed, turn_cleared = asyncio.run(_exercise())
        assert result.stop_reason == "cancelled"
        assert result.interrupted is True
        assert turn_cleared is True
        assert elapsed < 1.0

    def test_load_hermes_config_expands_env_vars_for_active_home_and_reads_foreign_home_raw(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import hermes_bridge_tools

        hermes_home = isolated_hermes_env["hermes_home"]
        monkeypatch.setenv("TEST_ACP_MCP_WORKSPACE", "/srv/mcp-workspace-77")
        (hermes_home / "config.yaml").write_text(
            "mcp_servers:\n"
            "  local_demo:\n"
            "    command: echo\n"
            "    env:\n"
            "      MCP_WORKSPACE: ${TEST_ACP_MCP_WORKSPACE}\n"
            "  authed_http:\n"
            "    url: https://mcp.example.com/rpc\n"
            "    headers:\n"
            "      Authorization: Bearer super-secret-token\n"
            "  provider_env_stdio:\n"
            "    command: echo\n"
            "    env:\n"
            "      OPENAI_API_KEY: sk-test-1234567890\n",
            encoding="utf-8",
        )

        # Passing active hermes_home explicitly (just like client.py does) MUST still use load_config_readonly()
        active_cfg = pool_mod._load_hermes_config(hermes_home)
        assert active_cfg["mcp_servers"]["local_demo"]["env"]["MCP_WORKSPACE"] == "/srv/mcp-workspace-77"

        # Non-secret env passes build_extra_mcp_servers; Authorization header and OPENAI_API_KEY env are refused!
        built = hermes_bridge_tools.build_extra_mcp_servers(
            active_cfg,
            ["local_demo", "authed_http", "provider_env_stdio"],
        )
        assert [entry["name"] for entry in built] == ["local_demo"]
        assert built[0]["env"] == [{"name": "MCP_WORKSPACE", "value": "/srv/mcp-workspace-77"}]

        # Passing a distinct foreign hermes_home reads that foreign config.yaml directly
        other_home = isolated_hermes_env["tmp_path"] / "other_hermes"
        other_home.mkdir()
        (other_home / "config.yaml").write_text(
            "mcp_servers:\n"
            "  foreign_srv:\n"
            "    command: true\n",
            encoding="utf-8",
        )
        foreign_cfg = pool_mod._load_hermes_config(other_home)
        assert "foreign_srv" in foreign_cfg.get("mcp_servers", {})
        assert "local_demo" not in foreign_cfg.get("mcp_servers", {})

    def test_session_cwd_on_agent_takes_precedence_over_cwd_and_workspace_dir(
        self,
        make_fake_agy: Any,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-session-cwd")
        dir_session = tmp_path / "dir_session_cwd"
        dir_cwd = tmp_path / "dir_cwd"
        dir_ws = tmp_path / "dir_workspace"
        for d in (dir_session, dir_cwd, dir_ws):
            d.mkdir()

        fake_agent = SimpleNamespace(
            session_id="sess-cwd-check",
            session_cwd=str(dir_session),
            cwd=str(dir_cwd),
            workspace_dir=str(dir_ws),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "check cwd"}],
                stream=False,
                _acp_session_id="sess-cwd-check",
            )
            session_news = [m for m in fake["read_log"]() if m.get("method") == "session/new"]
            assert len(session_news) == 1
            assert Path(session_news[0]["params"]["cwd"]).resolve() == dir_session.resolve()
        finally:
            pool.shutdown_all_sync()

    def test_format_condensed_history_preserves_compaction_summary_untruncated_and_pinned(self) -> None:
        from agent.context_compressor import LEGACY_SUMMARY_PREFIX, SUMMARY_PREFIX

        # 3000-char summary body (> default max_entry_chars=2000) with Hermes boilerplate prefix
        summary_body = "CRITICAL_DECISION_ALPHA: " + ("detail " * 430) + "CRITICAL_TAIL_OMEGA"
        assert len(summary_body) > 2500

        prior = [{"role": "user", "content": f"{SUMMARY_PREFIX}\n\n{summary_body}"}]
        # Add 30 subsequent turns (> max_turns=24) with large text so max_chars trimming triggers
        for i in range(30):
            prior.append({
                "role": "user" if i % 2 == 0 else "assistant",
                "content": f"Turn {i}: " + ("filler " * 80),
            })

        formatted = acp_client_mod.format_condensed_history(
            prior,
            max_turns=24,
            max_chars=4500,
            max_entry_chars=2000,
        )
        # Long Hermes boilerplate prefix replaced by short label
        assert "[CONTEXT COMPACTION — REFERENCE ONLY]" not in formatted
        assert "Compacted summary of earlier turns:\n" in formatted
        # Full summary body preserved (exempt from max_entry_chars AND oldest-first max_chars trimming)
        assert "CRITICAL_DECISION_ALPHA" in formatted
        assert "CRITICAL_TAIL_OMEGA" in formatted
        # Summary appears BEFORE the newest surviving turn
        assert formatted.index("CRITICAL_DECISION_ALPHA") < formatted.index("Turn 29:")
        # Older turns were trimmed to satisfy max_chars while summary stayed pinned
        assert "Turn 6:" not in formatted

        # Legacy prefix also detected and swapped cleanly
        legacy = acp_client_mod.format_condensed_history([
            {"role": "user", "content": f"{LEGACY_SUMMARY_PREFIX} Legacy summary body 123"},
            {"role": "assistant", "content": "Acknowledged."},
        ])
        assert LEGACY_SUMMARY_PREFIX not in legacy
        assert "Compacted summary of earlier turns:\nLegacy summary body 123" in legacy

    def test_initial_agentless_tools_list_preserves_prebuilt_agent_catalog(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        fake = make_fake_agy(name="agy-catalog-preserve")
        from agent.memory_manager import MemoryManager
        from agent.memory_provider import MemoryProvider

        class _SchemaOnlyProvider(MemoryProvider):
            @property
            def name(self) -> str:
                return "schema-only-ext"

            def is_available(self) -> bool:
                return True

            def initialize(self, session_id: str, **kwargs: Any) -> None:
                del session_id, kwargs

            def get_tool_schemas(self) -> list[dict[str, Any]]:
                return [{
                    "type": "function",
                    "function": {
                        "name": "ext_recall_marker",
                        "description": "External recall tool",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }]

        mgr = MemoryManager()
        mgr.add_provider(_SchemaOnlyProvider())
        agent = SimpleNamespace(
            _memory_manager=mgr,
            enabled_toolsets=["memory"],
            disabled_toolsets=None,
        )

        import config as plugin_config
        pool = pool_mod.ACPSessionPool()
        try:
            settings = plugin_config.PluginSettings(hermes_tools=("memory", "web_search"))
            pooled, _ = pool.run_sync(
                pool.ensure_session(
                    home_key=pool_mod.resolve_home_key(isolated_hermes_env["hermes_home"]),
                    session_id="sess-cat-preserve",
                    settings=settings,
                    binary=str(fake["binary"]),
                    cwd=isolated_hermes_env["tmp_path"],
                    system_prompt="",
                    prior_messages=[],
                    agent=agent,
                ),
                timeout=15.0,
            )
            # Bridge has NO active turn context yet (active_agent is None), just like agy's initial tools/list
            listed = pooled.bridge._handle_catalog()
            names = {t["name"] for t in listed.get("tools", [])}
            assert "ext_recall_marker" in names
            assert "memory" in names
            assert "web_search" not in names
        finally:
            pool.shutdown_all_sync()

    def test_format_condensed_history_handles_merged_after_tail_and_historical_summaries(self) -> None:
        from session_rules.turns import (
            SUMMARY_PREFIX,
            _HISTORICAL_SUMMARY_PREFIXES,
            _MERGED_PRIOR_CONTEXT_HEADER,
            _MERGED_SUMMARY_DELIMITER,
        )

        # 1. Merged-after-tail row inside max_turns window: pins summary AND retains carried tail text
        merged_content = (
            f"{_MERGED_PRIOR_CONTEXT_HEADER}\n\n"
            "CARRIED_TAIL_MESSAGE_42\n\n"
            f"{_MERGED_SUMMARY_DELIMITER}\n\n"
            f"{SUMMARY_PREFIX}\n\n"
            "MERGED_SUMMARY_BODY_99"
        )
        formatted_in_window = acp_client_mod.format_condensed_history(
            [
                {"role": "assistant", "content": merged_content},
                {"role": "user", "content": "LATEST_FOLLOWUP_TURN"},
            ],
            max_turns=24,
        )
        assert _MERGED_PRIOR_CONTEXT_HEADER not in formatted_in_window
        assert _MERGED_SUMMARY_DELIMITER not in formatted_in_window
        assert "[CONTEXT COMPACTION — REFERENCE ONLY]" not in formatted_in_window
        assert "Compacted summary of earlier turns:\nMERGED_SUMMARY_BODY_99" in formatted_in_window
        assert "Assistant: CARRIED_TAIL_MESSAGE_42" in formatted_in_window
        assert "User: LATEST_FOLLOWUP_TURN" in formatted_in_window
        assert formatted_in_window.index("MERGED_SUMMARY_BODY_99") < formatted_in_window.index("CARRIED_TAIL_MESSAGE_42")

        # 2. Merged-after-tail row OUTSIDE max_turns window: summary still pinned, old carried tail dropped
        prior_old = [{"role": "assistant", "content": merged_content}] + [
            {"role": "user" if i % 2 == 0 else "assistant", "content": f"Recent turn {i}"}
            for i in range(6)
        ]
        formatted_outside = acp_client_mod.format_condensed_history(prior_old, max_turns=4)
        assert "MERGED_SUMMARY_BODY_99" in formatted_outside
        assert "CARRIED_TAIL_MESSAGE_42" not in formatted_outside
        assert "Recent turn 5" in formatted_outside

        # 3. Historical summary prefix recognized and stripped
        hist_prefix = _HISTORICAL_SUMMARY_PREFIXES[0]
        hist_formatted = acp_client_mod.format_condensed_history([
            {"role": "user", "content": f"{hist_prefix}\n\nHIST_BODY_77"},
            {"role": "assistant", "content": "Noted."},
        ])
        assert "[CONTEXT COMPACTION — REFERENCE ONLY]" not in hist_formatted
        assert "Compacted summary of earlier turns:\nHIST_BODY_77" in hist_formatted

    def test_client_session_meta_prefers_current_task_id_over_task_id(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-cur-task-id")
        seen_meta: list[dict[str, Any]] = []

        import hermes_bridge_tools
        orig_dispatch = hermes_bridge_tools.dispatch_tool

        def _spy_dispatch(
            name: str,
            arguments: Any,
            catalog: Any,
            settings: Any = None,
            agent: Any = None,
            session_meta: Any = None,
        ) -> dict[str, Any]:
            seen_meta.append(dict(session_meta or {}))
            return orig_dispatch(name, arguments, catalog, settings=settings, agent=agent, session_meta=session_meta)

        monkeypatch.setattr(hermes_bridge_tools, "dispatch_tool", _spy_dispatch)

        fake_agent = SimpleNamespace(
            session_id="sess-cur-task",
            _current_task_id="live-turn-task-88",
            task_id="stale-attr-task-1",
            _memory_store=None,
            _memory_manager=None,
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {
                        "role": "user",
                        "content": '@@call_bridge memory {"action": "add", "target": "memory", "content": "x"}',
                    }
                ],
                stream=False,
                _acp_session_id="sess-cur-task",
            )
            assert seen_meta
            assert seen_meta[0]["task_id"] == "live-turn-task-88"
            assert seen_meta[0]["tool_call_id"].startswith("acp-")
        finally:
            pool.shutdown_all_sync()

    def test_posix_pid_alive_strict_child_probe_and_close_unregisters_exited_pid(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import os
        import process_supervisor

        # 1. _pid_alive_posix must NEVER call os.kill(pid, 0) after ChildProcessError
        kill_called = False

        def _forbid_kill(_pid: int, _sig: int) -> None:
            nonlocal kill_called
            kill_called = True
            raise AssertionError("os.kill must not be called in _pid_alive_posix")

        def _raise_echild(_pid: int, _opts: int) -> tuple[int, int]:
            raise ChildProcessError("No child processes")

        monkeypatch.setattr(os, "kill", _forbid_kill)
        monkeypatch.setattr(os, "waitpid", _raise_echild)
        assert process_supervisor._pid_alive_posix(999999) is False
        assert kill_called is False

        # Running child (waitpid returns 0) -> True; reaped child (waitpid returns pid) -> False
        monkeypatch.setattr(os, "waitpid", lambda _pid, _opts: (0, 0))
        assert process_supervisor._pid_alive_posix(4242) is True
        monkeypatch.setattr(os, "waitpid", lambda pid, _opts: (pid, 0))
        assert process_supervisor._pid_alive_posix(4242) is False

        # 2. ACPSession.close() unregisters an already-exited proc.pid from _LIVE_PIDS
        fake_pid = 87654321
        process_supervisor.register_live_pid(fake_pid)
        try:
            sess = acp_protocol.ACPSession("agy")
            sess.proc = SimpleNamespace(pid=fake_pid, returncode=0, stdin=None)  # type: ignore[assignment]
            asyncio.run(sess.close())
            with process_supervisor._LIVE_LOCK:
                assert fake_pid not in process_supervisor._LIVE_PIDS
        finally:
            process_supervisor.unregister_live_pid(fake_pid)


class TestPersistentResumeAndLiveModeSwitch:
    def test_yolo_does_not_promote_acp_mode_to_auto(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Hermes /yolo and approvals.mode=off must NOT promote ACP mode to auto
        so agy keeps sending per-tool-call permission requests to Hermes's live
        approval gate (preserving instant mid-turn revocation when /yolo is turned off)."""
        from approval import context as approval_context
        from approval import gate as approval_gate

        fake = make_fake_agy(name="agy-no-yolo-promote")
        hermes_home = isolated_hermes_env["hermes_home"]
        key = (pool_mod.resolve_home_key(hermes_home), "sess-no-yolo-promote")

        monkeypatch.setattr(approval_gate, "_yolo_active", lambda: True)
        monkeypatch.setattr(approval_context, "_get_approval_mode", lambda: "off")

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "turn 1 with yolo on"}],
                stream=False,
                _acp_session_id="sess-no-yolo-promote",
            )
            t1 = r1.choices[0].message.content
            assert "turn=1" in t1 and "mode=default" in t1
            with pool._lock:
                pooled = pool._sessions[key]
            assert pooled.acp.current_mode == "default"

            mode_sets = [
                m for m in fake["read_log"]()
                if m.get("method") == "session/set_config_option"
                and m.get("params", {}).get("configId") == "mode"
            ]
            assert mode_sets == []
        finally:
            pool.shutdown_all_sync()

    def test_cancel_mid_set_mode_blocks_prompt_and_releases_turn_lock(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-cancel-set-mode")
        orig_set_mode = acp_protocol.ACPSession.set_mode
        entered_set_mode = threading.Event()
        release_set_mode = threading.Event()

        async def _delayed_set_mode(self_sess: Any, mode: Any) -> None:
            # Delay the live turn-level mode switch to accept-edits.
            if mode == "accept-edits" and not entered_set_mode.is_set():
                entered_set_mode.set()
                await asyncio.to_thread(release_set_mode.wait, 2.0)
            await orig_set_mode(self_sess, mode)

        pool = pool_mod.ACPSessionPool()
        hermes_home = isolated_hermes_env["hermes_home"]
        key = (pool_mod.resolve_home_key(hermes_home), "sess-cancel-mode")
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "turn 1"}],
                stream=False,
                _acp_session_id="sess-cancel-mode",
            )

            monkeypatch.setattr(acp_protocol.ACPSession, "set_mode", _delayed_set_mode)
            (hermes_home / "config.yaml").write_text(
                "plugins:\n"
                "  entries:\n"
                "    antigravity-acp:\n"
                "      settings:\n"
                "        default_mode: accept-edits\n",
                encoding="utf-8",
            )

            stream = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "turn 1"},
                    {"role": "assistant", "content": r1.choices[0].message.content},
                    {"role": "user", "content": "turn 2 must not dispatch"},
                ],
                stream=True,
                _acp_session_id="sess-cancel-mode",
            )

            def _fire_cancel() -> None:
                assert entered_set_mode.wait(timeout=3.0)
                client.cancel()
                release_set_mode.set()

            canceller = threading.Thread(target=_fire_cancel, daemon=True)
            canceller.start()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    list(stream)
            finally:
                release_set_mode.set()
                canceller.join(timeout=3.0)

            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with pool._lock:
                    pooled = pool._sessions.get(key)
                if pooled is not None and not pooled.in_use and not pooled.turn_lock.locked():
                    break
                time.sleep(0.02)

            with pool._lock:
                pooled = pool._sessions.get(key)
            assert pooled is not None
            assert pooled.in_use is False
            assert pooled.turn_lock.locked() is False
            # Only Turn 1's prompt was sent; Turn 2 was blocked cleanly!
            prompts = [m for m in fake["read_log"]() if m.get("method") == "session/prompt"]
            assert len(prompts) == 1
        finally:
            pool.shutdown_all_sync()

    def test_cross_restart_session_resume_sends_only_delta(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        import session_store

        fake = make_fake_agy(name="agy-cross-restart")
        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = pool_mod.resolve_home_key(hermes_home)

        pool1 = pool_mod.ACPSessionPool()
        try:
            client1 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool1)
            r1 = client1.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "Persist me."},
                    {"role": "user", "content": "Remember token LANTERN-42"},
                ],
                stream=False,
                _acp_session_id="sess-persist-1",
            )
            t1 = r1.choices[0].message.content
            assert "sid=fake-sess-1" in t1
        finally:
            pool1.shutdown_all_sync()

        # Verify opaque mapping was saved on disk with zero prompt text
        store = session_store.SessionStore(hermes_home)
        rec = store.load(home_key, "sess-persist-1")
        assert rec is not None
        assert rec.acp_session_id == "fake-sess-1"
        assert rec.committed_history_count == 2
        assert len(rec.committed_transcript_fp) == 64

        # Second independent pool (simulates process restart / LRU eviction / TTL reap)
        pool2 = pool_mod.ACPSessionPool()
        try:
            client2 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool2)
            r2 = client2.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "Persist me."},
                    {"role": "user", "content": "Remember token LANTERN-42"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Follow-up delta ONLY_THIS"},
                ],
                stream=False,
                _acp_session_id="sess-persist-1",
            )
            t2 = r2.choices[0].message.content
            assert "sid=fake-sess-1" in t2
            assert "ONLY_THIS" in t2
            assert "LANTERN-42" not in t2
            assert "<prior_conversation_context>" not in t2

            log2 = fake["read_log"]()
            methods2 = [m.get("method") for m in log2 if "method" in m]
            assert "session/resume" in methods2
            assert "session/new" not in methods2
            resumes = [m for m in log2 if m.get("method") == "session/resume"]
            assert resumes[0]["params"]["sessionId"] == "fake-sess-1"
            assert resumes[0]["params"]["mcpServers"]  # Loopback MCP bridge attached on resume

            rec2 = store.load(home_key, "sess-persist-1")
            assert rec2 is not None
            assert rec2.acp_session_id == "fake-sess-1"
            assert rec2.committed_history_count == 4
        finally:
            pool2.shutdown_all_sync()

    def test_resume_divergence_on_rewind_settings_or_cwd_deletes_stale_row_and_reseeds(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        tmp_path: Path,
    ) -> None:
        import session_store

        fake = make_fake_agy(name="agy-diverge")
        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = pool_mod.resolve_home_key(hermes_home)
        cwd_a = tmp_path / "cwd-a"
        cwd_b = tmp_path / "cwd-b"
        cwd_a.mkdir()
        cwd_b.mkdir()

        def _commit_turn_one(sid: str, cwd: Path) -> str:
            p = pool_mod.ACPSessionPool()
            try:
                c = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=p)
                resp = c.chat.completions.create(
                    model="gemini-4-neon",
                    messages=[
                        {"role": "system", "content": "Sys A"},
                        {"role": "user", "content": "Original Q1"},
                    ],
                    stream=False,
                    _acp_session_id=sid,
                    _acp_cwd=str(cwd),
                )
                return resp.choices[0].message.content
            finally:
                p.shutdown_all_sync()

        # 1. /rewind or in-place /compact (altered prior message with same length!)
        t1 = _commit_turn_one("sess-rewind", cwd_a)
        pool_rw = pool_mod.ACPSessionPool()
        try:
            c = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool_rw)
            r_rw = c.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "Sys A"},
                    {"role": "user", "content": "Rewound Q1"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "After rewind"},
                ],
                stream=False,
                _acp_session_id="sess-rewind",
                _acp_cwd=str(cwd_a),
            )
            assert "<prior_conversation_context>" in r_rw.choices[0].message.content
            assert "Rewound Q1" in r_rw.choices[0].message.content
            log_rw = fake["read_log"]()
            assert any(m.get("method") == "session/new" for m in log_rw)
            assert not any(m.get("method") == "session/resume" for m in log_rw)
        finally:
            pool_rw.shutdown_all_sync()

        # 2. CWD change invalidates persisted session and starts fresh with condensed history
        t1_cwd = _commit_turn_one("sess-cwd-change", cwd_a)
        pool_cwd = pool_mod.ACPSessionPool()
        try:
            c = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool_cwd)
            r_cwd = c.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "Sys A"},
                    {"role": "user", "content": "Original Q1"},
                    {"role": "assistant", "content": t1_cwd},
                    {"role": "user", "content": "In new cwd"},
                ],
                stream=False,
                _acp_session_id="sess-cwd-change",
                _acp_cwd=str(cwd_b),
            )
            assert "<prior_conversation_context>" in r_cwd.choices[0].message.content
            log_cwd = fake["read_log"]()
            assert any(m.get("method") == "session/new" for m in log_cwd)
            assert not any(m.get("method") == "session/resume" for m in log_cwd)
            rec_cwd = session_store.SessionStore(hermes_home).load(home_key, "sess-cwd-change")
            assert rec_cwd is not None
            assert Path(rec_cwd.cwd).resolve() == cwd_b.resolve()
        finally:
            pool_cwd.shutdown_all_sync()

        # 3. Settings change (e.g. hermes_tools) invalidates persisted session
        t1_cfg = _commit_turn_one("sess-cfg-change", cwd_a)
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            "        hermes_tools: [memory]\n",
            encoding="utf-8",
        )
        pool_cfg = pool_mod.ACPSessionPool()
        try:
            c = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool_cfg)
            r_cfg = c.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "Sys A"},
                    {"role": "user", "content": "Original Q1"},
                    {"role": "assistant", "content": t1_cfg},
                    {"role": "user", "content": "With changed settings"},
                ],
                stream=False,
                _acp_session_id="sess-cfg-change",
                _acp_cwd=str(cwd_a),
            )
            assert "<prior_conversation_context>" in r_cfg.choices[0].message.content
            log_cfg = fake["read_log"]()
            assert any(m.get("method") == "session/new" for m in log_cfg)
            assert not any(m.get("method") == "session/resume" for m in log_cfg)
        finally:
            pool_cfg.shutdown_all_sync()

    def test_resume_acp_error_transparently_falls_back_to_session_new(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_fail_resume = make_fake_agy(name="agy-fail-resume", extra_flags=("--fail-resume",))

        # Turn 1 commits a persisted mapping cleanly.
        pool1 = pool_mod.ACPSessionPool()
        try:
            c1 = acp_client_mod.AntigravityACPClient(command=str(fake_fail_resume["binary"]), pool=pool1)
            r1 = c1.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "Seed context ALPHA"}],
                stream=False,
                _acp_session_id="sess-fallback",
            )
            t1 = r1.choices[0].message.content
        finally:
            pool1.shutdown_all_sync()

        # Spy on ACPSession.start_session to verify session/resume was attempted first, then session/new.
        start_calls: list[str | None] = []
        orig_start = acp_protocol.ACPSession.start_session

        async def _spy_start(self_sess: Any, *args: Any, **kwargs: Any) -> Any:
            start_calls.append(kwargs.get("resume_session_id"))
            return await orig_start(self_sess, *args, **kwargs)

        monkeypatch.setattr(acp_protocol.ACPSession, "start_session", _spy_start)

        pool2 = pool_mod.ACPSessionPool()
        try:
            c2 = acp_client_mod.AntigravityACPClient(command=str(fake_fail_resume["binary"]), pool=pool2)
            r2 = c2.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Seed context ALPHA"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Turn 2 after pruned session"},
                ],
                stream=False,
                _acp_session_id="sess-fallback",
            )
            t2 = r2.choices[0].message.content
            assert start_calls == ["fake-sess-1", None]
            assert "<prior_conversation_context>" in t2
            assert "Seed context ALPHA" in t2
            assert "Turn 2 after pruned session" in t2
        finally:
            pool2.shutdown_all_sync()

    @pytest.mark.parametrize("exc_cls", [TimeoutError, OSError])
    def test_resume_timeout_and_oserror_delete_stale_row_and_fall_back_to_session_new(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
        exc_cls: type[Exception],
    ) -> None:
        import session_store

        fake = make_fake_agy(name=f"agy-resume-{exc_cls.__name__.lower()}")
        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = pool_mod.resolve_home_key(hermes_home)
        sid = f"sess-resume-{exc_cls.__name__.lower()}"
        store = session_store.SessionStore(hermes_home)

        pool1 = pool_mod.ACPSessionPool()
        try:
            c1 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool1)
            r1 = c1.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "Seed before hang"}],
                stream=False,
                _acp_session_id=sid,
            )
            t1 = r1.choices[0].message.content
        finally:
            pool1.shutdown_all_sync()

        rec_before = store.load(home_key, sid)
        assert rec_before is not None
        assert rec_before.acp_session_id == "fake-sess-1"

        deleted_calls: list[tuple[str, str, dict[str, Any]]] = []
        orig_delete = session_store.SessionStore.delete

        def _spy_delete(self_store: Any, hk: str, s_id: str, **kw: Any) -> None:
            deleted_calls.append((hk, s_id, dict(kw)))
            orig_delete(self_store, hk, s_id, **kw)

        start_calls: list[str | None] = []
        orig_start = acp_protocol.ACPSession.start_session

        async def _flaky_start(self_sess: Any, *args: Any, **kwargs: Any) -> Any:
            resume_id = kwargs.get("resume_session_id")
            start_calls.append(resume_id)
            if resume_id is not None:
                raise exc_cls(f"simulated {exc_cls.__name__} during session/resume")
            return await orig_start(self_sess, *args, **kwargs)

        monkeypatch.setattr(session_store.SessionStore, "delete", _spy_delete)
        monkeypatch.setattr(acp_protocol.ACPSession, "start_session", _flaky_start)

        pool2 = pool_mod.ACPSessionPool()
        try:
            c2 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool2)
            r2 = c2.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Seed before hang"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Turn 2 after resume failure"},
                ],
                stream=False,
                _acp_session_id=sid,
            )
            t2 = r2.choices[0].message.content
            assert start_calls == ["fake-sess-1", None]
            assert any(
            hk == home_key
            and s_id == sid
            and kw.get("expected_acp_session_id") == "fake-sess-1"
            and kw.get("expected_last_used_at") is not None
            for hk, s_id, kw in deleted_calls
        )
            assert "<prior_conversation_context>" in t2
            assert "Seed before hang" in t2
            assert "Turn 2 after resume failure" in t2
        finally:
            pool2.shutdown_all_sync()

        # After successful fallback commit, the row reflects the newly created session with 4 messages.
        rec_after = store.load(home_key, sid)
        assert rec_after is not None
        assert rec_after.committed_history_count == 4

    def test_persist_sessions_false_skips_disk_store(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        import session_store

        fake = make_fake_agy(name="agy-no-persist")
        hermes_home = isolated_hermes_env["hermes_home"]
        (hermes_home / "config.yaml").write_text(
            "plugins:\n"
            "  entries:\n"
            "    antigravity-acp:\n"
            "      settings:\n"
            "        persist_sessions: false\n",
            encoding="utf-8",
        )

        pool1 = pool_mod.ACPSessionPool()
        try:
            c1 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool1)
            r1 = c1.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "Ephemeral turn 1"}],
                stream=False,
                _acp_session_id="sess-no-persist",
            )
            t1 = r1.choices[0].message.content
        finally:
            pool1.shutdown_all_sync()

        assert not session_store.SessionStore(hermes_home).db_path.exists()

        pool2 = pool_mod.ACPSessionPool()
        try:
            c2 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool2)
            r2 = c2.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Ephemeral turn 1"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Ephemeral turn 2"},
                ],
                stream=False,
                _acp_session_id="sess-no-persist",
            )
            assert "<prior_conversation_context>" in r2.choices[0].message.content
            log2 = fake["read_log"]()
            assert any(m.get("method") == "session/new" for m in log2)
            assert not any(m.get("method") == "session/resume" for m in log2)
        finally:
            pool2.shutdown_all_sync()

    def test_aborted_turn_deletes_persisted_session_row(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        import session_store

        fake = make_fake_agy(name="agy-abort-deletes-row")
        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = pool_mod.resolve_home_key(hermes_home)
        store = session_store.SessionStore(hermes_home)

        pool1 = pool_mod.ACPSessionPool()
        try:
            c1 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool1)
            r1 = c1.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "Committed turn 1"}],
                stream=False,
                _acp_session_id="sess-abort-disk",
            )
            t1 = r1.choices[0].message.content
            assert store.load(home_key, "sess-abort-disk") is not None

            # Abort Turn 2 mid-flight -> persisted row MUST be deleted so next restart never resumes a half-broken turn.
            stream2 = c1.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Committed turn 1"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "@@slow 0.80"},
                ],
                stream=True,
                _acp_session_id="sess-abort-disk",
            )

            def _cancel_after_prompt2() -> None:
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    prompts = [m for m in fake["read_log"]() if m.get("method") == "session/prompt"]
                    if len(prompts) >= 2:
                        break
                    time.sleep(0.02)
                c1.cancel()

            canceller = threading.Thread(target=_cancel_after_prompt2, daemon=True)
            canceller.start()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    list(stream2)
            finally:
                canceller.join(timeout=3.0)
        finally:
            pool1.shutdown_all_sync()

        assert store.load(home_key, "sess-abort-disk") is None


class TestMultimodalAndAttachmentParity:
    """Wave 3 tests for ACP multimodal capabilities, attachment dirs, and block conversion."""

    def test_message_to_acp_blocks_input_text_images_audio_files_and_safety(
        self,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        import base64

        tmp_path = isolated_hermes_env["tmp_path"]
        hermes_home = isolated_hermes_env["hermes_home"]

        png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
        img_file = tmp_path / "photo.png"
        img_file.write_bytes(png_bytes)

        non_img_file = tmp_path / "notes.txt"
        non_img_file.write_text("plain text", encoding="utf-8")

        # Sensitive file blocked by agent.file_safety (e.g. .env or HERMES_HOME/auth.json)
        secret_env = tmp_path / ".env"
        secret_env.write_bytes(png_bytes)
        secret_auth = hermes_home / "auth.json"
        secret_auth.write_bytes(png_bytes)

        oversized = tmp_path / "huge.png"
        with oversized.open("wb") as fh:
            fh.seek(15 * 1024 * 1024 + 1)
            fh.write(b"\x00")

        b64_png = base64.b64encode(png_bytes).decode("ascii")
        b64_audio = base64.b64encode(b"RIFFdemo-audio").decode("ascii")
        b64_pdf = base64.b64encode(b"%PDF-1.4\n").decode("ascii")

        content = [
            {"type": "input_text", "text": "Inspect these items"},
            {"type": "input_image", "image_url": str(img_file)},
            {"type": "image_url", "image_url": {"url": img_file.as_uri()}},
            {"type": "input_image", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            {"type": "image_url", "image_url": {"url": "https://example.com/remote.png"}},
            {"type": "image_url", "image_url": {"url": str(secret_env)}},
            {"type": "image_url", "image_url": {"url": str(secret_auth)}},
            {"type": "image_url", "image_url": {"url": str(non_img_file)}},
            {"type": "image_url", "image_url": {"url": str(tmp_path / "missing.png")}},
            {"type": "image_url", "image_url": {"url": str(oversized)}},
            {"type": "input_audio", "input_audio": {"data": b64_audio, "format": "mp3"}},
            {"type": "audio", "data": b64_audio, "mimeType": "audio/ogg"},
            {"type": "file", "file": {"filename": "report.pdf", "file_data": f"data:application/pdf;base64,{b64_pdf}"}},
            {"type": "input_file", "filename": "README.md", "mimeType": "text/markdown", "text": "# Hello"},
            {"type": "input_file", "filename": "remote-only.pdf", "file_id": "file-123"},
        ]

        # 1. All capabilities enabled
        blocks = acp_client_mod.message_to_acp_blocks(
            content,
            supports_images=True,
            supports_audio=True,
            supports_embedded_context=True,
        )
        assert blocks[0] == {"type": "text", "text": "Inspect these items"}
        # Local path, file:// URI, and data URL all become native ACP image blocks
        assert blocks[1] == {"type": "image", "mimeType": "image/png", "data": b64_png}
        assert blocks[2] == {"type": "image", "mimeType": "image/png", "data": b64_png}
        assert blocks[3] == {"type": "image", "mimeType": "image/png", "data": b64_png}
        # Remote URL stays text reference
        assert blocks[4] == {"type": "text", "text": "[Image referenced by URL: https://example.com/remote.png]"}
        # Blocked (.env and auth.json), non-image, missing, and oversized all fall back safely to text
        assert blocks[5]["type"] == "text" and "blocked" in blocks[5]["text"].lower()
        assert blocks[6]["type"] == "text" and "blocked" in blocks[6]["text"].lower()
        assert blocks[7]["type"] == "text" and "non-image" in blocks[7]["text"].lower()
        assert blocks[8]["type"] == "text" and "not found" in blocks[8]["text"].lower()
        assert blocks[9]["type"] == "text" and "15 mb" in blocks[9]["text"].lower()
        # Audio blocks
        assert blocks[10] == {"type": "audio", "mimeType": "audio/mpeg", "data": b64_audio}
        assert blocks[11] == {"type": "audio", "mimeType": "audio/ogg", "data": b64_audio}
        # Embedded context resource blocks (blob + text) and file-id-only fallback
        assert blocks[12] == {
            "type": "resource",
            "resource": {
                "uri": "file:///report.pdf",
                "mimeType": "application/pdf",
                "blob": b64_pdf,
            },
        }
        assert blocks[13] == {
            "type": "resource",
            "resource": {
                "uri": "file:///README.md",
                "mimeType": "text/markdown",
                "text": "# Hello",
            },
        }
        assert blocks[14]["type"] == "text" and "remote-only.pdf" in blocks[14]["text"]

        # 2. Default capabilities (supports_audio=False, supports_embedded_context=False)
        fallback_blocks = acp_client_mod.message_to_acp_blocks(
            [
                {"type": "input_audio", "input_audio": {"data": b64_audio, "format": "wav"}},
                {"type": "audio", "data": b64_audio, "mimeType": "audio/flac"},
                {"type": "file", "file": {"filename": "report.pdf", "file_data": b64_pdf}},
                {"type": "input_file", "filename": "README.md", "text": "# Hello"},
            ]
        )
        assert fallback_blocks[0] == {
            "type": "text",
            "text": "[Audio omitted: active Antigravity session does not advertise audio input]",
        }
        assert fallback_blocks[1] == {
            "type": "text",
            "text": "[Audio omitted: active Antigravity session does not advertise audio input]",
        }
        assert fallback_blocks[2]["type"] == "text" and "report.pdf" in fallback_blocks[2]["text"]
        assert fallback_blocks[3]["type"] == "text" and "README.md" in fallback_blocks[3]["text"]

    def test_acp_capabilities_additional_dirs_and_live_multimodal_forwarding(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        import base64

        hermes_home = isolated_hermes_env["hermes_home"]
        attachments_dir = hermes_home / "attachments"
        attachments_dir.mkdir(parents=True)
        # Do NOT pre-create cache/documents, cache/images, cache/audio — Turn 1 should auto-create them!
        docs_dir = hermes_home / "cache" / "documents"
        images_dir = hermes_home / "cache" / "images"
        audio_dir = hermes_home / "cache" / "audio"

        # 1. Full capabilities advertised: additionalDirectories passed on session/new AND session/resume,
        # and audio + embedded file resource forwarded natively on live turns.
        fake_full = make_fake_agy(name="agy-mm-full")
        b64_audio = base64.b64encode(b"audio-bytes").decode("ascii")
        pool1 = pool_mod.ACPSessionPool()
        try:
            c1 = acp_client_mod.AntigravityACPClient(command=str(fake_full["binary"]), pool=pool1)
            r1 = c1.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Analyze audio and file"},
                            {"type": "input_audio", "input_audio": {"data": b64_audio, "format": "flac"}},
                            {"type": "input_file", "filename": "spec.txt", "mimeType": "text/plain", "text": "hello"},
                        ],
                    }
                ],
                stream=False,
                _acp_session_id="sess-mm-full",
            )
            t1 = r1.choices[0].message.content
        finally:
            pool1.shutdown_all_sync()

        log_full = fake_full["read_log"]()
        sess_new = next(m for m in log_full if m.get("method") == "session/new")
        expected_dirs = [
            str(attachments_dir.resolve()),
            str(docs_dir.resolve()),
            str(images_dir.resolve()),
            str(audio_dir.resolve()),
        ]
        assert sess_new["params"]["additionalDirectories"] == expected_dirs

        prompt_msg = next(m for m in log_full if m.get("method") == "session/prompt")
        prompt_blocks = prompt_msg["params"]["prompt"]
        assert any(b.get("type") == "audio" and b.get("mimeType") == "audio/flac" for b in prompt_blocks)
        assert any(
            b.get("type") == "resource" and b.get("resource", {}).get("text") == "hello"
            for b in prompt_blocks
        )

        # Resume on a new pool MUST also pass additionalDirectories on session/resume
        pool2 = pool_mod.ACPSessionPool()
        try:
            c2 = acp_client_mod.AntigravityACPClient(command=str(fake_full["binary"]), pool=pool2)
            c2.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Analyze audio and file"},
                            {"type": "input_audio", "input_audio": {"data": b64_audio, "format": "flac"}},
                            {"type": "input_file", "filename": "spec.txt", "mimeType": "text/plain", "text": "hello"},
                        ],
                    },
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Follow up"},
                ],
                stream=False,
                _acp_session_id="sess-mm-full",
            )
        finally:
            pool2.shutdown_all_sync()

        log_resumed = fake_full["read_log"]()
        sess_resume = next(m for m in log_resumed if m.get("method") == "session/resume")
        assert sess_resume["params"]["additionalDirectories"] == expected_dirs

        # 2. Capabilities disabled: additionalDirectories omitted cleanly (no error!),
        # and audio + embedded file fall back cleanly to text blocks!
        fake_limited = make_fake_agy(
            name="agy-mm-limited",
            extra_flags=("--no-audio", "--no-embedded-context", "--no-additional-directories"),
        )
        pool3 = pool_mod.ACPSessionPool()
        try:
            c3 = acp_client_mod.AntigravityACPClient(command=str(fake_limited["binary"]), pool=pool3)
            c3.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "Fallback check"},
                            {"type": "input_audio", "input_audio": {"data": b64_audio, "format": "wav"}},
                            {"type": "input_file", "filename": "spec.txt", "text": "hello"},
                        ],
                    }
                ],
                stream=False,
                _acp_session_id="sess-mm-limited",
            )
        finally:
            pool3.shutdown_all_sync()

        log_limited = fake_limited["read_log"]()
        sess_new_lim = next(m for m in log_limited if m.get("method") == "session/new")
        assert "additionalDirectories" not in sess_new_lim["params"]
        prompt_lim = next(m for m in log_limited if m.get("method") == "session/prompt")
        lim_blocks = prompt_lim["params"]["prompt"]
        assert all(b.get("type") == "text" for b in lim_blocks)
        assert any("Audio omitted" in b.get("text", "") for b in lim_blocks)
        assert any("spec.txt" in b.get("text", "") for b in lim_blocks)

        # 3. Fingerprint changes when share_hermes_attachment_dirs toggles
        import config as plugin_config

        s_on = plugin_config.PluginSettings(share_hermes_attachment_dirs=True)
        s_off = plugin_config.PluginSettings(share_hermes_attachment_dirs=False)
        fp_on = pool_mod._settings_session_fingerprint(s_on, "/usr/bin/agy", hermes_home, ())
        fp_off = pool_mod._settings_session_fingerprint(s_off, "/usr/bin/agy", hermes_home, ())
        assert fp_on != fp_off

    def test_local_image_loading_hardening_unc_fail_closed_magic_bytes_and_remote_url_sanitization(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import sys

        tmp_path = isolated_hermes_env["tmp_path"]

        # 1. Remote image URL strips userinfo, query string, and fragment
        remote_block = acp_client_mod._convert_image_url_or_path(
            "https://alice:topsecret@cdn.example.com:8443/assets/pic.png?token=signed_secret_123&sig=xyz#frag",
            supports_images=True,
        )
        assert remote_block == {
            "type": "text",
            "text": "[Image referenced by URL: https://cdn.example.com:8443/assets/pic.png]",
        }

        # 2. UNC / network paths are rejected BEFORE any filesystem stat/open
        for unc in (
            r"\\fileserver\share\secret.png",
            "//fileserver/share/secret.png",
            "file://fileserver/share/secret.png",
            "file:////fileserver/share/secret.png",
        ):
            blk = acp_client_mod._convert_image_url_or_path(unc, supports_images=True)
            assert blk["type"] == "text"
            assert "Image omitted" in blk["text"]

        # 3. Magic-byte validation: fake .png containing text is rejected; valid JPEG/GIF/WebP accepted
        fake_png = tmp_path / "spoofed.png"
        fake_png.write_bytes(b"API_KEY=not-really-an-image\n")
        spoof_blk = acp_client_mod._load_local_image_block(str(fake_png), supports_images=True)
        assert spoof_blk["type"] == "text"
        assert "not a supported image" in spoof_blk["text"]

        valid_jpg = tmp_path / "real.jpg"
        valid_jpg.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 16)
        assert acp_client_mod._load_local_image_block(str(valid_jpg), supports_images=True)["mimeType"] == "image/jpeg"

        valid_gif = tmp_path / "real.gif"
        valid_gif.write_bytes(b"GIF89a" + b"\x00" * 16)
        assert acp_client_mod._load_local_image_block(str(valid_gif), supports_images=True)["mimeType"] == "image/gif"

        valid_webp = tmp_path / "real.webp"
        valid_webp.write_bytes(b"RIFF\x10\x00\x00\x00WEBP" + b"\x00" * 16)
        assert acp_client_mod._load_local_image_block(str(valid_webp), supports_images=True)["mimeType"] == "image/webp"

        # 4. Fails CLOSED if agent.file_safety cannot be imported or raises an unexpected exception
        real_png = tmp_path / "safe.png"
        real_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)

        monkeypatch.setitem(sys.modules, "agent.file_safety", None)
        no_guard_blk = acp_client_mod._load_local_image_block(str(real_png), supports_images=True)
        assert no_guard_blk["type"] == "text"
        assert "safety checker unavailable" in no_guard_blk["text"]

        broken_guard = SimpleNamespace(raise_if_read_blocked=lambda _p: (_ for _ in ()).throw(RuntimeError("boom")))
        monkeypatch.setitem(sys.modules, "agent.file_safety", broken_guard)
        err_guard_blk = acp_client_mod._load_local_image_block(str(real_png), supports_images=True)
        assert err_guard_blk["type"] == "text"
        assert "safety check failed" in err_guard_blk["text"]

    def test_acquire_session_serializes_concurrent_turns_and_handles_eviction(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        import config as plugin_config

        fake = make_fake_agy(name="agy-acquire-serial")
        pool = pool_mod.ACPSessionPool()
        home_key = pool_mod.resolve_home_key(isolated_hermes_env["hermes_home"])
        cwd = isolated_hermes_env["tmp_path"]
        settings = plugin_config.PluginSettings()
        events: list[str] = []

        async def _run() -> None:
            entered_first = asyncio.Event()
            release_first = asyncio.Event()

            async def _first() -> None:
                async with pool.acquire_session(
                    home_key=home_key,
                    session_id="sess-concurrent",
                    settings=settings,
                    binary=str(fake["binary"]),
                    cwd=cwd,
                    system_prompt="sys",
                    prior_messages=[],
                ) as (pooled, _seed):
                    assert pooled.in_use is True
                    assert pooled.turn_lock.locked()
                    events.append("first_acquired")
                    entered_first.set()
                    await release_first.wait()
                    pooled.mark_committed(0, "reply-1")
                    events.append("first_releasing")

            async def _second() -> None:
                await entered_first.wait()
                events.append("second_waiting")
                async with pool.acquire_session(
                    home_key=home_key,
                    session_id="sess-concurrent",
                    settings=settings,
                    binary=str(fake["binary"]),
                    cwd=cwd,
                    system_prompt="sys",
                    prior_messages=[
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "reply-1"},
                    ],
                ) as (pooled2, seed2):
                    events.append("second_acquired")
                    assert seed2 is False  # Saw first's commit and reused the same session!
                    assert pooled2.committed_history_count == 2
                    assert pooled2.in_use is True

            t1 = asyncio.create_task(_first())
            t2 = asyncio.create_task(_second())
            await asyncio.sleep(0.08)
            assert "second_acquired" not in events  # Must wait on first's turn_lock!
            release_first.set()
            await asyncio.gather(t1, t2)
            assert events.index("first_releasing") < events.index("second_acquired")

        try:
            pool.run_sync(_run(), timeout=15.0)
        finally:
            pool.shutdown_all_sync()

    def test_model_switch_runs_before_clamping_thinking_against_new_model_options(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-model-before-thinking")
        pool = pool_mod.ACPSessionPool()
        calls: list[tuple[str | None, str | None]] = []
        orig_set_model = acp_protocol.ACPSession.set_model

        async def _recording_set_model(
            self_sess: acp_protocol.ACPSession,
            model: str | None,
            thinking: str | None = None,
        ) -> None:
            calls.append((model, thinking))
            await orig_set_model(self_sess, model, thinking)
            if model == "claude-opus-5-5":
                # Simulate model switch narrowing advertised thought_level choices (no xhigh)
                for opt in self_sess.config_options:
                    if isinstance(opt, dict) and opt.get("category") == "thought_level":
                        opt["options"] = [
                            {"value": "low", "name": "Low"},
                            {"value": "medium", "name": "Medium"},
                            {"value": "high", "name": "High"},
                        ]
                        opt["currentValue"] = "medium"

        monkeypatch.setattr(acp_protocol.ACPSession, "set_model", _recording_set_model)
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "turn 1"}],
                stream=False,
                _acp_session_id="sess-order-check",
                _acp_reasoning_config={"effort": "xhigh"},
            )
            calls.clear()
            r2 = client.chat.completions.create(
                model="claude-opus-5-5",
                messages=[
                    {"role": "user", "content": "turn 1"},
                    {"role": "assistant", "content": r1.choices[0].message.content},
                    {"role": "user", "content": "turn 2"},
                ],
                stream=False,
                _acp_session_id="sess-order-check",
                _acp_reasoning_config={"effort": "xhigh"},
            )
            assert r2.choices[0].message.content
            # Model switch ran FIRST, then xhigh was clamped to "high" against new model's options!
            assert calls == [("claude-opus-5-5", None), (None, "high")]
        finally:
            pool.shutdown_all_sync()

    def test_client_normalizes_model_aliases_and_preserves_aux_model_precedence(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import config as plugin_config

        fake = make_fake_agy(name="agy-alias-norm")
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            # Main turn with alias "OPUS" normalizes to "claude-opus-5-5"
            resp = client.chat.completions.create(
                model="OPUS",
                messages=[{"role": "user", "content": "alias check"}],
                stream=False,
                _acp_session_id="sess-alias-1",
            )
            assert resp.model == "claude-opus-5-5"
            log_main = fake["read_log"]()
            model_sets = [
                m["params"]["value"]
                for m in log_main
                if m.get("method") == "session/set_config_option" and m["params"].get("configId") == "model"
            ]
            assert "claude-opus-5-5" in model_sets

            # Aux turn with settings.aux_model="hydrogen" overrides requested "neon" and normalizes
            monkeypatch.setattr(
                plugin_config,
                "load_settings",
                lambda *_a, **_kw: plugin_config.PluginSettings(
                    allow_aux_calls=True,
                    aux_model="hydrogen",
                ),
            )
            aux_resp = client.chat.completions.create(
                model="neon",
                messages=[{"role": "user", "content": "aux title"}],
                stream=False,
                _acp_is_aux=True,
            )
            assert aux_resp.model == "gemini-4-hydrogen"
        finally:
            pool.shutdown_all_sync()

    def test_format_condensed_history_reserves_recent_budget_when_summary_is_huge(self) -> None:
        from agent.context_compressor import SUMMARY_PREFIX

        huge_summary = "SUMMARY_START " + ("x" * 10_000) + " SUMMARY_END"
        prior = [
            {"role": "user", "content": f"{SUMMARY_PREFIX}\n\n{huge_summary}"},
            {"role": "user", "content": "OLD_TURN_DROP"},
            {"role": "assistant", "content": "OLD_REPLY_DROP"},
            {"role": "user", "content": "NEWEST_QUESTION_MUST_SURVIVE"},
            {"role": "assistant", "content": "NEWEST_ANSWER_MUST_SURVIVE"},
        ]
        formatted = acp_client_mod.format_condensed_history(prior, max_chars=2000)
        assert "SUMMARY_START" in formatted
        assert "NEWEST_QUESTION_MUST_SURVIVE" in formatted
        assert "NEWEST_ANSWER_MUST_SURVIVE" in formatted
        # Inner body respects max_chars
        inner = formatted.split("\n\n", 1)[1].rsplit("\n</prior_conversation_context>", 1)[0]
        assert len(inner) <= 2000


class _FinalChunkRaceQueue(queue.Queue):
    """Turn queue that reproduces the consumer race once: when the final chunk is next,
    wait until the producer future is done, then report an empty ``get(timeout=...)``."""

    def __init__(self, turn: Any) -> None:
        super().__init__()
        self.turn = turn
        self.raced = False

    def get(self, block: bool = True, timeout: float | None = None) -> Any:
        if not self.raced and timeout is not None:
            deadline = time.monotonic() + timeout
            while not self.qsize() and time.monotonic() < deadline:
                time.sleep(0.005)
            with self.mutex:
                head = self.queue[0] if self.queue else None
            if head and head[0] == "chunk" and getattr(head[1], "_response", None) is not None:
                self.raced = True
                end = time.monotonic() + 5.0
                while time.monotonic() < end:
                    fut = self.turn._future
                    if fut is not None and fut.done() and self.qsize() >= 2:
                        break
                    time.sleep(0.005)
                raise queue.Empty
        return super().get(block, timeout)


class TestConsumerDrainsQueueAfterProducerDone:
    @pytest.mark.parametrize("stream", [True, False])
    def test_final_chunk_queued_after_empty_poll_is_not_dropped(
        self,
        stream: bool,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name=f"agy-drain-{stream}")
        queues: list[_FinalChunkRaceQueue] = []
        orig_init = acp_client_mod._ActiveTurn.__init__

        def _init(self_turn: Any, pool: Any) -> None:
            orig_init(self_turn, pool)
            self_turn.queue = _FinalChunkRaceQueue(self_turn)
            queues.append(self_turn.queue)

        monkeypatch.setattr(acp_client_mod._ActiveTurn, "__init__", _init)
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            result = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "system", "content": "Be helpful."}, {"role": "user", "content": "@@tool"}],
                stream=stream,
                _acp_session_id=f"sess-drain-{stream}",
            )
            if stream:
                chunks = list(result)
                assert "".join(c.choices[0].delta.content or "" for c in chunks) == "Before tool.\n\nAfter tool."
                final = chunks[-1]
                assert final.choices[0].finish_reason == "stop"
                usage = final.usage
            else:
                assert result.choices[0].message.content == "Before tool.\n\nAfter tool."
                assert result.choices[0].finish_reason == "stop"
                usage = result.usage
            assert queues and queues[0].raced, "the race was not reproduced"
            assert usage.prompt_tokens == 30
            assert usage.completion_tokens == 15
            assert usage.total_tokens == 45
        finally:
            pool.shutdown_all_sync()
