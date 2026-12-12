"""Focused tests for Wave 2: native /branch via ACP session/fork and graceful session/close."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import acp_protocol
import client as acp_client_mod
import config as plugin_config
import session_pool as pool_mod
import session_store as store_mod


def _extract_reply_text(resp: Any) -> str:
    return str(resp.choices[0].message.content or "")


class TestProtocolForkAndClose:
    def test_capabilities_camel_and_snake_case(self) -> None:
        s1 = acp_protocol.ACPSession("agy")
        s1.agent_capabilities = {
            "sessionCapabilities": {
                "fork": {},
                "close": {},
                "additionalDirectories": {},
            }
        }
        assert s1.supports_fork is True
        assert s1.supports_close is True
        assert s1.supports_additional_directories is True

        s2 = acp_protocol.ACPSession("agy")
        s2.agent_capabilities = {
            "session_capabilities": {
                "fork": {},
                "close": {},
            }
        }
        assert s2.supports_fork is True
        assert s2.supports_close is True
        assert s2.supports_additional_directories is False

        s3 = acp_protocol.ACPSession("agy")
        s3.agent_capabilities = {"sessionCapabilities": {"fork": False, "close": None}}
        assert s3.supports_fork is False
        assert s3.supports_close is False

    def test_start_session_fork_guards(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        cwd = isolated_hermes_env["tmp_path"] / "fork-guards"
        cwd.mkdir(parents=True, exist_ok=True)

        fake_no_fork = make_fake_agy(name="agy-no-fork", extra_flags=("--no-fork",))
        fake_same_sid = make_fake_agy(name="agy-same-sid-fork", extra_flags=("--same-sid-fork",))

        async def _run() -> None:
            # 1. Mutually exclusive resume_session_id and fork_session_id
            s_mut = acp_protocol.ACPSession(str(fake_no_fork["binary"]), cwd=cwd)
            await s_mut.open(cwd=cwd)
            try:
                with pytest.raises(acp_protocol.ACPError, match="mutually exclusive"):
                    await s_mut.start_session(
                        cwd=cwd,
                        resume_session_id="parent-1",
                        fork_session_id="parent-1",
                    )
            finally:
                await s_mut.close()

            # 2. Server does not advertise fork capability
            s_no = acp_protocol.ACPSession(str(fake_no_fork["binary"]), cwd=cwd)
            await s_no.open(cwd=cwd)
            try:
                assert s_no.supports_fork is False
                with pytest.raises(acp_protocol.ACPError, match="does not support session/fork"):
                    await s_no.start_session(cwd=cwd, fork_session_id="parent-1")
            finally:
                await s_no.close()

            # 3. Server returns the parent sessionId instead of a distinct ID
            s_same = acp_protocol.ACPSession(str(fake_same_sid["binary"]), cwd=cwd)
            await s_same.open(cwd=cwd)
            try:
                assert s_same.supports_fork is True
                with pytest.raises(acp_protocol.ACPError, match="parent sessionId"):
                    await s_same.start_session(cwd=cwd, fork_session_id="parent-1")
            finally:
                await s_same.close()

        asyncio.run(_run())

    def test_graceful_session_close_sent_when_supported_and_skipped_otherwise(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
    ) -> None:
        cwd = isolated_hermes_env["tmp_path"] / "close-test"
        cwd.mkdir(parents=True, exist_ok=True)

        fake_with_close = make_fake_agy(name="agy-with-close")
        fake_no_close = make_fake_agy(name="agy-no-close", extra_flags=("--no-close",))
        fake_dead = make_fake_agy(name="agy-dead-close")
        fake_cancelled = make_fake_agy(name="agy-cancelled-close")

        async def _run() -> None:
            # 1. Clean close when supports_close=True sends session/close
            s1 = acp_protocol.ACPSession(str(fake_with_close["binary"]), cwd=cwd)
            await s1.open(cwd=cwd)
            await s1.start_session(cwd=cwd, mcp_servers=[])
            sid1 = s1.session_id
            assert sid1 and s1.supports_close is True
            await s1.close()

            log1 = fake_with_close["read_log"]()
            close_reqs = [m for m in log1 if m.get("method") == "session/close"]
            assert len(close_reqs) == 1
            assert close_reqs[0]["params"]["sessionId"] == sid1

            # 2. Skipped when supports_close=False
            s2 = acp_protocol.ACPSession(str(fake_no_close["binary"]), cwd=cwd)
            await s2.open(cwd=cwd)
            await s2.start_session(cwd=cwd, mcp_servers=[])
            assert s2.supports_close is False
            await s2.close()

            log2 = fake_no_close["read_log"]()
            assert not any(m.get("method") == "session/close" for m in log2)

            # 3. Skipped when subprocess is already dead
            s3 = acp_protocol.ACPSession(str(fake_dead["binary"]), cwd=cwd)
            await s3.open(cwd=cwd)
            await s3.start_session(cwd=cwd, mcp_servers=[])
            assert s3.proc is not None
            s3.proc.kill()
            await s3.proc.wait()
            assert s3.is_alive is False
            await s3.close()

            log3 = fake_dead["read_log"]()
            assert not any(m.get("method") == "session/close" for m in log3)

            # 4. Skipped when a turn was cancelled / stuck
            s4 = acp_protocol.ACPSession(str(fake_cancelled["binary"]), cwd=cwd)
            await s4.open(cwd=cwd)
            await s4.start_session(cwd=cwd, mcp_servers=[])
            await s4.cancel_turn()
            await s4.close()

            log4 = fake_cancelled["read_log"]()
            assert not any(m.get("method") == "session/close" for m in log4)

        asyncio.run(_run())

    def test_pool_eviction_triggers_graceful_session_close(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cwd = isolated_hermes_env["tmp_path"] / "evict-close"
        cwd.mkdir(parents=True, exist_ok=True)
        fake1 = make_fake_agy(name="agy-evict-1")
        fake2 = make_fake_agy(name="agy-evict-2")

        settings = plugin_config.PluginSettings(max_concurrent_sessions=1)
        pool = pool_mod.ACPSessionPool()
        try:
            async def _run() -> None:
                p1, _ = await pool.ensure_session(
                    home_key="home-evict",
                    session_id="sess-1",
                    settings=settings,
                    binary=str(fake1["binary"]),
                    cwd=cwd,
                    system_prompt="sys",
                    prior_messages=[],
                    hermes_home=isolated_hermes_env["hermes_home"],
                )
                sid1 = p1.acp_session_id
                assert sid1
                # Opening sess-2 with max_concurrent_sessions=1 evicts idle sess-1 -> session/close!
                await pool.ensure_session(
                    home_key="home-evict",
                    session_id="sess-2",
                    settings=settings,
                    binary=str(fake2["binary"]),
                    cwd=cwd,
                    system_prompt="sys",
                    prior_messages=[],
                    hermes_home=isolated_hermes_env["hermes_home"],
                )
                log1 = fake1["read_log"]()
                close_reqs = [m for m in log1 if m.get("method") == "session/close"]
                assert len(close_reqs) == 1
                assert close_reqs[0]["params"]["sessionId"] == sid1

            pool.run_sync(_run(), timeout=20.0)
        finally:
            pool.shutdown_all_sync()


class TestBranchLineageLookup:
    def test_lookup_order_and_strict_branch_filter(
        self,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]

        # 1. agent.persistence.sessions.get() with branched_from attribute
        agent_p = SimpleNamespace(
            persistence=SimpleNamespace(
                sessions=SimpleNamespace(
                    get=lambda sid: SimpleNamespace(
                        branched_from="parent-a",
                        parent_session_id="parent-a",
                        lineage_kind="branch",
                        model_config={"_branched_from": "parent-a"},
                    )
                    if sid == "child-a"
                    else None
                )
            )
        )
        assert pool_mod._lookup_branch_parent_session_id(agent_p, hermes_home, "child-a") == "parent-a"

        # 2. agent._session_db.get_session() with JSON string model_config (real Hermes shape)
        agent_db = SimpleNamespace(
            _session_db=SimpleNamespace(
                get_session=lambda sid: {
                    "id": sid,
                    "parent_session_id": "parent-b",
                    "model_config": json.dumps({"_branched_from": "parent-b"}),
                }
                if sid == "child-b"
                else None
            )
        )
        assert pool_mod._lookup_branch_parent_session_id(agent_db, hermes_home, "child-b") == "parent-b"

        # 3. lineage_kind == SessionLineageKind.BRANCH with parent_session_id
        from persistence.conversation.sessions import SessionLineageKind

        agent_enum = SimpleNamespace(
            persistence=SimpleNamespace(
                sessions=SimpleNamespace(
                    get=lambda sid: SimpleNamespace(
                        branched_from=None,
                        parent_session_id="parent-enum",
                        lineage_kind=SessionLineageKind.BRANCH,
                        model_config={},
                    )
                )
            )
        )
        assert pool_mod._lookup_branch_parent_session_id(agent_enum, hermes_home, "child-enum") == "parent-enum"

        # 4. Compression continuation (parent_session_id WITHOUT branched_from) -> MUST return None!
        agent_comp = SimpleNamespace(
            persistence=SimpleNamespace(
                sessions=SimpleNamespace(
                    get=lambda sid: SimpleNamespace(
                        branched_from=None,
                        parent_session_id="parent-comp",
                        lineage_kind=SessionLineageKind.NONE,
                        model_config={},
                    )
                )
            )
        )
        assert pool_mod._lookup_branch_parent_session_id(agent_comp, hermes_home, "child-comp") is None

        # 5. /new reset -> MUST return None!
        agent_reset = SimpleNamespace(
            persistence=SimpleNamespace(
                sessions=SimpleNamespace(
                    get=lambda sid: SimpleNamespace(
                        branched_from=None,
                        parent_session_id="parent-reset",
                        lineage_kind=SessionLineageKind.RESET,
                        model_config={"_reset_from": "parent-reset"},
                    )
                )
            )
        )
        assert pool_mod._lookup_branch_parent_session_id(agent_reset, hermes_home, "child-reset") is None

        # 6. Compression continuation of a branch (inherited _branched_from != parent_session_id) -> None!
        agent_comp_of_branch = SimpleNamespace(
            persistence=SimpleNamespace(
                sessions=SimpleNamespace(
                    get=lambda sid: SimpleNamespace(
                        branched_from="orig-root",
                        parent_session_id="branch-mid",
                        lineage_kind=SessionLineageKind.BRANCH,
                        model_config={"_branched_from": "orig-root"},
                    )
                )
            )
        )
        assert (
            pool_mod._lookup_branch_parent_session_id(agent_comp_of_branch, hermes_home, "comp-after-branch")
            is None
        )

        # 7. Real SQLite fallback via persistence_assembly.open_persistence_reader
        from persistence.conversation.sessions import NewSession
        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope(home=hermes_home)) as store:
            store.sessions.create(NewSession(session_id="real-parent", source="cli", model="gemini-4-neon"))
            store.sessions.create(
                NewSession(
                    session_id="real-branch-child",
                    source="cli",
                    model="gemini-4-neon",
                    parent_session_id="real-parent",
                    lineage_kind=SessionLineageKind.BRANCH,
                )
            )
            store.sessions.create(
                NewSession(
                    session_id="real-comp-child",
                    source="cli",
                    model="gemini-4-neon",
                    parent_session_id="real-parent",
                )
            )

        # Pass agent=None so step 3 (open_persistence_reader) is exercised against real state.db
        assert (
            pool_mod._lookup_branch_parent_session_id(None, hermes_home, "real-branch-child")
            == "real-parent"
        )
        assert pool_mod._lookup_branch_parent_session_id(None, hermes_home, "real-comp-child") is None

        # 8. Lookup error degrades gracefully to None
        def _boom(_sid: str) -> Any:
            raise RuntimeError("db locked")

        broken_agent = SimpleNamespace(
            persistence=SimpleNamespace(sessions=SimpleNamespace(get=_boom)),
            _session_db=SimpleNamespace(get_session=_boom),
        )
        assert pool_mod._lookup_branch_parent_session_id(broken_agent, hermes_home, "any-sid") is None


class TestNativeBranchSessionFork:
    def test_branch_child_forks_via_acp_delta_only_and_preserves_parent_record(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = pool_mod.resolve_home_key(hermes_home)
        cwd = isolated_hermes_env["tmp_path"] / "branch-happy"
        cwd.mkdir(parents=True, exist_ok=True)
        fake = make_fake_agy(name="agy-branch-happy")

        # Populate a real Hermes persistence store with parent -> branched child lineage
        from persistence.conversation.sessions import NewSession, SessionLineageKind
        from persistence_assembly import open_persistence, profile_scope

        with open_persistence(profile_scope(home=hermes_home)) as pstore:
            pstore.sessions.create(NewSession(session_id="sess-parent", source="cli", model="gemini-4-neon"))
            pstore.sessions.create(
                NewSession(
                    session_id="sess-child",
                    source="cli",
                    model="gemini-4-neon",
                    parent_session_id="sess-parent",
                    lineage_kind=SessionLineageKind.BRANCH,
                )
            )

        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: None)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            store = store_mod.SessionStore(hermes_home)

            # Turn 1 on parent
            resp1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Remember token SECRET-FORK-42"},
                ],
                stream=False,
                _acp_session_id="sess-parent",
                _acp_cwd=str(cwd),
            )
            text1 = _extract_reply_text(resp1)
            assert "SECRET-FORK-42" in text1

            parent_record_before = store.load(home_key, "sess-parent")
            assert parent_record_before is not None
            parent_acp_sid = parent_record_before.acp_session_id
            assert parent_acp_sid

            # Turn 2 on branched child with exact Turn 1 transcript -> MUST use session/fork!
            resp2 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": "Remember token SECRET-FORK-42"},
                    {"role": "assistant", "content": text1},
                    {"role": "user", "content": "@@recall_memory"},
                ],
                stream=False,
                _acp_session_id="sess-child",
                _acp_cwd=str(cwd),
            )
            text2 = _extract_reply_text(resp2)
            assert "SECRET-FORK-42" in text2
            assert f"forked_from={parent_acp_sid}" in text2

            log_child = fake["read_log"]()
            methods = [m.get("method") for m in log_child if "method" in m]
            assert "session/fork" in methods
            assert "session/new" not in methods
            fork_req = next(m for m in log_child if m.get("method") == "session/fork")
            assert fork_req["params"]["sessionId"] == parent_acp_sid

            # Delta-only: child prompt MUST NOT contain <prior_conversation_context> seed
            prompt_reqs = [m for m in log_child if m.get("method") == "session/prompt"]
            assert len(prompt_reqs) == 1
            prompt_json = json.dumps(prompt_reqs[0]["params"]["prompt"])
            assert "<prior_conversation_context>" not in prompt_json

            # Child got a distinct acp_session_id; parent's SessionRecord is untouched!
            child_record = store.load(home_key, "sess-child")
            parent_record_after = store.load(home_key, "sess-parent")
            assert child_record is not None
            assert child_record.acp_session_id != parent_acp_sid
            assert parent_record_after == parent_record_before
        finally:
            pool.shutdown_all_sync()

    def test_compression_continuation_does_not_fork(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cwd = isolated_hermes_env["tmp_path"] / "branch-comp"
        cwd.mkdir(parents=True, exist_ok=True)
        fake = make_fake_agy(name="agy-branch-comp")

        # Session has parent_session_id WITHOUT branched_from (compression continuation)
        lineage_map = {
            "sess-comp-child": {
                "id": "sess-comp-child",
                "parent_session_id": "sess-comp-parent",
                "model_config": "{}",
            }
        }
        fake_agent = SimpleNamespace(
            _session_db=SimpleNamespace(get_session=lambda sid: lineage_map.get(sid))
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            resp1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "Turn 1 on parent"}],
                stream=False,
                _acp_session_id="sess-comp-parent",
                _acp_cwd=str(cwd),
            )
            text1 = _extract_reply_text(resp1)

            # Even if prior_messages matched identically, compression continuation MUST NOT fork!
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Turn 1 on parent"},
                    {"role": "assistant", "content": text1},
                    {"role": "user", "content": "Continue after compression"},
                ],
                stream=False,
                _acp_session_id="sess-comp-child",
                _acp_cwd=str(cwd),
            )
            log_child = fake["read_log"]()
            methods = [m.get("method") for m in log_child if "method" in m]
            assert "session/fork" not in methods
            assert "session/new" in methods
            prompt_reqs = [m for m in log_child if m.get("method") == "session/prompt"]
            assert "<prior_conversation_context>" in json.dumps(prompt_reqs[-1]["params"]["prompt"])
        finally:
            pool.shutdown_all_sync()

    def test_diverged_or_mid_transcript_branch_falls_back_to_session_new(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = pool_mod.resolve_home_key(hermes_home)
        cwd = isolated_hermes_env["tmp_path"] / "branch-diverged"
        cwd.mkdir(parents=True, exist_ok=True)
        fake = make_fake_agy(name="agy-branch-diverged")

        lineage_map = {
            "sess-mid-child": SimpleNamespace(
                branched_from="sess-mid-parent",
                parent_session_id="sess-mid-parent",
                lineage_kind="branch",
                model_config={"_branched_from": "sess-mid-parent"},
            )
        }
        fake_agent = SimpleNamespace(
            persistence=SimpleNamespace(
                sessions=SimpleNamespace(get=lambda sid: lineage_map.get(sid))
            )
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            store = store_mod.SessionStore(hermes_home)

            # Parent runs Turn 1 and Turn 2 (so parent has moved ahead of Turn 1!)
            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "Parent Turn 1"}],
                stream=False,
                _acp_session_id="sess-mid-parent",
                _acp_cwd=str(cwd),
            )
            t1 = _extract_reply_text(r1)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Parent Turn 1"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Parent Turn 2"},
                ],
                stream=False,
                _acp_session_id="sess-mid-parent",
                _acp_cwd=str(cwd),
            )
            parent_record_before = store.load(home_key, "sess-mid-parent")
            assert parent_record_before is not None
            assert parent_record_before.committed_history_count == 4

            # Child branches from Turn 1 only (mid-transcript: 2 msgs != parent's 4 msgs)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Parent Turn 1"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Child alternative branch"},
                ],
                stream=False,
                _acp_session_id="sess-mid-child",
                _acp_cwd=str(cwd),
            )

            log_child = fake["read_log"]()
            methods = [m.get("method") for m in log_child if "method" in m]
            assert "session/fork" not in methods
            assert "session/new" in methods
            prompt_reqs = [m for m in log_child if m.get("method") == "session/prompt"]
            assert "<prior_conversation_context>" in json.dumps(prompt_reqs[-1]["params"]["prompt"])

            # Parent SessionRecord must remain intact
            assert store.load(home_key, "sess-mid-parent") == parent_record_before
        finally:
            pool.shutdown_all_sync()

    def test_fork_rpc_failure_falls_back_cleanly_without_deleting_parent_record(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        home_key = pool_mod.resolve_home_key(hermes_home)
        cwd = isolated_hermes_env["tmp_path"] / "branch-fail-fork"
        cwd.mkdir(parents=True, exist_ok=True)
        fake = make_fake_agy(name="agy-fail-fork", extra_flags=("--fail-fork",))

        lineage_map = {
            "sess-fail-child": SimpleNamespace(
                branched_from="sess-fail-parent",
                parent_session_id="sess-fail-parent",
                lineage_kind="branch",
                model_config={"_branched_from": "sess-fail-parent"},
            )
        }
        fake_agent = SimpleNamespace(
            persistence=SimpleNamespace(
                sessions=SimpleNamespace(get=lambda sid: lineage_map.get(sid))
            )
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        start_calls: list[tuple[str | None, str | None]] = []
        orig_start = acp_protocol.ACPSession.start_session

        async def _spy_start(self_sess: Any, *args: Any, **kwargs: Any) -> Any:
            start_calls.append((kwargs.get("resume_session_id"), kwargs.get("fork_session_id")))
            return await orig_start(self_sess, *args, **kwargs)

        monkeypatch.setattr(acp_protocol.ACPSession, "start_session", _spy_start)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            store = store_mod.SessionStore(hermes_home)

            r1 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "Remember FALLBACK-99"}],
                stream=False,
                _acp_session_id="sess-fail-parent",
                _acp_cwd=str(cwd),
            )
            t1 = _extract_reply_text(r1)
            parent_record_before = store.load(home_key, "sess-fail-parent")
            assert parent_record_before is not None

            # Child attempts session/fork -> RPC error -> transparently falls back to session/new + condensed seed
            r2 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "Remember FALLBACK-99"},
                    {"role": "assistant", "content": t1},
                    {"role": "user", "content": "Follow-up on child"},
                ],
                stream=False,
                _acp_session_id="sess-fail-child",
                _acp_cwd=str(cwd),
            )
            t2 = _extract_reply_text(r2)
            assert "Follow-up on child" in t2

            # Verify child attempted session/fork with parent ACP session ID first, then fell back to session/new
            assert start_calls == [
                (None, None),
                (None, parent_record_before.acp_session_id),
                (None, None),
            ]

            log_child = fake["read_log"]()
            methods = [m.get("method") for m in log_child if "method" in m]
            assert "session/new" in methods
            prompt_reqs = [m for m in log_child if m.get("method") == "session/prompt"]
            prompt_json = json.dumps(prompt_reqs[-1]["params"]["prompt"])
            assert "<prior_conversation_context>" in prompt_json
            assert "FALLBACK-99" in prompt_json

            # Parent's SessionRecord MUST NOT be deleted when child fork fails!
            assert store.load(home_key, "sess-fail-parent") == parent_record_before
            # Child still gets its own saved SessionRecord from the fallback session/new
            child_record = store.load(home_key, "sess-fail-child")
            assert child_record is not None
            assert child_record.committed_history_count == 4
        finally:
            pool.shutdown_all_sync()
