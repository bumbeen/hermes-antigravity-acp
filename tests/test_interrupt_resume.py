"""Keep the ``agy`` session alive across a clean ``/stop`` / interrupt / mid-turn redirect.

A clean user interrupt (agy acknowledges ``session/cancel`` with ``stopReason: cancelled``
on a live session) must keep the pooled ACP session and its resume record, so the next
request continuing the interrupted exchange reuses the same ``acp_session_id`` and sends
only the new user message. Real failures (crash, timeout, cancel-grace expiry, RPC error)
and diverged histories (``/undo``, edits) must still reset exactly as before.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
import os
from pathlib import Path
import shutil
import sqlite3
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import acp_protocol
import client as acp_client_mod
import session_pool as pool_mod
import session_store

MODEL = "gemini-4-neon"
SYSTEM = {"role": "system", "content": "Interrupt-resume test system prompt."}
NOTE = acp_client_mod.INTERRUPTED_PIVOT_NOTE


def _key(hermes_home: Path, session_id: str) -> tuple[str, str]:
    return (pool_mod.resolve_home_key(hermes_home), session_id)


def _wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not reached before timeout")


def _wait_idle(pool: pool_mod.ACPSessionPool, key: tuple[str, str]) -> pool_mod.PooledACPSession:
    """Wait until the producer of the last turn released the pooled session."""
    found: list[pool_mod.PooledACPSession] = []

    def _idle() -> bool:
        with pool._lock:
            sess = pool._sessions.get(key)
        if sess is not None and not sess.in_use and not sess.turn_lock.locked():
            found.append(sess)
            return True
        return False

    _wait_until(_idle)
    return found[-1]


def _methods(fake: dict[str, Any], method: str) -> list[dict[str, Any]]:
    return [m for m in fake["read_log"]() if m.get("method") == method]


def _prompt_text(msg: dict[str, Any]) -> str:
    return "\n".join(
        str(b.get("text") or "")
        for b in msg["params"]["prompt"]
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _complete(client: Any, messages: list[dict[str, Any]], sid: str) -> str:
    resp = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=False,
        _acp_session_id=sid,
    )
    return str(resp.choices[0].message.content)


def _interrupt_after_text(client: Any, messages: list[dict[str, Any]], sid: str, *, chunks: int = 2) -> str:
    """Stream a turn, ``/stop`` it after *chunks* content deltas; return what Hermes saw."""
    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        _acp_session_id=sid,
    )
    seen: list[str] = []
    with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                seen.append(delta)
                if len(seen) >= chunks:
                    client.cancel()
    return "".join(seen)


def _interrupt_before_text(
    client: Any,
    fake: dict[str, Any],
    messages: list[dict[str, Any]],
    sid: str,
) -> None:
    """Stream a turn and ``/stop`` it as soon as agy received the prompt (no text yet)."""
    marker = str(messages[-1].get("content") or "")
    before = _methods(fake, "session/prompt")
    before_last = before[-1] if before else None

    def _prompted() -> bool:
        # A reseed spawns a new fake process, which truncates the shared log: match by content.
        now = _methods(fake, "session/prompt")
        if not now or marker not in _prompt_text(now[-1]):
            return False
        return len(now) != len(before) or now[-1] != before_last

    stream = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        stream=True,
        _acp_session_id=sid,
    )

    def _cancel_once_prompted() -> None:
        _wait_until(_prompted)
        client.cancel()

    canceller = threading.Thread(target=_cancel_once_prompted, daemon=True)
    canceller.start()
    try:
        with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
            for chunk in stream:
                assert not (chunk.choices and chunk.choices[0].delta.content)
    finally:
        canceller.join(timeout=6.0)


@pytest.fixture
def pool() -> Any:
    p = pool_mod.ACPSessionPool()
    try:
        yield p
    finally:
        p.shutdown_all_sync()


class TestCleanInterruptKeepsSession:
    def test_stop_on_turn2_reuses_same_session_and_sends_only_delta(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        fake = make_fake_agy(name="agy-int-t2")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-t2"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@stream_until_cancel T2"}
        partial = _interrupt_after_text(client, [SYSTEM, u1, a1, u2], sid)
        assert partial.startswith("T2-0")

        pooled = _wait_idle(pool, key)
        assert pooled.acp.is_alive
        assert pooled.needs_reset is False
        assert pooled.committed_history_count == 2  # committed boundary untouched
        assert pooled.interrupted_prefix_count == 3
        assert any(m.get("method") == "session/cancel" for m in fake["read_log"]())

        rec = session_store.SessionStore(hermes_home).load(*key)
        assert rec is not None, "clean interrupt must keep the resume record"
        assert rec.acp_session_id == "fake-sess-1"
        assert rec.committed_history_count == 2
        assert rec.interrupted_prefix_count == 3
        assert len(rec.interrupted_user_fp) == 64
        assert len(rec.interrupted_partial_fp) == 64

        # Hermes replays the streamed partial as an assistant row (wire copy, no metadata).
        u3 = {"role": "user", "content": "New direction DELTA_T3"}
        t3 = _complete(client, [SYSTEM, u1, a1, u2, {"role": "assistant", "content": partial}, u3], sid)
        assert "sid=fake-sess-1,turn=3" in t3
        assert "DELTA_T3" in t3
        assert NOTE in t3
        assert "KESTREL-9" not in t3, "must send only the delta, not a condensed reseed"
        assert len(_methods(fake, "session/new")) == 1

        after = _wait_idle(pool, key)
        assert after is pooled
        assert after.committed_history_count == 6
        assert not after.has_pending_interrupt
        rec3 = session_store.SessionStore(hermes_home).load(*key)
        assert rec3 is not None
        assert rec3.committed_history_count == 6
        assert rec3.interrupted_prefix_count == 0

    def test_stop_on_turn1_then_turn2_reuses_same_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        fake = make_fake_agy(name="agy-int-t1")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-t1"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "@@stream_until_cancel T1"}
        partial = _interrupt_after_text(client, [SYSTEM, u1], sid)
        pooled = _wait_idle(pool, key)
        assert pooled.committed_history_count == 0
        assert pooled.interrupted_prefix_count == 1
        rec = session_store.SessionStore(hermes_home).load(*key)
        assert rec is not None and rec.committed_history_count == 0 and rec.interrupted_prefix_count == 1

        u2 = {"role": "user", "content": "Second ask AFTER_T1_STOP"}
        t2 = _complete(client, [SYSTEM, u1, {"role": "assistant", "content": partial}, u2], sid)
        assert "sid=fake-sess-1,turn=2" in t2
        assert "AFTER_T1_STOP" in t2
        assert len(_methods(fake, "session/new")) == 1
        assert _wait_idle(pool, key) is pooled

    def test_redirect_with_hidden_placeholder_reuses_same_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        fake = make_fake_agy(name="agy-int-redirect")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-redirect"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@slow 4.0"}
        _interrupt_before_text(client, fake, [SYSTEM, u1, a1, u2], sid)
        pooled = _wait_idle(pool, key)
        assert pooled.interrupted_prefix_count == 3
        assert pooled.interrupted_partial_fp == ""

        # Hermes's mid-request redirect: hidden placeholder (api_content substituted on the
        # wire) + the correction carrying its interruption scaffold in api_content.
        placeholder = {"role": "assistant", "content": "[interrupt: no assistant output for this turn]"}
        correction = {
            "role": "user",
            "content": (
                "[Context from the interrupted assistant response]\n"
                "[Your previous response was interrupted]\n\nUse plan B instead REDIRECT_OK"
            ),
        }
        t3 = _complete(client, [SYSTEM, u1, a1, u2, placeholder, correction], sid)
        assert "sid=fake-sess-1,turn=3" in t3
        assert "REDIRECT_OK" in t3
        assert "KESTREL-9" not in t3
        assert len(_methods(fake, "session/new")) == 1
        assert _wait_idle(pool, key) is pooled

    def test_back_to_back_interrupts_reuse_same_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        fake = make_fake_agy(name="agy-int-chain")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-chain"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@stream_until_cancel T2"}
        p2 = {"role": "assistant", "content": _interrupt_after_text(client, [SYSTEM, u1, a1, u2], sid)}
        pooled = _wait_idle(pool, key)

        u3 = {"role": "user", "content": "@@stream_until_cancel T3"}
        p3 = {"role": "assistant", "content": _interrupt_after_text(client, [SYSTEM, u1, a1, u2, p2, u3], sid)}
        assert _wait_idle(pool, key) is pooled
        assert pooled.committed_history_count == 2  # still the last completed turn
        assert pooled.interrupted_prefix_count == 5  # pending state advanced to U3
        t3_prompt = _prompt_text(_methods(fake, "session/prompt")[-1])
        assert NOTE in t3_prompt and "KESTREL-9" not in t3_prompt

        u4 = {"role": "user", "content": "Finally do this CHAIN_T4"}
        t4 = _complete(client, [SYSTEM, u1, a1, u2, p2, u3, p3, u4], sid)
        assert "sid=fake-sess-1,turn=4" in t4
        assert NOTE in t4
        assert "KESTREL-9" not in t4
        assert _wait_idle(pool, key) is pooled
        assert pooled.committed_history_count == 8
        assert not pooled.has_pending_interrupt

        # A normal follow-up after the chain reuses the session via the committed boundary.
        a4 = {"role": "assistant", "content": t4}
        u5 = {"role": "user", "content": "Plain follow-up T5"}
        t5 = _complete(client, [SYSTEM, u1, a1, u2, p2, u3, p3, u4, a4, u5], sid)
        assert "sid=fake-sess-1,turn=5" in t5
        assert NOTE not in t5
        assert len(_methods(fake, "session/new")) == 1

    def test_merged_interrupted_user_message_reuses_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        """No text before the stop: Hermes appends no assistant row and merges the
        interrupted user message into the next one (``_merge_consecutive_users``)."""
        fake = make_fake_agy(name="agy-int-merged")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-merged"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@slow 4.0"}
        _interrupt_before_text(client, fake, [SYSTEM, u1, a1, u2], sid)
        pooled = _wait_idle(pool, key)

        # Exact Hermes merge shape: interrupted content + "\n\n" + new content.
        merged = {"role": "user", "content": f"{u2['content']}\n\nMERGED_FOLLOWUP"}
        prompts_before = len(_methods(fake, "session/prompt"))
        out = _complete(client, [SYSTEM, u1, a1, merged], sid)
        assert "SLOW_DONE" in out
        assert len(_methods(fake, "session/new")) == 1
        last_prompt = _methods(fake, "session/prompt")[prompts_before]
        text = _prompt_text(last_prompt)
        assert NOTE in text and "MERGED_FOLLOWUP" in text and "KESTREL-9" not in text
        assert _wait_idle(pool, key) is pooled


PLACEHOLDER = {"role": "assistant", "content": "[interrupt: no assistant output for this turn]"}
UNSENT_HEADER = acp_client_mod.UNSENT_REQUEST_HEADER


def _cancel_turns_in_set_mode(client: Any, monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    """Patch ``set_mode`` so that, while the returned event is set, the turn is redirected
    (``client.cancel()``) during set-up, before ``session/prompt`` can be sent."""
    armed = threading.Event()
    orig_set_mode = acp_protocol.ACPSession.set_mode

    async def _set_mode_then_redirect(self_sess: Any, mode: str | None) -> None:
        if armed.is_set():
            client.cancel()
        await orig_set_mode(self_sess, mode)

    monkeypatch.setattr(acp_protocol.ACPSession, "set_mode", _set_mode_then_redirect)
    return armed


def _redirect_before_dispatch(
    client: Any,
    armed: threading.Event,
    messages: list[dict[str, Any]],
    sid: str,
) -> None:
    armed.set()
    try:
        with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
            _complete(client, messages, sid)
    finally:
        armed.clear()


class TestPreDispatchRedirectKeepsSession:
    """A redirect landing before ``session/prompt`` was sent leaves agy untouched: Hermes's
    ``[u2, empty/placeholder assistant]`` rows must not throw the healthy session away."""

    def test_redirect_during_set_mode_reuses_same_session_and_forwards_unsent_request(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-predispatch-redirect")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-predispatch-redirect"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
        armed = _cancel_turns_in_set_mode(client, monkeypatch)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        pooled = _wait_idle(pool, key)
        u2 = {"role": "user", "content": "Write the report UNSENT_U2"}
        _redirect_before_dispatch(client, armed, [SYSTEM, u1, a1, u2], sid)

        assert _wait_idle(pool, key) is pooled
        assert pooled.acp.is_alive and pooled.needs_reset is False
        assert not pooled.has_pending_interrupt
        assert len(_methods(fake, "session/prompt")) == 1, "u2 never reached agy"

        correction = {"role": "user", "content": "Actually make it a table REDIRECT_FIX"}
        out = _complete(client, [SYSTEM, u1, a1, u2, PLACEHOLDER, correction], sid)
        assert "sid=fake-sess-1,turn=2" in out
        assert len(_methods(fake, "session/new")) == 1
        assert "KESTREL-9" not in out, "must not reseed condensed history"
        # agy gets the request it never saw, the pivot note, then the correction, in order.
        assert out.index(UNSENT_HEADER) < out.index("UNSENT_U2") < out.index(NOTE)
        assert out.index(NOTE) < out.index("REDIRECT_FIX")

        assert _wait_idle(pool, key) is pooled
        assert pooled.committed_history_count == 6
        rec = session_store.SessionStore(hermes_home).load(*key)
        assert rec is not None and rec.acp_session_id == "fake-sess-1"
        assert rec.committed_history_count == 6

        # The next normal turn reuses the session via the new committed boundary.
        a3 = {"role": "assistant", "content": out}
        u4 = {"role": "user", "content": "Plain follow-up T4"}
        t4 = _complete(client, [SYSTEM, u1, a1, u2, PLACEHOLDER, correction, a3, u4], sid)
        assert "sid=fake-sess-1,turn=3" in t4
        assert UNSENT_HEADER not in t4 and NOTE not in t4
        assert len(_methods(fake, "session/new")) == 1

    def test_back_to_back_pre_dispatch_redirects_forward_every_unsent_request(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-predispatch-chain")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-predispatch-chain"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
        armed = _cancel_turns_in_set_mode(client, monkeypatch)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        pooled = _wait_idle(pool, key)
        u2 = {"role": "user", "content": "First ask CHAIN_U2"}
        _redirect_before_dispatch(client, armed, [SYSTEM, u1, a1, u2], sid)
        empty_row = {"role": "assistant", "content": ""}
        u3 = {"role": "user", "content": "Second ask CHAIN_U3"}
        _redirect_before_dispatch(client, armed, [SYSTEM, u1, a1, u2, empty_row, u3], sid)
        assert _wait_idle(pool, key) is pooled
        assert len(_methods(fake, "session/prompt")) == 1

        u4 = {"role": "user", "content": "Final correction CHAIN_U4"}
        out = _complete(client, [SYSTEM, u1, a1, u2, empty_row, u3, PLACEHOLDER, u4], sid)
        assert "sid=fake-sess-1,turn=2" in out
        assert "KESTREL-9" not in out
        assert out.count(UNSENT_HEADER) == 2
        assert out.index("CHAIN_U2") < out.index("CHAIN_U3") < out.index(NOTE) < out.index("CHAIN_U4")
        assert len(_methods(fake, "session/new")) == 1
        assert _wait_idle(pool, key) is pooled
        assert pooled.committed_history_count == 8

    def test_turn1_redirect_before_dispatch_reuses_fresh_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-predispatch-t1")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-predispatch-t1"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
        armed = _cancel_turns_in_set_mode(client, monkeypatch)

        u1 = {"role": "user", "content": "Opening ask T1_UNSENT"}
        _redirect_before_dispatch(client, armed, [SYSTEM, u1], sid)
        pooled = _wait_idle(pool, key)
        assert pooled.committed_history_count == 0
        assert not _methods(fake, "session/prompt")

        correction = {"role": "user", "content": "Shorter please T1_FIX"}
        out = _complete(client, [SYSTEM, u1, PLACEHOLDER, correction], sid)
        assert "sid=fake-sess-1,turn=1" in out
        assert out.index("T1_UNSENT") < out.index(NOTE) < out.index("T1_FIX")
        assert len(_methods(fake, "session/new")) == 1
        assert _wait_idle(pool, key) is pooled
        assert pooled.committed_history_count == 4

    def test_pre_dispatch_redirect_survives_restart_via_session_resume(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-predispatch-restart")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-predispatch-restart"
        key = _key(hermes_home, sid)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        u2 = {"role": "user", "content": "Write the report RESTART_U2"}
        pool1 = pool_mod.ACPSessionPool()
        try:
            c1 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool1)
            armed = _cancel_turns_in_set_mode(c1, monkeypatch)
            a1 = {"role": "assistant", "content": _complete(c1, [SYSTEM, u1], sid)}
            _redirect_before_dispatch(c1, armed, [SYSTEM, u1, a1, u2], sid)
            _wait_idle(pool1, key)
        finally:
            pool1.shutdown_all_sync()

        rec = session_store.SessionStore(hermes_home).load(*key)
        assert rec is not None, "a pre-dispatch redirect must keep the resume record"
        assert rec.committed_history_count == 2
        assert rec.interrupted_prefix_count == 0

        pool2 = pool_mod.ACPSessionPool()
        try:
            c2 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool2)
            correction = {"role": "user", "content": "Make it a table RESTART_FIX"}
            out = _complete(c2, [SYSTEM, u1, a1, u2, PLACEHOLDER, correction], sid)
            assert "sid=fake-sess-1,turn=2" in out
            assert "KESTREL-9" not in out
            assert out.index("RESTART_U2") < out.index(NOTE) < out.index("RESTART_FIX")
            methods2 = [m.get("method") for m in fake["read_log"]() if "method" in m]
            assert "session/resume" in methods2
            assert "session/new" not in methods2
            rec2 = session_store.SessionStore(hermes_home).load(*key)
            assert rec2 is not None
            assert rec2.acp_session_id == "fake-sess-1"
            assert rec2.committed_history_count == 6
        finally:
            pool2.shutdown_all_sync()

    @pytest.mark.parametrize("reply_kind", ["other_provider_reply", "interrupted_partial", "tool_call"])
    def test_real_assistant_reply_after_unsent_user_reseeds(
        self,
        reply_kind: str,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """agy never ran u2, so a real assistant row after it came from elsewhere: reseed."""
        fake = make_fake_agy(name=f"agy-predispatch-guard-{reply_kind}")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = f"sess-predispatch-guard-{reply_kind}"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
        armed = _cancel_turns_in_set_mode(client, monkeypatch)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "Write the report GUARD_U2"}
        _redirect_before_dispatch(client, armed, [SYSTEM, u1, a1, u2], sid)
        first = _wait_idle(pool, key)

        if reply_kind == "other_provider_reply":
            reply = {"role": "assistant", "content": "A complete reply from some other provider."}
        elif reply_kind == "interrupted_partial":
            reply = {"role": "assistant", "content": "Partial text from a lost run", "finish_reason": "interrupted"}
        else:
            reply = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}],
            }
        correction = {"role": "user", "content": "Next question GUARD_NEW"}
        history = [SYSTEM, u1, a1, u2, reply, correction]
        out = _complete(client, history, sid)
        assert ",turn=1," in out, out
        assert "<prior_conversation_context>" in out
        assert "KESTREL-9" in out and "GUARD_NEW" in out
        assert UNSENT_HEADER not in out

        second = _wait_idle(pool, key)
        assert second is not first
        assert first.acp.is_alive is False
        rec = session_store.SessionStore(hermes_home).load(*key)
        assert rec is not None and rec.committed_history_count == len(history)


class TestDivergedHistoryAfterInterruptReseeds:
    @pytest.mark.parametrize("variant", ["undo", "edited_past_turn", "completed_assistant_in_gap"])
    def test_diverged_history_after_interrupt_falls_back_to_condensed_reseed(
        self,
        variant: str,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        fake = make_fake_agy(name=f"agy-int-diverge-{variant}")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = f"sess-int-diverge-{variant}"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@stream_until_cancel T2"}
        partial = _interrupt_after_text(client, [SYSTEM, u1, a1, u2], sid)
        first = _wait_idle(pool, key)

        u_new = {"role": "user", "content": "Unrelated question DIVERGED_NEW"}
        if variant == "undo":
            history = [SYSTEM, u1, a1, u_new]
        elif variant == "edited_past_turn":
            history = [
                SYSTEM, u1, {"role": "assistant", "content": "edited reply"}, u2,
                {"role": "assistant", "content": partial}, u_new,
            ]
        else:
            history = [
                SYSTEM, u1, a1, u2,
                {"role": "assistant", "content": "A complete reply from some other provider."}, u_new,
            ]
        out = _complete(client, history, sid)
        # Fresh agy process (its session counter restarts) seeded with condensed history.
        assert ",turn=1," in out, out
        assert "<prior_conversation_context>" in out
        assert "KESTREL-9" in out
        assert "DIVERGED_NEW" in out
        assert NOTE not in out

        second = _wait_idle(pool, key)
        assert second is not first
        assert second.acp is not first.acp
        assert first.acp.is_alive is False
        rec = session_store.SessionStore(hermes_home).load(*key)
        assert rec is not None
        assert rec.interrupted_prefix_count == 0
        # prior (history minus system and new user) + new user + reply
        assert rec.committed_history_count == len(history)

    @pytest.mark.parametrize("variant", ["retry_exact", "retry_prefix"])
    def test_undo_retry_after_partial_output_reseeds(
        self,
        variant: str,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        """Partial output means Hermes kept a reply row: a later request at the base history
        is ``/undo`` + ``/retry`` (or a new prompt sharing the prefix), never a user merge."""
        fake = make_fake_agy(name=f"agy-int-undo-{variant}")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = f"sess-int-undo-{variant}"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@stream_until_cancel T2"}
        assert _interrupt_after_text(client, [SYSTEM, u1, a1, u2], sid)
        first = _wait_idle(pool, key)
        assert first.interrupted_partial_fp

        retry = u2 if variant == "retry_exact" else {"role": "user", "content": f"{u2['content']}\n\nmore"}
        _interrupt_after_text(client, [SYSTEM, u1, a1, retry], sid)
        second = _wait_idle(pool, key)
        assert second is not first, "must reseed, not resume the interrupted agy session"
        assert first.acp.is_alive is False
        assert NOTE not in _prompt_text(_methods(fake, "session/prompt")[-1])

    def test_undo_then_prompt_sharing_interrupted_prefix_reseeds(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        """No output ("hi" interrupted), ``/undo``, then "history of Rome": a plain prefix
        without Hermes's "\\n\\n" merge separator is a new prompt, not a merged user row."""
        fake = make_fake_agy(name="agy-int-undo-prefix")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-undo-prefix"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@slow 4.0 hi"}
        _interrupt_before_text(client, fake, [SYSTEM, u1, a1, u2], sid)
        first = _wait_idle(pool, key)
        assert first.has_pending_interrupt and first.interrupted_partial_fp == ""

        u_new = {"role": "user", "content": "@@slow 4.0 history of Rome"}
        _interrupt_before_text(client, fake, [SYSTEM, u1, a1, u_new], sid)
        second = _wait_idle(pool, key)
        assert second is not first, "must reseed, not resume the interrupted agy session"
        assert first.acp.is_alive is False
        assert NOTE not in _prompt_text(_methods(fake, "session/prompt")[-1])


class TestRealFailuresStillReset:
    def test_cancel_grace_expiry_closes_session_and_deletes_record(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(acp_protocol, "CANCEL_GRACE_SECONDS", 0.3)
        fake = make_fake_agy(name="agy-int-grace")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-grace"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        first = _wait_idle(pool, key)
        assert session_store.SessionStore(hermes_home).load(*key) is not None

        u2 = {"role": "user", "content": "@@ignore_cancel 5.0"}
        _interrupt_after_text(client, [SYSTEM, u1, a1, u2], sid, chunks=1)

        _wait_until(lambda: key not in pool.list_session_keys(), timeout=5.0)
        assert first.acp.is_alive is False
        assert session_store.SessionStore(hermes_home).load(*key) is None

    def test_agent_interrupt_against_ignored_cancel_flags_grace_expiry_and_resets(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Hermes's ``_interrupt_requested`` (polled by ``prompt()``'s ``cancel_check``) on a
        server that never answers ``session/cancel``: ``prompt()`` reports the grace expiry
        itself, and the wedged session is closed, never kept for the next turn."""
        monkeypatch.setattr(acp_protocol, "CANCEL_GRACE_SECONDS", 0.3)
        fake = make_fake_agy(name="agy-int-grace-agent")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-grace-agent"
        key = _key(hermes_home, sid)
        fake_agent = SimpleNamespace(session_id=sid, _interrupt_requested=False)
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)
        results: list[acp_protocol.TurnResult] = []
        orig_prompt = acp_protocol.ACPSession.prompt

        async def _recording_prompt(self_sess: Any, *args: Any, **kwargs: Any) -> acp_protocol.TurnResult:
            res = await orig_prompt(self_sess, *args, **kwargs)
            results.append(res)
            return res

        monkeypatch.setattr(acp_protocol.ACPSession, "prompt", _recording_prompt)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        first = _wait_idle(pool, key)
        assert results[-1].cancel_grace_expired is False

        u2 = {"role": "user", "content": "@@ignore_cancel 5.0"}
        stream = client.chat.completions.create(
            model=MODEL,
            messages=[SYSTEM, u1, a1, u2],
            stream=True,
            _acp_session_id=sid,
        )
        with pytest.raises(InterruptedError):
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    fake_agent._interrupt_requested = True

        _wait_until(lambda: key not in pool.list_session_keys(), timeout=5.0)
        assert len(results) == 2
        assert results[-1].interrupted is True
        assert results[-1].cancel_grace_expired is True
        assert first.acp.is_alive is False
        assert session_store.SessionStore(hermes_home).load(*key) is None

    def test_crash_on_turn_after_interrupt_closes_session_and_deletes_record(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        fake = make_fake_agy(name="agy-int-crash")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-crash"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        u2 = {"role": "user", "content": "@@stream_until_cancel T2"}
        p2 = {"role": "assistant", "content": _interrupt_after_text(client, [SYSTEM, u1, a1, u2], sid)}
        pooled = _wait_idle(pool, key)
        assert pooled.has_pending_interrupt

        u3 = {"role": "user", "content": "@@crash_after_delta"}
        with pytest.raises(acp_client_mod.AntigravityMidTurnError):
            _complete(client, [SYSTEM, u1, a1, u2, p2, u3], sid)
        _wait_until(lambda: key not in pool.list_session_keys(), timeout=5.0)
        assert pooled.acp.is_alive is False
        assert session_store.SessionStore(hermes_home).load(*key) is None

    def test_late_cancel_from_detached_turn_does_not_hit_next_turn(
        self,
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        calls: list[str] = []

        class _StubACP:
            async def cancel_turn(self) -> None:
                calls.append("cancel")

        pool.loop_thread.ensure_started()
        stub = _StubACP()
        turn = acp_client_mod._ActiveTurn(pool)
        turn.attach_session(stub)  # type: ignore[arg-type]
        turn.attach_session(None)  # the cleanly interrupted turn detached
        turn._schedule_acp_cancel(stub)  # type: ignore[arg-type]
        pool.run_sync(asyncio.sleep(0.05), timeout=2.0)
        assert calls == []

        turn.attach_session(stub)  # type: ignore[arg-type]
        turn._schedule_acp_cancel(stub)  # type: ignore[arg-type]
        pool.run_sync(asyncio.sleep(0.05), timeout=2.0)
        assert calls == ["cancel"]

    def test_pre_dispatch_error_then_late_stream_close_does_not_cancel_next_turn(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A turn that fails before ``session/prompt`` keeps the pooled session; closing its
        stream later (while the next turn runs on that session) must not cancel that turn."""
        fake = make_fake_agy(name="agy-int-predispatch")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-predispatch"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        a1 = {"role": "assistant", "content": _complete(client, [SYSTEM, u1], sid)}
        pooled = _wait_idle(pool, key)

        orig_set_mode = acp_protocol.ACPSession.set_mode
        fail_next = threading.Event()

        async def _set_mode_fails_once(self_sess: Any, mode: str | None) -> None:
            if fail_next.is_set():
                fail_next.clear()
                raise acp_protocol.ACPError("session/set_mode rejected by agy")
            await orig_set_mode(self_sess, mode)

        monkeypatch.setattr(acp_protocol.ACPSession, "set_mode", _set_mode_fails_once)
        fail_next.set()
        u2 = {"role": "user", "content": "This turn fails before dispatch"}
        failed = client.chat.completions.create(
            model=MODEL,
            messages=[SYSTEM, u1, a1, u2],
            stream=True,
            _acp_session_id=sid,
        )
        with pytest.raises(acp_protocol.ACPError, match="set_mode rejected"):
            for _chunk in failed:
                pass
        assert _wait_idle(pool, key) is pooled, "nothing was dispatched: the session stays pooled"
        assert not _methods(fake, "session/cancel")

        prompts_before = len(_methods(fake, "session/prompt"))
        outcome: dict[str, Any] = {}

        def _next_turn() -> None:
            try:
                outcome["text"] = _complete(
                    client, [SYSTEM, u1, a1, {"role": "user", "content": "@@slow 1.0"}], sid
                )
            except BaseException as exc:
                outcome["error"] = exc

        runner = threading.Thread(target=_next_turn, daemon=True)
        runner.start()
        _wait_until(lambda: len(_methods(fake, "session/prompt")) > prompts_before)
        failed.close()  # the failed turn's late close, while the next turn's prompt runs
        runner.join(timeout=10.0)
        assert "error" not in outcome, outcome.get("error")
        assert "SLOW_DONE" in outcome["text"]
        assert not _methods(fake, "session/cancel")
        assert _wait_idle(pool, key) is pooled


class TestKeptInterruptedSessionClosesGracefully:
    def test_clean_interrupt_then_shutdown_still_sends_session_close(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
    ) -> None:
        fake = make_fake_agy(name="agy-int-close")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-close"
        key = _key(hermes_home, sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "@@stream_until_cancel T1"}
        assert _interrupt_after_text(client, [SYSTEM, u1], sid)
        pooled = _wait_idle(pool, key)
        assert pooled.acp.is_alive and pooled.has_pending_interrupt
        assert pooled.acp.supports_close
        assert not _methods(fake, "session/close")

        pool.shutdown_all_sync()
        assert pooled.acp.is_alive is False
        closes = _methods(fake, "session/close")
        assert len(closes) == 1
        assert closes[0]["params"]["sessionId"] == "fake-sess-1"


class TestPendingInterruptPersistence:
    def test_pending_interrupt_survives_process_restart_and_resumes_with_delta(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        fake = make_fake_agy(name="agy-int-restart")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-int-restart"
        key = _key(hermes_home, sid)

        u1 = {"role": "user", "content": "Remember token KESTREL-9"}
        u2 = {"role": "user", "content": "@@stream_until_cancel T2"}
        pool1 = pool_mod.ACPSessionPool()
        try:
            c1 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool1)
            a1 = {"role": "assistant", "content": _complete(c1, [SYSTEM, u1], sid)}
            p2 = {"role": "assistant", "content": _interrupt_after_text(c1, [SYSTEM, u1, a1, u2], sid)}
            _wait_idle(pool1, key)
        finally:
            pool1.shutdown_all_sync()

        rec = session_store.SessionStore(hermes_home).load(*key)
        assert rec is not None
        assert rec.committed_history_count == 2
        assert rec.interrupted_prefix_count == 3

        pool2 = pool_mod.ACPSessionPool()
        try:
            c2 = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool2)
            u3 = {"role": "user", "content": "After restart RESTART_DELTA"}
            t3 = _complete(c2, [SYSTEM, u1, a1, u2, p2, u3], sid)
            assert "sid=fake-sess-1,turn=3" in t3
            assert "RESTART_DELTA" in t3
            assert NOTE in t3
            assert "KESTREL-9" not in t3
            log2 = fake["read_log"]()
            methods2 = [m.get("method") for m in log2 if "method" in m]
            assert "session/resume" in methods2
            assert "session/new" not in methods2
            rec3 = session_store.SessionStore(hermes_home).load(*key)
            assert rec3 is not None
            assert rec3.committed_history_count == 6
            assert rec3.interrupted_prefix_count == 0
        finally:
            pool2.shutdown_all_sync()

    def test_v031_store_file_migrates_in_place_with_strict_permissions(
        self,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        hermes_home = isolated_hermes_env["hermes_home"]
        store = session_store.SessionStore(hermes_home)
        store.db_dir.mkdir(parents=True)
        now = time.time()
        # The exact v0.3.1 schema (no interrupted_* columns).
        conn = sqlite3.connect(str(store.db_path))
        try:
            conn.executescript(
                """
                CREATE TABLE acp_sessions (
                    home_key TEXT NOT NULL, session_id TEXT NOT NULL,
                    acp_session_id TEXT NOT NULL, binary TEXT NOT NULL,
                    gemini_dir TEXT NOT NULL, cwd TEXT NOT NULL, config_fp TEXT NOT NULL,
                    system_prompt_fp TEXT NOT NULL, committed_history_count INTEGER NOT NULL,
                    committed_transcript_fp TEXT NOT NULL,
                    committed_last_assistant_fp TEXT NOT NULL,
                    created_at REAL NOT NULL, last_used_at REAL NOT NULL,
                    PRIMARY KEY (home_key, session_id)
                );
                CREATE INDEX idx_acp_sessions_home_last_used ON acp_sessions (home_key, last_used_at);
                """
            )
            conn.execute(
                "INSERT INTO acp_sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("home-a", "sess-old", "acp-old", "/usr/bin/agy", "", "/tmp/w", "cfg", "sys",
                 2, "tx", "asst", now, now),
            )
            conn.commit()
        finally:
            conn.close()

        old = store.load("home-a", "sess-old")
        assert old is not None
        assert old.acp_session_id == "acp-old"
        assert old.committed_history_count == 2
        assert old.interrupted_prefix_count == 0
        assert old.interrupted_prefix_fp == old.interrupted_user_fp == old.interrupted_partial_fp == ""

        conn = sqlite3.connect(str(store.db_path))
        try:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(acp_sessions)")}
        finally:
            conn.close()
        assert {
            "interrupted_prefix_count", "interrupted_prefix_fp",
            "interrupted_user_fp", "interrupted_partial_fp",
        } <= cols

        store.save(session_store.SessionRecord(
            home_key="home-a", session_id="sess-old", acp_session_id="acp-old",
            binary="/usr/bin/agy", gemini_dir="", cwd="/tmp/w", config_fp="cfg",
            system_prompt_fp="sys", committed_history_count=2, committed_transcript_fp="tx",
            committed_last_assistant_fp="asst", created_at=now, last_used_at=now,
            interrupted_prefix_count=3, interrupted_prefix_fp="p" * 64,
            interrupted_user_fp="u" * 64, interrupted_partial_fp="a" * 64,
        ))
        # A second store instance (another process) reads the pending state back.
        again = session_store.SessionStore(hermes_home).load("home-a", "sess-old")
        assert again is not None
        assert again.interrupted_prefix_count == 3
        assert again.interrupted_prefix_fp == "p" * 64
        assert again.interrupted_user_fp == "u" * 64
        assert again.interrupted_partial_fp == "a" * 64
        if os.name != "nt":
            assert (store.db_dir.stat().st_mode & 0o777) == 0o700
            assert (store.db_path.stat().st_mode & 0o777) == 0o600


@pytest.mark.live_agy
class TestLiveAgyInterruptKeepsSession:
    def test_live_agy_stop_then_followup_reuses_same_session_coherently(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")
        # Let real `agy` use the OS user's Antigravity login while HERMES_HOME stays isolated.
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)

        work_dir = isolated_hermes_env["tmp_path"] / "live-interrupt-workspace"
        work_dir.mkdir(parents=True, exist_ok=True)
        sid = "live-interrupt-resume"
        common: dict[str, Any] = {
            "model": "gemini-4-hydrogen",
            "_acp_session_id": sid,
            "_acp_cwd": str(work_dir),
            "_acp_reasoning_config": {"effort": "low"},
        }
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(pool=pool)
            u1 = {"role": "user", "content": "Remember the code word HERON-5 and reply OK."}
            r1 = client.chat.completions.create(messages=[u1], stream=False, **common)
            a1 = {"role": "assistant", "content": r1.choices[0].message.content}
            assert a1["content"]
            first = list(pool._sessions.values())
            assert len(first) == 1
            acp_sid = first[0].acp_session_id
            pid = first[0].acp.proc.pid

            u2 = {"role": "user", "content": "Count slowly from 1 to 200 with a short note on each number."}
            stream = client.chat.completions.create(messages=[u1, a1, u2], stream=True, **common)
            seen: list[str] = []
            t_cancel = 0.0
            with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                for chunk in stream:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                    if delta:
                        seen.append(delta)
                        if len(seen) >= 3 and not t_cancel:
                            t_cancel = time.monotonic()
                            client.cancel()
            partial = "".join(seen)
            assert partial

            u3 = {
                "role": "user",
                "content": (
                    "Stop counting. In one short line: what was the code word, and what number "
                    "had I asked you to count up to?"
                ),
            }
            r3 = client.chat.completions.create(
                messages=[u1, a1, u2, {"role": "assistant", "content": partial}, u3],
                stream=False,
                **common,
            )
            text3 = str(r3.choices[0].message.content)
            assert "HERON-5" in text3.upper(), text3
            assert "200" in text3, text3

            after = list(pool._sessions.values())
            assert len(after) == 1
            assert after[0].acp_session_id == acp_sid, "must reuse the same agy session"
            assert after[0].acp.proc.pid == pid
            assert after[0].committed_history_count == 6
            assert not after[0].has_pending_interrupt
        finally:
            pool.shutdown_all_sync()

    def test_live_agy_redirect_before_dispatch_reuses_session_with_unsent_context(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)

        work_dir = isolated_hermes_env["tmp_path"] / "live-predispatch-workspace"
        work_dir.mkdir(parents=True, exist_ok=True)
        sid = "live-predispatch-redirect"
        common: dict[str, Any] = {
            "model": "gemini-4-hydrogen",
            "_acp_session_id": sid,
            "_acp_cwd": str(work_dir),
            "_acp_reasoning_config": {"effort": "low"},
        }
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(pool=pool)
            armed = _cancel_turns_in_set_mode(client, monkeypatch)
            u1 = {"role": "user", "content": "Remember the code word HERON-5 and reply OK."}
            r1 = client.chat.completions.create(messages=[u1], stream=False, **common)
            a1 = {"role": "assistant", "content": r1.choices[0].message.content}
            assert a1["content"]
            first = list(pool._sessions.values())
            assert len(first) == 1
            acp_sid = first[0].acp_session_id
            pid = first[0].acp.proc.pid

            # Redirected during set-up: session/prompt is never sent for u2.
            u2 = {"role": "user", "content": "Count slowly from 1 to 200 with a short note on each number."}
            armed.set()
            try:
                with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
                    client.chat.completions.create(messages=[u1, a1, u2], stream=False, **common)
            finally:
                armed.clear()

            u3 = {
                "role": "user",
                "content": (
                    "Don't do that. In one short line: what was the code word, and what number "
                    "had I asked you to count up to?"
                ),
            }
            r3 = client.chat.completions.create(
                messages=[u1, a1, u2, PLACEHOLDER, u3],
                stream=False,
                **common,
            )
            text3 = str(r3.choices[0].message.content)
            assert "HERON-5" in text3.upper(), text3
            assert "200" in text3, text3

            after = list(pool._sessions.values())
            assert len(after) == 1
            assert after[0].acp_session_id == acp_sid, "must reuse the same agy session"
            assert after[0].acp.proc.pid == pid
            assert after[0].committed_history_count == 6
        finally:
            pool.shutdown_all_sync()
