"""Native mid-turn ``/busy steer`` on ``agy >= 1.5.0``: a steer is another ``session/prompt``.

agy 1.5.x steers a running turn with a concurrent ``session/prompt`` on the same session
(verified live on 1.5.30): the running prompt is answered ``end_turn`` with no usage at once,
the current step finishes streaming, and the turn carries on under the new prompt, whose
response reports the whole turn's usage. The plugin drains Hermes's ``_pending_steer`` into
such a prompt (never ``session/cancel``), keeps the session for the next turn, requeues steer
text agy never accepted, and on ``agy < 1.5.0`` leaves the steer for Hermes's post-turn
``leftover_steer`` delivery.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
import json
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import pytest

from agent.interrupt_control import InterruptControlMixin
import acp_protocol
import client as acp_client_mod
import config as plugin_config
import session_pool as pool_mod
import session_store

MODEL = "gemini-4-neon"
SYSTEM = {"role": "system", "content": "Mid-turn steer test system prompt."}
PLUGIN_ROOT = Path(__file__).resolve().parent.parent


class _SteerAgent(InterruptControlMixin):
    """The slice of Hermes's ``AIAgent`` the plugin reads: real ``steer`` / drain / requeue."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self._interrupt_requested = False
        self._pending_steer: str | None = None
        self._pending_steer_lock = threading.Lock()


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


def _events(fake: dict[str, Any], event: str) -> list[dict[str, Any]]:
    return [m for m in fake["read_log"]() if m.get("_event") == event]


def _prompt_text(msg: dict[str, Any]) -> str:
    return "\n".join(
        str(b.get("text") or "")
        for b in msg["params"]["prompt"]
        if isinstance(b, dict) and b.get("type") == "text"
    )


def _complete(client: Any, messages: list[dict[str, Any]], sid: str) -> str:
    resp = client.chat.completions.create(model=MODEL, messages=messages, stream=False, _acp_session_id=sid)
    return str(resp.choices[0].message.content)


Step = tuple[str, Callable[[], Any]]


def _stream(client: Any, messages: list[dict[str, Any]], sid: str, steps: list[Step]) -> tuple[str, Any]:
    """Stream a turn; run each step's action once its marker has streamed. Returns (deltas, completion)."""
    stream = client.chat.completions.create(model=MODEL, messages=messages, stream=True, _acp_session_id=sid)
    seen: list[str] = []
    pending = list(steps)
    final = None
    for chunk in stream:
        delta = chunk.choices[0].delta.content if chunk.choices else None
        if delta:
            seen.append(delta)
        if getattr(chunk, "_response", None) is not None:
            final = chunk._response
        while pending and pending[0][0] in "".join(seen):
            pending.pop(0)[1]()
    assert not pending, f"steps never ran: {[marker for marker, _ in pending]}"
    return "".join(seen), final


@pytest.fixture
def pool() -> Any:
    p = pool_mod.ACPSessionPool()
    try:
        yield p
    finally:
        p.shutdown_all_sync()


@pytest.fixture
def steer_agent(monkeypatch: pytest.MonkeyPatch) -> Callable[[str], _SteerAgent]:
    def _make(sid: str) -> _SteerAgent:
        agent = _SteerAgent(sid)
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent)
        return agent

    return _make


class TestPromptSteer:
    def test_single_steer_sends_second_prompt_without_cancel_and_turn2_reuses_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-single")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-single"
        key = _key(hermes_home, sid)
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "@@steerable A"}
        streamed, final = _stream(
            client, [SYSTEM, u1], sid, [("A-1 ", lambda: agent.steer("Switch to plan B STEER_ONE"))]
        )
        content = final.choices[0].message.content
        assert streamed == content, "streamed deltas and message.content must match"
        assert content.startswith("A-0 A-1 ")
        assert content.endswith("\n\nSTEERED[sid=fake-sess-1,turn=1,segment=1]: Switch to plan B STEER_ONE")
        assert final.choices[0].finish_reason == "stop"
        assert agent._pending_steer is None, "the steer was delivered inside the turn"

        prompts = _methods(fake, "session/prompt")
        assert [_prompt_text(p) for p in prompts[1:]] == ["Switch to plan B STEER_ONE"]
        assert prompts[1]["params"]["sessionId"] == prompts[0]["params"]["sessionId"]
        assert _methods(fake, "session/cancel") == []
        assert [e["rid"] for e in _events(fake, "steer_superseded")] == [prompts[0]["id"]]

        pooled = _wait_idle(pool, key)
        assert pooled.needs_reset is False
        assert pooled.committed_history_count == 2
        a1 = {"role": "assistant", "content": content}
        assert pooled.committed_last_assistant_fp == pool_mod.fingerprint_assistant_text(content)
        assert pooled.committed_transcript_fp == session_store.transcript_fingerprint([u1, a1])

        u2 = {"role": "user", "content": "Next ask AFTER_STEER"}
        t2 = _complete(client, [SYSTEM, u1, a1, u2], sid)
        assert "sid=fake-sess-1,turn=2" in t2
        last_prompt = _prompt_text(_methods(fake, "session/prompt")[-1])
        assert "AFTER_STEER" in last_prompt
        assert "STEER_ONE" not in last_prompt and "@@steerable" not in last_prompt, "no reseed"
        assert len(_methods(fake, "session/new")) == 1
        assert _wait_idle(pool, key) is pooled
        assert pooled.committed_history_count == 4

    def test_chained_double_steer_follows_the_newest_prompt(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-chain")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-chain"
        key = _key(hermes_home, sid)
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "@@steerable A"}
        streamed, final = _stream(
            client,
            [SYSTEM, u1],
            sid,
            [
                ("A-1 ", lambda: agent.steer("@@steerable B")),
                ("B-1 ", lambda: agent.steer("Final answer STEER_TWO")),
            ],
        )
        content = final.choices[0].message.content
        assert streamed == content
        assert "A-0 " in content and "B-0 " in content
        assert content.endswith("\n\nSTEERED[sid=fake-sess-1,turn=1,segment=2]: Final answer STEER_TWO")

        prompts = _methods(fake, "session/prompt")
        assert [_prompt_text(p) for p in prompts[1:]] == ["@@steerable B", "Final answer STEER_TWO"]
        assert _methods(fake, "session/cancel") == []
        assert [e["rid"] for e in _events(fake, "steer_superseded")] == [prompts[0]["id"], prompts[1]["id"]]

        a1 = {"role": "assistant", "content": content}
        t2 = _complete(client, [SYSTEM, u1, a1, {"role": "user", "content": "Then CHAIN_T2"}], sid)
        assert "sid=fake-sess-1,turn=2" in t2
        assert len(_methods(fake, "session/new")) == 1
        assert _wait_idle(pool, key).committed_history_count == 4

    def test_old_agy_never_drains_pending_steer(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-legacy", extra_flags=["--version=1.4.0"])
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-legacy"
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        assert agent.steer("LEFTOVER_FOR_HERMES")
        text = _complete(client, [SYSTEM, {"role": "user", "content": "@@slow 0.8"}], sid)
        assert "SLOW_DONE" in text
        assert agent._pending_steer == "LEFTOVER_FOR_HERMES", "left for Hermes's post-turn leftover_steer"
        assert len(_methods(fake, "session/prompt")) == 1
        pooled = _wait_idle(pool, _key(hermes_home, sid))
        assert pooled.acp.supports_prompt_steer is False

    @pytest.mark.parametrize(
        ("version", "expected"),
        [
            ("1.5.30", True),
            ("1.5.0", True),
            ("2.0.1", True),
            ("1.4.9", False),
            ("1.5", False),
            ("dev", False),
            (None, False),
        ],
    )
    def test_prompt_steer_version_gate(self, version: str | None, expected: bool) -> None:
        sess = acp_protocol.ACPSession("agy")
        sess.agent_info = {} if version is None else {"version": version}
        assert sess.supports_prompt_steer is expected

    def test_refused_steer_is_requeued_and_turn_completes(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-reject")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-reject"
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "@@steerable A 30"}
        _, final = _stream(client, [SYSTEM, u1], sid, [("A-1 ", lambda: agent.steer("@@reject_steer REQUEUE_ME"))])
        content = final.choices[0].message.content
        assert content.rstrip().endswith("A-29")
        assert "STEERED" not in content
        # Exactly one attempt: a refused steer is not re-sent every poll.
        assert len(_methods(fake, "session/prompt")) == 2
        assert _methods(fake, "session/cancel") == []
        # Hermes's turn finalizer delivers the requeued text as the next turn.
        assert agent._drain_leftover_steer() == "@@reject_steer REQUEUE_ME"
        assert _wait_idle(pool, _key(hermes_home, sid)).committed_history_count == 2

    def test_failed_steer_send_is_requeued(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        orig_send = acp_protocol.ACPSession._send
        attempts: list[Any] = []

        async def _flaky_send(self_sess: Any, payload: Any) -> None:
            if payload.get("method") == "session/prompt" and "SEND_FAIL" in json.dumps(payload.get("params")):
                attempts.append(payload["id"])
                raise acp_protocol.ACPError("Antigravity process is not running", status_code=503)
            await orig_send(self_sess, payload)

        monkeypatch.setattr(acp_protocol.ACPSession, "_send", _flaky_send)
        fake = make_fake_agy(name="agy-steer-sendfail")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-sendfail"
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "@@steerable A 30"}
        _, final = _stream(client, [SYSTEM, u1], sid, [("A-1 ", lambda: agent.steer("SEND_FAIL keep me"))])
        assert final.choices[0].message.content.rstrip().endswith("A-29")
        assert len(attempts) == 1, "drained and tried once, never re-sent every poll"
        assert len(_methods(fake, "session/prompt")) == 1
        assert agent._pending_steer == "SEND_FAIL keep me"
        assert _wait_idle(pool, _key(hermes_home, sid)).needs_reset is False

    def test_stop_after_steer_cancels_steered_prompt_and_keeps_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-stop")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-stop"
        key = _key(hermes_home, sid)
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        u1 = {"role": "user", "content": "@@steerable A"}
        seen: list[str] = []
        steps: list[Step] = [("A-1 ", lambda: agent.steer("@@steerable B")), ("B-1 ", client.cancel)]
        stream = client.chat.completions.create(model=MODEL, messages=[SYSTEM, u1], stream=True, _acp_session_id=sid)
        with pytest.raises(acp_client_mod.AntigravityTurnCancelled):
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    seen.append(delta)
                while steps and steps[0][0] in "".join(seen):
                    steps.pop(0)[1]()
        partial = "".join(seen)

        pooled = _wait_idle(pool, key)
        assert pooled.acp.is_alive
        assert pooled.needs_reset is False
        assert pooled.has_pending_interrupt
        assert len(_methods(fake, "session/cancel")) == 1
        assert len(_methods(fake, "session/prompt")) == 2

        u2 = {"role": "user", "content": "After stop AFTER_STOP"}
        t2 = _complete(client, [SYSTEM, u1, {"role": "assistant", "content": partial}, u2], sid)
        assert "sid=fake-sess-1,turn=2" in t2
        assert len(_methods(fake, "session/new")) == 1
        assert _wait_idle(pool, key) is pooled

    def test_stop_after_steer_against_ignored_cancel_expires_grace_and_resets(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(acp_protocol, "CANCEL_GRACE_SECONDS", 0.5)
        results: list[acp_protocol.TurnResult] = []
        orig_prompt = acp_protocol.ACPSession.prompt

        async def _recording_prompt(self_sess: Any, *args: Any, **kwargs: Any) -> acp_protocol.TurnResult:
            res = await orig_prompt(self_sess, *args, **kwargs)
            results.append(res)
            return res

        monkeypatch.setattr(acp_protocol.ACPSession, "prompt", _recording_prompt)
        fake = make_fake_agy(name="agy-steer-grace")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-grace"
        key = _key(hermes_home, sid)
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        def _stop() -> None:
            agent._interrupt_requested = True

        steps: list[Step] = [("A-1 ", lambda: agent.steer("@@steerable B deaf")), ("B-1 ", _stop)]
        seen: list[str] = []
        stream = client.chat.completions.create(
            model=MODEL, messages=[SYSTEM, {"role": "user", "content": "@@steerable A"}], stream=True, _acp_session_id=sid
        )
        with pytest.raises(InterruptedError):
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    seen.append(delta)
                while steps and steps[0][0] in "".join(seen):
                    steps.pop(0)[1]()

        _wait_until(lambda: key not in pool.list_session_keys(), timeout=8.0)
        assert results and results[-1].cancel_grace_expired is True
        assert results[-1].interrupted is True
        assert session_store.SessionStore(hermes_home).load(*key) is None

    def test_steered_usage_sums_prompts_once_and_keeps_latest_context_fill(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-usage")
        sid = "sess-steer-usage"
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        _, final = _stream(
            client,
            [SYSTEM, {"role": "user", "content": "@@steerable A"}],
            sid,
            [("A-1 ", lambda: agent.steer("Wrap up USAGE"))],
        )
        usage = final.usage
        # Fake agy (like live 1.5.30): the superseded prompt reports nothing, the last one the
        # whole turn: input 5000 + 5200, output 20 + 10; context fill is the last step's 5210.
        assert usage.prompt_tokens == 10200
        assert usage.completion_tokens == 30
        assert usage.total_tokens == 10230
        assert usage.completion_tokens_details.reasoning_tokens == 6
        assert usage.initial_prompt_tokens == 5210 - 30, "context fill, not the summed input"
        assert usage.context_window == 1048576

    def test_sum_segment_usage_adds_counters_and_skips_context_fill(self) -> None:
        superseded: dict[str, Any] = {}
        natural = {"inputTokens": 400, "outputTokens": 30, "thoughtTokens": 5, "totalTokens": 430, "used": 430}
        steered = {"input_tokens": 900, "outputTokens": 12, "cachedReadTokens": 300, "totalTokens": 912, "size": 9}
        assert acp_protocol.sum_segment_usage([superseded, steered]) == {
            "inputTokens": 900,
            "outputTokens": 12,
            "cachedReadTokens": 300,
            "totalTokens": 912,
        }
        assert acp_protocol.sum_segment_usage([natural, steered]) == {
            "inputTokens": 1300,
            "outputTokens": 42,
            "cachedReadTokens": 300,
            "thoughtTokens": 5,
            "totalTokens": 1342,
        }


async def _session_steer_turn(
    binary: str, cwd: Path, prompt: str, steer_text: str, *, after: str = "A-1 "
) -> tuple[acp_protocol.TurnResult, list[str]]:
    """One ACPSession turn that steers once with *steer_text* after *after* streamed."""
    seen: list[str] = []
    requeued: list[str] = []
    pending = [steer_text]

    def _poll() -> str | None:
        return pending.pop() if pending and after in "".join(seen) else None

    session = acp_protocol.ACPSession(binary, plugin_config.PluginSettings(), cwd=cwd)
    try:
        await session.open(cwd=cwd)
        await session.start_session(cwd=cwd, mcp_servers=[])
        result = await session.prompt(
            [{"type": "text", "text": prompt}],
            callbacks=acp_protocol.TurnCallbacks(on_text_delta=seen.append),
            steer_poll=_poll,
            on_steer_requeue=requeued.append,
        )
        return result, requeued
    finally:
        await session.close()


class TestSteerReviewFixes:
    def test_second_steer_waits_until_agy_acknowledges_the_first(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-gate")
        sid = "sess-steer-gate"
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        def _second_steer() -> None:
            _wait_until(lambda: len(_methods(fake, "session/prompt")) == 2)
            assert agent.steer("Final answer GATED_TWO")

        _, final = _stream(
            client,
            [SYSTEM, {"role": "user", "content": "@@steerable A 200"}],
            sid,
            [("A-1 ", lambda: agent.steer("@@steerable B 200 @@slow_ack 0.8")), ("A-2 ", _second_steer)],
        )
        content = final.choices[0].message.content
        assert content.endswith("\n\nSTEERED[sid=fake-sess-1,turn=1,segment=2]: Final answer GATED_TWO")
        log = fake["read_log"]()
        prompts = [m for m in log if m.get("method") == "session/prompt"]
        assert [_prompt_text(p) for p in prompts[1:]] == ["@@steerable B 200 @@slow_ack 0.8", "Final answer GATED_TWO"]
        ack = next(
            i for i, m in enumerate(log) if m.get("_event") == "steer_superseded" and m["rid"] == prompts[0]["id"]
        )
        assert ack < log.index(prompts[2]), "the second steer went out only after agy settled the first prompt"
        assert _methods(fake, "session/cancel") == []

    def test_refused_steer_with_a_buffered_second_steer_keeps_the_first_prompt(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-gate-reject")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-steer-gate-reject"
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        def _second_steer() -> None:
            _wait_until(lambda: len(_methods(fake, "session/prompt")) == 2)
            assert agent.steer("BUFFERED_TWO")

        _, final = _stream(
            client,
            [SYSTEM, {"role": "user", "content": "@@steerable A 60"}],
            sid,
            [("A-1 ", lambda: agent.steer("@@reject_steer @@slow_ack 0.6 REFUSED_ONE")), ("A-2 ", _second_steer)],
        )
        content = final.choices[0].message.content
        assert content.rstrip().endswith("A-59"), "the first prompt ran to its end"
        assert "STEERED" not in content
        assert len(_methods(fake, "session/prompt")) == 2, "the buffered steer never went out"
        assert _methods(fake, "session/cancel") == []
        leftover = agent._drain_leftover_steer() or ""
        assert "REFUSED_ONE" in leftover and "BUFFERED_TWO" in leftover
        assert _wait_idle(pool, _key(hermes_home, sid)).committed_history_count == 2

    def test_pre_output_crash_retry_requeues_the_drained_steer(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        pool: pool_mod.ACPSessionPool,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        fake = make_fake_agy(name="agy-steer-crash")
        flag = isolated_hermes_env["tmp_path"] / "crash-on-steer.flag"
        sid = "sess-steer-crash"
        agent = steer_agent(sid)
        client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)

        assert agent.steer("Carry on RETRY_STEER")
        u1 = {"role": "user", "content": f"@@crash_once_after_steer {flag} @@steerable R 40"}
        content = _complete(client, [SYSTEM, u1], sid)
        assert flag.is_file(), "attempt 0 drained the steer, sent it, and agy crashed before output"
        assert content.startswith("R-0 ")
        assert content.endswith("]: Carry on RETRY_STEER"), "attempt 1 delivered the requeued steer"
        assert agent._pending_steer is None
        # The log holds the retry's process only: one prompt, then the steer once.
        prompts = _methods(fake, "session/prompt")
        assert [_prompt_text(p) for p in prompts[1:]] == ["Carry on RETRY_STEER"]

    def test_newer_usage_update_context_fill_beats_an_earlier_prompt_response(
        self, make_fake_agy: Any, tmp_path: Path
    ) -> None:
        fake = make_fake_agy(name="agy-steer-fill")
        result, requeued = asyncio.run(
            _session_steer_turn(str(fake["binary"]), tmp_path, "@@steerable A 40", "@@ack_usage Wrap up FILL")
        )
        assert requeued == []
        assert result.text.endswith("]: @@ack_usage Wrap up FILL")
        usage = result.usage or {}
        # rpc1 answered with used 430; rpc2 streamed usage_update used 5210 and its response has none.
        assert usage["used"] == 5210
        assert usage["inputTokens"] == 400 + 5000 + 5200, "token counters still add every prompt"
        assert usage["outputTokens"] == 30 + 20 + 10


def _install_plugin_symlink(hermes_home: Path) -> None:
    import providers

    dest = hermes_home / "plugins" / "model-providers" / "antigravity-acp"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        dest.symlink_to(PLUGIN_ROOT)
    providers.refresh_bound_home()


class TestRealAIAgentSteer:
    def test_real_aiagent_steer_is_drained_into_the_running_turn(
        self,
        isolated_hermes_env: dict[str, Path],
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from run_agent import AIAgent

        hermes_home = isolated_hermes_env["hermes_home"]
        fake = make_fake_agy(name="agy-steer-aiagent")
        monkeypatch.setenv("HERMES_ANTIGRAVITY_ACP_COMMAND", str(fake["binary"]))
        _install_plugin_symlink(hermes_home)

        agent = AIAgent(
            provider="antigravity-acp",
            model="gemini-4-neon",
            session_id="sess-steer-aiagent",
            quiet_mode=True,
            skip_memory=True,
            skip_context_files=True,
            skip_background_review=True,
        )
        chunks: list[str] = []
        accepted: list[bool] = []

        def _on_delta(delta: str) -> None:
            chunks.append(delta)
            if not accepted and "A-1 " in "".join(chunks):
                accepted.append(agent.steer("Use plan B AIAGENT_STEER"))

        res1 = agent.run_conversation("@@steerable A", stream_callback=_on_delta)
        assert accepted == [True]
        final1 = res1.get("final_response") or ""
        assert final1.startswith("A-0 ")
        assert "STEERED[sid=fake-sess-1,turn=1,segment=1]: Use plan B AIAGENT_STEER" in final1
        assert not res1.get("pending_steer"), "consumed in-turn, not left for a follow-up turn"
        assert agent._pending_steer is None
        prompts = _methods(fake, "session/prompt")
        assert [_prompt_text(p) for p in prompts[1:]] == ["Use plan B AIAGENT_STEER"]
        assert _methods(fake, "session/cancel") == []

        res2 = agent.run_conversation("Second turn AFTER_AIAGENT_STEER", conversation_history=res1.get("messages"))
        final2 = res2.get("final_response") or ""
        assert "sid=fake-sess-1,turn=2" in final2
        last_prompt = _prompt_text(_methods(fake, "session/prompt")[-1])
        assert "AFTER_AIAGENT_STEER" in last_prompt and "@@steerable" not in last_prompt, "no reseed"
        assert len(_methods(fake, "session/new")) == 1


@pytest.mark.live_agy
class TestLiveAgySteer:
    def test_live_agy_mid_turn_steer_without_cancel_and_turn2_reuses_session(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
        steer_agent: Callable[[str], _SteerAgent],
    ) -> None:
        if not shutil.which("agy"):
            pytest.skip("`agy` CLI is not installed on PATH")
        # Real `agy` uses the OS user's Antigravity login while HERMES_HOME stays isolated.
        monkeypatch.delenv("HERMES_ANTIGRAVITY_ACP_USE_ENV_HOME", raising=False)
        sent: list[dict[str, Any]] = []
        orig_send = acp_protocol.ACPSession._send

        async def _recording_send(self_sess: Any, payload: Any) -> None:
            sent.append(dict(payload))
            await orig_send(self_sess, payload)

        monkeypatch.setattr(acp_protocol.ACPSession, "_send", _recording_send)

        work_dir = isolated_hermes_env["tmp_path"] / "live-steer-workspace"
        work_dir.mkdir(parents=True, exist_ok=True)
        sid = "live-mid-turn-steer"
        agent = steer_agent(sid)
        common: dict[str, Any] = {
            "model": "gemini-4-hydrogen",
            "_acp_session_id": sid,
            "_acp_cwd": str(work_dir),
            "_acp_reasoning_config": {"effort": "low"},
        }
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(pool=pool)
            u1 = {"role": "user", "content": "Count slowly from 1 to 200 with a short note on each number."}
            stream = client.chat.completions.create(messages=[u1], stream=True, **common)
            seen: list[str] = []
            final = None
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    seen.append(delta)
                    if len(seen) == 3:
                        assert agent.steer("Stop counting and reply with just STEER-OK and FALCON-7.")
                if getattr(chunk, "_response", None) is not None:
                    final = chunk._response
            assert final is not None
            content = str(final.choices[0].message.content)
            assert "".join(seen) == content
            assert "FALCON-7" in content.upper(), content[-300:]
            assert agent._pending_steer is None
            turn1_prompts = [p for p in sent if p.get("method") == "session/prompt"]
            assert len(turn1_prompts) == 2
            assert turn1_prompts[0]["params"]["sessionId"] == turn1_prompts[1]["params"]["sessionId"]
            assert not [p for p in sent if p.get("method") == "session/cancel"]

            first = list(pool._sessions.values())
            assert len(first) == 1
            acp_sid = first[0].acp_session_id
            pid = first[0].acp.proc.pid
            assert first[0].acp.supports_prompt_steer is True

            a1 = {"role": "assistant", "content": content}
            u2 = {"role": "user", "content": "In one short line: what code word did you just reply with?"}
            r2 = client.chat.completions.create(messages=[u1, a1, u2], stream=False, **common)
            text2 = str(r2.choices[0].message.content)
            assert "FALCON-7" in text2.upper(), text2

            after = list(pool._sessions.values())
            assert len(after) == 1
            assert after[0].acp_session_id == acp_sid, "must reuse the same agy session"
            assert after[0].acp.proc.pid == pid
            assert after[0].committed_history_count == 4
            last_prompt = [p for p in sent if p.get("method") == "session/prompt"][-1]
            assert "Count slowly" not in json.dumps(last_prompt["params"]["prompt"]), "no reseed"
        finally:
            pool.shutdown_all_sync()
