"""Post-settle hold: background commands, scheduled wakes and subagents that outlive a prompt.

Like T3 Code's Antigravity adapter (``enablePostSettleContinuation``,
``deferFinalizeForBackgroundWork``, ``replyEndsWithUsageUpdate``, ``postSettleCommandHold``):
when ``session/prompt`` answers ``end_turn`` while a non-daemon command, a ``schedule`` wake or a
subagent it started still runs, agy goes on with it and replies by itself, permission requests
included. The turn and its handlers stay open until those tools end and agy's own reply ends
with its ``usage_update`` (or a quiet timeout), up to a hard cap. Turns with no such tool end at
once. Driven against ``tests/fake_agy.py`` (``@@bg_tool``).
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
import logging
from pathlib import Path
import time
from typing import Any

import pytest

import acp_protocol
import client as acp_client_mod
import config as plugin_config
import session_pool as pool_mod
import session_store

MODEL = "gemini-4-neon"
SYSTEM = {"role": "system", "content": "Post-settle hold test system prompt."}


class _Run:
    """What one ACPSession turn streamed and how long ``prompt()`` took."""

    def __init__(self) -> None:
        self.deltas: list[str] = []
        self.delta_at: list[tuple[float, str]] = []
        self.permissions: list[dict[str, Any]] = []
        self.result: acp_protocol.TurnResult | None = None
        self.error: BaseException | None = None
        self.elapsed = 0.0
        self.returned_at = 0.0
        self.followup: acp_protocol.TurnResult | None = None

    @property
    def text(self) -> str:
        return "".join(self.deltas)

    def first_delta_at(self, needle: str) -> float:
        return next(at for at, delta in self.delta_at if needle in delta)


async def _run_turn(
    binary: str,
    cwd: Path,
    prompt: str,
    *,
    steer_poll: Callable[[_Run], str | None] | None = None,
    cancel_when: Callable[[_Run], bool] | None = None,
    followup: str | None = None,
) -> _Run:
    run = _Run()

    async def _approve(call: dict[str, Any], options: list[dict[str, Any]]) -> str:
        run.permissions.append(call)
        await asyncio.sleep(0.1)  # the user takes a moment
        return "allow_once"

    def _on_delta(text: str) -> None:
        run.deltas.append(text)
        run.delta_at.append((time.monotonic(), text))

    session = acp_protocol.ACPSession(
        binary, plugin_config.PluginSettings(), cwd=cwd, interactive_permission=_approve
    )
    try:
        await session.open(cwd=cwd)
        await session.start_session(cwd=cwd, mcp_servers=[])
        started = time.monotonic()
        try:
            run.result = await session.prompt(
                [{"type": "text", "text": prompt}],
                callbacks=acp_protocol.TurnCallbacks(on_text_delta=_on_delta),
                cancel_check=(lambda: cancel_when(run)) if cancel_when is not None else None,
                steer_poll=(lambda: steer_poll(run)) if steer_poll is not None else None,
            )
        except BaseException as exc:  # noqa: BLE001
            run.error = exc
        run.returned_at = time.monotonic()
        run.elapsed = run.returned_at - started
        if followup is not None and run.error is None:
            session.prepare_for_turn()
            run.followup = await session.prompt([{"type": "text", "text": followup}])
        return run
    finally:
        await session.close()


def _after_started(run: _Run, delay: float) -> bool:
    """True once ``STARTED `` streamed more than *delay* seconds ago (the prompt has ended)."""
    return any("STARTED" in d for _, d in run.delta_at) and time.monotonic() - run.first_delta_at("STARTED") > delay


def _methods(fake: dict[str, Any], method: str) -> list[dict[str, Any]]:
    return [m for m in fake["read_log"]() if m.get("method") == method]


def _prompt_text(msg: dict[str, Any]) -> str:
    return "\n".join(
        str(b.get("text") or "") for b in msg["params"]["prompt"] if isinstance(b, dict) and b.get("type") == "text"
    )


@pytest.fixture
def slow_quiet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Long quiet timers and cap: a turn that wrongly holds takes far longer than the asserts allow."""
    monkeypatch.setattr(acp_protocol, "POST_SETTLE_QUIET_SECONDS", 30.0)
    monkeypatch.setattr(acp_protocol, "POST_SETTLE_REPLY_GRACE_SECONDS", 30.0)
    monkeypatch.setattr(acp_protocol, "POST_SETTLE_HOLD_MAX_SECONDS", 60.0)


@pytest.fixture
def fast_grace(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(acp_protocol, "POST_SETTLE_REPLY_GRACE_SECONDS", 0.3)
    monkeypatch.setattr(acp_protocol, "POST_SETTLE_QUIET_SECONDS", 3.0)


class TestNoHold:
    # A command that ended before end_turn holds nothing, like a turn with no tool at all.
    @pytest.mark.parametrize("prompt", ["@@silent_command 0.3", "plain reply"])
    def test_turn_with_no_running_background_tool_returns_at_once(
        self, make_fake_agy: Any, tmp_path: Path, slow_quiet: None, prompt: str
    ) -> None:
        fake = make_fake_agy(name="agy-no-hold")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, prompt))
        assert run.error is None and run.result is not None
        assert run.result.stop_reason == "end_turn"
        assert run.elapsed < 2.0, f"no hold expected, took {run.elapsed:.2f}s"

    def test_daemon_command_does_not_hold_the_turn(
        self, make_fake_agy: Any, tmp_path: Path, slow_quiet: None
    ) -> None:
        fake = make_fake_agy(name="agy-daemon-no-hold")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool daemon 0.4 reply"))
        assert run.error is None and run.result is not None
        assert run.result.text == "STARTED "
        assert run.elapsed < 2.0

    @pytest.mark.parametrize(
        ("call", "held"),
        [
            ({"kind": "execute", "rawInput": {"CommandLine": "make"}}, True),
            ({"kind": "execute", "rawInput": {"CommandLine": "npm run dev", "IsDaemon": True}}, False),
            ({"kind": "execute", "rawInput": {"CommandLine": "npm run dev", "isDaemon": True}}, False),
            ({"kind": "other", "title": "Running schedule"}, True),
            ({"name": "schedule"}, True),
            ({"kind": "other", "name": "invoke_subagent"}, True),
            ({"name": "start_subagent"}, True),
            ({"kind": "other", "name": "subagent"}, True),
            ({"kind": "read", "name": "read_file"}, False),
        ],
    )
    def test_which_tools_outlive_their_prompt(self, call: dict[str, Any], held: bool) -> None:
        assert acp_protocol._is_long_running_tool(call) is held


class TestPostSettleHold:
    @pytest.mark.parametrize("tool_kind", ["command", "subagent", "schedule"])
    def test_background_tool_keeps_turn_open_escalates_late_permission_and_streams_reply(
        self, make_fake_agy: Any, tmp_path: Path, fast_grace: None, tool_kind: str
    ) -> None:
        fake = make_fake_agy(name=f"agy-hold-{tool_kind}")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, f"@@bg_tool {tool_kind} 0.6 perm reply"))
        assert run.error is None and run.result is not None
        # The permission asked by the background work after end_turn reached the user and was allowed.
        assert [p.get("toolCallId") for p in run.permissions] == ["bg-perm-1"]
        assert run.result.text == "STARTED BG_REPLY PERM:selected:allow_once"
        assert run.text == run.result.text
        assert run.result.stop_reason == "end_turn" and run.result.interrupted is False
        assert run.result.usage is not None and run.result.usage["used"] == 7777
        bg = next(t for t in run.result.tool_calls if t["id"] == "bg-1")
        assert bg["status"] == "completed"
        # Ends on the short grace after the reply's usage_update, not the 3s no-reply quiet.
        assert run.returned_at - run.first_delta_at("BG_REPLY") < 1.5

    def test_no_reply_after_the_tool_ends_finishes_after_the_quiet_timeout(
        self, make_fake_agy: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(acp_protocol, "POST_SETTLE_QUIET_SECONDS", 0.5)
        fake = make_fake_agy(name="agy-hold-quiet")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 0.4"))
        assert run.error is None and run.result is not None
        assert run.result.text == "STARTED "
        assert 0.8 <= run.elapsed < 3.0
        assert next(t for t in run.result.tool_calls if t["id"] == "bg-1")["status"] == "completed"

    def test_steer_during_hold_sends_a_fresh_prompt_without_cancel(
        self, make_fake_agy: Any, tmp_path: Path, fast_grace: None
    ) -> None:
        fake = make_fake_agy(name="agy-hold-steer")
        pending = ["Status please HOLD_STEER"]

        def _poll(run: _Run) -> str | None:
            return pending.pop() if pending and _after_started(run, 0.3) else None

        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 1.2 reply", steer_poll=_poll))
        assert run.error is None and run.result is not None
        prompts = _methods(fake, "session/prompt")
        assert [_prompt_text(p) for p in prompts[1:]] == ["Status please HOLD_STEER"]
        assert _methods(fake, "session/cancel") == [], "the running command was left alone"
        text = run.result.text
        assert text.startswith("STARTED ")
        assert text.index("ECHO[") < text.index("Status please HOLD_STEER") < text.index("BG_REPLY")
        assert next(t for t in run.result.tool_calls if t["id"] == "bg-1")["status"] == "completed"
        assert run.result.stop_reason == "end_turn" and run.result.interrupted is False

    def test_stop_during_hold_cancels_cleanly_and_the_session_stays_usable(
        self, make_fake_agy: Any, tmp_path: Path, fast_grace: None
    ) -> None:
        fake = make_fake_agy(name="agy-hold-stop")
        run = asyncio.run(
            _run_turn(
                str(fake["binary"]),
                tmp_path,
                "@@bg_tool command 30 reply",
                cancel_when=lambda r: _after_started(r, 0.3),
                followup="After stop FOLLOWUP",
            )
        )
        assert run.error is None and run.result is not None
        assert run.result.interrupted is True and run.result.cancel_grace_expired is False
        assert "BG_REPLY" not in run.result.text
        assert run.elapsed < 3.0
        assert len(_methods(fake, "session/cancel")) == 1
        assert run.followup is not None and "turn=2" in run.followup.text

    def test_hard_cap_ends_a_hold_whose_tool_never_reports_back(
        self, make_fake_agy: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        monkeypatch.setattr(acp_protocol, "POST_SETTLE_HOLD_MAX_SECONDS", 0.8)
        fake = make_fake_agy(name="agy-hold-cap")
        with caplog.at_level(logging.WARNING, logger=acp_protocol.logger.name):
            run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 1 lost"))
        assert run.error is None and run.result is not None
        assert run.result.text == "STARTED "
        assert run.result.stop_reason == "end_turn" and run.result.interrupted is False
        assert 0.8 <= run.elapsed < 3.0
        assert any("reached its" in r.getMessage() for r in caplog.records)

    def test_agy_exiting_during_the_hold_fails_the_turn_without_waiting_for_the_cap(
        self, make_fake_agy: Any, tmp_path: Path, slow_quiet: None
    ) -> None:
        fake = make_fake_agy(name="agy-hold-die")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 0.4 die"))
        assert isinstance(run.error, acp_protocol.ACPError)
        assert "background work" in str(run.error)
        assert run.elapsed < 3.0

    def test_error_step_logged_during_the_hold_is_raised_after_it(
        self, make_fake_agy: Any, tmp_path: Path, fast_grace: None, isolated_hermes_env: dict[str, Path]
    ) -> None:
        # A signed-in agy always has its conversations dir (the session DB is created per prompt).
        (isolated_hermes_env["home"] / ".gemini" / "antigravity-cli" / "conversations").mkdir(parents=True)
        fake = make_fake_agy(name="agy-hold-error")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 0.3 error reply"))
        assert isinstance(run.error, acp_protocol.AntigravityTurnOutcomeError)
        assert "BG_REPLY" in run.text, "the hold ran before the outcome check"


class TestHoldReviewFixes:
    """Regressions from the post-settle hold review (late daemon flag, names, steers, quiet timer)."""

    def test_late_isdaemon_update_does_not_hold(
        self, make_fake_agy: Any, tmp_path: Path, slow_quiet: None
    ) -> None:
        # The execute call's first frame has no rawInput; IsDaemon: True arrives on an update.
        fake = make_fake_agy(name="agy-hold-late-daemon")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool latedaemon 30 lost reply"))
        assert run.error is None and run.result is not None
        assert run.result.text == "STARTED "
        assert run.elapsed < 2.0, f"a daemon must not hold, took {run.elapsed:.2f}s"

    def test_single_frame_tool_named_only_by_toolname_holds(
        self, make_fake_agy: Any, tmp_path: Path, fast_grace: None
    ) -> None:
        fake = make_fake_agy(name="agy-hold-toolname")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool namedsubagent 0.5 reply"))
        assert run.error is None and run.result is not None
        assert run.result.text == "STARTED BG_REPLY"

    @pytest.mark.parametrize("steer", ["@@auth_error HOLD_STEER", "@@reject_prompt 429 HOLD_STEER"])
    def test_hold_steer_auth_or_rate_limit_error_is_raised(
        self, make_fake_agy: Any, tmp_path: Path, slow_quiet: None, steer: str
    ) -> None:
        fake = make_fake_agy(name="agy-hold-steer-error")
        pending = [steer]

        def _poll(run: _Run) -> str | None:
            return pending.pop() if pending and _after_started(run, 0.3) else None

        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 30 reply", steer_poll=_poll))
        assert isinstance(run.error, acp_protocol.ACPError), f"expected an error, got {run.result!r}"
        assert run.error.status_code in (401, 429)
        assert run.elapsed < 5.0

    def test_fast_settling_hold_steer_refusal_ends_the_hold(
        self, make_fake_agy: Any, tmp_path: Path, slow_quiet: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        orig_dispatch = acp_protocol.ACPSession._dispatch_steer

        async def _dispatch_and_wait(self_sess: Any, rpcs: list[Any], *args: Any, **kwargs: Any) -> bool:
            sent_before = len(rpcs)
            keep = await orig_dispatch(self_sess, rpcs, *args, **kwargs)
            if len(rpcs) > sent_before:
                # The steer settles before the prompt loop next looks at it.
                await asyncio.wait([rpcs[-1].fut], timeout=5.0)
            return keep

        monkeypatch.setattr(acp_protocol.ACPSession, "_dispatch_steer", _dispatch_and_wait)
        fake = make_fake_agy(name="agy-hold-steer-fast")
        pending = ["@@refusal HOLD_STEER"]

        def _poll(run: _Run) -> str | None:
            return pending.pop() if pending and _after_started(run, 0.3) else None

        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 30 reply", steer_poll=_poll))
        assert isinstance(run.error, acp_protocol.AntigravityTurnOutcomeError)
        assert run.elapsed < 5.0, f"the refused steer must end the hold, took {run.elapsed:.2f}s"

    def test_refused_hold_steer_keeps_the_post_settle_reply_streaming(
        self, make_fake_agy: Any, tmp_path: Path, fast_grace: None
    ) -> None:
        fake = make_fake_agy(name="agy-hold-steer-refused")
        pending = ["@@reject_prompt NOPE"]

        def _poll(run: _Run) -> str | None:
            return pending.pop() if pending and "BG_REPLY" in run.text else None

        run = asyncio.run(
            _run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 0.4 slowreply", steer_poll=_poll)
        )
        assert run.error is None and run.result is not None
        assert not pending, "the steer was sent"
        assert run.result.text == "STARTED BG_REPLY MORE"
        assert run.result.usage is not None and run.result.usage["used"] == 7777

    def test_permission_answered_while_tool_runs_does_not_wait_for_an_open_reply(
        self, make_fake_agy: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(acp_protocol, "POST_SETTLE_QUIET_SECONDS", 0.5)
        monkeypatch.setattr(acp_protocol, "POST_SETTLE_OPEN_REPLY_QUIET_SECONDS", 10.0)
        fake = make_fake_agy(name="agy-hold-perm-quiet")
        run = asyncio.run(_run_turn(str(fake["binary"]), tmp_path, "@@bg_tool command 0.6 perm"))
        assert run.error is None and run.result is not None
        assert [p.get("toolCallId") for p in run.permissions] == ["bg-perm-1"]
        assert run.result.text == "STARTED "
        assert run.elapsed < 4.0, f"no-reply quiet expected, took {run.elapsed:.2f}s"


class TestClientPostSettleHold:
    def test_late_reply_is_committed_and_turn2_reuses_the_session(
        self,
        make_fake_agy: Any,
        isolated_hermes_env: dict[str, Path],
        fast_grace: None,
    ) -> None:
        fake = make_fake_agy(name="agy-hold-client")
        hermes_home = isolated_hermes_env["hermes_home"]
        sid = "sess-hold-client"
        key = (pool_mod.resolve_home_key(hermes_home), sid)
        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            u1 = {"role": "user", "content": "@@bg_tool subagent 0.5 reply"}
            stream = client.chat.completions.create(model=MODEL, messages=[SYSTEM, u1], stream=True, _acp_session_id=sid)
            streamed: list[str] = []
            final = None
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if delta:
                    streamed.append(delta)
                if getattr(chunk, "_response", None) is not None:
                    final = chunk._response
            assert final is not None
            content = final.choices[0].message.content
            assert content == "STARTED BG_REPLY"
            assert "".join(streamed) == content, "streamed deltas and message.content must match"
            assert final.choices[0].finish_reason == "stop"

            deadline = time.monotonic() + 5.0
            pooled = None
            while time.monotonic() < deadline:
                with pool._lock:
                    pooled = pool._sessions.get(key)
                if pooled is not None and not pooled.in_use and not pooled.turn_lock.locked():
                    break
                time.sleep(0.01)
            assert pooled is not None
            assert pooled.needs_reset is False
            a1 = {"role": "assistant", "content": content}
            assert pooled.committed_last_assistant_fp == pool_mod.fingerprint_assistant_text(content)
            assert pooled.committed_transcript_fp == session_store.transcript_fingerprint([u1, a1])

            u2 = {"role": "user", "content": "Next ask AFTER_HOLD"}
            resp = client.chat.completions.create(
                model=MODEL, messages=[SYSTEM, u1, a1, u2], stream=False, _acp_session_id=sid
            )
            t2 = str(resp.choices[0].message.content)
            assert "sid=fake-sess-1,turn=2" in t2
            last_prompt = _prompt_text(_methods(fake, "session/prompt")[-1])
            assert "AFTER_HOLD" in last_prompt and "@@bg_tool" not in last_prompt, "no reseed"
            assert len(_methods(fake, "session/new")) == 1
        finally:
            pool.shutdown_all_sync()
