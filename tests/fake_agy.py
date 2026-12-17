#!/usr/bin/env python3
"""Fast, scriptable ACP v2 stdio simulator for testing hermes-antigravity-acp.

Implements JSON-RPC 2.0 over newline-delimited stdio matching the official
`agy acp` lifecycle (`initialize`, `session/new`, `session/resume`,
`session/fork`, `session/close`, `session/set_config_option`,
`session/prompt`, `session/cancel`, plus server-initiated
`session/request_permission` and `elicitation/create`).

Prompt directives (inside user text blocks):
  - default: emits `agent_thought_chunk`, `agent_message_chunk`, `usage_update`
  - `@@tool`: emits pre-tool text, `tool_call`, `tool_call_update` completed, post-tool text
  - `@@plan_update`: emits ACP `plan` updates with `pending`, `in_progress`, and `completed` entries
  - `@@tool_progress_and_diff [tool_name]`: emits `tool_call` with `rawInput` + `locations`,
    intermediate `tool_call_update` progress frames (with a duplicate), and a terminal
    `tool_call_update` containing a `type: "diff"` content block
  - `@@perm_native`: sends `session/request_permission` for native `run_command`
  - `@@perm_mcp_legacy [server] [tool]`: sends legacy `mcp_<server>_<tool>` permission request
  - `@@perm_call_mcp_tool [server] [tool]`: sends `call_mcp_tool` permission request
  - `@@elicit`: sends non-sensitive `elicitation/create` form
  - `@@elicit_secret`: sends password/secret `elicitation/create` form
  - `@@call_bridge <tool_name> <json_args>`: spawns `mcpServers[0]` stdio shim,
    runs real MCP `initialize` -> `tools/list` -> `tools/call`, and echoes the result
  - `@@call_bridge_quiet <tool_name> <json_args>` (one per line, repeatable): same real bridge
    calls without echoing results; replies with the `@@reply <text>` line (`\n` escapes become
    newlines) or "Here you go."
  - `@@slow <seconds>`: waits cleanly while honoring `session/cancel`
  - `@@stream_until_cancel [tag]`: streams `<tag>-N` chunks until `session/cancel`, then
    returns `stopReason: cancelled`; the session stays alive and remembers the prompt
  - `@@steerable [tag] [max_chunks] [deaf]`: streams `<tag>-N` chunks until `session/cancel`, a
    steer, or `max_chunks` (default 500; `deaf` ignores `session/cancel` from then on). Like live
    agy 1.5.30 (`--version` >= 1.5.0), a second `session/prompt` on the session while it runs
    is a steer: the running prompt is answered `end_turn` (no usage) at once, the current step
    streams a few more chunks, then the steer runs as the next step under the new prompt (a steer
    whose text is itself `@@steerable <tag2>` keeps streaming, so steers chain). The last prompt
    returns the whole turn's usage; `session/cancel` answers it `cancelled` with that usage.
    A steer containing `@@reject_steer` is refused with a JSON-RPC error and changes nothing.
  - `@@ignore_cancel <seconds>`: emits one chunk, then ignores `session/cancel` for <seconds>
  - `@@auth_error`: returns JSON-RPC `-32000` Authentication required
  - `@@dump_log`: flushes received RPC transcript to `--log` / `FAKE_AGY_LOG`
  - `@@refusal`: streams a partial chunk, then `stopReason: "refusal"` (agy's quota exhaustion)
  - `@@error_step <kind>`: like live agy, replies with a normal `end_turn` but appends an error
    step (`step_type` 17) to `$HOME/.gemini/antigravity-cli/conversations/<sid>.db`; kinds:
    `quota`, `rate`, `server`, `signature`, `notfound_after`, `notfound_before`, `status_quota`
  - `@@stray_stdout <n>`: writes <n> non-JSON lines to stdout, then replies normally
  - `@@silent_command <seconds> [daemon]`: opens a native `execute` tool call, stays silent for
    <seconds>, then completes it with `combinedOutput`/`exitCode`
  - `@@interaction`: asks an `interaction_*` multiple-choice question; echoes `ANSWER:<json>`
  - `@@update_steps`: agy's `update_steps` checklist tool calls (two revisions)
  - `@@native_image <path>`: a native `generate_image` call completing with `rawOutput.imagePath`
  - `@@after_settle`: answers `end_turn`, then streams one more chunk after the turn settled
  - `@@reject_prompt [429]`: refuses the prompt after 0.2s with a JSON-RPC error (`-32603`, or a
    `429` rate limit)
  - `@@bg_tool <command|daemon|latedaemon|subagent|namedsubagent|schedule> <seconds> [perm] [reply]
    [slowreply] [lost] [error] [die]`: (`latedaemon` sends `IsDaemon` only on a follow-up update;
    `namedsubagent` names itself only via `toolName`; `slowreply` streams ` MORE` 0.8s into the reply)
    like live agy with a background command/subagent/wake, opens tool call `bg-1` (`in_progress`),
    streams `STARTED ` and answers `end_turn` at once; the tool runs on with no prompt open and
    completes after <seconds> (`cancelled` on `session/cancel`; `lost`: never ends; `die`: the
    process exits after <seconds> instead). `perm` asks a
    `session/request_permission` from the background work first; `error` appends an error step
    (step_type 17) to the session log; `reply` then streams a self-started `BG_REPLY` (with the
    permission outcome) closed by a `usage_update` (`used` 7777), as agy does after a wake
  - `@@crash_once_after_steer <flag>`: without <flag>, waits silently for a steer prompt, then
    writes <flag> and exits before any output; with <flag>, runs the rest as a normal prompt
  - In steer text: `@@slow_ack <seconds>` acknowledges (or refuses) the steer only after
    <seconds>; `@@ack_usage` answers the superseded prompt with its own usage (`used` 430)
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
import copy
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

# `@@steerable [tag] [max_chunks] [deaf]` (see the module docstring).
_STEERABLE_RE = re.compile(r"@@steerable(?:[ \t]+(?!deaf\b)([^\s\d]\S*))?((?:[ \t]+(?:\d+|deaf)\b)*)")

DEFAULT_AVAILABLE_MODELS: list[dict[str, Any]] = [
    {"modelId": "gemini-4-neon", "name": "Gemini 4 Neon", "description": "Default Gemini 4"},
    {"modelId": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen", "description": "Fast Gemini 4"},
    {"modelId": "claude-opus-5-5", "name": "Claude Opus 5.5", "description": "Claude Opus"},
]


def _default_config_options() -> list[dict[str, Any]]:
    return [
        {
            "id": "model",
            "category": "model",
            "name": "Model",
            "currentValue": "gemini-4-neon",
            "options": [
                {"value": "gemini-4-neon", "name": "Gemini 4 Neon", "description": "Default"},
                {"value": "gemini-4-hydrogen", "name": "Gemini 4 Hydrogen", "description": "Fast"},
                {"value": "claude-opus-5-5", "name": "Claude Opus 5.5", "description": "Opus"},
            ],
        },
        {
            "id": "thought_level",
            "category": "thought_level",
            "name": "Thinking",
            "currentValue": "medium",
            "options": [
                {"value": "low", "name": "Low"},
                {"value": "medium", "name": "Medium"},
                {"value": "high", "name": "High"},
                {"value": "xhigh", "name": "Extra High"},
            ],
        },
        {
            "id": "mode",
            "category": "mode",
            "name": "Permission Mode",
            "currentValue": "default",
            "options": [
                {"value": "default", "name": "Default"},
                {"value": "accept-edits", "name": "Accept Edits"},
                {"value": "auto", "name": "Auto"},
                {"value": "plan", "name": "Plan"},
            ],
        },
    ]


PER_MODEL_THINKING: dict[str, list[str]] = {
    "gemini-4-neon": ["low", "medium", "high", "xhigh"],
    "gemini-4-hydrogen": ["low", "medium", "high", "xhigh"],
    "gemini-4-carbon": ["low", "medium", "high"],
    "gemini-pro-orchestrator-neon": [],
    "claude-opus-5-5": ["low", "medium", "high"],
    "claude-sonnet-5-5": ["low", "medium", "high"],
}
# Live agy's default level after a model switch (Gemini: high, Claude: medium).
PER_MODEL_DEFAULT_THINKING: dict[str, str] = {
    "claude-opus-5-5": "medium",
    "claude-sonnet-5-5": "medium",
}


def _per_model_config_options(model: str, thinking: str | None) -> list[dict[str, Any]]:
    """configOptions as live agy 1.5.30 advertises them for *model* (no thought_level when empty)."""
    levels = PER_MODEL_THINKING.get(model, [])
    options: list[dict[str, Any]] = [{
        "id": "model",
        "category": "model",
        "name": "Model",
        "currentValue": model,
        "options": [{"value": mid, "name": mid} for mid in PER_MODEL_THINKING],
    }]
    if levels:
        current = thinking if thinking in levels else PER_MODEL_DEFAULT_THINKING.get(model, "high")
        options.append({
            "id": "thought_level",
            "category": "thought_level",
            "name": "Thinking",
            "currentValue": current,
            "options": [{"value": lv, "name": lv} for lv in levels],
        })
    mode_opt = next(o for o in _default_config_options() if o["id"] == "mode")
    options.append(mode_opt)
    return options


class FakeAgyServer:
    """Async ACP v2 server speaking JSON-RPC 2.0 on stdin/stdout."""

    def __init__(self, argv: list[str]) -> None:
        self.argv = list(argv)
        self.log_path: str | None = os.environ.get("FAKE_AGY_LOG") or None
        self.auth_fail_session_new = False
        self.fail_resume = False
        self.fail_fork = False
        self.same_sid_fork = False
        self.no_fork = False
        self.no_close = False
        self.no_system_append = False
        self.no_images = False
        self.no_audio = False
        self.no_embedded_context = False
        self.no_additional_directories = False
        self.legacy_models = False
        # Mirror live agy 1.5.30: thought_level choices follow the selected model.
        self.per_model_thinking = False
        # With --per-model-thinking: the model a fresh session starts on (agy's account default).
        self.default_model = "gemini-4-neon"
        # agentInfo.version; >= 1.5.0 steers a running `@@steerable` prompt with the next prompt.
        self.version = "1.5.30"
        self.reject_thinking = False

        i = 0
        while i < len(argv):
            arg = argv[i]
            if arg == "--log" and i + 1 < len(argv):
                self.log_path = argv[i + 1]
                i += 2
                continue
            if arg.startswith("--log="):
                self.log_path = arg.split("=", 1)[1]
            elif arg == "--auth-fail-session-new":
                self.auth_fail_session_new = True
            elif arg == "--fail-resume":
                self.fail_resume = True
            elif arg == "--fail-fork":
                self.fail_fork = True
            elif arg == "--same-sid-fork":
                self.same_sid_fork = True
            elif arg == "--no-fork":
                self.no_fork = True
            elif arg == "--no-close":
                self.no_close = True
            elif arg == "--no-system-append":
                self.no_system_append = True
            elif arg == "--no-images":
                self.no_images = True
            elif arg == "--no-audio":
                self.no_audio = True
            elif arg == "--no-embedded-context":
                self.no_embedded_context = True
            elif arg == "--no-additional-directories":
                self.no_additional_directories = True
            elif arg == "--legacy-models":
                self.legacy_models = True
            elif arg == "--per-model-thinking":
                self.per_model_thinking = True
            elif arg.startswith("--default-model="):
                self.default_model = arg.split("=", 1)[1]
            elif arg.startswith("--version="):
                self.version = arg.split("=", 1)[1]
            elif arg == "--reject-thinking":
                self.reject_thinking = True
            i += 1
        match = re.match(r"(\d+)\.(\d+)\.(\d+)", self.version)
        self.steers_with_prompt = bool(match) and tuple(int(g) for g in match.groups()) >= (1, 5, 0)

        self._write_lock = asyncio.Lock()
        self._server_req_id = 1000
        self._pending_server_reqs: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._session_counter = 0
        self._saw_prompt = False
        self._rpc_log: list[dict[str, Any]] = [
            {
                "_event": "startup",
                "pid": os.getpid(),
                "argv": self.argv,
                "cwd": os.getcwd(),
                "home": os.environ.get("HOME", ""),
                "agy_disable_auto_update": os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE", ""),
                "env_keys": sorted(os.environ.keys()),
            }
        ]
        self._flush_log()
        self._background_tasks: set[asyncio.Task[None]] = set()

    def _record_log(self, entry: dict[str, Any]) -> None:
        if entry.get("method") == "session/prompt":
            self._saw_prompt = True
        self._rpc_log.append(entry)
        self._flush_log()

    def _yield_to_live_turn_log(self, path: Path) -> bool:
        """True when *path* holds the transcript of another live process that ran a prompt.

        Every process from one wrapper shares ``--log``; a metadata probe (initialize,
        session/new, session/close, no prompt) started during a turn must not overwrite
        that turn's transcript, so it writes a per-pid sidecar instead.
        """
        if self._saw_prompt or not path.is_file():
            return False
        writer_pid: int | None = None
        has_prompt = False
        try:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                if not isinstance(entry, dict):
                    continue
                if entry.get("_event") == "startup" and isinstance(entry.get("pid"), int):
                    writer_pid = entry["pid"]
                elif entry.get("method") == "session/prompt":
                    has_prompt = True
        except (OSError, ValueError):
            return False
        if not has_prompt or writer_pid is None or writer_pid == os.getpid():
            return False
        try:
            os.kill(writer_pid, 0)
        except ProcessLookupError:
            return False
        except OSError:
            return True
        return True

    def _flush_log(self, target_path: str | None = None) -> str | None:
        path_str = target_path or self.log_path or os.environ.get("FAKE_AGY_LOG")
        if not path_str:
            return None
        path = Path(path_str)
        path.parent.mkdir(parents=True, exist_ok=True)
        if target_path is None and self._yield_to_live_turn_log(path):
            path = path.with_suffix(f"{path.suffix}.probe-{os.getpid()}")
        lines = [json.dumps(item, ensure_ascii=False) for item in self._rpc_log]
        tmp_path = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
        tmp_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        os.replace(tmp_path, path)
        return str(path)

    def _state_file_path(self) -> Path | None:
        path_str = self.log_path or os.environ.get("FAKE_AGY_LOG")
        if not path_str:
            return None
        path = Path(path_str)
        return path.with_suffix(f"{path.suffix}.sessions.json")

    def _load_shared_sessions(self) -> dict[str, dict[str, Any]]:
        state_path = self._state_file_path()
        if state_path is None or not state_path.is_file():
            return {}
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_shared_session(self, sid: str, sess: dict[str, Any]) -> None:
        state_path = self._state_file_path()
        if state_path is None:
            return
        data = self._load_shared_sessions()
        data[sid] = {
            "turn_count": int(sess.get("turn_count", 0)),
            "history": list(sess.get("history") or []),
            "forked_from": sess.get("forked_from"),
        }
        state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = state_path.with_suffix(f".{os.getpid()}.tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, state_path)

    async def send(self, payload: dict[str, Any]) -> None:
        encoded = (json.dumps({"jsonrpc": "2.0", **payload}, ensure_ascii=False) + "\n").encode("utf-8")
        async with self._write_lock:
            sys.stdout.buffer.write(encoded)
            sys.stdout.buffer.flush()

    async def send_update(self, session_id: str, update: dict[str, Any]) -> None:
        await self.send({
            "method": "session/update",
            "params": {"sessionId": session_id, "update": update},
        })

    async def server_request(self, method: str, params: dict[str, Any], timeout: float = 15.0) -> dict[str, Any]:
        self._server_req_id += 1
        rid = self._server_req_id
        fut: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending_server_reqs[rid] = fut
        try:
            await self.send({"id": rid, "method": method, "params": params})
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending_server_reqs.pop(rid, None)

    def _make_session_state(self, sid: str, params: dict[str, Any]) -> dict[str, Any]:
        meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
        ag_meta = meta.get("antigravity") if isinstance(meta.get("antigravity"), dict) else {}
        sp_meta = ag_meta.get("systemPrompt") if isinstance(ag_meta.get("systemPrompt"), dict) else {}
        return {
            "session_id": sid,
            "cwd": params.get("cwd", ""),
            "mcp_servers": list(params.get("mcpServers") or []),
            "system_prompt_append": sp_meta.get("append", ""),
            "config_options": (
                []
                if self.legacy_models
                else _per_model_config_options(self.default_model, None)
                if self.per_model_thinking
                else _default_config_options()
            ),
            "current_model": self.default_model if self.per_model_thinking else "gemini-4-neon",
            "current_thinking": "medium",
            "current_mode": "default",
            "turn_count": 0,
            "history": [],
            "forked_from": None,
            "cancel_event": asyncio.Event(),
        }

    def _session_response_payload(self, sess: dict[str, Any]) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "sessionId": sess["session_id"],
            "models": {
                "currentModelId": sess["current_model"],
                "availableModels": copy.deepcopy(DEFAULT_AVAILABLE_MODELS),
            },
            "modes": {
                "currentModeId": sess["current_mode"],
                "availableModes": [
                    {"id": "default", "name": "Default"},
                    {"id": "accept-edits", "name": "Accept Edits"},
                    {"id": "auto", "name": "Auto"},
                    {"id": "plan", "name": "Plan"},
                ],
            },
            "_meta": {
                "antigravity": {
                    "tier": {"id": "pro", "name": "Antigravity Pro"},
                }
            },
        }
        if not self.legacy_models:
            payload["configOptions"] = copy.deepcopy(sess["config_options"])
        return payload

    async def _call_mcp_bridge(
        self,
        sess: dict[str, Any],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        servers = sess.get("mcp_servers") or []
        if not servers:
            return {"error": "No mcpServers attached to session"}
        entry = servers[0]
        cmd = entry.get("command")
        args = list(entry.get("args") or [])
        env = dict(os.environ)
        for item in entry.get("env") or []:
            if isinstance(item, dict) and item.get("name"):
                env[str(item["name"])] = str(item.get("value", ""))

        proc = await asyncio.create_subprocess_exec(
            cmd,
            *args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None

        async def _rpc(msg: dict[str, Any], expect_reply: bool = True) -> dict[str, Any] | None:
            raw = (json.dumps({"jsonrpc": "2.0", **msg}, ensure_ascii=False) + "\n").encode("utf-8")
            proc.stdin.write(raw)
            await proc.stdin.drain()
            if not expect_reply:
                return None
            line = await asyncio.wait_for(proc.stdout.readline(), timeout=15.0)
            if not line:
                raise RuntimeError("MCP stdio shim closed stdout unexpectedly")
            return json.loads(line.decode("utf-8"))

        try:
            init_resp = await _rpc({
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2024-11-05", "clientInfo": {"name": "fake-agy", "version": "1.0"}},
            })
            await _rpc({"method": "notifications/initialized", "params": {}}, expect_reply=False)
            list_resp = await _rpc({"id": 2, "method": "tools/list", "params": {}})
            call_resp = await _rpc({
                "id": 3,
                "method": "tools/call",
                "params": {"name": tool_name, "arguments": arguments},
            })
            listed_names = [
                t.get("name")
                for t in ((list_resp or {}).get("result") or {}).get("tools") or []
                if isinstance(t, dict)
            ]
            return {
                "init_ok": bool((init_resp or {}).get("result")),
                "listed_tools": listed_names,
                "call_result": (call_resp or {}).get("result"),
            }
        finally:
            with suppress(Exception):
                proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except TimeoutError:
                with suppress(Exception):
                    proc.kill()
                    await proc.wait()

    _ERROR_STEP_PAYLOADS: dict[str, tuple[str, bool]] = {
        # kind -> (error step payload text, whether the model answered first)
        "quota": (
            "Error 429, Message: Quota exhausted for test model., Status: RESOURCE_EXHAUSTED, "
            "Details: [map[@type:type.googleapis.com/google.rpc.ErrorInfo domain:googleapis.com "
            "metadata:map[quotaResetDelay:3600s quotaResetTimeStamp:soon] reason:QUOTA_EXHAUSTED]]\n"
            "goroutine 1 [running]:\nmain.main()\n\t/Users/example/src/agy/main.go:42",
            False,
        ),
        "rate": (
            "Error 429, Message: Resource has been exhausted (e.g. check quota)., Status: "
            "RESOURCE_EXHAUSTED, Details: [map[@type:type.googleapis.com/google.rpc.RetryInfo "
            "retryDelay:42s]]",
            False,
        ),
        "server": (
            "Error 502, Message: Bad Gateway: Failed to connect to backend API, Status: 502 Bad Gateway, "
            "Details: []",
            False,
        ),
        "signature": (
            'Error 400, Message: {"type":"error","error":{"type":"invalid_request_error","message":'
            '"messages.1.content.0.thinking.signature: Field required"}}, Status: INVALID_ARGUMENT, '
            "Details: []",
            False,
        ),
        "notfound_after": ("Error 404, Message: Requested entity was not found., Status: NOT_FOUND, Details: []", True),
        "notfound_before": ("Error 404, Message: Requested entity was not found., Status: NOT_FOUND, Details: []", False),
        "status_quota": (
            "RESOURCE_EXHAUSTED (code 429): Individual quota reached. Resets in 4m42s.",
            False,
        ),
        "third_party_quota": (
            "third-party quota reached for Claude models; resets in 1h30m",
            False,
        ),
    }

    def _append_error_step(self, sid: str, kind: str) -> None:
        import sqlite3

        payload, reached = self._ERROR_STEP_PAYLOADS[kind]
        conv = Path(os.environ["HOME"]) / ".gemini" / "antigravity-cli" / "conversations"
        conv.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(conv / f"{sid}.db")
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS steps (idx integer, step_type integer NOT NULL DEFAULT 0, "
                "status integer NOT NULL DEFAULT 0, error_details blob, step_payload blob, "
                "PRIMARY KEY (idx))"
            )
            row = conn.execute("SELECT max(idx) FROM steps").fetchone()
            idx = (row[0] if row and row[0] is not None else -1) + 1
            conn.execute("INSERT INTO steps (idx, step_type, step_payload) VALUES (?, 14, ?)", (idx, b"user"))
            if reached:
                idx += 1
                conn.execute("INSERT INTO steps (idx, step_type, step_payload) VALUES (?, 15, ?)", (idx, b"answer"))
            conn.execute(
                "INSERT INTO steps (idx, step_type, step_payload) VALUES (?, 17, ?)",
                (idx + 1, payload.encode("utf-8")),
            )
            conn.commit()
        finally:
            conn.close()

    async def _finish(self, sid: str, rid: Any, text: str, stop: str = "end_turn") -> None:
        await self.send_update(sid, {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": text}})
        await self.send({"id": rid, "result": {"stopReason": stop}})

    async def _handle_parity_scenario(self, sid: str, rid: Any, text: str) -> bool:
        """T3 Code parity scenarios (see the module docstring); True when one handled the prompt."""
        if "@@safety_refusal" in text:
            await self._finish(sid, rid, "I'm sorry, I cannot assist with that request.", stop="refusal")
            return True
        if "@@refusal_partial" in text:
            await self._finish(sid, rid, "Partial ", stop="refusal")
            return True
        if "@@refusal_5h" in text:
            await self._finish(
                sid,
                rid,
                "5-hour third-party usage limit reached. Resets in 2h15m.",
                stop="refusal",
            )
            return True
        if "@@refusal" in text:
            await self._finish(
                sid,
                rid,
                "Usage Limit Reached: You have reached your current quota for this period.",
                stop="refusal",
            )
            return True
        if "@@user_chunk_truncated" in text:
            await self.send_update(
                sid,
                {
                    "sessionUpdate": "user_message_chunk",
                    "content": {"type": "text", "text": "prompt... <truncated 2048 bytes>"},
                },
            )
            await self._finish(sid, rid, "Got it.")
            return True
        if "@@quote_truncated_tag" in text:
            await self._finish(
                sid,
                rid,
                "The tool output contained:\n<truncated 4096 bytes>\nSo I summarized the tail.",
                stop="end_turn",
            )
            return True
        if "@@connection_lost" in text:
            await self._finish(
                sid,
                rid,
                "Agent connection was lost and could not be re-established: upstream stream EOF",
                stop="end_turn",
            )
            return True
        if "@@truncation_notice" in text:
            await self._finish(
                sid,
                rid,
                "Your message was truncated to fit context (4096 bytes removed).\nHere is the answer.",
                stop="end_turn",
            )
            return True
        match = re.search(r"@@error_step\s+(\w+)", text)
        if match:
            self._append_error_step(sid, match.group(1))
            await self._finish(sid, rid, "Error: the upstream request failed.")
            return True
        match = re.search(r"@@stray_stdout\s+(\d+)", text)
        if match:
            async with self._write_lock:
                for idx in range(int(match.group(1))):
                    sys.stdout.buffer.write(f"native diagnostic {idx}: not json {{\n".encode())
                sys.stdout.buffer.flush()
            await self._finish(sid, rid, "STRAY_OK")
            return True
        match = re.search(r"@@silent_command\s+([0-9.]+)(\s+daemon)?", text)
        if match:
            raw_input: dict[str, Any] = {"CommandLine": "sleep 1 && echo done", "Cwd": "/tmp/work"}
            if match.group(2):
                raw_input["IsDaemon"] = True
            await self.send_update(sid, {
                "sessionUpdate": "tool_call", "toolCallId": "cmd-1", "name": "run_command",
                "title": "sleep 1 && echo done", "kind": "execute", "status": "in_progress",
                "rawInput": raw_input,
            })
            await asyncio.sleep(float(match.group(1)))
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update", "toolCallId": "cmd-1", "status": "completed",
                "rawOutput": {"combinedOutput": "line one\nline two\ndone\n", "exitCode": 0},
            })
            await self._finish(sid, rid, "COMMAND_DONE")
            return True
        if "@@interaction" in text:
            try:
                answer = await self.server_request("session/request_permission", {
                    "sessionId": sid,
                    "toolCall": {"toolCallId": "interaction_7", "title": "Which database should I use?"},
                    "options": [
                        {"optionId": "opt-pg", "name": "PostgreSQL", "kind": "allow_once"},
                        {"optionId": "opt-sqlite", "name": "SQLite", "kind": "allow_once"},
                        {"optionId": "opt-none", "name": "Neither", "kind": "reject_once"},
                    ],
                })
            except Exception as exc:  # noqa: BLE001
                answer = {"error": type(exc).__name__}
            await self._finish(sid, rid, f"ANSWER:{json.dumps(answer, sort_keys=True)}")
            return True
        if "@@update_steps" in text:
            for revision, statuses in enumerate((("in_progress", "pending"), ("done", "in_progress")), start=1):
                await self.send_update(sid, {
                    "sessionUpdate": "tool_call", "toolCallId": f"steps-{revision}", "name": "update_steps",
                    "title": "Run update_steps", "kind": "other", "status": "pending",
                    "rawInput": {"steps": [
                        {"title": "Read the code", "status": statuses[0]},
                        {"title": "Write the fix", "status": statuses[1]},
                    ], "toolSummary": "Update steps"},
                })
                await self.send_update(sid, {
                    "sessionUpdate": "tool_call_update", "toolCallId": f"steps-{revision}", "status": "completed",
                })
            await self._finish(sid, rid, "STEPS_DONE")
            return True
        match = re.search(r"@@native_image\s+(\S+)", text)
        if match:
            await self.send_update(sid, {
                "sessionUpdate": "tool_call", "toolCallId": "img-1", "name": "generate_image",
                "title": "Generating image", "kind": "other", "status": "in_progress",
                "rawInput": {"Prompt": "a red square"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update", "toolCallId": "img-1", "status": "completed",
                "rawOutput": {"imagePath": match.group(1)},
            })
            await self._finish(sid, rid, "Here is your image.")
            return True
        if "@@after_settle" in text:
            await self._finish(sid, rid, "SETTLED")
            await asyncio.sleep(0.05)
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "LATE"},
            })
            return True
        match = re.search(
            r"@@bg_tool\s+(command|daemon|latedaemon|subagent|namedsubagent|schedule)\s+([0-9.]+)"
            r"((?:[ \t]+(?:perm|reply|slowreply|lost|error|die))*)",
            text,
        )
        if match:
            tool_kind, seconds, opts = match.group(1), float(match.group(2)), match.group(3).split()
            call: dict[str, Any] = {"sessionUpdate": "tool_call", "toolCallId": "bg-1", "status": "in_progress"}
            if tool_kind in ("command", "daemon"):
                raw_input: dict[str, Any] = {"CommandLine": "make build", "Cwd": "/tmp/work"}
                if tool_kind == "daemon":
                    raw_input["IsDaemon"] = True
                call.update(name="run_command", title="make build", kind="execute", rawInput=raw_input)
            elif tool_kind == "latedaemon":
                # The first frame has no rawInput; IsDaemon only arrives on a follow-up update.
                call.update(name="run_command", title="npm run dev", kind="execute")
            elif tool_kind == "subagent":
                call.update(name="invoke_subagent", title="Running invoke_subagent", kind="other",
                            rawInput={"prompt": "check the docs"})
            elif tool_kind == "namedsubagent":
                # Named only through toolName, with a custom title, in one frame.
                call.update(toolName="invoke_subagent", title="Checking the docs", kind="other",
                            rawInput={"prompt": "check the docs"})
            else:
                call.update(title="Running schedule", kind="other", rawInput={"DelaySeconds": seconds})
            await self.send_update(sid, call)
            if tool_kind == "latedaemon":
                await self.send_update(sid, {
                    "sessionUpdate": "tool_call_update", "toolCallId": "bg-1",
                    "rawInput": {"CommandLine": "npm run dev", "Cwd": "/tmp/work", "IsDaemon": True},
                })
            await self._finish(sid, rid, "STARTED ")
            task = asyncio.create_task(self._background_tool(sid, seconds, opts))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            return True
        return False

    async def _background_tool(self, sid: str, seconds: float, opts: list[str]) -> None:
        """`@@bg_tool`'s work after its prompt ended (see the module docstring)."""
        sess = self._sessions.get(sid)
        if sess is None:
            return
        cancel_event = sess["cancel_event"]
        perm_text = ""
        if "perm" in opts:
            await asyncio.sleep(0.2)
            res = await self.server_request("session/request_permission", {
                "sessionId": sid,
                "toolCall": {
                    "toolCallId": "bg-perm-1", "name": "run_command", "title": "rm -rf build",
                    "kind": "execute", "rawInput": {"CommandLine": "rm -rf build"},
                },
                "options": [
                    {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                    {"optionId": "reject_once", "name": "Reject once", "kind": "reject_once"},
                ],
            }, timeout=30.0)
            outcome = (res.get("outcome") or {}) if isinstance(res, dict) else {}
            perm_text = f" PERM:{outcome.get('outcome')}:{outcome.get('optionId', '')}"
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        if "die" in opts:
            await asyncio.sleep(seconds)
            os._exit(1)
        while "lost" in opts or loop.time() < deadline:
            if cancel_event.is_set():
                await self.send_update(sid, {
                    "sessionUpdate": "tool_call_update", "toolCallId": "bg-1", "status": "cancelled",
                })
                return
            await asyncio.sleep(0.02)
        await self.send_update(sid, {
            "sessionUpdate": "tool_call_update", "toolCallId": "bg-1", "status": "completed",
            "rawOutput": {"combinedOutput": "build ok\n", "exitCode": 0},
        })
        if "error" in opts:
            self._append_error_step(sid, "server")
        if "reply" in opts or "slowreply" in opts:
            await asyncio.sleep(0.1)
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk", "messageId": "bg-reply",
                "content": {"type": "text", "text": f"BG_REPLY{perm_text}"},
            })
            if "slowreply" in opts:
                await asyncio.sleep(0.8)
                await self.send_update(sid, {
                    "sessionUpdate": "agent_message_chunk", "messageId": "bg-reply",
                    "content": {"type": "text", "text": " MORE"},
                })
            await self.send_update(sid, {"sessionUpdate": "usage_update", "used": 7777, "size": 1048576})

    async def handle_prompt(self, rid: Any, params: dict[str, Any]) -> None:
        sid = str(params.get("sessionId") or "")
        sess = self._sessions.get(sid)
        if sess is None:
            await self.send({
                "id": rid,
                "error": {"code": -32602, "message": f"Unknown sessionId: {sid}"},
            })
            return

        sess["cancel_event"].clear()
        sess["turn_count"] += 1
        turn_num = sess["turn_count"]

        blocks = params.get("prompt") or []
        text_parts: list[str] = []
        images: list[dict[str, Any]] = []
        for blk in blocks:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "text":
                text_parts.append(str(blk.get("text") or ""))
            elif blk.get("type") == "image":
                images.append({
                    "mimeType": blk.get("mimeType"),
                    "data_len": len(str(blk.get("data") or "")),
                })
        full_prompt = "\n".join(text_parts)

        if "@@auth_error" in full_prompt:
            await self.send({
                "id": rid,
                "error": {"code": -32000, "message": "Authentication required"},
            })
            return

        reject_prompt = re.search(r"@@reject_prompt(?:[ \t]+(\d+))?", full_prompt)
        if reject_prompt:
            await asyncio.sleep(0.2)
            if reject_prompt.group(1) == "429":
                error = {"code": 429, "message": "Too many requests"}
            else:
                error = {"code": -32603, "message": "Prompt rejected"}
            await self.send({"id": rid, "error": error})
            return

        if "@@dump_log" in full_prompt:
            dumped = self._flush_log()
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"DUMPED_LOG:{dumped or 'none'}"},
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        slow_match = re.search(r"@@slow\s+([0-9]+(?:\.[0-9]+)?)", full_prompt)
        if slow_match:
            duration = float(slow_match.group(1))
            deadline = asyncio.get_running_loop().time() + duration
            while asyncio.get_running_loop().time() < deadline:
                if sess["cancel_event"].is_set():
                    await self.send({"id": rid, "result": {"stopReason": "cancelled"}})
                    return
                await asyncio.sleep(min(0.02, max(0.005, deadline - asyncio.get_running_loop().time())))
            if sess["cancel_event"].is_set():
                await self.send({"id": rid, "result": {"stopReason": "cancelled"}})
                return
            await self.send_update(sid, {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": f"Waited {duration:.2f}s"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"SLOW_DONE:{duration:.2f}"},
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        # The interrupt triggers match only the final text block (the actual user message), so a
        # condensed-history reseed that quotes an earlier interrupted prompt does not re-fire them.
        last_text = text_parts[-1] if text_parts else ""
        crash_steer = re.search(r"@@crash_once_after_steer\s+(\S+)", last_text)
        if crash_steer and not Path(crash_steer.group(1)).exists():
            # handle_message crashes the process on the next prompt (the steer), before output.
            sess["crash_on_steer"] = crash_steer.group(1)
            while not sess["cancel_event"].is_set():
                await asyncio.sleep(0.02)
            await self.send({"id": rid, "result": {"stopReason": "cancelled"}})
            return
        if _STEERABLE_RE.search(last_text):
            sess["history"].append(full_prompt)
            self._save_shared_session(sid, sess)
            await self._run_steerable_turn(sid, sess, rid, last_text, turn_num)
            return

        stream_match = re.search(r"@@stream_until_cancel(?:\s+(\S+))?", last_text)
        if stream_match:
            # Like real agy 1.5.30: the interrupted prompt stays in session memory and
            # session/cancel is answered promptly with stopReason=cancelled.
            sess["history"].append(full_prompt)
            self._save_shared_session(sid, sess)
            tag = stream_match.group(1) or "partial"
            for idx in range(500):
                if sess["cancel_event"].is_set():
                    break
                await self.send_update(sid, {
                    "sessionUpdate": "agent_message_chunk",
                    "content": {"type": "text", "text": f"{tag}-{idx} "},
                })
                await asyncio.sleep(0.02)
            stop = "cancelled" if sess["cancel_event"].is_set() else "end_turn"
            await self.send({
                "id": rid,
                "result": {
                    "stopReason": stop,
                    "usage": {"inputTokens": 30, "outputTokens": 5, "totalTokens": 35},
                },
            })
            return

        ignore_match = re.search(r"@@ignore_cancel\s+([0-9]+(?:\.[0-9]+)?)", last_text)
        if ignore_match:
            # Misbehaving server: never acknowledges session/cancel in time.
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "IGNORING_CANCEL "},
            })
            await asyncio.sleep(float(ignore_match.group(1)))
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        if await self._handle_parity_scenario(sid, rid, last_text):
            return

        if "@@plan_update" in full_prompt:
            await self.send_update(sid, {
                "sessionUpdate": "plan",
                "entries": [
                    {"content": "Inspect repository layout", "status": "completed", "priority": "high"},
                    {"content": "Implement Wave 3 handlers", "status": "in_progress", "priority": "high"},
                    {"content": "Run full verification suite", "status": "pending", "priority": "medium"},
                    {"content": "   ", "status": "pending"},
                ],
            })
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "PLAN_UPDATED_STEP_1"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "plan",
                "entries": [
                    {"content": "Inspect repository layout", "status": "completed", "priority": "high"},
                    {"content": "Implement Wave 3 handlers", "status": "completed", "priority": "high"},
                    {"content": "Run full verification suite", "status": "in_progress", "priority": "medium"},
                ],
            })
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "inputTokens": 24,
                "outputTokens": 12,
                "totalTokens": 36,
                "size": 1048576,
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        diff_match = re.search(r"@@tool_progress_and_diff(?:\s+(\S+))?", full_prompt)
        if diff_match:
            tool_name = diff_match.group(1) or "patch"
            await self.send_update(sid, {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-diff-1",
                "name": tool_name,
                "title": "Edit src/app.py",
                "kind": "edit",
                "status": "in_progress",
                "rawInput": {"TargetFile": "src/app.py"},
                "locations": [{"path": "src/app.py", "line": 1}],
            })
            # First intermediate progress update
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-diff-1",
                "status": "in_progress",
                "title": "Applying edit to src/app.py",
                "locations": [{"path": "src/app.py", "line": 2}],
            })
            # Duplicate intermediate frame (should be suppressed)
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-diff-1",
                "status": "in_progress",
                "title": "Applying edit to src/app.py",
                "locations": [{"path": "src/app.py", "line": 2}],
            })
            # Distinct second intermediate progress update
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-diff-1",
                "status": "in_progress",
                "title": "Verifying edit in src/app.py",
            })
            # Terminal completion with ACP type=="diff" content block
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-diff-1",
                "status": "completed",
                "content": [
                    {
                        "type": "diff",
                        "path": "src/app.py",
                        "oldText": "def greet():\n    return 'hello'\n",
                        "newText": "def greet():\n    return 'hello world'\n",
                    }
                ],
            })
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "DIFF_TOOL_DONE"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "inputTokens": 35,
                "outputTokens": 15,
                "totalTokens": 50,
                "size": 1048576,
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        failed_edit_match = re.search(r"@@tool_edit_failed(?:\s+(\S+))?", full_prompt)
        if failed_edit_match:
            tool_name = failed_edit_match.group(1) or "edit_file"
            await self.send_update(sid, {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-edit-fail-1",
                "name": tool_name,
                "title": "Edit src/app.py",
                "kind": "edit",
                "status": "in_progress",
                "rawInput": {"TargetFile": "src/app.py"},
                "locations": [{"path": "src/app.py", "line": 1}],
                "content": [
                    {
                        "type": "diff",
                        "path": "src/app.py",
                        "oldText": "x = 1\n",
                        "newText": "x = 2\n",
                    }
                ],
            })
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-edit-fail-1",
                "status": "failed",
                "rawOutput": {"error": "Permission denied by user"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "EDIT_FAILED_DONE"},
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        crash_once_match = re.search(r"@@crash_once_before_delta\s+(\S+)", full_prompt)
        if crash_once_match:
            flag_path = Path(crash_once_match.group(1))
            if not flag_path.exists():
                flag_path.write_text("crashed\n", encoding="utf-8")
                os._exit(1)
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"RECOVERED_AFTER_CRASH:turn={sess['turn_count']}"},
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        def _record_attempt(path_str: str | None) -> None:
            if not path_str:
                return
            with Path(path_str).open("a", encoding="utf-8") as fh:
                fh.write("attempt\n")

        crash_always_match = re.search(r"@@crash_always_before_delta(?:\s+(\S+))?", full_prompt)
        if crash_always_match:
            _record_attempt(crash_always_match.group(1))
            os._exit(1)

        crash_after_match = re.search(r"@@crash_after_delta(?:\s+(\S+))?", full_prompt)
        if crash_after_match:
            _record_attempt(crash_after_match.group(1))
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "PARTIAL_BEFORE_CRASH"},
            })
            await asyncio.sleep(0.05)
            os._exit(1)

        if "@@tool" in full_prompt:
            await self.send_update(sid, {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": "Checking file via tool."},
            })
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "Before tool."},
            })
            await self.send_update(sid, {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-1",
                "name": "read_file",
                "title": "Read example.py",
                "status": "in_progress",
                "rawInput": {"AbsolutePath": "/tmp/example.py"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-1",
                "status": "completed",
                "rawOutput": {"output": "ok-tool-output"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": "After tool."},
            })
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "inputTokens": 30,
                "outputTokens": 15,
                "totalTokens": 45,
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "@@perm_native" in full_prompt:
            perm_res = await self.server_request(
                "session/request_permission",
                {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "perm-native-1",
                        "name": "run_command",
                        "title": "Run shell command",
                        "kind": "execute",
                        "rawInput": {"CommandLine": "rm -rf /tmp/fake-target"},
                    },
                    "options": [
                        {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                        {"optionId": "reject_once", "name": "Reject once", "kind": "reject_once"},
                    ],
                },
            )
            outcome = (perm_res.get("outcome") or {}) if isinstance(perm_res, dict) else {}
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": f"PERM_NATIVE:{outcome.get('outcome')}:{outcome.get('optionId', '')}",
                },
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        legacy_match = re.search(r"@@perm_mcp_legacy(?:\s+(\S+)\s+(\S+))?", full_prompt)
        if legacy_match:
            server = legacy_match.group(1) or "hermes-antigravity-acp"
            tool = legacy_match.group(2) or "memory"
            full_name = f"mcp_{server}_{tool}"
            perm_res = await self.server_request(
                "session/request_permission",
                {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "perm-mcp-legacy-1",
                        "name": full_name,
                        "title": f"Run {full_name}",
                        "kind": "other",
                        "rawInput": {"action": "add"},
                    },
                    "options": [
                        {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                        {"optionId": "reject_once", "name": "Reject once", "kind": "reject_once"},
                    ],
                },
            )
            outcome = (perm_res.get("outcome") or {}) if isinstance(perm_res, dict) else {}
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": f"PERM_MCP_LEGACY:{outcome.get('outcome')}:{outcome.get('optionId', '')}",
                },
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        call_mcp_match = re.search(r"@@perm_call_mcp_tool(?:\s+(\S+)\s+(\S+))?", full_prompt)
        if call_mcp_match:
            server = call_mcp_match.group(1) or "hermes-antigravity-acp"
            tool = call_mcp_match.group(2) or "memory"
            perm_res = await self.server_request(
                "session/request_permission",
                {
                    "sessionId": sid,
                    "toolCall": {
                        "toolCallId": "perm-call-mcp-1",
                        "name": "call_mcp_tool",
                        "title": f"MCP Tool {tool}",
                        "kind": "execute",
                        "rawInput": {
                            "ServerName": server,
                            "ToolName": tool,
                            "Arguments": {"action": "add"},
                        },
                    },
                    "options": [
                        {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
                        {"optionId": "reject_once", "name": "Reject once", "kind": "reject_once"},
                    ],
                },
            )
            outcome = (perm_res.get("outcome") or {}) if isinstance(perm_res, dict) else {}
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": f"PERM_CALL_MCP:{outcome.get('outcome')}:{outcome.get('optionId', '')}",
                },
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "@@elicit_secret" in full_prompt:
            elicit_res = await self.server_request(
                "elicitation/create",
                {
                    "sessionId": sid,
                    "mode": "form",
                    "message": "Enter your API password",
                    "requestedSchema": {
                        "type": "object",
                        "properties": {
                            "password": {"type": "string", "title": "Password"},
                        },
                        "required": ["password"],
                    },
                },
            )
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": "ELICIT_SECRET:" + json.dumps(elicit_res, sort_keys=True),
                },
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "@@elicit" in full_prompt:
            elicit_res = await self.server_request(
                "elicitation/create",
                {
                    "sessionId": sid,
                    "mode": "form",
                    "message": "Choose target environment",
                    "requestedSchema": {
                        "type": "object",
                        "properties": {
                            "environment": {
                                "type": "string",
                                "title": "Environment",
                                "enum": ["staging", "prod"],
                            },
                            "confirm": {
                                "type": "boolean",
                                "title": "Confirm deploy",
                            },
                        },
                        "required": ["environment"],
                    },
                },
            )
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": "ELICIT:" + json.dumps(elicit_res, sort_keys=True),
                },
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        quiet_calls = re.findall(r"^@@call_bridge_quiet\s+(\S+)\s+(\{.*\})\s*$", full_prompt, re.MULTILINE)
        if quiet_calls:
            decoder = json.JSONDecoder()
            for idx, (tool_name, raw_json) in enumerate(quiet_calls, start=1):
                tool_args, _ = decoder.raw_decode(raw_json)
                call_id = f"tc-quiet-{idx}"
                await self.send_update(sid, {
                    "sessionUpdate": "tool_call",
                    "toolCallId": call_id,
                    "name": tool_name,
                    "title": f"MCP Tool {tool_name}",
                    "status": "in_progress",
                    "rawInput": tool_args,
                })
                outcome = await self._call_mcp_bridge(sess, tool_name, tool_args)
                call_result = outcome.get("call_result") if isinstance(outcome, dict) else None
                failed = not isinstance(call_result, dict) or bool(call_result.get("isError"))
                await self.send_update(sid, {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": call_id,
                    "status": "failed" if failed else "completed",
                    "rawOutput": outcome,
                })
            reply_match = re.search(r"^@@reply (.*)$", full_prompt, re.MULTILINE)
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": reply_match.group(1).replace("\\n", "\n") if reply_match else "Here you go.",
                },
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        bridge_match = re.search(r"@@call_bridge\s+(\S+)\s+(\{.*\})", full_prompt)
        if bridge_match:
            tool_name = bridge_match.group(1)
            raw_json = bridge_match.group(2)
            # Parse only the first valid JSON object in case trailing text follows on the line.
            decoder = json.JSONDecoder()
            tool_args, _ = decoder.raw_decode(raw_json)
            await self.send_update(sid, {
                "sessionUpdate": "agent_thought_chunk",
                "content": {"type": "text", "text": f"Calling bridged tool {tool_name}"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "tool_call",
                "toolCallId": "tc-bridge-1",
                "name": tool_name,
                "title": f"MCP Tool {tool_name}",
                "status": "in_progress",
                "rawInput": tool_args,
            })
            bridge_outcome = await self._call_mcp_bridge(sess, tool_name, tool_args)
            await self.send_update(sid, {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "tc-bridge-1",
                "status": "completed",
                "rawOutput": bridge_outcome,
            })
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": "BRIDGE_RESULT:" + json.dumps(bridge_outcome, ensure_ascii=False, sort_keys=True),
                },
            })
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "inputTokens": 50,
                "outputTokens": 25,
                "totalTokens": 75,
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "@@usage_turn_meta" in full_prompt:
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"USAGE_META[turn={turn_num}]"},
            })
            # Intermediate usage_update that should be overridden by PromptResponse._meta.antigravity.turnUsage
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "used": 1000,
                "size": 1048576,
                "inputTokens": 500,
                "outputTokens": 5,
            })
            await self.send({
                "id": rid,
                "result": {
                    "stopReason": "end_turn",
                    "usage": {
                        "used": 12159,
                        "size": 1048576,
                    },
                    "_meta": {
                        "antigravity": {
                            "turnUsage": {
                                "inputTokens": 2468,
                                "outputTokens": 26,
                                "cachedReadTokens": 9665,
                                "cachedWriteTokens": 0,
                                "thoughtTokens": 18,
                                "totalTokens": 12159,
                            },
                        },
                    },
                },
            })
            return

        if "@@usage_none" in full_prompt:
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"USAGE_NONE[turn={turn_num}]"},
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "@@usage_custom_window" in full_prompt:
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {"type": "text", "text": f"USAGE_WINDOW[turn={turn_num}]"},
            })
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "used": 4000,
                "size": 524288,
                "inputTokens": 3900,
                "outputTokens": 100,
                "totalTokens": 4000,
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        if "@@recall_memory" in full_prompt:
            inherited = " | ".join(sess.get("history") or [])
            sess["history"].append(full_prompt)
            self._save_shared_session(sid, sess)
            await self.send_update(sid, {
                "sessionUpdate": "agent_message_chunk",
                "content": {
                    "type": "text",
                    "text": (
                        f"RECALL[sid={sid},forked_from={sess.get('forked_from') or ''},"
                        f"turn={turn_num}]: {inherited}"
                    ),
                },
            })
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "inputTokens": 40,
                "outputTokens": 10,
                "totalTokens": 50,
                "size": 1000000,
            })
            await self.send({"id": rid, "result": {"stopReason": "end_turn"}})
            return

        # Default echo turn
        sess["history"].append(full_prompt)
        self._save_shared_session(sid, sess)
        await self.send_update(sid, {
            "sessionUpdate": "agent_thought_chunk",
            "content": {"type": "text", "text": f"Thinking on turn {turn_num}."},
        })
        summary_tag = (
            f"ECHO[sid={sid},turn={turn_num},model={sess['current_model']},"
            f"thinking={sess['current_thinking']},mode={sess['current_mode']},images={len(images)}"
        )
        if images:
            summary_tag += f",mime={images[0]['mimeType']}"
        summary_tag += f"]: {full_prompt}"
        await self.send_update(sid, {
            "sessionUpdate": "agent_message_chunk",
            "content": {"type": "text", "text": summary_tag},
        })
        await self.send_update(sid, {
            "sessionUpdate": "usage_update",
            "inputTokens": 42,
            "outputTokens": 12,
            "totalTokens": 54,
            "cachedTokens": 5,
            "thoughtTokens": 7,
            "size": 1000000,
        })
        await self.send({"id": rid, "result": {"stopReason": "end_turn"}})

    async def _accept_steer(
        self, steered: dict[str, Any], rid: Any, params: dict[str, Any], *, delayed: bool = False
    ) -> None:
        """A `session/prompt` while a `@@steerable` turn runs: supersede the live prompt (agy 1.5.x)."""
        text = "\n".join(
            str(blk.get("text") or "")
            for blk in params.get("prompt") or []
            if isinstance(blk, dict) and blk.get("type") == "text"
        )
        slow_ack = re.search(r"@@slow_ack\s+([0-9.]+)", text)
        if slow_ack and not delayed:
            # Acknowledge later without blocking the read loop, so further prompts still arrive.
            async def _later() -> None:
                await asyncio.sleep(float(slow_ack.group(1)))
                await self._accept_steer(steered, rid, params, delayed=True)

            task = asyncio.create_task(_later())
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            return
        if "@@reject_steer" in text:
            await self.send({"id": rid, "error": {"code": -32603, "message": "Steer rejected"}})
            return
        superseded = steered["live_rid"]
        steered["live_rid"] = rid
        steered["pending"].append(text)
        self._record_log({"_event": "steer_superseded", "rid": superseded, "by": rid})
        result: dict[str, Any] = {"stopReason": "end_turn"}
        if "@@ack_usage" in text:
            # The superseded prompt had ended its own step: it reports its own usage.
            result["usage"] = {"inputTokens": 400, "outputTokens": 30, "totalTokens": 430, "used": 430}
        await self.send({"id": superseded, "result": result})

    async def _run_steerable_turn(
        self, sid: str, sess: dict[str, Any], rid: Any, text: str, turn_num: int
    ) -> None:
        steered: dict[str, Any] = {"live_rid": rid, "pending": []}
        sess["steerable"] = steered
        usage = {"inputTokens": 0, "outputTokens": 0, "thoughtTokens": 0, "totalTokens": 0}
        step = 1
        segment = 0
        current = text
        deaf = False  # Set by a `deaf` segment: ignores session/cancel from then on.
        while True:
            match = _STEERABLE_RE.search(current)
            if match:
                tag = match.group(1) or f"seg{segment}"
                opts = (match.group(2) or "").split()
                max_chunks = next((int(o) for o in opts if o.isdigit()), 500)
                deaf = deaf or "deaf" in opts
                tail = None  # Chunks the current step still streams after a steer lands.
                for idx in range(max_chunks):
                    if sess["cancel_event"].is_set() and not deaf:
                        break
                    if steered["pending"] and tail is None:
                        tail = 3
                    if tail is not None:
                        if tail == 0:
                            break
                        tail -= 1
                    await self.send_update(sid, {
                        "sessionUpdate": "agent_message_chunk",
                        "messageId": f"step-{step}",
                        "content": {"type": "text", "text": f"{tag}-{idx} "},
                    })
                    await asyncio.sleep(0.02)
                # Each step re-reads the whole context: input grows, context fill does not add up.
                seg_usage = (5000 + 200 * segment, 20, 4)
            else:
                # Like live agy, the steered step's text opens with a paragraph break.
                await self.send_update(sid, {
                    "sessionUpdate": "agent_message_chunk",
                    "messageId": f"step-{step}",
                    "content": {
                        "type": "text",
                        "text": f"\n\nSTEERED[sid={sid},turn={turn_num},segment={segment}]: {current}",
                    },
                })
                seg_usage = (5000 + 200 * segment, 10, 2)
            usage["inputTokens"] += seg_usage[0]
            usage["outputTokens"] += seg_usage[1]
            usage["thoughtTokens"] += seg_usage[2]
            usage["totalTokens"] = usage["inputTokens"] + usage["outputTokens"]
            context_used = seg_usage[0] + seg_usage[1]
            if sess["cancel_event"].is_set() and not deaf:
                sess["steerable"] = None
                await self.send({
                    "id": steered["live_rid"],
                    "result": {"stopReason": "cancelled", "usage": dict(usage)},
                })
                return
            if steered["pending"]:
                # Each accepted steer prompt runs as its own step, in order.
                current = steered["pending"].pop(0)
                sess["history"].append(current)
                self._save_shared_session(sid, sess)
                segment += 1
                step += 2
                continue
            sess["steerable"] = None
            # Live agy's usage_update carries only context fill at the top level.
            await self.send_update(sid, {
                "sessionUpdate": "usage_update",
                "used": context_used,
                "size": 1048576,
            })
            await self.send({
                "id": steered["live_rid"],
                "result": {"stopReason": "end_turn", "usage": dict(usage)},
            })
            return

    async def handle_message(self, msg: dict[str, Any]) -> None:
        self._record_log(msg)

        # Response to a server-initiated request (permission / elicitation)
        if "id" in msg and "method" not in msg:
            rid = msg.get("id")
            fut = self._pending_server_reqs.get(rid)
            if fut is not None and not fut.done():
                if "error" in msg:
                    fut.set_result({"error": msg["error"]})
                else:
                    fut.set_result(dict(msg.get("result") or {}))
            return

        method = msg.get("method")
        rid = msg.get("id")
        params = msg.get("params") if isinstance(msg.get("params"), dict) else {}

        if method == "initialize":
            session_caps: dict[str, Any] = {"resume": {}}
            if not self.no_fork:
                session_caps["fork"] = {}
            if not self.no_close:
                session_caps["close"] = {}
            if not self.no_additional_directories:
                session_caps["additionalDirectories"] = {}
            await self.send({
                "id": rid,
                "result": {
                    "protocolVersion": 2,
                    "agentInfo": {"name": "fake-agy", "version": self.version},
                    "agentCapabilities": {
                        "promptCapabilities": {
                            "image": not self.no_images,
                            "audio": not self.no_audio,
                            "embeddedContext": not self.no_embedded_context,
                        },
                        "sessionCapabilities": session_caps,
                        "_meta": {
                            "antigravity": {
                                "systemPrompt": {"append": not self.no_system_append},
                            }
                        },
                    },
                    "authMethods": [],
                },
            })
            return

        if method == "session/new":
            if self.auth_fail_session_new:
                await self.send({
                    "id": rid,
                    "error": {"code": -32000, "message": "Authentication required"},
                })
                return
            self._session_counter += 1
            sid = f"fake-sess-{self._session_counter}"
            sess = self._make_session_state(sid, params)
            self._sessions[sid] = sess
            await self.send({"id": rid, "result": self._session_response_payload(sess)})
            await self.send_update(sid, {
                "sessionUpdate": "available_commands_update",
                "availableCommands": [{"name": "help"}],
            })
            return

        if method == "session/resume":
            sid = str(params.get("sessionId") or f"fake-resumed-{self._session_counter + 1}")
            if self.fail_resume:
                await self.send({
                    "id": rid,
                    "error": {"code": -32602, "message": f"Session not found: {sid}"},
                })
                return
            sess = self._sessions.get(sid)
            if sess is None:
                sess = self._make_session_state(sid, params)
                saved = self._load_shared_sessions().get(sid)
                if isinstance(saved, dict):
                    sess["turn_count"] = int(saved.get("turn_count", 0))
                    sess["history"] = list(saved.get("history") or [])
                    sess["forked_from"] = saved.get("forked_from")
                self._sessions[sid] = sess
            await self.send({"id": rid, "result": self._session_response_payload(sess)})
            return

        if method == "session/fork":
            parent_sid = str(params.get("sessionId") or "")
            if self.fail_fork:
                await self.send({
                    "id": rid,
                    "error": {"code": -32602, "message": f"Cannot fork session: {parent_sid}"},
                })
                return
            self._session_counter += 1
            new_sid = (
                parent_sid
                if self.same_sid_fork
                else f"fake-fork-{os.getpid()}-{self._session_counter}"
            )
            parent_mem = self._sessions.get(parent_sid) or self._load_shared_sessions().get(parent_sid) or {}
            sess = self._make_session_state(new_sid, params)
            sess["turn_count"] = int(parent_mem.get("turn_count", 0))
            sess["history"] = list(parent_mem.get("history") or [])
            sess["forked_from"] = parent_sid
            self._sessions[new_sid] = sess
            self._save_shared_session(new_sid, sess)
            await self.send({"id": rid, "result": self._session_response_payload(sess)})
            return

        if method == "session/close":
            sid = str(params.get("sessionId") or "")
            self._sessions.pop(sid, None)
            await self.send({"id": rid, "result": {}})
            return

        if method == "session/set_config_option":
            sid = str(params.get("sessionId") or "")
            sess = self._sessions.get(sid)
            if sess is None:
                await self.send({"id": rid, "error": {"code": -32602, "message": "Unknown session"}})
                return
            config_id = str(params.get("configId") or "")
            value = str(params.get("value") or "")
            if self.reject_thinking and config_id == "thought_level":
                await self.send({
                    "id": rid,
                    "error": {"code": -32602, "message": f"Invalid params: unsupported thought_level {value!r}"},
                })
                return
            updated = False
            for opt in sess["config_options"]:
                if opt.get("id") == config_id or opt.get("category") == config_id:
                    valid_vals = {o.get("value") for o in opt.get("options") or []}
                    if value not in valid_vals:
                        await self.send({
                            "id": rid,
                            "error": {"code": -32602, "message": f"Invalid value {value!r} for {config_id}"},
                        })
                        return
                    opt["currentValue"] = value
                    if config_id == "model" and self.per_model_thinking:
                        sess["current_model"] = value
                        rebuilt = _per_model_config_options(value, None)
                        for new_opt in rebuilt:
                            if new_opt["id"] == "mode":
                                new_opt["currentValue"] = sess["current_mode"]
                            elif new_opt["id"] == "thought_level":
                                sess["current_thinking"] = new_opt["currentValue"]
                        sess["config_options"] = rebuilt
                    elif config_id == "model":
                        sess["current_model"] = value
                    elif config_id == "thought_level":
                        sess["current_thinking"] = value
                    elif config_id == "mode":
                        sess["current_mode"] = value
                    updated = True
                    break
            if not updated:
                await self.send({"id": rid, "error": {"code": -32602, "message": f"Unknown configId {config_id}"}})
                return
            await self.send({"id": rid, "result": {"configOptions": copy.deepcopy(sess["config_options"])}})
            await self.send_update(sid, {
                "sessionUpdate": "config_option_update",
                "configOptions": copy.deepcopy(sess["config_options"]),
            })
            return

        if method == "session/set_model":
            sid = str(params.get("sessionId") or "")
            sess = self._sessions.get(sid)
            if sess is None:
                await self.send({"id": rid, "error": {"code": -32602, "message": "Unknown session"}})
                return
            sess["current_model"] = str(params.get("modelId") or sess["current_model"])
            await self.send({"id": rid, "result": {}})
            return

        if method == "session/set_mode":
            sid = str(params.get("sessionId") or "")
            sess = self._sessions.get(sid)
            if sess is None:
                await self.send({"id": rid, "error": {"code": -32602, "message": "Unknown session"}})
                return
            sess["current_mode"] = str(params.get("modeId") or sess["current_mode"])
            await self.send({"id": rid, "result": {}})
            return

        if method == "session/cancel":
            sid = str(params.get("sessionId") or "")
            sess = self._sessions.get(sid)
            if sess is not None:
                sess["cancel_event"].set()
            return

        if method == "session/prompt":
            crash_flag = self._sessions.get(str(params.get("sessionId") or ""), {}).get("crash_on_steer")
            if crash_flag:
                Path(crash_flag).write_text("crashed on steer\n", encoding="utf-8")
                os._exit(1)
            steered = self._sessions.get(str(params.get("sessionId") or ""), {}).get("steerable")
            if steered is not None and self.steers_with_prompt:
                await self._accept_steer(steered, rid, params)
                return
            task = asyncio.create_task(self.handle_prompt(rid, params))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            return

        if rid is not None:
            await self.send({
                "id": rid,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })

    async def run(self) -> int:
        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader(limit=40 * 1024 * 1024)
        protocol = asyncio.StreamReaderProtocol(reader)
        await loop.connect_read_pipe(lambda: protocol, sys.stdin)

        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    msg = json.loads(stripped.decode("utf-8"))
                except ValueError:
                    continue
                if isinstance(msg, dict):
                    await self.handle_message(msg)
        finally:
            for task in list(self._background_tasks):
                task.cancel()
            if self._background_tasks:
                await asyncio.gather(*self._background_tasks, return_exceptions=True)
            self._flush_log()
        return 0


def main() -> int:
    server = FakeAgyServer(sys.argv[1:])
    return asyncio.run(server.run())


if __name__ == "__main__":
    raise SystemExit(main())
