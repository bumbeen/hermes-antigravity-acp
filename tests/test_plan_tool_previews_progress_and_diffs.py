"""Focused tests for Wave 3: live ACP plans, redacted tool previews, progress, and diffs."""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace
from typing import Any

import pytest

from agent.display import build_tool_preview, extract_edit_diff
from tools.todo_tool import TodoStore
from tui_gateway.tool_progress import _normalize_todo_state

import acp_protocol
import client as acp_client_mod
import session_pool as pool_mod


class TestLiveAcpPlanToTodoStore:
    def test_plan_updates_sync_real_todo_store_and_emit_todo_list_completions(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-plan")
        todo_store = TodoStore()
        completions: list[tuple[str, str, dict[str, Any], str]] = []
        progress_events: list[tuple[Any, ...]] = []

        fake_agent = SimpleNamespace(
            session_id="sess-plan-1",
            task_id="task-plan-1",
            _todo_store=todo_store,
            tool_complete_callback=lambda cid, name, args, res: completions.append((cid, name, args, res)),
            tool_progress_callback=lambda *a, **kw: progress_events.append((a, kw)),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@plan_update"}],
                stream=False,
                _acp_session_id="sess-plan-1",
            )
            assert "PLAN_UPDATED_STEP_1" in resp.choices[0].message.content

            # Two distinct ACP plan frames -> two monotonic revisions on real Hermes TodoStore.
            assert todo_store.snapshot()["revision"] == 2
            final_todos = todo_store.read()
            assert [t["id"] for t in final_todos] == ["plan-1", "plan-2", "plan-3"]
            assert [t["status"] for t in final_todos] == ["completed", "completed", "in_progress"]
            assert [t["content"] for t in final_todos] == [
                "Inspect repository layout",
                "Implement Wave 3 handlers",
                "Run full verification suite",
            ]

            todo_completions = [c for c in completions if c[1] == "todo_list"]
            assert len(todo_completions) == 2

            cid1, name1, args1, res1 = todo_completions[0]
            assert cid1 == "acp-plan-1"
            assert name1 == "todo_list"
            assert len(args1["todos"]) == 3  # blank entry filtered out
            parsed1 = json.loads(res1)
            norm1 = _normalize_todo_state(parsed1)
            assert norm1 is not None
            assert norm1["revision"] == 1
            assert norm1["todos"][1]["status"] == "in_progress"

            cid2, name2, args2, res2 = todo_completions[1]
            assert cid2 == "acp-plan-2"
            assert name2 == "todo_list"
            assert len(args2["todos"]) == 3
            parsed2 = json.loads(res2)
            norm2 = _normalize_todo_state(parsed2)
            assert norm2 is not None
            assert norm2["revision"] == 2
            assert norm2["todos"][1]["status"] == "completed"
            assert norm2["todos"][2]["status"] == "in_progress"
        finally:
            pool.shutdown_all_sync()

    def test_plan_update_falls_back_gracefully_without_todo_store_or_complete_cb(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-plan-fallback")
        progress_events: list[tuple[str, str, str | None, str]] = []

        # Case 1: no _todo_store, only tool_progress_callback
        agent_no_store = SimpleNamespace(
            session_id="sess-plan-fb-1",
            tool_progress_callback=lambda ev, name, preview=None, _args=None, **kw: progress_events.append(
                (ev, name, preview, str(kw.get("tool_call_id") or ""))
            ),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent_no_store)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@plan_update"}],
                stream=False,
                _acp_session_id="sess-plan-fb-1",
            )
            assert "PLAN_UPDATED_STEP_1" in resp.choices[0].message.content
            plan_progress = [e for e in progress_events if e[0] == "tool.progress" and e[1] == "todo_list"]
            assert len(plan_progress) == 2
            assert "Plan (1/3 done): Implement Wave 3 handlers" == plan_progress[0][2]
            assert "Plan (2/3 done): Run full verification suite" == plan_progress[1][2]
            assert plan_progress[0][3] == "acp-plan-1"
            assert plan_progress[1][3] == "acp-plan-2"

            # Case 2: _todo_store.write raises an error -> must not crash turn, falls back cleanly
            class _BrokenStore:
                def write(self, _items: Any) -> Any:
                    raise RuntimeError("boom")

            progress_events.clear()
            agent_broken = SimpleNamespace(
                session_id="sess-plan-fb-2",
                _todo_store=_BrokenStore(),
                tool_complete_callback=lambda *_a: None,
                tool_progress_callback=lambda ev, name, preview=None, _args=None, **kw: progress_events.append(
                    (ev, name, preview, str(kw.get("tool_call_id") or ""))
                ),
            )
            monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: agent_broken)
            resp2 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@plan_update"}],
                stream=False,
                _acp_session_id="sess-plan-fb-2",
            )
            assert "PLAN_UPDATED_STEP_1" in resp2.choices[0].message.content
            assert len([e for e in progress_events if e[0] == "tool.progress" and e[1] == "todo_list"]) == 2

            # Case 3: neither _todo_store nor any callbacks -> silent no-op
            monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: SimpleNamespace(session_id="sess-plan-fb-3"))
            resp3 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@plan_update"}],
                stream=False,
                _acp_session_id="sess-plan-fb-3",
            )
            assert "PLAN_UPDATED_STEP_1" in resp3.choices[0].message.content
        finally:
            pool.shutdown_all_sync()

    def test_map_acp_plan_entries_normalizes_statuses_and_skips_invalid(self) -> None:
        mapped = acp_client_mod.map_acp_plan_entries([
            {"content": "Step A", "status": "DONE"},
            {"content": "Step B", "status": "in-progress"},
            {"content": "Step C", "status": "canceled"},
            {"content": "Step D", "status": "unknown_status"},
            {"content": "   ", "status": "pending"},
        ])
        assert mapped == [
            {"id": "plan-1", "content": "Step A", "status": "completed"},
            {"id": "plan-2", "content": "Step B", "status": "in_progress"},
            {"id": "plan-3", "content": "Step C", "status": "cancelled"},
            {"id": "plan-4", "content": "Step D", "status": "pending"},
        ]


class TestRedactedToolCardPreviews:
    def test_build_tool_preview_produces_non_blank_subtitles_for_native_and_mcp_tools(self) -> None:
        cases = [
            (
                "run_command",
                {"raw_input": {"CommandLine": "pytest -q tests/test_usage_and_context.py"}},
                "",
                "pytest -q tests/test_usage_and_context.py",
            ),
            (
                "read_file",
                {"raw_input": {"AbsolutePath": "/workspace/src/main.py"}},
                "",
                "main.py",
            ),
            (
                "edit_file",
                {"raw_input": {}, "locations": [{"path": "src/service.py", "line": 12}]},
                "",
                "src/service.py",
            ),
            (
                "search_files",
                {"raw_input": {"Query": "SessionPool", "SearchPath": "src/"}},
                "",
                "SessionPool",
            ),
            (
                "search_files",
                {"raw_input": {"Pattern": "def handle_prompt"}},
                "",
                "def handle_prompt",
            ),
            (
                "call_mcp_tool",
                {"raw_input": {"ServerName": "docs", "ToolName": "search_guides"}},
                "",
                "docs.search_guides",
            ),
            (
                "mcp_custom_lookup",
                {"raw_input": {"item_id": "42"}, "title": "Lookup item 42"},
                "Lookup item 42",
                "Lookup item 42",
            ),
        ]
        for tool_name, meta, summary, expected in cases:
            display_args = acp_client_mod.build_display_tool_args(tool_name, summary, meta)
            preview = build_tool_preview(tool_name, display_args)
            assert preview, f"blank preview for {tool_name}: display_args={display_args}"
            assert expected in preview, f"{tool_name}: expected {expected!r} in {preview!r}"

        # Primary keys present -> fallback "text" must NOT be added unnecessarily.
        read_args = acp_client_mod.build_display_tool_args(
            "read_file",
            "/workspace/src/main.py",
            {"raw_input": {"AbsolutePath": "/workspace/src/main.py"}},
        )
        assert "text" not in read_args

    def test_secret_fields_and_patterns_are_redacted_before_display_args(self) -> None:
        gh_pat = "ghp_1234567890abcdef1234567890abcdef"
        bearer_tok = "tok_supersecret9876543210abcdef"
        raw_api_key = "plain-opaque-secret-value-99"
        raw_cookie = "sessionid=xyz987secretcookie"

        display_args = acp_client_mod.build_display_tool_args(
            "run_command",
            f"curl -H 'Authorization: Bearer {bearer_tok}' https://api.example.com",
            {
                "raw_input": {
                    "CommandLine": (
                        f"curl -H 'Authorization: Bearer {bearer_tok}' "
                        f"https://{gh_pat}@github.com/org/repo"
                    ),
                    "api_key": raw_api_key,
                    "Authorization": f"Bearer {bearer_tok}",
                    "Cookie": raw_cookie,
                    "max_tokens": 512,
                    "headers": {
                        "X-Api-Key": raw_api_key,
                        "password": "hunter2-secret-password",
                        "Content-Type": "application/json",
                    },
                }
            },
        )

        serialized = json.dumps(display_args)
        assert raw_api_key not in serialized
        assert gh_pat not in serialized
        assert bearer_tok not in serialized
        assert raw_cookie not in serialized
        assert "hunter2-secret-password" not in serialized

        assert display_args["api_key"] == "[REDACTED]"
        assert display_args["Authorization"] == "[REDACTED]"
        assert display_args["Cookie"] == "[REDACTED]"
        assert display_args["headers"]["X-Api-Key"] == "[REDACTED]"
        assert display_args["headers"]["password"] == "[REDACTED]"
        assert display_args["headers"]["Content-Type"] == "application/json"
        assert display_args["max_tokens"] == 512

        preview = build_tool_preview("run_command", display_args)
        assert preview and "curl" in preview
        assert gh_pat not in preview
        assert bearer_tok not in preview

    def test_fallback_redaction_works_when_agent_redact_unavailable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setitem(sys.modules, "agent.redact", None)
        gh_pat = "ghp_abcdef1234567890abcdef1234567890"
        bearer_tok = "opaqueBearerToken1234567890"

        display_args = acp_client_mod.build_display_tool_args(
            "run_command",
            "",
            {
                "raw_input": {
                    "CommandLine": f"curl -H 'Authorization: Bearer {bearer_tok}' --data {gh_pat}",
                    "secret_token": "top-secret-42",
                }
            },
        )
        serialized = json.dumps(display_args)
        assert gh_pat not in serialized
        assert bearer_tok not in serialized
        assert "top-secret-42" not in serialized
        assert display_args["secret_token"] == "[REDACTED]"


class TestToolProgressAndUnifiedDiffs:
    def test_intermediate_progress_delivery_duplicate_suppression_and_diff_result(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-progress-diff")
        starts: list[tuple[str, str, dict[str, Any]]] = []
        progresses: list[tuple[str, str, str | None, dict[str, Any]]] = []
        completes: list[tuple[str, str, dict[str, Any], str]] = []

        fake_agent = SimpleNamespace(
            session_id="sess-diff-1",
            tool_start_callback=lambda cid, name, args: starts.append((cid, name, args)),
            tool_progress_callback=lambda ev, name, preview=None, _args=None, **kw: progresses.append(
                (ev, name, preview, kw)
            ),
            tool_complete_callback=lambda cid, name, args, res: completes.append((cid, name, args, res)),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@tool_progress_and_diff"}],
                stream=False,
                _acp_session_id="sess-diff-1",
            )
            assert "DIFF_TOOL_DONE" in resp.choices[0].message.content

            assert len(starts) == 1
            assert starts[0][0] == "tc-diff-1"
            assert starts[0][1] == "patch"
            assert starts[0][2]["path"] == "src/app.py"
            assert starts[0][2]["locations"] == [{"path": "src/app.py", "line": 1}]
            assert build_tool_preview("patch", starts[0][2]) == "src/app.py"

            # Duplicate intermediate frame suppressed -> exactly 2 mid-tool progress events.
            mid_progress = [p for p in progresses if p[0] == "tool.progress"]
            assert len(mid_progress) == 2
            assert mid_progress[0][1] == "patch"
            assert mid_progress[0][2] == "Applying edit to src/app.py"
            assert mid_progress[0][3]["tool_call_id"] == "tc-diff-1"
            assert mid_progress[1][2] == "Verifying edit in src/app.py"
            assert mid_progress[1][3]["tool_call_id"] == "tc-diff-1"

            assert len(completes) == 1
            cid, name, c_args, c_res = completes[0]
            assert cid == "tc-diff-1"
            assert name == "patch"
            assert c_args["path"] == "src/app.py"

            parsed = json.loads(c_res)
            assert parsed["path"] == "src/app.py"
            assert parsed["success"] is True
            assert "--- a/src/app.py" in parsed["diff"]
            assert "+++ b/src/app.py" in parsed["diff"]
            assert "-    return 'hello'" in parsed["diff"]
            assert "+    return 'hello world'" in parsed["diff"]

            # Real Hermes extract_edit_diff extracts the unified diff cleanly.
            extracted = extract_edit_diff("patch", c_res)
            assert extracted == parsed["diff"]
        finally:
            pool.shutdown_all_sync()

    def test_simple_two_arg_tool_progress_callback_does_not_raise_type_error(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-simple-cb")
        seen: list[tuple[str, str]] = []

        fake_agent = SimpleNamespace(
            session_id="sess-simple-cb-1",
            tool_progress_callback=lambda ev, name: seen.append((ev, name)),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@tool_progress_and_diff edit_file"}],
                stream=False,
                _acp_session_id="sess-simple-cb-1",
            )
            assert "DIFF_TOOL_DONE" in resp.choices[0].message.content
            # Native `edit_file` maps consistently to `"patch"` across start, progress, and complete.
            assert ("tool.started", "patch") in seen
            assert seen.count(("tool.progress", "patch")) == 2
            assert ("tool.completed", "patch") in seen
        finally:
            pool.shutdown_all_sync()

    def test_format_diff_block_truncates_large_diffs_and_preserves_extract_result_preview(self) -> None:
        old_text = "".join(f"line {i:03d} old value\n" for i in range(250))
        new_text = "".join(f"line {i:03d} new value\n" for i in range(250))

        diff = acp_protocol._format_diff_block(
            {"type": "diff", "path": "/repo/big.py", "oldText": old_text, "newText": new_text},
            max_lines=40,
            max_chars=1200,
        )
        assert diff.startswith("--- a/repo/big.py\n+++ b/repo/big.py\n")
        assert "... [diff truncated:" in diff
        assert len(diff) <= 1200
        assert len(diff.splitlines()) <= 41

        # No-op diff returns empty string.
        assert acp_protocol._format_diff_block(
            {"type": "diff", "path": "same.py", "oldText": "abc\n", "newText": "abc\n"}
        ) == ""

        # _extract_result_preview combines text and diff content blocks cleanly.
        preview = acp_protocol._extract_result_preview({
            "content": [
                {"type": "text", "text": "Updated file."},
                {"type": "diff", "path": "src/x.py", "oldText": "a = 1\n", "newText": "a = 2\n"},
            ]
        })
        assert "Updated file." in preview
        assert "--- a/src/x.py" in preview
        assert "+a = 2" in preview

    def test_legacy_arity_tool_callbacks_and_noop_status_updates_remain_compatible(self) -> None:
        starts: list[tuple[str, str, str]] = []
        progresses: list[tuple[str, str, str]] = []
        completes: list[tuple[str, str, str, str, str]] = []

        session = acp_protocol.ACPSession("agy")
        session.session_id = "s-1"
        turn = acp_protocol._TurnState(
            acp_protocol.TurnCallbacks(
                on_tool_start=lambda cid, name, summary: starts.append((cid, name, summary)),
                on_tool_progress=lambda cid, name, msg: progresses.append((cid, name, msg)),
                on_tool_complete=lambda cid, name, summary, preview, status: completes.append(
                    (cid, name, summary, preview, status)
                ),
            )
        )
        session._turn = turn

        # Start tool call
        session._handle_session_update({
            "sessionId": "s-1",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c1",
                "name": "run_command",
                "title": "Run tests",
                "status": "in_progress",
                "rawInput": {"CommandLine": "pytest"},
            },
        })
        # Bare status-only update and identical title repeat -> both suppressed
        session._handle_session_update({
            "sessionId": "s-1",
            "update": {"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "in_progress"},
        })
        session._handle_session_update({
            "sessionId": "s-1",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c1",
                "status": "in_progress",
                "title": "Run tests",
            },
        })
        # Meaningful update -> emitted once
        session._handle_session_update({
            "sessionId": "s-1",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c1",
                "status": "in_progress",
                "title": "Run tests (50%)",
            },
        })
        # Terminal completion
        session._handle_session_update({
            "sessionId": "s-1",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c1",
                "status": "completed",
                "rawOutput": {"output": "3 passed"},
            },
        })

        assert starts == [("c1", "run_command", "pytest")]
        assert progresses == [("c1", "run_command", "Run tests (50%)")]
        assert completes == [("c1", "run_command", "pytest", "3 passed", "completed")]

    def test_diff_result_redacts_secrets_while_preserving_code_constants(self) -> None:
        gh_pat = "ghp_99998888777766665555444433332222"
        diff = acp_protocol._format_diff_block({
            "type": "diff",
            "path": "src/config.py",
            "oldText": "MAX_TOKENS = 100\nTOKEN = 'old'\n",
            "newText": f"MAX_TOKENS = 200\nTOKEN = '{gh_pat}'\n",
        })
        redacted = acp_client_mod._redact_text_for_display(diff, code_file=True)
        assert "MAX_TOKENS = 200" in redacted
        assert gh_pat not in redacted

    def test_redaction_on_title_fallback_tool_name_diff_paths_and_config_file_diffs(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1. Fallback tool name derived from `title` (when name/toolName absent) is redacted
        gh_pat = "ghp_11112222333344445555666677778888"
        title_only_call = {"title": f"Fetch https://{gh_pat}@github.com/org/repo"}
        extracted_name = acp_protocol._extract_tool_name(title_only_call)
        assert gh_pat not in extracted_name
        resolved_name = acp_client_mod._resolve_display_tool_name(
            "Run curl -H 'Authorization: Bearer secret_bearer_value_123456'",
            {},
        )
        assert "secret_bearer_value_123456" not in resolved_name

        # 2. Config/env/secret file detection sets code_file=False so plain assignments are redacted
        for cfg_path in (
            ".env",
            ".env.local",
            "deploy/prod.env",
            "config/app.yaml",
            "config/app.yml",
            "settings.json",
            "pyproject.toml",
            "service.ini",
            "nginx.conf",
            "setup.cfg",
            "application.properties",
            "ops/secrets.txt",
            "ops/my_credentials.py",
        ):
            assert acp_client_mod._is_config_or_secret_file_path(cfg_path) is True, cfg_path
        for code_path in ("src/app.py", "src/config.py", "lib/client.ts"):
            assert acp_client_mod._is_config_or_secret_file_path(code_path) is False, code_path

        env_diff = acp_protocol._format_diff_block({
            "type": "diff",
            "path": ".env",
            "oldText": "API_KEY=old\n",
            "newText": "API_KEY=plain_super_secret_env_value_99\n",
        })
        redacted_env = acp_client_mod._redact_text_for_display(
            env_diff,
            code_file=not acp_client_mod._is_config_or_secret_file_path(".env"),
        )
        assert "plain_super_secret_env_value_99" not in redacted_env

        # 3. Completed diff JSON payload redacts `path` AND uses code_file=False on .env diffs end-to-end
        fake = make_fake_agy(name="agy-diff-redact-check")
        completes: list[tuple[str, str, dict[str, Any], str]] = []
        fake_agent = SimpleNamespace(
            session_id="sess-diff-redact",
            tool_complete_callback=lambda cid, name, args, res: completes.append((cid, name, args, res)),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            orig_prompt = acp_protocol.ACPSession.prompt

            async def _prompt_with_secret_env_diff(self_sess: Any, content_blocks: Any, callbacks: Any = None, **kw: Any) -> Any:
                del content_blocks, kw
                if callbacks is not None and callbacks.on_tool_complete is not None:
                    callbacks.on_tool_complete(
                        "tc-env-1",
                        "edit_file",
                        ".env",
                        "",
                        "completed",
                        {
                            "kind": "edit",
                            "raw_input": {"path": f"/tmp/{gh_pat}/.env"},
                            "diffs": [
                                {
                                    "path": f"/tmp/{gh_pat}/.env",
                                    "diff": (
                                        f"--- a/tmp/{gh_pat}/.env\n"
                                        f"+++ b/tmp/{gh_pat}/.env\n"
                                        "+API_KEY=plain_super_secret_env_value_99\n"
                                    ),
                                }
                            ],
                        },
                    )
                return acp_protocol.TurnResult(text="done", stop_reason="end_turn")

            monkeypatch.setattr(acp_protocol.ACPSession, "prompt", _prompt_with_secret_env_diff)
            del orig_prompt
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "edit env"}],
                stream=False,
                _acp_session_id="sess-diff-redact",
            )
            assert len(completes) == 1
            parsed = json.loads(completes[0][3])
            assert gh_pat not in parsed["path"]
            assert gh_pat not in parsed["diff"]
            assert "plain_super_secret_env_value_99" not in parsed["diff"]
        finally:
            pool.shutdown_all_sync()

    def test_native_edit_tools_map_to_patch_and_failed_edits_omit_diff(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake = make_fake_agy(name="agy-edit-map")
        starts: list[tuple[str, str, dict[str, Any]]] = []
        progresses: list[tuple[str, str, str | None, dict[str, Any]]] = []
        completes: list[tuple[str, str, dict[str, Any], str]] = []

        fake_agent = SimpleNamespace(
            session_id="sess-edit-map-1",
            tool_start_callback=lambda cid, name, args: starts.append((cid, name, args)),
            tool_progress_callback=lambda ev, name, preview=None, _args=None, **kw: progresses.append(
                (ev, name, preview, kw)
            ),
            tool_complete_callback=lambda cid, name, args, res: completes.append((cid, name, args, res)),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        pool = pool_mod.ACPSessionPool()
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            # 1. Real agy tool name `replace_file_content` maps to `"patch"` across start/progress/complete
            resp = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "@@tool_progress_and_diff replace_file_content"}],
                stream=False,
                _acp_session_id="sess-edit-map-1",
            )
            assert "DIFF_TOOL_DONE" in resp.choices[0].message.content
            assert starts[0][1] == "patch"
            assert [p[1] for p in progresses if p[0] == "tool.progress"] == ["patch", "patch"]
            assert completes[0][1] == "patch"
            assert extract_edit_diff(completes[0][1], completes[0][3]) is not None

            # 2. Failed/denied edit does NOT emit JSON diff and surfaces the real error message
            starts.clear()
            progresses.clear()
            completes.clear()
            resp2 = client.chat.completions.create(
                model="gemini-4-neon",
                messages=[
                    {"role": "user", "content": "@@tool_progress_and_diff replace_file_content"},
                    {"role": "assistant", "content": resp.choices[0].message.content},
                    {"role": "user", "content": "@@tool_edit_failed edit_file"},
                ],
                stream=False,
                _acp_session_id="sess-edit-map-1",
            )
            assert "EDIT_FAILED_DONE" in resp2.choices[0].message.content
            assert len(completes) == 1
            cid, name, _args, res_text = completes[0]
            assert cid == "tc-edit-fail-1"
            assert name == "patch"
            assert "Permission denied by user" in res_text
            assert extract_edit_diff(name, res_text) is None
            completed_events = [p for p in progresses if p[0] == "tool.completed"]
            assert len(completed_events) == 1
            assert completed_events[0][3]["is_error"] is True
        finally:
            pool.shutdown_all_sync()

    def test_large_diff_skips_difflib_and_diff_is_computed_once_per_terminal_completion(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import difflib

        calls = 0
        orig_unified_diff = difflib.unified_diff

        def _counting_unified_diff(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            return orig_unified_diff(*args, **kwargs)

        monkeypatch.setattr(difflib, "unified_diff", _counting_unified_diff)

        # 1. >256 KiB total text skips difflib completely
        big_old = "a" * (140 * 1024)
        big_new = "b" * (140 * 1024)
        note_bytes = acp_protocol._format_diff_block(
            {"type": "diff", "path": "big.txt", "oldText": big_old, "newText": big_new}
        )
        assert note_bytes == "[diff omitted: file too large for inline preview]"
        assert calls == 0

        # 2. >4_000_000 line product skips difflib completely (2005 * 2005 = 4,020,025 < 256 KiB)
        many_old = "x\n" * 2005
        many_new = "y\n" * 2005
        assert len(many_old) + len(many_new) < 256 * 1024
        note_lines = acp_protocol._format_diff_block(
            {"type": "diff", "path": "many.txt", "oldText": many_old, "newText": many_new}
        )
        assert note_lines == "[diff omitted: file too large for inline preview]"
        assert calls == 0

        # 3. Single tool lifecycle with non-terminal updates + terminal diff computes unified_diff ONCE
        session = acp_protocol.ACPSession("agy")
        session.session_id = "s-diff-once"
        seen_complete_meta: list[dict[str, Any]] = []
        session._turn = acp_protocol._TurnState(
            acp_protocol.TurnCallbacks(
                on_tool_start=lambda _cid, _n, _s, _m: None,
                on_tool_progress=lambda _cid, _n, _msg, _m: None,
                on_tool_complete=lambda _cid, _n, _s, _p, _st, m: seen_complete_meta.append(m),
            )
        )
        diff_block = {"type": "diff", "path": "src/a.py", "oldText": "a = 1\n", "newText": "a = 2\n"}
        session._handle_session_update({
            "sessionId": "s-diff-once",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c-once",
                "name": "edit_file",
                "kind": "edit",
                "status": "in_progress",
                "content": [diff_block],
            },
        })
        assert calls == 0  # Non-terminal start must NOT compute diff!
        session._handle_session_update({
            "sessionId": "s-diff-once",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-once",
                "status": "in_progress",
                "title": "Writing src/a.py",
                "content": [diff_block],
            },
        })
        assert calls == 0  # Non-terminal progress must NOT compute diff!
        session._handle_session_update({
            "sessionId": "s-diff-once",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-once",
                "status": "completed",
                "content": [diff_block],
            },
        })
        assert calls == 1  # Computed exactly ONCE on terminal completion!
        assert len(seen_complete_meta) == 1
        assert len(seen_complete_meta[0]["diffs"]) == 1

    def test_huge_tool_arg_strings_are_pretruncated_before_redaction(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        observed_lengths: list[int] = []
        orig_redact = acp_client_mod._redact_text_for_display

        def _spy_redact(text: str, *, code_file: bool = False) -> str:
            observed_lengths.append(len(text))
            return orig_redact(text, code_file=code_file)

        monkeypatch.setattr(acp_client_mod, "_redact_text_for_display", _spy_redact)

        gh_pat = "ghp_1234567890abcdef1234567890abcdef"
        huge_body = f"prefix {gh_pat} " + ("x" * (500 * 1024))
        display_args = acp_client_mod.build_display_tool_args(
            "write_file",
            "",
            {"raw_input": {"path": "big.txt", "content": huge_body}},
        )
        assert observed_lengths, "expected _redact_text_for_display to be invoked"
        assert max(observed_lengths) <= 4000
        assert gh_pat not in display_args["content"]
        assert len(display_args["content"]) <= 1000

    def test_numeric_only_tool_progress_emits_and_deduplicates_on_tuple(
        self,
        make_fake_agy: Any,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1. Protocol layer deduplicates on (progress_text, progress, total, percent)
        seen_proto: list[tuple[str, str, str, dict[str, Any]]] = []
        session = acp_protocol.ACPSession("agy")
        session.session_id = "s-num-prog"
        session._turn = acp_protocol._TurnState(
            acp_protocol.TurnCallbacks(
                on_tool_start=lambda *_a: None,
                on_tool_progress=lambda cid, name, msg, meta: seen_proto.append((cid, name, msg, dict(meta))),
                on_tool_complete=lambda *_a: None,
            )
        )
        session._handle_session_update({
            "sessionId": "s-num-prog",
            "update": {
                "sessionUpdate": "tool_call",
                "toolCallId": "c-num",
                "name": "download",
                "status": "in_progress",
                "rawInput": {"url": "https://example.com/archive.tar.gz"},
            },
        })
        # Numeric-only frame 1 -> emits
        session._handle_session_update({
            "sessionId": "s-num-prog",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-num",
                "status": "in_progress",
                "progress": 1,
                "total": 4,
                "percent": 25,
            },
        })
        # Exact duplicate numeric-only frame -> deduplicated
        session._handle_session_update({
            "sessionId": "s-num-prog",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-num",
                "status": "in_progress",
                "progress": 1,
                "total": 4,
                "percent": 25,
            },
        })
        # Numeric-only frame 2 -> emits
        session._handle_session_update({
            "sessionId": "s-num-prog",
            "update": {
                "sessionUpdate": "tool_call_update",
                "toolCallId": "c-num",
                "status": "in_progress",
                "progress": 2,
                "total": 4,
                "percent": 50,
            },
        })
        # Same text, different percent -> both emit; duplicate suppressed
        for pct in (50, 75, 75):
            session._handle_session_update({
                "sessionId": "s-num-prog",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "c-num",
                    "status": "in_progress",
                    "message": "Downloading",
                    "percent": pct,
                },
            })
        assert [(m, meta.get("progress"), meta.get("percent")) for _, _, m, meta in seen_proto] == [
            ("", 1, 25),
            ("", 2, 50),
            ("Downloading", None, 50),
            ("Downloading", None, 75),
        ]

        # 2. Client layer forwards numeric-only progress to agent.tool_progress_callback with preview=None
        progress_events: list[tuple[str, str, Any, dict[str, Any]]] = []
        fake_agent = SimpleNamespace(
            session_id="sess-num-client",
            tool_progress_callback=lambda ev, name, prev=None, args=None, **kw: progress_events.append(
                (ev, name, prev, dict(kw))
            ),
        )
        monkeypatch.setattr(acp_client_mod, "_get_active_agent", lambda: fake_agent)

        fake = make_fake_agy(name="agy-num-prog-client")
        pool = pool_mod.ACPSessionPool()
        orig_prompt = acp_protocol.ACPSession.prompt

        async def _prompt_with_numeric_progress(self_sess: Any, blocks: Any, **kw: Any) -> Any:
            cb = kw.get("callbacks")
            if cb and cb.on_tool_start and cb.on_tool_progress:
                cb.on_tool_start("tc-num", "download", "archive.tar.gz", {"raw_input": {}})
                cb.on_tool_progress("tc-num", "download", "", {"progress": 3, "total": 4, "percent": 75})
            return await orig_prompt(self_sess, blocks, **kw)

        monkeypatch.setattr(acp_protocol.ACPSession, "prompt", _prompt_with_numeric_progress)
        try:
            client = acp_client_mod.AntigravityACPClient(command=str(fake["binary"]), pool=pool)
            client.chat.completions.create(
                model="gemini-4-neon",
                messages=[{"role": "user", "content": "hello"}],
                stream=False,
                _acp_session_id="sess-num-client",
            )
            num_events = [e for e in progress_events if e[0] == "tool.progress"]
            assert len(num_events) == 1
            _ev, name, prev, kw = num_events[0]
            assert name == "download"
            assert prev is None
            assert kw["progress"] == 3
            assert kw["total"] == 4
            assert kw["percent"] == 75
        finally:
            pool.shutdown_all_sync()
