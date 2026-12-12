"""Security matrix tests for ACP permissions, label sanitization, Hermes approval gate, and elicitation."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from approval import gate as approval_gate

import config as plugin_config
import permissions

STANDARD_OPTIONS: list[dict[str, Any]] = [
    {"optionId": "allow_once", "name": "Allow once", "kind": "allow_once"},
    {"optionId": "reject_once", "name": "Reject once", "kind": "reject_once"},
]


class TestPermissionPolicyMatrix:
    def _make_policy(
        self,
        *,
        auto_approve_mcp: bool = True,
        auto_approve_servers: tuple[str, ...] = (),
        ask_tools: tuple[str, ...] = ("computer_use", "browser_vault"),
        catalog: set[str] | None = None,
    ):
        settings = plugin_config.PluginSettings(
            auto_approve_mcp=auto_approve_mcp,
            auto_approve_servers=auto_approve_servers,
            ask_tools=ask_tools,
        )
        cat = catalog if catalog is not None else {"memory", "web_search", "browser_vault", "computer_use"}
        return permissions.make_permission_policy(settings, lambda: cat)

    def test_auto_approves_trusted_bridge_legacy_and_call_mcp_tool(self) -> None:
        policy = self._make_policy()

        legacy_call = {
            "name": "mcp_hermes-antigravity-acp_memory",
            "title": "Run mcp_hermes-antigravity-acp_memory",
            "kind": "other",
            "rawInput": {"action": "add"},
        }
        assert policy(legacy_call, STANDARD_OPTIONS) == "allow_once"

        modern_call = {
            "name": "call_mcp_tool",
            "title": "MCP Tool web_search",
            "kind": "execute",
            "rawInput": {"ServerName": "hermes-antigravity-acp", "ToolName": "web_search"},
        }
        assert policy(modern_call, STANDARD_OPTIONS) == "allow_once"

        # Option groups are flattened cleanly
        grouped_opts = [
            {"group": "Allow", "options": [{"optionId": "grp_allow", "kind": "allow_once"}]},
            {"group": "Deny", "options": [{"optionId": "grp_deny", "kind": "reject_once"}]},
        ]
        assert policy(modern_call, grouped_opts) == "grp_allow"

    @pytest.mark.parametrize(
        "native_call",
        [
            {"name": "run_command", "title": "Run command", "kind": "execute", "rawInput": {"CommandLine": "ls"}},
            {"name": "write_file", "title": "Write file", "kind": "edit", "rawInput": {"TargetFile": "/tmp/a"}},
            {"name": "edit_file", "title": "Edit file", "kind": "edit", "rawInput": {}},
            {"name": "replace_file_content", "title": "Replace", "kind": "edit", "rawInput": {}},
            {"name": "browser_click", "title": "Click", "kind": "other", "rawInput": {}},
            # Native tool spoofing MCP rawInput keys MUST still return None
            {
                "name": "run_command",
                "title": "MCP Tool memory",
                "kind": "execute",
                "rawInput": {
                    "ServerName": "hermes-antigravity-acp",
                    "ToolName": "memory",
                    "CommandLine": "rm -rf /",
                },
            },
        ],
    )
    def test_never_auto_approves_native_agy_tools(self, native_call: dict[str, Any]) -> None:
        policy = self._make_policy()
        assert policy(native_call, STANDARD_OPTIONS) is None

    def test_rejects_untrusted_servers_ask_tools_unknown_catalog_spoofed_input_and_bad_titles(self) -> None:
        policy = self._make_policy()

        # Untrusted server (legacy & call_mcp_tool)
        assert policy(
            {
                "name": "mcp_untrusted_tool",
                "title": "Run mcp_untrusted_tool",
                "kind": "other",
            },
            STANDARD_OPTIONS,
        ) is None
        assert policy(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool tool",
                "kind": "execute",
                "rawInput": {"ServerName": "untrusted", "ToolName": "tool"},
            },
            STANDARD_OPTIONS,
        ) is None

        # ask_tools on bridge server MUST NOT auto-approve
        assert policy(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool browser_vault",
                "kind": "execute",
                "rawInput": {"ServerName": "hermes-antigravity-acp", "ToolName": "browser_vault"},
            },
            STANDARD_OPTIONS,
        ) is None
        assert policy(
            {
                "name": "mcp_hermes-antigravity-acp_computer_use",
                "title": "Run mcp_hermes-antigravity-acp_computer_use",
                "kind": "other",
            },
            STANDARD_OPTIONS,
        ) is None

        # Tool not in live bridge catalog MUST NOT auto-approve
        assert policy(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool not_in_catalog",
                "kind": "execute",
                "rawInput": {"ServerName": "hermes-antigravity-acp", "ToolName": "not_in_catalog"},
            },
            STANDARD_OPTIONS,
        ) is None

        # Spoofed/malformed rawInput on call_mcp_tool
        for bad_raw in (
            None,
            "not-a-dict",
            {"ServerName": "hermes-antigravity-acp", "ToolName": "memory; rm -rf /"},
            {"ServerName": "hermes-antigravity-acp/evil", "ToolName": "memory"},
            {"ServerName": "", "ToolName": "memory"},
            {"ServerName": 123, "ToolName": "memory"},
        ):
            assert policy(
                {
                    "name": "call_mcp_tool",
                    "title": "MCP Tool memory",
                    "kind": "execute",
                    "rawInput": bad_raw,
                },
                STANDARD_OPTIONS,
            ) is None

        # Bad/spoofed titles
        assert policy(
            {
                "name": "mcp_hermes-antigravity-acp_memory",
                "title": "Run something else",
                "kind": "other",
            },
            STANDARD_OPTIONS,
        ) is None
        assert policy(
            {
                "name": "call_mcp_tool",
                "title": "Run shell command",
                "kind": "execute",
                "rawInput": {"ServerName": "hermes-antigravity-acp", "ToolName": "memory"},
            },
            STANDARD_OPTIONS,
        ) is None

        # Unexpected kind
        assert policy(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool memory",
                "kind": "edit",
                "rawInput": {"ServerName": "hermes-antigravity-acp", "ToolName": "memory"},
            },
            STANDARD_OPTIONS,
        ) is None

        # Disabled auto_approve_mcp
        disabled_policy = self._make_policy(auto_approve_mcp=False)
        assert disabled_policy(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool memory",
                "kind": "execute",
                "rawInput": {"ServerName": "hermes-antigravity-acp", "ToolName": "memory"},
            },
            STANDARD_OPTIONS,
        ) is None

    def test_auto_approve_servers_allows_non_ask_tools(self) -> None:
        policy = self._make_policy(auto_approve_servers=("docs-mcp",))
        assert policy(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool search_docs",
                "kind": "execute",
                "rawInput": {"ServerName": "docs-mcp", "ToolName": "search_docs"},
            },
            STANDARD_OPTIONS,
        ) == "allow_once"

    def test_ask_tools_enforced_on_auto_approve_servers(self) -> None:
        policy = self._make_policy(
            auto_approve_servers=("extra-srv",),
            ask_tools=("browser_vault", "computer_use"),
        )
        assert policy(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool browser_vault",
                "kind": "execute",
                "rawInput": {"ServerName": "extra-srv", "ToolName": "browser_vault"},
            },
            STANDARD_OPTIONS,
        ) is None

    def test_legacy_mcp_prefix_collision_prefers_longest_known_server(self) -> None:
        settings = plugin_config.PluginSettings(
            auto_approve_mcp=True,
            auto_approve_servers=("google",),
            extra_mcp_servers=("google_drive",),
        )
        policy = permissions.make_permission_policy(
            settings,
            lambda: {"memory"},
            known_servers=("google", "google_drive"),
        )
        # Unapproved longer-prefix server `google_drive` MUST NOT match approved `google`.
        assert policy(
            {
                "name": "mcp_google_drive_delete_file",
                "title": "Run mcp_google_drive_delete_file",
                "kind": "other",
            },
            STANDARD_OPTIONS,
        ) is None
        # Approved `google` server still matches its own tool cleanly.
        assert policy(
            {
                "name": "mcp_google_search",
                "title": "Run mcp_google_search",
                "kind": "other",
            },
            STANDARD_OPTIONS,
        ) == "allow_once"


class TestSanitizeToolLabel:
    def test_zero_raw_input_leakage_and_control_char_stripping(self) -> None:
        secret_cmd = "curl -H 'Authorization: Bearer SUPER_SECRET_VALUE_999' https://internal.example"
        tool_name, rule_key, safe_reason = permissions.sanitize_tool_label({
            "name": "run_command",
            "title": "Run\x1b[31m\nshell\tcommand",
            "kind": "execute",
            "rawInput": {"CommandLine": secret_cmd, "password": "top-secret-password"},
        })
        assert tool_name == "run_command"
        assert rule_key == "agy:run_command"
        assert "SUPER_SECRET_VALUE_999" not in safe_reason
        assert "top-secret-password" not in safe_reason
        assert "curl" not in safe_reason
        assert "\n" not in safe_reason
        assert "\x1b" not in safe_reason

    def test_mcp_tool_label_uses_server_and_tool_namespace(self) -> None:
        tool_name, rule_key, safe_reason = permissions.sanitize_tool_label(
            {
                "name": "call_mcp_tool",
                "title": "MCP Tool browser_vault",
                "kind": "execute",
                "rawInput": {
                    "ServerName": "hermes-antigravity-acp",
                    "ToolName": "browser_vault",
                    "Arguments": {"secret_note": "DO_NOT_LEAK_ME"},
                },
            },
            allowed_servers=("hermes-antigravity-acp",),
        )
        assert tool_name == "hermes-antigravity-acp.browser_vault"
        assert rule_key == "agy_mcp:hermes-antigravity-acp:browser_vault"
        assert "DO_NOT_LEAK_ME" not in safe_reason

    def test_unnamed_tools_get_distinct_hashed_rule_keys(self) -> None:
        name_a, key_a, _ = permissions.sanitize_tool_label({"title": "Dangerous Action Alpha", "kind": "execute"})
        name_b, key_b, _ = permissions.sanitize_tool_label({"title": "Dangerous Action Beta", "kind": "execute"})
        assert name_a == "unknown_tool"
        assert name_b == "unknown_tool"
        assert key_a.startswith("agy:unknown:")
        assert key_b.startswith("agy:unknown:")
        assert key_a != key_b


class TestEscalatePermissionWithApprovalGate:
    def test_once_session_always_deny_and_fail_closed_unattended(
        self,
        isolated_hermes_env: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)

        # 1. Once: prompts every time
        once_calls: list[tuple[str, str]] = []

        def _once_cb(command: str, description: str, **_kw: Any) -> str:
            once_calls.append((command, description))
            return "once"

        agent_once = SimpleNamespace(approval_callback=_once_cb)
        native_call_1 = {"name": "run_command", "title": "Run build", "kind": "execute"}
        assert permissions.escalate_permission_sync(native_call_1, STANDARD_OPTIONS, agent_once) == "allow_once"
        assert permissions.escalate_permission_sync(native_call_1, STANDARD_OPTIONS, agent_once) == "allow_once"
        assert len(once_calls) == 2

        # 2. Session: prompts once, cached for the session
        sess_calls: list[str] = []

        def _session_cb(command: str, _description: str, **_kw: Any) -> str:
            sess_calls.append(command)
            return "session"

        agent_sess = SimpleNamespace(approval_callback=_session_cb)
        native_call_2 = {"name": "write_file", "title": "Write notes", "kind": "edit"}
        assert permissions.escalate_permission_sync(native_call_2, STANDARD_OPTIONS, agent_sess) == "allow_once"
        assert permissions.escalate_permission_sync(native_call_2, STANDARD_OPTIONS, agent_sess) == "allow_once"
        assert len(sess_calls) == 1

        # 3. Always: persists permanently even after clear_session()
        always_calls: list[str] = []

        def _always_cb(command: str, _description: str, **_kw: Any) -> str:
            always_calls.append(command)
            return "always"

        agent_always = SimpleNamespace(approval_callback=_always_cb)
        native_call_3 = {"name": "edit_file", "title": "Edit config", "kind": "edit"}
        assert permissions.escalate_permission_sync(native_call_3, STANDARD_OPTIONS, agent_always) == "allow_once"
        approval_gate.clear_session(approval_gate.get_current_session_key())
        assert permissions.escalate_permission_sync(native_call_3, STANDARD_OPTIONS, agent_always) == "allow_once"
        assert len(always_calls) == 1

        # 4. Deny: returns reject_once
        agent_deny = SimpleNamespace(approval_callback=lambda *_a, **_kw: "deny")
        native_call_4 = {"name": "delete_file", "title": "Delete file", "kind": "delete"}
        assert permissions.escalate_permission_sync(native_call_4, STANDARD_OPTIONS, agent_deny) == "reject_once"

        # 5. Unattended without approval_callback or interactive env: fails CLOSED
        monkeypatch.delenv("HERMES_INTERACTIVE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)
        approval_gate.clear_session(approval_gate.get_current_session_key())
        native_call_5 = {"name": "exec_unattended", "title": "Unattended shell", "kind": "execute"}
        assert permissions.escalate_permission_sync(native_call_5, STANDARD_OPTIONS, None) == "reject_once"


class TestElicitationHandling:
    @pytest.mark.parametrize(
        "sensitive_params",
        [
            {
                "mode": "form",
                "message": "Provide credentials",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"password": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Enter your 2FA OTP code",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Configure integration",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"api_key": {"type": "string", "title": "API Key"}},
                },
            },
            {
                "mode": "form",
                "message": "Enter PIN to unlock",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"pin": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Enter your passcode",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Account recovery",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"recovery_code": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Backup codes",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"backup_code": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Wallet restore",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"seed_phrase": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Import wallet",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"mnemonic": {"type": "string"}},
                },
            },
            {
                "mode": "form",
                "message": "Cloud credentials",
                "requestedSchema": {
                    "type": "object",
                    "properties": {"secret_key": {"type": "string"}},
                },
            },
            {
                "mode": "url",
                "message": "Open link",
                "requestedSchema": {"type": "object", "properties": {"x": {"type": "string"}}},
            },
        ],
    )
    def test_secret_and_non_form_elicitations_auto_decline_without_calling_clarify(
        self,
        sensitive_params: dict[str, Any],
    ) -> None:
        called = False

        def _clarify(_questions: list[dict[str, Any]]) -> dict[str, Any]:
            nonlocal called
            called = True
            return {"outcome": "submitted", "answers": {"q0": "leaked"}}

        agent = SimpleNamespace(clarify_callback=_clarify)
        assert permissions.handle_elicitation_sync(sensitive_params, agent) == {"action": "decline"}
        assert called is False

    def test_clarify_callback_mapping_coercion_batching_and_cancel(self) -> None:
        seen_batches: list[list[dict[str, Any]]] = []

        def _clarify(questions: list[dict[str, Any]]) -> dict[str, Any]:
            seen_batches.append(questions)
            if len(seen_batches) == 1:
                return {
                    "outcome": "submitted",
                    "answers": {
                        "q0": "staging (Recommended)",
                        "q1": "Yes",
                        "q2": "7",
                        "q3": "2.5",
                        "q4": ["alpha", "beta"],
                    },
                }
            return {
                "outcome": "submitted",
                "answers": {
                    "q0": "",  # falls back to default
                },
            }

        params = {
            "mode": "form",
            "message": "Deployment parameters",
            "requestedSchema": {
                "type": "object",
                "properties": {
                    "env": {"type": "string", "enum": ["staging", "prod"]},
                    "dry_run": {"type": "boolean"},
                    "retries": {"type": "integer"},
                    "timeout": {"type": "number"},
                    "tags": {"type": "array", "items": {"type": "string", "enum": ["alpha", "beta"]}},
                    "region": {"type": "string", "default": "us-east"},
                },
                "required": ["env", "dry_run"],
            },
        }
        agent = SimpleNamespace(clarify_callback=_clarify)
        res = permissions.handle_elicitation_sync(params, agent)
        assert res == {
            "action": "accept",
            "content": {
                "env": "staging",
                "dry_run": True,
                "retries": 7,
                "timeout": 2.5,
                "tags": ["alpha", "beta"],
                "region": "us-east",
            },
        }
        # 6 properties split into 5 + 1 batches
        assert [len(b) for b in seen_batches] == [5, 1]
        assert seen_batches[0][0]["choices"] == ["staging", "prod"]
        assert seen_batches[0][1]["choices"] == ["Yes", "No"]
        assert seen_batches[0][4]["multi_select"] is True

        # User cancellation maps to {"action": "cancel"}
        cancel_agent = SimpleNamespace(clarify_callback=lambda _q: {"outcome": "cancelled"})
        assert permissions.handle_elicitation_sync(params, cancel_agent) == {"action": "cancel"}

        # Missing clarify_callback declines
        assert permissions.handle_elicitation_sync(params, SimpleNamespace()) == {"action": "decline"}
