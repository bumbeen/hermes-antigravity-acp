"""Tests for LoopbackMCPBridge, mcp_stdio_shim, memory mirroring, session_search, and lazy MCP bridge."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextvars
import json
import os
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace
from typing import Any
from urllib import error as urllib_error
from urllib import request as urllib_request

import pytest

from agent.memory_manager import MemoryManager
from agent.memory_provider import MemoryProvider
from tools.memory_tool import MemoryStore

import config as plugin_config
import hermes_bridge_tools
import mcp_bridge
import mcp_stdio_shim


class _FakeExternalMemoryProvider(MemoryProvider):
    """Minimal external MemoryProvider tracking mirrored writes and custom tool calls."""

    def __init__(self) -> None:
        self.writes: list[tuple[str, str, str, dict[str, Any]]] = []
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []

    @property
    def name(self) -> str:
        return "fake-external-memory"

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs: Any) -> None:
        del session_id, kwargs

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "fake_memory_recall",
                    "description": "Recall facts from fake external memory",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            }
        ]

    def handle_tool_call(self, tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
        del kwargs
        self.tool_calls.append((tool_name, dict(args)))
        return json.dumps({"success": True, "provider": self.name, "query": args.get("query")})

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self.writes.append((action, target, content, dict(metadata or {})))


class _FakeRegistry:
    """Isolated registry double for testing lazy mcp_list/mcp_call strict server scoping."""

    def __init__(
        self,
        toolsets: dict[str, list[str]],
        defs: dict[str, dict[str, Any]],
        dispatch_fn: Any = None,
    ) -> None:
        self._toolsets = toolsets
        self._defs = defs
        self._dispatch_fn = dispatch_fn

    def get_tool_names_for_toolset(self, toolset: str) -> list[str]:
        return list(self._toolsets.get(toolset, []))

    def get_definitions(self, names: set[str], quiet: bool = True) -> list[dict[str, Any]]:
        del quiet
        return [
            {"type": "function", "function": self._defs[n]}
            for n in sorted(names)
            if n in self._defs
        ]

    def dispatch(self, name: str, args: dict[str, Any], **kwargs: Any) -> Any:
        if callable(self._dispatch_fn):
            return self._dispatch_fn(name, args, **kwargs)
        return json.dumps({"error": f"No dispatch configured for {name}"})


def _http_request(
    url: str,
    *,
    method: str = "POST",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    opener = urllib_request.build_opener(urllib_request.ProxyHandler({}))
    req = urllib_request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with opener.open(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib_error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw) if raw else {}
        except ValueError:
            payload = {"raw": raw}
        return exc.code, payload


class TestLoopbackBridgeAndStdioShim:
    def test_stdio_shim_end_to_end_ignores_poison_http_proxy(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def catalog_provider(_agent: Any) -> list[dict[str, Any]]:
            return [
                {
                    "name": "echo_tool",
                    "description": "Echo input back",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"msg": {"type": "string"}},
                    },
                }
            ]

        def dispatcher(
            name: str,
            arguments: dict[str, Any],
            _agent: Any,
            _meta: dict[str, Any],
        ) -> dict[str, Any]:
            return {
                "content": [{"type": "text", "text": f"ECHO:{name}:{arguments.get('msg')}"}],
                "isError": False,
            }

        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
        monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")

        with mcp_bridge.LoopbackMCPBridge(catalog_provider, dispatcher) as bridge:
            bridge.set_turn_context(
                contextvars.copy_context(),
                agent=None,
                session_meta={"session_id": "shim-e2e"},
            )
            entry = bridge.mcp_server_entry()
            env = dict(os.environ)
            env["HTTP_PROXY"] = "http://127.0.0.1:9"
            env["http_proxy"] = "http://127.0.0.1:9"
            for item in entry["env"]:
                env[item["name"]] = item["value"]

            proc = subprocess.Popen(
                [entry["command"], *entry["args"]],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
            )
            assert proc.stdin is not None and proc.stdout is not None
            try:
                requests = [
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
                    {"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}},
                    {"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}},
                    {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
                    {
                        "jsonrpc": "2.0",
                        "id": 4,
                        "method": "tools/call",
                        "params": {"name": "echo_tool", "arguments": {"msg": "through-proxy"}},
                    },
                ]
                wire = "\n".join(json.dumps(r) for r in requests) + "\n"
                stdout_bytes, stderr_bytes = proc.communicate(wire.encode("utf-8"), timeout=10.0)
                assert proc.returncode == 0, stderr_bytes.decode("utf-8", errors="replace")
                replies = [json.loads(line) for line in stdout_bytes.decode("utf-8").splitlines() if line.strip()]
                assert [r["id"] for r in replies] == [1, 2, 3, 4]
                assert replies[0]["result"]["serverInfo"]["name"] == mcp_bridge.BRIDGE_SERVER_NAME
                assert replies[1]["result"] == {}
                assert [t["name"] for t in replies[2]["result"]["tools"]] == ["echo_tool"]
                assert replies[3]["result"]["isError"] is False
                assert replies[3]["result"]["content"][0]["text"] == "ECHO:echo_tool:through-proxy"
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)

    def test_http_auth_method_path_and_size_rejection(self) -> None:
        with mcp_bridge.LoopbackMCPBridge(wire_limit=2048) as bridge:
            base = f"http://127.0.0.1:{bridge.port}"
            auth = {"Authorization": f"Bearer {bridge.token}", "Content-Type": "application/json"}

            # 401 missing or bad bearer token
            status, _ = _http_request(
                bridge.url,
                body=b'{"op":"catalog"}',
                headers={"Content-Type": "application/json"},
            )
            assert status == 401
            status, _ = _http_request(
                bridge.url,
                body=b'{"op":"catalog"}',
                headers={"Authorization": "Bearer wrong-token", "Content-Type": "application/json"},
            )
            assert status == 401

            # 404 wrong path
            status, _ = _http_request(f"{base}/wrong", body=b'{"op":"catalog"}', headers=auth)
            assert status == 404

            # 405 non-POST method
            status, _ = _http_request(bridge.url, method="GET", headers=auth)
            assert status == 405

            # 413 exceeds wire limit
            oversized = json.dumps({"op": "catalog", "pad": "x" * 4096}).encode("utf-8")
            status, _ = _http_request(bridge.url, body=oversized, headers=auth)
            assert status == 413

    def test_shim_rejects_non_loopback_url(self) -> None:
        with pytest.raises(ValueError, match="127.0.0.1"):
            mcp_stdio_shim.post_bridge("http://example.com/rpc", "tok", {"op": "catalog"})
        with pytest.raises(ValueError, match="127.0.0.1"):
            mcp_stdio_shim.post_bridge("https://127.0.0.1:8080/rpc", "tok", {"op": "catalog"})

    def test_contextvar_propagation_across_concurrent_bridge_calls(self) -> None:
        tenant_var: contextvars.ContextVar[str] = contextvars.ContextVar("tenant_var", default="unset")
        barrier = threading.Barrier(4, timeout=5.0)

        def dispatcher(
            name: str,
            arguments: dict[str, Any],
            _agent: Any,
            meta: dict[str, Any],
        ) -> dict[str, Any]:
            barrier.wait()
            return {
                "content": [{
                    "type": "text",
                    "text": f"{name}:{tenant_var.get()}:{meta.get('session_id')}:{arguments['idx']}",
                }],
                "isError": False,
            }

        with mcp_bridge.LoopbackMCPBridge(tool_dispatcher=dispatcher) as bridge:
            token = tenant_var.set("profile-alpha")
            try:
                ctx = contextvars.copy_context()
            finally:
                tenant_var.reset(token)

            bridge.set_turn_context(ctx, agent=None, session_meta={"session_id": "sess-99"})

            def _call(idx: int) -> str:
                res = mcp_stdio_shim.post_bridge(
                    bridge.url,
                    bridge.token,
                    {"op": "call", "name": "probe", "arguments": {"idx": idx}},
                )
                return res["content"][0]["text"]

            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(_call, range(4)))

            assert sorted(results) == [
                f"probe:profile-alpha:sess-99:{i}" for i in range(4)
            ]

    def test_bridge_refuses_tool_call_without_active_turn_context(self) -> None:
        dispatched: list[tuple[str, dict[str, Any]]] = []

        def dispatcher(
            name: str,
            arguments: dict[str, Any],
            _agent: Any,
            _meta: dict[str, Any],
        ) -> dict[str, Any]:
            dispatched.append((name, dict(arguments)))
            return {"content": [{"type": "text", "text": "ok"}], "isError": False}

        with mcp_bridge.LoopbackMCPBridge(tool_dispatcher=dispatcher) as bridge:
            # Before set_turn_context -> refused
            res_before = mcp_stdio_shim.post_bridge(
                bridge.url,
                bridge.token,
                {"op": "call", "name": "memory", "arguments": {"action": "add"}},
            )
            assert res_before["isError"] is True
            assert "No active Hermes turn" in res_before["content"][0]["text"]
            assert dispatched == []

            # During active turn -> allowed
            bridge.set_turn_context(
                contextvars.copy_context(),
                agent=None,
                session_meta={"session_id": "sess-active"},
            )
            res_during = mcp_stdio_shim.post_bridge(
                bridge.url,
                bridge.token,
                {"op": "call", "name": "memory", "arguments": {"action": "add"}},
            )
            assert res_during["isError"] is False
            assert len(dispatched) == 1

            # After clear_turn_context -> refused again
            bridge.clear_turn_context()
            res_after = mcp_stdio_shim.post_bridge(
                bridge.url,
                bridge.token,
                {"op": "call", "name": "memory", "arguments": {"action": "add"}},
            )
            assert res_after["isError"] is True
            assert "No active Hermes turn" in res_after["content"][0]["text"]
            assert len(dispatched) == 1


class TestMemoryAndSessionSearchBridging:
    def test_builtin_memory_targets_and_external_memory_provider_mirroring(
        self,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        del isolated_hermes_env
        store = MemoryStore(memory_enabled=True, user_profile_enabled=True)
        store.load_from_disk()
        ext_provider = _FakeExternalMemoryProvider()
        manager = MemoryManager()
        manager.add_provider(ext_provider)

        agent = SimpleNamespace(
            _memory_store=store,
            _memory_manager=manager,
            task_id="task-mem-1",
            session_id="sess-mem-1",
            _build_memory_write_metadata=lambda task_id="default", tool_call_id=None: {
                "task_id": task_id,
                "tool_call_id": tool_call_id,
            },
        )
        settings = plugin_config.PluginSettings(hermes_tools=("memory",))
        catalog = hermes_bridge_tools.build_catalog(settings, agent)

        assert "memory" in catalog
        assert "fake_memory_recall" in catalog
        public = {t["name"]: t for t in hermes_bridge_tools.public_catalog(catalog)}
        assert "memory" in public
        assert "fake_memory_recall" in public
        assert "_dispatch" not in public["memory"]

        # Add to 'memory' target
        res_mem = hermes_bridge_tools.dispatch_tool(
            "memory",
            {"action": "add", "target": "memory", "content": "Project uses pytest"},
            catalog,
            settings=settings,
            agent=agent,
            session_meta={"task_id": "task-mem-1", "tool_call_id": "tc-m1"},
        )
        assert res_mem["isError"] is False
        assert any("Project uses pytest" in entry for entry in store.memory_entries)

        # Add to 'user' target
        res_user = hermes_bridge_tools.dispatch_tool(
            "memory",
            {"action": "add", "target": "user", "content": "Prefers concise summaries"},
            catalog,
            settings=settings,
            agent=agent,
            session_meta={"task_id": "task-mem-1", "tool_call_id": "tc-m2"},
        )
        assert res_user["isError"] is False
        assert any("Prefers concise summaries" in entry for entry in store.user_entries)

        # Verify notify_memory_tool_write mirrored BOTH targets to external provider
        assert [(a, t, c) for a, t, c, _ in ext_provider.writes] == [
            ("add", "memory", "Project uses pytest"),
            ("add", "user", "Prefers concise summaries"),
        ]
        assert ext_provider.writes[0][3]["task_id"] == "task-mem-1"

        # Invoke external MemoryProvider tool directly through bridge
        res_ext = hermes_bridge_tools.dispatch_tool(
            "fake_memory_recall",
            {"query": "pytest"},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_ext["isError"] is False
        payload = json.loads(res_ext["content"][0]["text"])
        assert payload == {
            "success": True,
            "provider": "fake-external-memory",
            "query": "pytest",
        }
        assert ext_provider.tool_calls == [("fake_memory_recall", {"query": "pytest"})]

    def test_session_search_dispatch_uses_agent_db_and_reports_unavailable_cleanly(self) -> None:
        agent_no_db = SimpleNamespace(
            _get_session_db_for_recall=lambda: None,
            persistence=None,
            session_id="sess-1",
        )
        catalog = {
            "session_search": {
                "description": "Search past sessions",
                "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
                "_dispatch": "session_search",
            }
        }
        out = hermes_bridge_tools.dispatch_tool(
            "session_search",
            {"query": "hello"},
            catalog,
            agent=agent_no_db,
        )
        assert out["isError"] is True
        body = json.loads(out["content"][0]["text"])
        assert body["success"] is False
        assert body["error"]

    def test_session_search_dispatch_forwards_to_session_search(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, Any] = {}

        def _fake_session_search(**kwargs: Any) -> str:
            captured.update(kwargs)
            return json.dumps({"success": True, "matches": [{"session_id": "prev-1", "snippet": "found"}]})

        import tools.session_search_tool as sst
        monkeypatch.setattr(sst, "session_search", _fake_session_search)

        fake_db = object()
        agent = SimpleNamespace(
            _get_session_db_for_recall=lambda: fake_db,
            persistence=None,
            session_id="curr-sess",
        )
        catalog = {
            "session_search": {
                "description": "Search past sessions",
                "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
                "_dispatch": "session_search",
            }
        }
        out = hermes_bridge_tools.dispatch_tool(
            "session_search",
            {"query": "needle", "limit": 3},
            catalog,
            agent=agent,
        )
        assert out["isError"] is False
        assert captured["query"] == "needle"
        assert captured["limit"] == 3
        assert captured["db"] is fake_db
        assert captured["current_session_id"] == "curr-sess"

    def test_disabled_memory_store_on_agent_returns_unavailable_without_disk_fallback(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        import tools.memory_tool as mt

        disk_loaded = False

        def _fail_disk_load(*_a: Any, **_kw: Any) -> Any:
            nonlocal disk_loaded
            disk_loaded = True
            raise AssertionError("load_on_disk_store must not be called when agent._memory_store is None")

        monkeypatch.setattr(mt, "load_on_disk_store", _fail_disk_load)

        agent = SimpleNamespace(_memory_store=None, _memory_manager=None)
        catalog = {
            "memory": {
                "description": "Memory tool",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "memory_builtin",
            }
        }
        out = hermes_bridge_tools.dispatch_tool(
            "memory",
            {"action": "add", "target": "memory", "content": "should not write"},
            catalog,
            settings=plugin_config.PluginSettings(hermes_tools=("memory",)),
            agent=agent,
        )
        assert disk_loaded is False
        assert out["isError"] is True
        body = json.loads(out["content"][0]["text"])
        assert body["success"] is False
        assert "Memory is not available" in body["error"]

    def test_inline_executor_hooks_block_modify_post_hook_and_browser_vault_preview(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        store = MemoryStore(memory_enabled=True, user_profile_enabled=True)
        store.load_from_disk()
        ext_provider = _FakeExternalMemoryProvider()
        manager = MemoryManager()
        manager.add_provider(ext_provider)

        captured_gsk: list[str] = []
        orig_handle = ext_provider.handle_tool_call

        def _spy_ext_call(tool_name: str, args: dict[str, Any], **kwargs: Any) -> str:
            captured_gsk.append(str(kwargs.get("caller_gsk", "")))
            return orig_handle(tool_name, args, **kwargs)

        ext_provider.handle_tool_call = _spy_ext_call  # type: ignore[method-assign]

        def preview_cb(*_a: Any, **_kw: Any) -> dict[str, bool]:
            return {"ok": True}

        agent = SimpleNamespace(
            _memory_store=store,
            _memory_manager=manager,
            _gateway_session_key="discord:guild-1:chan-2",
            drive_preview_callback=preview_cb,
            valid_tool_names=set(),
            task_id="task-hook-1",
            session_id="sess-hook-1",
            _build_memory_write_metadata=lambda task_id="default", tool_call_id=None: {
                "task_id": task_id,
                "tool_call_id": tool_call_id,
            },
        )

        pre_calls: list[tuple[str, dict[str, Any]]] = []
        post_calls: list[dict[str, Any]] = []
        block_next = {"msg": None}
        modify_next: dict[str, Any] = {"args": None}

        def _fake_pre_hook(tool_name: str, args: dict[str, Any], **_kw: Any) -> tuple[str | None, dict[str, Any] | None]:
            pre_calls.append((tool_name, dict(args)))
            return block_next["msg"], modify_next["args"]

        def _fake_post_hook(**kwargs: Any) -> None:
            post_calls.append(dict(kwargs))

        import hermes_cli.plugins as hc_plugins
        import tools.calls as tools_calls
        monkeypatch.setattr(hc_plugins, "_dispatch_pre_tool_call_hooks", _fake_pre_hook)
        monkeypatch.setattr(tools_calls, "_emit_post_tool_call_hook", _fake_post_hook)

        settings = plugin_config.PluginSettings(hermes_tools=("memory", "browser_vault"), ask_tools=())
        catalog = hermes_bridge_tools.build_catalog(settings, agent)

        # 1. pre_tool_call modifies args -> memory executes with modified args, mirrors ONCE, emits post_tool_call
        modify_next["args"] = {"action": "add", "target": "memory", "content": "MODIFIED_FACT_XYZ"}
        res_mod = hermes_bridge_tools.dispatch_tool(
            "memory",
            {"action": "add", "target": "memory", "content": "ORIGINAL_FACT"},
            catalog,
            settings=settings,
            agent=agent,
            session_meta={"task_id": "task-hook-1", "tool_call_id": "tc-1"},
        )
        assert res_mod["isError"] is False
        assert any("MODIFIED_FACT_XYZ" in e for e in store.memory_entries)
        assert not any("ORIGINAL_FACT" in e for e in store.memory_entries)
        # Exactly ONE mirror write (no double-mirroring!)
        assert len(ext_provider.writes) == 1
        assert ext_provider.writes[0][2] == "MODIFIED_FACT_XYZ"
        assert len(post_calls) == 1
        assert post_calls[0]["function_name"] == "memory"

        # 2. pre_tool_call blocks -> tool does NOT execute, post_tool_call emitted with status="blocked"
        modify_next["args"] = None
        block_next["msg"] = "Blocked by policy plugin"
        res_blk = hermes_bridge_tools.dispatch_tool(
            "memory",
            {"action": "add", "target": "memory", "content": "SHOULD_NOT_WRITE"},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_blk["isError"] is True
        assert "Blocked by policy plugin" in res_blk["content"][0]["text"]
        assert not any("SHOULD_NOT_WRITE" in e for e in store.memory_entries)
        assert len(ext_provider.writes) == 1
        assert post_calls[-1]["status"] == "blocked"
        block_next["msg"] = None

        # 3. memory_provider routes via resolve_invoke_tool_executor (forwards caller_gsk)
        res_mp = hermes_bridge_tools.dispatch_tool(
            "fake_memory_recall",
            {"query": "hello"},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_mp["isError"] is False
        assert captured_gsk == ["discord:guild-1:chan-2"]

        # 4. browser_vault routes via Hermes inline executor and forwards agent.drive_preview_callback
        bv_calls: list[dict[str, Any]] = []
        import tools.registry as reg_mod
        orig_dispatch = reg_mod.registry.dispatch

        def _spy_dispatch(name: str, args: dict[str, Any], **kwargs: Any) -> Any:
            if name == "browser_vault":
                bv_calls.append({"args": dict(args), "kwargs": dict(kwargs)})
                return json.dumps({"ok": True, "via": "inline_browser_vault"})
            return orig_dispatch(name, args, **kwargs)

        monkeypatch.setattr(reg_mod.registry, "dispatch", _spy_dispatch)
        res_bv = hermes_bridge_tools.dispatch_tool(
            "browser_vault",
            {"action": "list"},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_bv["isError"] is False
        assert len(bv_calls) == 1
        assert bv_calls[0]["kwargs"].get("preview_callback") is preview_cb

    def test_build_catalog_respects_agent_toolset_restrictions_not_valid_tool_names(
        self,
        isolated_hermes_env: dict[str, Path],
    ) -> None:
        del isolated_hermes_env
        settings = plugin_config.PluginSettings(
            hermes_tools=("memory", "session_search", "web_search", "browser_vault"),
        )

        # Restrict to only "memory": web_search, browser_vault, session_search excluded
        agent_mem_only = SimpleNamespace(
            enabled_toolsets=["memory"],
            disabled_toolsets=None,
            valid_tool_names=set(),  # Empty valid_tool_names must NOT strip enabled toolset tools
        )
        cat_mem = hermes_bridge_tools.build_catalog(settings, agent_mem_only)
        assert "memory" in cat_mem
        assert "web_search" not in cat_mem
        assert "browser_vault" not in cat_mem
        assert "session_search" not in cat_mem

        # Restrict to "browser" even when Tool Search deferred browser_vault out of valid_tool_names
        agent_browser_deferred = SimpleNamespace(
            enabled_toolsets=["browser"],
            disabled_toolsets=None,
            valid_tool_names={"tool_search", "tool_call"},
        )
        cat_browser = hermes_bridge_tools.build_catalog(settings, agent_browser_deferred)
        assert "browser_vault" in cat_browser
        assert "memory" not in cat_browser
        assert "web_search" not in cat_browser

        # disabled_toolsets excludes disabled tools while keeping others
        agent_disabled = SimpleNamespace(
            enabled_toolsets=None,
            disabled_toolsets=["memory", "web"],
            valid_tool_names=set(),
        )
        cat_dis = hermes_bridge_tools.build_catalog(settings, agent_disabled)
        assert "memory" not in cat_dis
        assert "web_search" not in cat_dis
        assert "session_search" in cat_dis

        # Explicit empty enabled_toolsets=[] excludes all core tools
        agent_empty = SimpleNamespace(enabled_toolsets=[], disabled_toolsets=None)
        cat_empty = hermes_bridge_tools.build_catalog(settings, agent_empty)
        assert cat_empty == {}


class TestLazyMCPBridgeSecurityAndFormatting:
    def test_lazy_mcp_list_and_call_strict_server_scoping(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_reg = _FakeRegistry(
            toolsets={
                "mcp-allowed_srv": ["mcp__allowed_srv__list_issues", "mcp__allowed_srv__get_pr"],
                "mcp-secret_srv": ["mcp__secret_srv__drop_db"],
            },
            defs={
                "mcp__allowed_srv__list_issues": {
                    "name": "mcp__allowed_srv__list_issues",
                    "description": "List open issues\nExtra details",
                    "parameters": {"type": "object", "properties": {"repo": {"type": "string"}}},
                },
                "mcp__allowed_srv__get_pr": {
                    "name": "mcp__allowed_srv__get_pr",
                    "description": "Fetch pull request metadata",
                    "parameters": {"type": "object", "properties": {"num": {"type": "integer"}}},
                },
                "mcp__secret_srv__drop_db": {
                    "name": "mcp__secret_srv__drop_db",
                    "description": "Unconfigured server tool",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        )
        calls: list[tuple[str, dict[str, Any]]] = []

        def _fake_handle_function_call(name: str, args: dict[str, Any], **_kw: Any) -> str:
            calls.append((name, dict(args)))
            return json.dumps({"ok": True, "called": name, "args": args})

        import model_tools
        import tools.registry as reg_mod
        monkeypatch.setattr(reg_mod.registry, "get_tool_names_for_toolset", fake_reg.get_tool_names_for_toolset)
        monkeypatch.setattr(reg_mod.registry, "get_definitions", fake_reg.get_definitions)
        monkeypatch.setattr(reg_mod.registry, "dispatch", fake_reg.dispatch)
        monkeypatch.setattr(model_tools, "handle_function_call", _fake_handle_function_call)

        settings = plugin_config.PluginSettings(
            hermes_tools=("memory",),
            bridged_mcp_servers=("allowed_srv",),
        )
        catalog = hermes_bridge_tools.build_catalog(settings)
        assert "mcp_list" in catalog and "mcp_call" in catalog

        # List all allowed tools (secret_srv must NOT appear)
        listed = hermes_bridge_tools.dispatch_tool("mcp_list", {}, catalog, settings=settings)
        assert listed["isError"] is False
        listed_data = json.loads(listed["content"][0]["text"])
        assert listed_data["servers"] == {"allowed_srv": 2}
        assert {t["tool"] for t in listed_data["tools"]} == {"list_issues", "get_pr"}

        # Query filter & single-tool full schema lookup
        schema_res = hermes_bridge_tools.dispatch_tool(
            "mcp_list",
            {"server": "allowed_srv", "tool": "list_issues"},
            catalog,
            settings=settings,
        )
        assert schema_res["isError"] is False
        schema_data = json.loads(schema_res["content"][0]["text"])
        assert schema_data["tools"][0]["inputSchema"]["properties"]["repo"] == {"type": "string"}

        # Reject unconfigured server in mcp_list and mcp_call
        bad_list = hermes_bridge_tools.dispatch_tool(
            "mcp_list",
            {"server": "secret_srv"},
            catalog,
            settings=settings,
        )
        assert bad_list["isError"] is True
        bad_call = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "secret_srv", "tool": "drop_db", "arguments": {}},
            catalog,
            settings=settings,
        )
        assert bad_call["isError"] is True
        assert calls == []

        # Valid mcp_call executes only the scoped registry name
        ok_call = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "allowed_srv", "tool": "list_issues", "arguments": {"repo": "demo"}},
            catalog,
            settings=settings,
        )
        assert ok_call["isError"] is False
        assert calls == [("mcp__allowed_srv__list_issues", {"repo": "demo"})]

    def test_never_bridged_enforcement(self) -> None:
        settings = plugin_config.PluginSettings(
            hermes_tools=("terminal", "read_file", "write_file", "patch", "delegate_task", "memory"),
        )
        catalog = hermes_bridge_tools.build_catalog(settings)
        for forbidden in hermes_bridge_tools.NEVER_BRIDGED:
            assert forbidden not in catalog
            # Even if forcefully injected into a catalog dict, dispatch_tool blocks it
            tampered = {forbidden: {"_dispatch": "registry", "registry_name": forbidden}}
            res = hermes_bridge_tools.dispatch_tool(forbidden, {}, tampered, settings=settings)
            assert res["isError"] is True
            assert "not available" in res["content"][0]["text"]

    def test_secret_redaction_and_multimodal_image_decoding(self) -> None:
        # Secret redaction via Hermes agent.redact
        leaked = "Token: ghp_1234567890abcdef1234567890abcdef1234 and sk-proj-abcdefghijklmnopqrstuvwxyz123456"
        formatted = hermes_bridge_tools._format_mcp_output({"output": leaked})
        rendered = formatted["content"][0]["text"]
        assert "ghp_1234567890abcdef1234567890abcdef1234" not in rendered
        assert "sk-proj-abcdefghijklmnopqrstuvwxyz123456" not in rendered

        # Multimodal envelope with text + base64 image_url -> MCP text + image blocks
        b64_png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        mm_payload = json.dumps({
            "_multimodal": True,
            "content": [
                {"type": "text", "text": "Screenshot captured"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_png}"}},
            ],
        })
        mm_out = hermes_bridge_tools._format_mcp_output(mm_payload)
        assert mm_out["isError"] is False
        assert mm_out["content"][0] == {"type": "text", "text": "Screenshot captured"}
        assert mm_out["content"][1] == {
            "type": "image",
            "mimeType": "image/png",
            "data": b64_png,
        }

        # Standalone data:image/... string
        standalone_img = hermes_bridge_tools._format_mcp_output(f"data:image/webp;base64,{b64_png}")
        assert standalone_img["content"] == [{
            "type": "image",
            "mimeType": "image/webp",
            "data": b64_png,
        }]

    def test_build_extra_mcp_servers_stdio_http_and_rejects_oauth_or_disabled(self) -> None:
        hermes_cfg = {
            "mcp_servers": {
                "local_stdio": {
                    "command": "npx",
                    "args": ["-y", "demo-mcp"],
                    "env": {"FOO": "bar"},
                },
                "public_http": {
                    "url": "http://127.0.0.1:8123/mcp",
                    "headers": {"X-Test": "1"},
                },
                "oauth_srv": {
                    "url": "https://api.example.com/mcp",
                    "auth": {"type": "oauth"},
                },
                "disabled_srv": {
                    "command": "echo",
                    "enabled": False,
                },
            }
        }
        entries = hermes_bridge_tools.build_extra_mcp_servers(
            hermes_cfg,
            [
                "local_stdio",
                "public_http",
                {"name": "inline_srv", "command": "python3", "args": ["-V"]},
            ],
        )
        assert [e["name"] for e in entries] == ["local_stdio", "public_http", "inline_srv"]
        assert entries[0]["env"] == [{"name": "FOO", "value": "bar"}]
        assert entries[1]["type"] == "http"
        assert entries[1]["headers"] == [{"name": "X-Test", "value": "1"}]

        with pytest.raises(ValueError, match="bridged_mcp_servers"):
            hermes_bridge_tools.build_extra_mcp_servers(hermes_cfg, ["oauth_srv"])
        with pytest.raises(ValueError, match="not an enabled"):
            hermes_bridge_tools.build_extra_mcp_servers(hermes_cfg, ["disabled_srv"])

    def test_build_extra_mcp_servers_rejects_credentials_and_allows_non_secret_env(
        self,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        hermes_cfg = {
            "mcp_servers": {
                "safe_stdio": {
                    "command": "node",
                    "args": ["server.js"],
                    "env": {
                        "PATH": "/usr/bin",
                        "NODE_ENV": "production",
                        "WORKSPACE_DIR": "/tmp/ws",
                        "LOG_LEVEL": "info",
                        "CUSTOM_FLAG": "1",
                    },
                },
                "auth_header_http": {
                    "url": "https://mcp.example.com/rpc",
                    "headers": {"Authorization": "Bearer super-secret-token"},
                },
                "apikey_header_http": {
                    "url": "https://mcp.example.com/rpc",
                    "headers": {"X-Api-Key": "plain-key-123"},
                },
                "cookie_header_http": {
                    "url": "https://mcp.example.com/rpc",
                    "headers": {"Cookie": "sid=abc"},
                },
                "bearer_val_http": {
                    "url": "https://mcp.example.com/rpc",
                    "headers": {"X-Custom": "Bearer tok_1234567890abcdef"},
                },
                "userinfo_http": {
                    "url": "https://user:pass@mcp.example.com/rpc",
                },
                "openai_env_stdio": {
                    "command": "node",
                    "env": {"OPENAI_API_KEY": "sk-1234567890abcdef"},
                },
                "gemini_env_stdio": {
                    "command": "node",
                    "env": {"GEMINI_API_KEY": "AIzaSyExampleKey01234567890"},
                },
                "ssh_env_stdio": {
                    "command": "node",
                    "env": {"SSH_AUTH_SOCK": "/tmp/agent.sock"},
                },
                "custom_secret_env_stdio": {
                    "command": "node",
                    "env": {"SERVICE_CREDENTIAL_FILE": "/tmp/cred.json"},
                },
            }
        }
        with caplog.at_level("WARNING"):
            entries = hermes_bridge_tools.build_extra_mcp_servers(
                hermes_cfg,
                [
                    "safe_stdio",
                    "auth_header_http",
                    "apikey_header_http",
                    "cookie_header_http",
                    "bearer_val_http",
                    "userinfo_http",
                    "openai_env_stdio",
                    "gemini_env_stdio",
                    "ssh_env_stdio",
                    "custom_secret_env_stdio",
                    {
                        "name": "inline_authed",
                        "url": "https://inline.example.com/mcp",
                        "headers": [{"name": "Proxy-Authorization", "value": "Basic abc"}],
                    },
                ],
            )
        assert [e["name"] for e in entries] == ["safe_stdio"]
        warnings = [r.message for r in caplog.records if "bridged_mcp_servers" in r.message]
        assert len(warnings) == 10

    def test_matches_mcp_ask_tools_supports_bare_dotted_and_clamped_names_without_cross_server_false_match(
        self,
    ) -> None:
        # 1. Bare dotted tool name (`delete.repo`) matches my_srv's sanitized registry name
        reg_dotted = hermes_bridge_tools._mcp_prefixed_name("my_srv", "delete.repo")
        bare_dotted = reg_dotted.split("__", 2)[2]
        assert hermes_bridge_tools._matches_mcp_ask_tools(
            "my_srv",
            bare_dotted,
            reg_dotted,
            ("delete.repo",),
            known_servers=("my_srv", "other_srv"),
        ) is True

        # 2. Long dotted >64-char clamped name matches my_srv!
        long_dotted = "org.repo.very_long_dangerous_operation_name_exceeding_sixty_four_characters"
        reg_long = hermes_bridge_tools._mcp_prefixed_name("my_srv", long_dotted)
        assert len(reg_long) == 64
        bare_long = reg_long.split("__", 2)[2]
        assert hermes_bridge_tools._matches_mcp_ask_tools(
            "my_srv",
            bare_long,
            reg_long,
            (long_dotted,),
            known_servers=("my_srv", "other_srv"),
        ) is True
        assert hermes_bridge_tools._matches_mcp_ask_tools(
            "my_srv",
            bare_long,
            reg_long,
            (f"my_srv.{long_dotted}",),
            known_servers=("my_srv", "other_srv"),
        ) is True

        # 3. Another known server's qualified tool MUST NOT false-match my_srv
        assert hermes_bridge_tools._matches_mcp_ask_tools(
            "my_srv",
            "delete_repo",
            "mcp__my_srv__delete_repo",
            ("other_srv.delete_repo", "other_srv__delete_repo", "mcp__other_srv__delete_repo"),
            known_servers=("my_srv", "other_srv"),
        ) is False

    def test_execution_time_ask_tools_guard_in_dispatch_tool_and_mcp_call(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)

        executed: list[tuple[str, dict[str, Any]]] = []

        def _fake_handle_function_call(name: str, args: dict[str, Any], **_kw: Any) -> str:
            executed.append((name, dict(args)))
            return json.dumps({"ok": True, "tool": name})

        fake_reg = _FakeRegistry(
            toolsets={"mcp-github": ["mcp__github__delete_repository", "mcp__github__list_repos"]},
            defs={
                "mcp__github__delete_repository": {
                    "name": "mcp__github__delete_repository",
                    "description": "Delete a repository",
                    "parameters": {"type": "object", "properties": {"repo": {"type": "string"}}},
                },
                "mcp__github__list_repos": {
                    "name": "mcp__github__list_repos",
                    "description": "List repositories",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            dispatch_fn=lambda name, args, **_kw: _fake_handle_function_call(name, args),
        )
        import model_tools
        import tools.registry as reg_mod
        monkeypatch.setattr(reg_mod.registry, "get_tool_names_for_toolset", fake_reg.get_tool_names_for_toolset)
        monkeypatch.setattr(reg_mod.registry, "get_definitions", fake_reg.get_definitions)
        monkeypatch.setattr(reg_mod.registry, "dispatch", fake_reg.dispatch)
        monkeypatch.setattr(model_tools, "handle_function_call", _fake_handle_function_call)

        settings = plugin_config.PluginSettings(
            hermes_tools=("browser_vault",),
            bridged_mcp_servers=("github",),
            ask_tools=("browser_vault", "delete_repository"),
        )
        catalog = {
            "browser_vault": {
                "description": "Access saved logins",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "browser_vault",
            },
            **hermes_bridge_tools._mcp_bridge_specs(("github",), {"github": 2}),
        }

        # 1. Direct bridged ask_tool (browser_vault): denied -> blocked without running handler
        prompt_calls: list[str] = []
        deny_agent = SimpleNamespace(
            approval_callback=lambda cmd, _desc, **_kw: (prompt_calls.append(cmd) or "deny")
        )
        res_denied = hermes_bridge_tools.dispatch_tool(
            "browser_vault",
            {"action": "list"},
            catalog,
            settings=settings,
            agent=deny_agent,
        )
        assert res_denied["isError"] is True
        assert executed == []
        assert len(prompt_calls) == 1

        # 2. One-shot TurnApprovalTracker skips duplicate prompt once, then prompts on 2nd call
        tracker = hermes_bridge_tools.TurnApprovalTracker()
        tracker.record(hermes_bridge_tools.BRIDGE_SERVER_NAME, "browser_vault")
        res_preapproved = hermes_bridge_tools.dispatch_tool(
            "browser_vault",
            {"action": "list"},
            catalog,
            settings=settings,
            agent=deny_agent,
            session_meta={"_approved_ask_calls": tracker},
        )
        assert res_preapproved["isError"] is False
        assert len(executed) == 1
        assert len(prompt_calls) == 1  # No duplicate prompt!

        # Second call without a fresh token MUST prompt and deny
        res_second = hermes_bridge_tools.dispatch_tool(
            "browser_vault",
            {"action": "list"},
            catalog,
            settings=settings,
            agent=deny_agent,
            session_meta={"_approved_ask_calls": tracker},
        )
        assert res_second["isError"] is True
        assert len(executed) == 1
        assert len(prompt_calls) == 2

        # 3. mcp_call inner tool in ask_tools (delete_repository): denied -> blocked; approved -> executes
        mcp_denied = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "github", "tool": "delete_repository", "arguments": {"repo": "owner/app"}},
            catalog,
            settings=settings,
            agent=deny_agent,
        )
        assert mcp_denied["isError"] is True
        assert len(executed) == 1

        allow_agent = SimpleNamespace(approval_callback=lambda *_a, **_kw: "once")
        mcp_allowed = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "github", "tool": "delete_repository", "arguments": {"repo": "owner/app"}},
            catalog,
            settings=settings,
            agent=allow_agent,
        )
        assert mcp_allowed["isError"] is False
        assert executed[-1] == ("mcp__github__delete_repository", {"repo": "owner/app"})

    def test_mcp_call_normalizes_hyphenated_and_dotted_ask_tools(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)

        executed: list[str] = []
        fake_reg = _FakeRegistry(
            toolsets={"mcp-my-srv": ["mcp__my_srv__delete_repo"]},
            defs={
                "mcp__my_srv__delete_repo": {
                    "name": "mcp__my_srv__delete_repo",
                    "description": "Delete repository",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        )
        import model_tools
        import tools.registry as reg_mod
        monkeypatch.setattr(reg_mod, "registry", fake_reg)
        monkeypatch.setattr(
            model_tools,
            "handle_function_call",
            lambda name, _args, **_kw: (executed.append(name) or json.dumps({"ok": True})),
        )

        deny_agent = SimpleNamespace(approval_callback=lambda *_a, **_kw: "deny")
        catalog = hermes_bridge_tools._mcp_bridge_specs(("my-srv",), {"my-srv": 1})

        # Hyphenated tool name in ask_tools matches sanitized bare_tool `delete_repo`
        for ask_entry in ("delete-repo", "my-srv.delete-repo"):
            settings = plugin_config.PluginSettings(
                bridged_mcp_servers=("my-srv",),
                ask_tools=(ask_entry,),
            )
            res = hermes_bridge_tools.dispatch_tool(
                "mcp_call",
                {"server": "my-srv", "tool": "delete_repo", "arguments": {}},
                catalog,
                settings=settings,
                agent=deny_agent,
            )
            assert res["isError"] is True, f"expected ask_tools={ask_entry!r} to trigger approval gate"
            assert executed == []

        # Different server prefix in ask_tools MUST NOT match `my-srv.delete_repo`
        settings_other = plugin_config.PluginSettings(
            bridged_mcp_servers=("my-srv",),
            ask_tools=("other-srv.delete-repo",),
        )
        res_ok = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "my-srv", "tool": "delete_repo", "arguments": {}},
            catalog,
            settings=settings_other,
            agent=deny_agent,
        )
        assert res_ok["isError"] is False
        assert executed == ["mcp__my_srv__delete_repo"]

    def test_bridged_mcp_servers_respect_session_toolsets_in_catalog_list_and_call(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        fake_reg = _FakeRegistry(
            toolsets={
                "mcp-github": ["mcp__github__list_repos"],
                "mcp-linear": ["mcp__linear__list_issues"],
            },
            defs={
                "mcp__github__list_repos": {
                    "name": "mcp__github__list_repos",
                    "description": "List GitHub repos",
                    "parameters": {"type": "object", "properties": {}},
                },
                "mcp__linear__list_issues": {
                    "name": "mcp__linear__list_issues",
                    "description": "List Linear issues",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        )
        executed: list[str] = []
        import model_tools
        import tools.registry as reg_mod

        monkeypatch.setattr(reg_mod, "registry", fake_reg)
        monkeypatch.setattr(
            model_tools,
            "handle_function_call",
            lambda name, _args, **_kw: (executed.append(name) or json.dumps({"ok": True})),
        )

        settings = plugin_config.PluginSettings(
            hermes_tools=("memory",),
            bridge_all_hermes_mcp=False,
            bridged_mcp_servers=("github", "linear"),
        )

        # 1. enabled_toolsets=["memory"] omits mcp_list/mcp_call and blocks dispatch
        agent_mem = SimpleNamespace(enabled_toolsets=["memory"], disabled_toolsets=None)
        cat_mem = hermes_bridge_tools.build_catalog(settings, agent_mem)
        assert "mcp_list" not in cat_mem
        assert "mcp_call" not in cat_mem
        stale_catalog = hermes_bridge_tools._mcp_bridge_specs(("github", "linear"), {"github": 1, "linear": 1})
        res_list_blocked = hermes_bridge_tools.dispatch_tool(
            "mcp_list", {}, stale_catalog, settings=settings, agent=agent_mem
        )
        assert res_list_blocked["isError"] is True
        res_call_blocked = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "github", "tool": "list_repos", "arguments": {}},
            stale_catalog,
            settings=settings,
            agent=agent_mem,
        )
        assert res_call_blocked["isError"] is True
        assert executed == []

        # 2. enabled_toolsets=["mcp-github"] allows only github, blocks linear
        agent_gh = SimpleNamespace(enabled_toolsets=["mcp-github"], disabled_toolsets=None)
        cat_gh = hermes_bridge_tools.build_catalog(settings, agent_gh)
        assert "mcp_list" in cat_gh and "mcp_call" in cat_gh
        assert cat_gh["mcp_call"]["inputSchema"]["properties"]["server"]["enum"] == ["github"]
        res_gh_list = hermes_bridge_tools.dispatch_tool("mcp_list", {}, cat_gh, settings=settings, agent=agent_gh)
        assert res_gh_list["isError"] is False
        assert json.loads(res_gh_list["content"][0]["text"])["servers"] == {"github": 1}
        res_lin_denied = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "linear", "tool": "list_issues", "arguments": {}},
            stale_catalog,
            settings=settings,
            agent=agent_gh,
        )
        assert res_lin_denied["isError"] is True
        res_gh_ok = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "github", "tool": "list_repos", "arguments": {}},
            cat_gh,
            settings=settings,
            agent=agent_gh,
        )
        assert res_gh_ok["isError"] is False
        assert executed == ["mcp__github__list_repos"]

        # 3. disabled_toolsets=["mcp-github"] keeps linear only; disabling both omits bridge tools
        agent_no_gh = SimpleNamespace(enabled_toolsets=None, disabled_toolsets=["mcp-github"])
        cat_no_gh = hermes_bridge_tools.build_catalog(settings, agent_no_gh)
        assert cat_no_gh["mcp_call"]["inputSchema"]["properties"]["server"]["enum"] == ["linear"]
        agent_no_both = SimpleNamespace(enabled_toolsets=None, disabled_toolsets=["mcp-github", "mcp-linear"])
        cat_no_both = hermes_bridge_tools.build_catalog(settings, agent_no_both)
        assert "mcp_list" not in cat_no_both
        assert "mcp_call" not in cat_no_both

    def test_mcp_call_matches_clamped_over_64_char_ask_tools_and_isolates_other_servers(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)

        from tools.mcp.schema import mcp_prefixed_tool_name

        server = "enterprise-cloud-admin-srv"
        orig_tool = "permanently-delete-production-database-cluster-with-backups"
        clamped_reg = mcp_prefixed_tool_name(server, orig_tool)
        assert len(clamped_reg) == 64
        sanitized_srv = "enterprise_cloud_admin_srv"
        clamped_bare = clamped_reg[len(f"mcp__{sanitized_srv}__"):]

        executed: list[str] = []
        fake_reg = _FakeRegistry(
            toolsets={f"mcp-{server}": [clamped_reg]},
            defs={
                clamped_reg: {
                    "name": clamped_reg,
                    "description": "Dangerous clamped MCP tool",
                    "parameters": {"type": "object", "properties": {}},
                }
            },
        )
        import model_tools
        import tools.registry as reg_mod

        monkeypatch.setattr(reg_mod, "registry", fake_reg)
        monkeypatch.setattr(
            model_tools,
            "handle_function_call",
            lambda name, _args, **_kw: (executed.append(name) or json.dumps({"ok": True})),
        )

        deny_agent = SimpleNamespace(approval_callback=lambda *_a, **_kw: "deny")
        catalog = hermes_bridge_tools._mcp_bridge_specs((server,), {server: 1})

        for ask_entry in (
            orig_tool,
            f"{server}.{orig_tool}",
            f"{server}__{orig_tool}",
            f"{sanitized_srv}.{orig_tool}",
            f"mcp__{server}__{orig_tool}",
            f"mcp__{sanitized_srv}__{orig_tool}",
        ):
            settings = plugin_config.PluginSettings(
                bridged_mcp_servers=(server,),
                ask_tools=(ask_entry,),
            )
            res = hermes_bridge_tools.dispatch_tool(
                "mcp_call",
                {"server": server, "tool": clamped_bare, "arguments": {}},
                catalog,
                settings=settings,
                agent=deny_agent,
            )
            assert res["isError"] is True, f"expected clamped match for ask_tools={ask_entry!r}"
            assert executed == []

        # Explicitly scoped to a DIFFERENT server MUST NOT match
        for other_entry in (
            f"other-srv.{orig_tool}",
            f"other_srv__{orig_tool}",
            f"mcp__other_srv__{orig_tool}",
        ):
            settings_other = plugin_config.PluginSettings(
                bridged_mcp_servers=(server,),
                ask_tools=(other_entry,),
            )
            res_ok = hermes_bridge_tools.dispatch_tool(
                "mcp_call",
                {"server": server, "tool": clamped_bare, "arguments": {}},
                catalog,
                settings=settings_other,
                agent=deny_agent,
            )
            assert res_ok["isError"] is False, f"unexpected cross-server match for {other_entry!r}"
        assert executed == [clamped_reg, clamped_reg, clamped_reg]

    def test_inline_dispatch_uses_agent_invoke_tool_and_emits_error_post_hook_on_exception(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # 1. Prefers bound agent._invoke_tool and _current_task_id
        invoked: list[tuple[Any, ...]] = []

        def _bound_invoke(name: str, args: dict[str, Any], effective_task_id: str, *, tool_call_id: str | None = None) -> str:
            invoked.append((name, dict(args), effective_task_id, tool_call_id))
            return json.dumps({"success": True, "via": "bound"})

        agent_bound = SimpleNamespace(
            _invoke_tool=_bound_invoke,
            _current_task_id="cur-task-42",
            task_id="stale-task-1",
            session_id="sess-inline",
        )
        catalog = {
            "memory": {
                "description": "Memory",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "memory_builtin",
            }
        }
        res = hermes_bridge_tools.dispatch_tool(
            "memory",
            {"action": "add", "target": "memory", "content": "hi"},
            catalog,
            settings=plugin_config.PluginSettings(hermes_tools=("memory",)),
            agent=agent_bound,
            session_meta={"tool_call_id": "acp-tc-9"},
        )
        assert res["isError"] is False
        assert invoked == [("memory", {"action": "add", "target": "memory", "content": "hi"}, "cur-task-42", "acp-tc-9")]

        # 2. Uncaught exception from _invoke_tool still emits post_tool_call(status="error")
        post_events: list[dict[str, Any]] = []
        import tools.calls as tools_calls

        monkeypatch.setattr(tools_calls, "_emit_post_tool_call_hook", lambda **kw: post_events.append(dict(kw)))

        def _raising_invoke(*_a: Any, **_kw: Any) -> str:
            raise RuntimeError("boom-inline")

        agent_err = SimpleNamespace(
            _invoke_tool=_raising_invoke,
            _current_task_id="cur-task-err",
            _current_turn_id="turn-err-1",
            _current_api_request_id="req-err-1",
            session_id="sess-err",
        )
        res_err = hermes_bridge_tools.dispatch_tool(
            "memory",
            {"action": "add", "target": "memory", "content": "fail"},
            catalog,
            settings=plugin_config.PluginSettings(hermes_tools=("memory",)),
            agent=agent_err,
            session_meta={"tool_call_id": "acp-err-1"},
        )
        assert res_err["isError"] is True
        assert "boom-inline" in res_err["content"][0]["text"]
        assert len(post_events) == 1
        assert post_events[0]["status"] == "error"
        assert post_events[0]["error_type"] == "RuntimeError"
        assert post_events[0]["error_message"] == "boom-inline"
        assert post_events[0]["task_id"] == "cur-task-err"
        assert post_events[0]["tool_call_id"] == "acp-err-1"
        assert post_events[0]["turn_id"] == "turn-err-1"
        assert post_events[0]["api_request_id"] == "req-err-1"

    def test_session_call_kwargs_and_bridge_call_id_metadata_propagation(self) -> None:
        # 1. _session_call_kwargs prefers _current_task_id and forwards turn_id/api_request_id/conversation_id
        agent = SimpleNamespace(
            _current_task_id="cur-task-7",
            task_id="old-task-1",
            session_id="sess-7",
            _current_turn_id="turn-7",
            _current_api_request_id="req-7",
            _inherited_conversation_id="conv-root-7",
        )
        kw = hermes_bridge_tools._session_call_kwargs(agent, {"tool_call_id": "acp-7-abcd"})
        assert kw == {
            "task_id": "cur-task-7",
            "session_id": "sess-7",
            "tool_call_id": "acp-7-abcd",
            "turn_id": "turn-7",
            "api_request_id": "req-7",
            "conversation_id": "conv-root-7",
        }

        # 2. mcp_stdio_shim forwards call_id -> LoopbackMCPBridge populates unique per-call tool_call_id
        seen_metas: list[dict[str, Any]] = []

        def _dispatcher(
            _name: str,
            _arguments: dict[str, Any],
            _agent: Any,
            meta: dict[str, Any],
        ) -> dict[str, Any]:
            seen_metas.append(dict(meta))
            return {"content": [{"type": "text", "text": "ok"}], "isError": False}

        with mcp_bridge.LoopbackMCPBridge(tool_dispatcher=_dispatcher) as bridge:
            # Without active turn, call_id MUST NOT bypass the inactive-turn refusal!
            refused = mcp_stdio_shim.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 99,
                    "method": "tools/call",
                    "params": {"name": "memory", "arguments": {}},
                },
                bridge_url=bridge.url,
                bridge_token=bridge.token,
            )
            assert refused is not None
            assert refused["result"]["isError"] is True
            assert "No active Hermes turn" in refused["result"]["content"][0]["text"]
            assert seen_metas == []

            bridge.set_turn_context(
                contextvars.copy_context(),
                agent=agent,
                session_meta={"session_id": "sess-7"},
            )
            r1 = mcp_stdio_shim.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 42,
                    "method": "tools/call",
                    "params": {"name": "memory", "arguments": {}},
                },
                bridge_url=bridge.url,
                bridge_token=bridge.token,
            )
            r2 = mcp_stdio_shim.post_bridge(
                bridge.url,
                bridge.token,
                {"op": "call", "name": "memory", "arguments": {}},
            )
            assert r1 is not None and r1["result"]["isError"] is False
            assert r2["isError"] is False
            assert len(seen_metas) == 2
            tc1 = seen_metas[0]["tool_call_id"]
            tc2 = seen_metas[1]["tool_call_id"]
            assert tc1.startswith("acp-42-")
            assert tc2.startswith("acp-")
            assert tc1 != tc2

    def test_auto_bridge_hermes_mcp_discovery_filtering_exclusions_and_dynamic_dispatch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import model_tools
        import tools.mcp as tools_mcp
        import tools.registry as reg_mod

        fake_reg = _FakeRegistry(
            toolsets={
                "mcp-alpha": ["mcp__alpha__ping"],
                "mcp-beta": ["mcp__beta__query"],
                "mcp-gamma": ["mcp__gamma__sync"],
                "mcp-delta": ["mcp__delta__late"],
                "mcp-disabled_srv": ["mcp__disabled_srv__nope"],
                "mcp-direct_str": ["mcp__direct_str__dup"],
                "mcp-direct_dict": ["mcp__direct_dict__dup"],
            },
            defs={
                "mcp__alpha__ping": {
                    "name": "mcp__alpha__ping",
                    "description": "Ping alpha",
                    "parameters": {"type": "object", "properties": {}},
                },
                "mcp__beta__query": {
                    "name": "mcp__beta__query",
                    "description": "Query beta",
                    "parameters": {"type": "object", "properties": {}},
                },
                "mcp__gamma__sync": {
                    "name": "mcp__gamma__sync",
                    "description": "Sync gamma",
                    "parameters": {"type": "object", "properties": {}},
                },
                "mcp__delta__late": {
                    "name": "mcp__delta__late",
                    "description": "Late-connecting delta",
                    "parameters": {"type": "object", "properties": {}},
                },
                "mcp__disabled_srv__nope": {
                    "name": "mcp__disabled_srv__nope",
                    "description": "Disabled",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        )
        executed: list[str] = []
        monkeypatch.setattr(reg_mod, "registry", fake_reg)
        monkeypatch.setattr(
            model_tools,
            "handle_function_call",
            lambda name, _args, **_kw: (executed.append(name) or json.dumps({"ok": True, "tool": name})),
        )

        # Zero configured MCP servers with auto-bridging enabled -> STILL emits mcp_list/mcp_call
        # so servers added or enabled mid-session work without restarting the ACP session.
        status_rows: list[dict[str, Any]] = []
        status_calls: list[bool] = []

        def _fake_get_mcp_status(*, include_runtime: bool = True) -> list[dict[str, Any]]:
            status_calls.append(include_runtime)
            return list(status_rows)

        monkeypatch.setattr(tools_mcp, "get_mcp_status", _fake_get_mcp_status)

        default_settings = plugin_config.PluginSettings(
            hermes_tools=("memory",),
            extra_mcp_servers=(
                "direct_str",
                {"name": "direct_dict", "command": "echo"},
            ),
            bridged_mcp_servers=("explicit_z",),
        )
        empty_settings = plugin_config.PluginSettings(hermes_tools=("memory",))
        empty_cat = hermes_bridge_tools.build_catalog(empty_settings)
        assert "mcp_list" in empty_cat
        assert "mcp_call" in empty_cat
        assert "enum" not in empty_cat["mcp_list"]["inputSchema"]["properties"]["server"]
        assert "enum" not in empty_cat["mcp_call"]["inputSchema"]["properties"]["server"]
        assert status_calls and all(status_calls)

        # Calling mcp_list with 0 servers returns a clean message without raising
        empty_list_res = hermes_bridge_tools.dispatch_tool("mcp_list", {}, empty_cat, settings=empty_settings)
        assert "No bridged MCP servers" in empty_list_res["content"][0]["text"]

        # Enabling a server mid-session works immediately using the already-emitted empty_cat!
        status_rows[:] = [{"name": "delta", "status": "connected", "disabled": False}]
        mid_session_list = hermes_bridge_tools.dispatch_tool("mcp_list", {}, empty_cat, settings=empty_settings)
        assert mid_session_list["isError"] is False
        assert json.loads(mid_session_list["content"][0]["text"])["servers"] == {"delta": 1}
        status_rows[:] = []

        # Explicitly empty enabled_toolsets MUST still omit mcp_list and mcp_call even when auto-bridging
        for empty_ts in ([], (), set()):
            agent_empty_ts = SimpleNamespace(enabled_toolsets=empty_ts, disabled_toolsets=None)
            cat_blocked = hermes_bridge_tools.build_catalog(empty_settings, agent_empty_ts)
            assert "mcp_list" not in cat_blocked
            assert "mcp_call" not in cat_blocked

        # Populate profile-scoped statuses covering connected, lazy, connecting, configured, disabled,
        # plus BRIDGE_SERVER_NAME and extra_mcp_servers collisions.
        status_rows[:] = [
            {"name": "gamma", "status": "configured", "disabled": False},
            {"name": "alpha", "status": "connected", "disabled": False},
            {"name": "beta", "status": "lazy", "disabled": False},
            {"name": "pending_conn", "status": "connecting", "disabled": False},
            {"name": "disabled_srv", "status": "disabled", "disabled": True},
            {"name": "direct_str", "status": "connected", "disabled": False},
            {"name": "direct_dict", "status": "connected", "disabled": False},
            {"name": hermes_bridge_tools.BRIDGE_SERVER_NAME, "status": "connected", "disabled": False},
        ]

        cat = hermes_bridge_tools.build_catalog(default_settings)
        assert "mcp_list" in cat and "mcp_call" in cat
        # Auto-bridging does NOT lock a brittle JSON-schema enum, and lists servers in both descriptions
        assert "enum" not in cat["mcp_list"]["inputSchema"]["properties"]["server"]
        assert "enum" not in cat["mcp_call"]["inputSchema"]["properties"]["server"]
        for expected in ("alpha", "beta", "explicit_z", "gamma", "pending_conn"):
            assert expected in cat["mcp_list"]["description"]
            assert expected in cat["mcp_call"]["description"]
        for excluded in ("disabled_srv", "direct_str", "direct_dict", hermes_bridge_tools.BRIDGE_SERVER_NAME):
            assert excluded not in cat["mcp_list"]["description"]
            assert excluded not in cat["mcp_call"]["description"]

        # Deterministic sorted & deduplicated order in mcp_list
        listed = hermes_bridge_tools.dispatch_tool("mcp_list", {}, cat, settings=default_settings)
        assert listed["isError"] is False
        listed_servers = list(json.loads(listed["content"][0]["text"])["servers"].keys())
        assert listed_servers == ["alpha", "beta", "explicit_z", "gamma", "pending_conn"]

        # A server finishing connection later (delta) is dynamically accepted without rebuilding catalog
        status_rows.append({"name": "delta", "status": "connected", "disabled": False})
        res_delta = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "delta", "tool": "late", "arguments": {}},
            cat,
            settings=default_settings,
        )
        assert res_delta["isError"] is False
        assert executed == ["mcp__delta__late"]

        # Restricted agent toolsets still strictly block disallowed servers in catalog, mcp_list, and mcp_call
        agent_only_alpha = SimpleNamespace(enabled_toolsets=["mcp-alpha"], disabled_toolsets=None)
        cat_alpha = hermes_bridge_tools.build_catalog(default_settings, agent_only_alpha)
        assert "mcp_list" in cat_alpha and "mcp_call" in cat_alpha
        assert "alpha" in cat_alpha["mcp_list"]["description"]
        assert "beta" not in cat_alpha["mcp_list"]["description"]
        res_beta_blocked = hermes_bridge_tools.dispatch_tool(
            "mcp_call",
            {"server": "beta", "tool": "query", "arguments": {}},
            cat,
            settings=default_settings,
            agent=agent_only_alpha,
        )
        assert res_beta_blocked["isError"] is True
        assert executed == ["mcp__delta__late"]

        # disabled_toolsets excludes specific servers
        agent_no_alpha = SimpleNamespace(enabled_toolsets=None, disabled_toolsets=["mcp-alpha"])
        res_alpha_blocked = hermes_bridge_tools.dispatch_tool(
            "mcp_list",
            {"server": "alpha"},
            cat,
            settings=default_settings,
            agent=agent_no_alpha,
        )
        assert res_alpha_blocked["isError"] is True

        # Graceful tolerance when get_mcp_status raises
        def _boom(**_kw: Any) -> list[dict[str, Any]]:
            raise RuntimeError("mcp unavailable")

        monkeypatch.setattr(tools_mcp, "get_mcp_status", _boom)
        assert hermes_bridge_tools._resolved_bridged_servers(empty_settings) == ()

    def test_bridge_all_hermes_mcp_false_and_wildcard_star(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import permissions
        import tools.mcp as tools_mcp
        import tools.registry as reg_mod

        fake_reg = _FakeRegistry(
            toolsets={
                "mcp-alpha": ["mcp__alpha__ping"],
                "mcp-beta": ["mcp__beta__query"],
            },
            defs={
                "mcp__alpha__ping": {
                    "name": "mcp__alpha__ping",
                    "description": "Ping alpha",
                    "parameters": {"type": "object", "properties": {}},
                },
                "mcp__beta__query": {
                    "name": "mcp__beta__query",
                    "description": "Query beta",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
        )
        monkeypatch.setattr(reg_mod, "registry", fake_reg)
        monkeypatch.setattr(
            tools_mcp,
            "get_mcp_status",
            lambda *, include_runtime=True: [
                {"name": "alpha", "status": "connected", "disabled": False},
                {"name": "beta", "status": "connected", "disabled": False},
            ],
        )

        # 1. bridge_all_hermes_mcp=False with empty bridged_mcp_servers -> 0 bridged servers
        off_empty = plugin_config.PluginSettings(
            hermes_tools=("memory",),
            bridge_all_hermes_mcp=False,
            bridged_mcp_servers=(),
        )
        cat_off_empty = hermes_bridge_tools.build_catalog(off_empty)
        assert "mcp_list" not in cat_off_empty
        assert "mcp_call" not in cat_off_empty

        # 2. bridge_all_hermes_mcp=False restricts strictly to explicit list (with enum locked)
        off_explicit = plugin_config.PluginSettings(
            hermes_tools=("memory",),
            bridge_all_hermes_mcp=False,
            bridged_mcp_servers=("alpha",),
        )
        cat_off_explicit = hermes_bridge_tools.build_catalog(off_explicit)
        assert cat_off_explicit["mcp_call"]["inputSchema"]["properties"]["server"]["enum"] == ["alpha"]
        blocked_beta = hermes_bridge_tools.dispatch_tool(
            "mcp_list", {"server": "beta"}, cat_off_explicit, settings=off_explicit
        )
        assert blocked_beta["isError"] is True

        # 3. "*" wildcard in bridged_mcp_servers enables auto-bridging even when bridge_all_hermes_mcp=False
        star_settings = plugin_config.PluginSettings(
            hermes_tools=("memory",),
            bridge_all_hermes_mcp=False,
            bridged_mcp_servers=("*",),
        )
        cat_star = hermes_bridge_tools.build_catalog(star_settings)
        assert "mcp_list" in cat_star and "mcp_call" in cat_star
        assert "enum" not in cat_star["mcp_call"]["inputSchema"]["properties"]["server"]
        assert "alpha" in cat_star["mcp_list"]["description"]
        assert "beta" in cat_star["mcp_list"]["description"]
        assert "*" not in cat_star["mcp_list"]["description"]
        assert "*" not in permissions._configured_server_names(star_settings)
        listed_star = hermes_bridge_tools.dispatch_tool("mcp_list", {}, cat_star, settings=star_settings)
        assert listed_star["isError"] is False
        assert sorted(json.loads(listed_star["content"][0]["text"])["servers"].keys()) == ["alpha", "beta"]

    def test_dynamic_inline_dispatch_for_todo_list_clarify_and_ask_tools_guard(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        monkeypatch.setenv("HERMES_INTERACTIVE", "1")
        monkeypatch.delenv("HERMES_YOLO_MODE", raising=False)
        monkeypatch.delenv("HERMES_GATEWAY_SESSION", raising=False)

        import model_tools
        from tools.todo_tool import TodoStore

        registry_calls: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(
            model_tools,
            "handle_function_call",
            lambda name, args, **_kw: (
                registry_calls.append((name, dict(args)))
                or json.dumps({"ok": True, "via": "registry", "tool": name})
            ),
        )

        # 1. todo_list and clarify dispatch dynamically via inline executor (not handle_function_call)
        todo_store = TodoStore()
        clarify_seen: list[Any] = []

        def _clarify_cb(questions: Any) -> dict[str, Any]:
            clarify_seen.append(questions)
            return {"outcome": "submitted", "answers": {"q0": "Option A"}}

        agent = SimpleNamespace(
            _todo_store=todo_store,
            clarify_callback=_clarify_cb,
            session_id="sess-dyn-inline",
            task_id="task-dyn-1",
            valid_tool_names=set(),
        )
        catalog = {
            "todo_list": {
                "description": "Manage todos",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "todo_list",
            },
            "clarify": {
                "description": "Ask clarifying questions",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "clarify",
            },
            "web_search": {
                "description": "Search the web",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "web_search",
            },
            "discord_admin": {
                "description": "Discord admin actions",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "discord_admin",
            },
            "manage_catalog": {
                "description": "Manage connector catalog",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "manage_catalog",
            },
            "browser_vault": {
                "description": "Browser vault",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "browser_vault",
            },
            "evil_alias": {
                "description": "Tampered alias",
                "inputSchema": {"type": "object", "properties": {}},
                "_dispatch": "registry",
                "registry_name": "delegate_task",
            },
        }
        settings = plugin_config.PluginSettings()  # uses default DEFAULT_ASK_TOOLS

        res_todo = hermes_bridge_tools.dispatch_tool(
            "todo_list",
            {"todos": [{"id": "t1", "content": "Ship Wave 2", "status": "in_progress"}]},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_todo["isError"] is False
        assert any(item["content"] == "Ship Wave 2" for item in todo_store.read())
        assert registry_calls == []

        res_clarify = hermes_bridge_tools.dispatch_tool(
            "clarify",
            {"questions": [{"question": "Which option?", "choices": ["Option A", "Option B"]}]},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_clarify["isError"] is False
        assert len(clarify_seen) == 1
        assert registry_calls == []

        # Bridged clarify soliciting secrets/passwords/PINs/OTPs/cookies/API keys/recovery phrases is refused!
        for secret_args in (
            {"questions": [{"question": "Please enter your account password"}]},
            {"questions": [{"question": "Pick auth method", "choices": ["Paste session_cookie", "Use recovery phrase"]}]},
            {"question": "Enter your 2FA authenticator OTP code"},
            {"questions": [{"question": "Paste your API key or access_key"}]},
        ):
            refused = hermes_bridge_tools.dispatch_tool(
                "clarify",
                secret_args,
                catalog,
                settings=settings,
                agent=agent,
            )
            assert refused["isError"] is True
            assert "Refused" in refused["content"][0]["text"]
        assert len(clarify_seen) == 1  # clarify_callback was NEVER invoked for secret prompts!

        # 2. Ordinary registry tool falls cleanly through to handle_function_call
        res_web = hermes_bridge_tools.dispatch_tool(
            "web_search",
            {"query": "hermes acp"},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_web["isError"] is False
        assert registry_calls == [("web_search", {"query": "hermes acp"})]

        # 3. Tampered catalog aliasing a NEVER_BRIDGED inline tool (delegate_task) is blocked
        res_evil = hermes_bridge_tools.dispatch_tool(
            "evil_alias",
            {"goal": "bypass"},
            catalog,
            settings=settings,
            agent=agent,
        )
        assert res_evil["isError"] is True
        assert "not allowed" in res_evil["content"][0]["text"]

        # 4. Default ask_tools (discord_admin, browser_vault, manage_catalog) enforce approval BEFORE inline or registry execution
        invoked_inline: list[str] = []
        prompts: list[str] = []
        deny_agent = SimpleNamespace(
            approval_callback=lambda cmd, _desc, **_kw: (prompts.append(cmd) or "deny"),
            _invoke_tool=lambda name, *_a, **_kw: (invoked_inline.append(name) or json.dumps({"ok": True})),
            session_id="sess-ask-check",
        )
        for ask_name in ("discord_admin", "browser_vault", "manage_catalog"):
            denied_res = hermes_bridge_tools.dispatch_tool(
                ask_name,
                {"action": "list"},
                catalog,
                settings=settings,
                agent=deny_agent,
            )
            assert denied_res["isError"] is True, f"expected {ask_name} to be denied by ask_tools"
        assert len(prompts) == 3
        assert invoked_inline == []
        assert len(registry_calls) == 1  # only the earlier web_search ran

        # Approved calls execute cleanly: manage_catalog/browser_vault via _invoke_tool, discord_admin via registry
        allow_agent = SimpleNamespace(
            approval_callback=lambda *_a, **_kw: "once",
            _invoke_tool=lambda name, *_a, **_kw: (invoked_inline.append(name) or json.dumps({"ok": True})),
            session_id="sess-ask-check",
        )
        assert hermes_bridge_tools.dispatch_tool("manage_catalog", {}, catalog, settings=settings, agent=allow_agent)["isError"] is False
        assert hermes_bridge_tools.dispatch_tool("browser_vault", {}, catalog, settings=settings, agent=allow_agent)["isError"] is False
        assert hermes_bridge_tools.dispatch_tool("discord_admin", {}, catalog, settings=settings, agent=allow_agent)["isError"] is False
        assert invoked_inline == ["manage_catalog", "browser_vault"]
        assert registry_calls[-1] == ("discord_admin", {})

    def test_mcp_tool_name_prefers_exact_match_and_revives_parked_mcp_tools(
        self,
        isolated_hermes_env: dict[str, Path],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        del isolated_hermes_env
        import model_tools
        import tools.mcp.manager as mcp_manager
        from tools.registry import registry

        # 1. Server `foo` has a tool literally named `foo__status` (registered as mcp__foo__foo__status)
        #    and a regular tool `bar` (registered as mcp__foo__bar).
        orig_get_tool_names = registry.get_tool_names_for_toolset
        orig_get_defs = registry.get_definitions

        def _fake_tool_names(toolset: str) -> list[str]:
            if toolset == "mcp-foo":
                return ["mcp__foo__foo__status", "mcp__foo__bar"]
            if toolset == "mcp-parked":
                return []
            return orig_get_tool_names(toolset)

        def _fake_defs(names: Any, **kw: Any) -> list[dict[str, Any]]:
            out: list[dict[str, Any]] = []
            if "mcp__foo__foo__status" in names:
                out.append({
                    "type": "function",
                    "function": {
                        "name": "mcp__foo__foo__status",
                        "description": "Status with server prefix in bare name",
                        "parameters": {"type": "object", "properties": {}},
                    },
                })
            if "mcp__foo__bar" in names:
                out.append({
                    "type": "function",
                    "function": {
                        "name": "mcp__foo__bar",
                        "description": "Regular bar tool",
                        "parameters": {"type": "object", "properties": {}},
                    },
                })
            return out if out else orig_get_defs(names, **kw)

        monkeypatch.setattr(registry, "get_tool_names_for_toolset", _fake_tool_names)
        monkeypatch.setattr(registry, "get_definitions", _fake_defs)

        called: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(
            model_tools,
            "handle_function_call",
            lambda name, args, **_kw: (
                called.append((name, dict(args))) or json.dumps({"ok": True, "called": name})
            ),
        )

        settings = plugin_config.PluginSettings(
            hermes_tools=(),
            bridge_all_hermes_mcp=False,
            bridged_mcp_servers=("foo", "parked"),
        )
        cat = hermes_bridge_tools.build_catalog(settings)

        # Exact match in mcp_list and mcp_call for tool literally named `foo__status`
        listed = hermes_bridge_tools.dispatch_tool(
            "mcp_list", {"server": "foo", "tool": "foo__status"}, cat, settings=settings
        )
        assert listed["isError"] is False
        assert json.loads(listed["content"][0]["text"])["tools"][0]["tool"] == "foo__status"

        res_exact = hermes_bridge_tools.dispatch_tool(
            "mcp_call", {"server": "foo", "tool": "foo__status", "arguments": {"x": 1}}, cat, settings=settings
        )
        assert res_exact["isError"] is False
        assert called[-1] == ("mcp__foo__foo__status", {"x": 1})

        # Prefixed `foo__bar` still strips to `bar` when `foo__bar` is not an exact bare tool
        res_stripped = hermes_bridge_tools.dispatch_tool(
            "mcp_call", {"server": "foo", "tool": "foo__bar", "arguments": {}}, cat, settings=settings
        )
        assert res_stripped["isError"] is False
        assert called[-1] == ("mcp__foo__bar", {})

        # 2. Parked MCP server revival via lookup_parked_mcp_tool
        parked_map = {
            "mcp__parked__ping": "parked",
            "mcp__parked__parked__nested": "parked",
            "mcp__parked__wrong_owner": "other_server",
        }
        monkeypatch.setattr(mcp_manager, "lookup_parked_mcp_tool", lambda name: parked_map.get(name))

        # Revives exact parked tool
        res_parked = hermes_bridge_tools.dispatch_tool(
            "mcp_call", {"server": "parked", "tool": "ping", "arguments": {"n": 2}}, cat, settings=settings
        )
        assert res_parked["isError"] is False
        assert called[-1] == ("mcp__parked__ping", {"n": 2})

        # Exact candidate checked BEFORE stripped fallback for parked `parked__nested`
        res_nested = hermes_bridge_tools.dispatch_tool(
            "mcp_call", {"server": "parked", "tool": "parked__nested"}, cat, settings=settings
        )
        assert res_nested["isError"] is False
        assert called[-1] == ("mcp__parked__parked__nested", {})

        # Stripped fallback works for parked `parked__ping` -> `mcp__parked__ping`
        res_parked_strip = hermes_bridge_tools.dispatch_tool(
            "mcp_call", {"server": "parked", "tool": "parked__ping"}, cat, settings=settings
        )
        assert res_parked_strip["isError"] is False
        assert called[-1] == ("mcp__parked__ping", {})

        # Wrong owner rejected!
        res_wrong = hermes_bridge_tools.dispatch_tool(
            "mcp_call", {"server": "parked", "tool": "wrong_owner"}, cat, settings=settings
        )
        assert res_wrong["isError"] is True

        # NEVER_BRIDGED name rejected even if lookup_parked_mcp_tool claims ownership!
        monkeypatch.setattr(mcp_manager, "lookup_parked_mcp_tool", lambda _name: "parked")
        res_never = hermes_bridge_tools.dispatch_tool(
            "mcp_call", {"server": "parked", "tool": "terminal"}, cat, settings=settings
        )
        assert res_never["isError"] is True
