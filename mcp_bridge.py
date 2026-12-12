"""Cross-platform loopback HTTP bridge for exposing Hermes tools to ``agy acp``.

Binds ``ThreadingHTTPServer(("127.0.0.1", 0), ...)`` on an ephemeral port with a
256-bit random bearer token. Tool calls run on HTTP worker threads inside a copy
of the active turn's ``contextvars.Context`` so the ACP asyncio loop is never
blocked and Hermes profile/secret ContextVars remain intact across threads.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import contextvars
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import secrets
import sys
import threading
from typing import Any

logger = logging.getLogger(__name__)

WIRE_LIMIT = 8 * 1024 * 1024  # 8 MiB request/response limit
BRIDGE_SERVER_NAME = "hermes-antigravity-acp"
RPC_PATH = "/rpc"

CatalogProvider = Callable[[Any], list[dict[str, Any]]]
ToolDispatcher = Callable[[str, dict[str, Any], Any, dict[str, Any]], dict[str, Any]]


def _is_windows() -> bool:
    return os.name == "nt"


def _resolve_shim_python(python_exe: str | None = None) -> str:
    candidate = str(python_exe or sys.executable)
    if _is_windows() and candidate:
        normalized = candidate.replace("\\", "/")
        if normalized.rsplit("/", 1)[-1].lower() == "pythonw.exe":
            sibling = Path(candidate).with_name("python.exe")
            if sibling.is_file():
                return str(sibling)
    return candidate


def _error_mcp_result(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps({"error": message}, ensure_ascii=False)}],
        "isError": True,
    }


def _normalize_tool_result(result: Any) -> dict[str, Any]:
    if isinstance(result, dict):
        if isinstance(result.get("content"), list):
            return {
                "content": result["content"],
                "isError": bool(result.get("isError", False)),
            }
        if isinstance(result.get("_mcp_content"), list):
            return {
                "content": result["_mcp_content"],
                "isError": bool(result.get("isError", False)),
            }
    return {
        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
        "isError": isinstance(result, dict) and bool(result.get("error")),
    }


class _LoopbackHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer configured safely for an ephemeral loopback port."""

    daemon_threads = True
    # Port 0 allocates a fresh ephemeral port; disabling SO_REUSEADDR avoids
    # port-hijack semantics on Windows and is unneeded for ephemeral binds.
    allow_reuse_address = False

    def __init__(self, bridge: LoopbackMCPBridge) -> None:
        self.bridge = bridge
        super().__init__(("127.0.0.1", 0), _BridgeRequestHandler)


class _BridgeRequestHandler(BaseHTTPRequestHandler):
    """Strict loopback-only, bearer-authenticated JSON RPC handler."""

    server: _LoopbackHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug("mcp_bridge: " + format, *args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if len(body) > self.server.bridge._wire_limit:
            fallback = _error_mcp_result("Tool result exceeds the 8 MiB wire limit")
            body = json.dumps(fallback, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _check_loopback_and_path(self) -> bool:
        if not self.client_address or self.client_address[0] != "127.0.0.1":
            self._send_json(403, {"error": "Loopback access only"})
            return False
        if self.path != RPC_PATH:
            self._send_json(404, {"error": "Not found"})
            return False
        return True

    def _check_bearer_auth(self) -> bool:
        header = self.headers.get("Authorization") or ""
        prefix = "Bearer "
        if not header.startswith(prefix):
            self._send_json(401, {"error": "Unauthorized"})
            return False
        provided = header[len(prefix):]
        expected = self.server.bridge._token
        if not provided or not hmac.compare_digest(provided, expected):
            self._send_json(401, {"error": "Unauthorized"})
            return False
        return True

    def do_POST(self) -> None:
        if not self._check_loopback_and_path():
            return
        if not self._check_bearer_auth():
            return

        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            self._send_json(400, {"error": "Missing Content-Length header"})
            return
        try:
            content_length = int(raw_length)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header"})
            return
        if content_length < 0:
            self._send_json(400, {"error": "Negative Content-Length header"})
            return
        if content_length > self.server.bridge._wire_limit:
            self._send_json(413, {"error": "Request body exceeds wire limit"})
            return

        raw_body = self.rfile.read(content_length)
        if len(raw_body) > self.server.bridge._wire_limit:
            self._send_json(413, {"error": "Request body exceeds wire limit"})
            return

        try:
            body = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            self._send_json(400, {"error": "Invalid JSON body"})
            return
        if not isinstance(body, dict):
            self._send_json(400, {"error": "JSON body must be an object"})
            return

        op = body.get("op")
        if op == "catalog":
            self._send_json(200, self.server.bridge._handle_catalog())
            return

        if op == "call":
            name = body.get("name")
            if not isinstance(name, str) or not name.strip():
                self._send_json(400, {"error": "Missing tool name"})
                return
            arguments = body.get("arguments")
            if arguments is None:
                arguments = {}
            elif not isinstance(arguments, dict):
                self._send_json(400, {"error": "Tool arguments must be a JSON object"})
                return
            raw_call_id = body.get("call_id")
            call_id = str(raw_call_id).strip() if raw_call_id is not None else None
            self._send_json(
                200,
                self.server.bridge._handle_call(name, arguments, call_id=call_id or None),
            )
            return

        self._send_json(400, {"error": f"Unknown op: {op!r}"})

    def _reject_method(self) -> None:
        if not self._check_loopback_and_path():
            return
        self._send_json(405, {"error": "Method not allowed"})

    do_GET = _reject_method
    do_PUT = _reject_method
    do_DELETE = _reject_method
    do_HEAD = _reject_method
    do_PATCH = _reject_method
    do_OPTIONS = _reject_method


class LoopbackMCPBridge:
    """In-process loopback HTTP bridge serving Hermes tools to ``mcp_stdio_shim.py``."""

    def __init__(
        self,
        catalog_provider: CatalogProvider | None = None,
        tool_dispatcher: ToolDispatcher | None = None,
        *,
        wire_limit: int = WIRE_LIMIT,
    ) -> None:
        self._catalog_provider = catalog_provider
        self._tool_dispatcher = tool_dispatcher
        self._wire_limit = max(1024, int(wire_limit))
        self._token = secrets.token_urlsafe(32)
        self._lock = threading.RLock()
        self._server: _LoopbackHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._turn_ctx: contextvars.Context | None = None
        self._agent: Any = None
        self._session_meta: dict[str, Any] = {}

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._server is not None

    @property
    def port(self) -> int:
        with self._lock:
            if self._server is None:
                raise RuntimeError("LoopbackMCPBridge is not started")
            return int(self._server.server_address[1])

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}{RPC_PATH}"

    @property
    def token(self) -> str:
        return self._token

    def start(self) -> LoopbackMCPBridge:
        """Bind the ephemeral loopback port and start serving in a daemon thread."""
        with self._lock:
            if self._server is not None:
                return self
            server = _LoopbackHTTPServer(self)
            thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name=f"hermes-acp-mcp-bridge-{server.server_address[1]}",
                daemon=True,
            )
            self._server = server
            self._thread = thread
            thread.start()
        return self

    def stop(self) -> None:
        """Stop the HTTP server cleanly and release its socket."""
        with self._lock:
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None
            self._turn_ctx = None
            self._agent = None
            self._session_meta = {}

        if server is not None:
            try:
                server.shutdown()
            except Exception:
                logger.debug("LoopbackMCPBridge shutdown error", exc_info=True)
            if thread is not None and thread.is_alive():
                thread.join(timeout=5.0)
            try:
                server.server_close()
            except Exception:
                logger.debug("LoopbackMCPBridge server_close error", exc_info=True)

    def __enter__(self) -> LoopbackMCPBridge:
        return self.start()

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.stop()

    def set_turn_context(
        self,
        ctx: contextvars.Context | None,
        agent: Any = None,
        session_meta: Mapping[str, Any] | None = None,
    ) -> None:
        """Bind the active turn's ContextVars snapshot, agent, and metadata."""
        with self._lock:
            self._turn_ctx = ctx
            self._agent = agent
            self._session_meta = dict(session_meta) if session_meta else {}

    def clear_turn_context(self) -> None:
        """Clear the active turn context between turns."""
        with self._lock:
            self._turn_ctx = None
            self._agent = None
            self._session_meta = {}

    def get_turn_context(self) -> tuple[contextvars.Context | None, Any, dict[str, Any]]:
        """Return a thread-safe snapshot of ``(ctx_copy, agent, session_meta)``."""
        with self._lock:
            # Copy the Context snapshot before leaving the lock so concurrent
            # HTTP worker threads never collide trying to enter the same Context.
            ctx_copy = self._turn_ctx.copy() if self._turn_ctx is not None else None
            return ctx_copy, self._agent, dict(self._session_meta)

    def mcp_server_entry(
        self,
        server_name: str = BRIDGE_SERVER_NAME,
        python_exe: str | None = None,
    ) -> dict[str, Any]:
        """Return the ACP ``mcpServers`` stdio entry for this bridge."""
        shim_path = Path(__file__).resolve().with_name("mcp_stdio_shim.py")
        return {
            "name": server_name,
            "command": _resolve_shim_python(python_exe),
            "args": ["-B", str(shim_path)],
            "env": [
                {"name": "HERMES_ACP_BRIDGE_URL", "value": self.url},
                {"name": "HERMES_ACP_BRIDGE_TOKEN", "value": self._token},
                {"name": "HERMES_ACP_SERVER_NAME", "value": server_name},
                {"name": "PYTHONUTF8", "value": "1"},
            ],
        }

    def _handle_catalog(self) -> dict[str, Any]:
        provider = self._catalog_provider
        if provider is None:
            return {"tools": []}
        ctx_copy, agent, _ = self.get_turn_context()
        try:
            if ctx_copy is not None:
                result = ctx_copy.run(provider, agent)
            else:
                result = provider(agent)
        except Exception as exc:
            logger.warning("LoopbackMCPBridge catalog_provider failed: %s", exc, exc_info=True)
            return {"tools": []}
        if isinstance(result, dict) and isinstance(result.get("tools"), list):
            return {"tools": result["tools"]}
        if isinstance(result, list):
            return {"tools": result}
        return {"tools": []}

    def _handle_call(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        call_id: str | None = None,
    ) -> dict[str, Any]:
        dispatcher = self._tool_dispatcher
        if dispatcher is None:
            return _error_mcp_result("No Hermes tool dispatcher is configured")
        ctx_copy, agent, session_meta = self.get_turn_context()
        if ctx_copy is None and agent is None and not session_meta:
            return _error_mcp_result("No active Hermes turn; tool call refused")
        if not session_meta.get("tool_call_id"):
            cleaned_call_id = str(call_id).strip() if call_id is not None else ""
            if cleaned_call_id:
                session_meta["tool_call_id"] = f"acp-{cleaned_call_id}-{secrets.token_hex(4)}"
            else:
                session_meta["tool_call_id"] = f"acp-{secrets.token_hex(8)}"
        try:
            if ctx_copy is not None:
                result = ctx_copy.run(dispatcher, name, arguments, agent, session_meta)
            else:
                result = dispatcher(name, arguments, agent, session_meta)
        except Exception as exc:
            logger.warning("LoopbackMCPBridge tool_dispatcher(%s) failed: %s", name, exc, exc_info=True)
            return _error_mcp_result(f"Tool '{name}' failed: {exc}")
        return _normalize_tool_result(result)
