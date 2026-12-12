"""Standalone stdlib-only MCP stdio shim executed by ``agy acp``.

Reads ``HERMES_ACP_BRIDGE_URL`` and ``HERMES_ACP_BRIDGE_TOKEN`` from its own
environment (supplied only in the ACP ``mcpServers`` entry, never to ``agy``)
and forwards MCP ``tools/list`` and ``tools/call`` JSON-RPC 2.0 requests to
Hermes's in-process loopback HTTP bridge.
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

WIRE_LIMIT = 8 * 1024 * 1024  # 8 MiB wire limit
BRIDGE_TIMEOUT_SECONDS = 900  # Long-running browser / media tools
DEFAULT_SERVER_NAME = "hermes-antigravity-acp"
PROTOCOL_VERSION_DEFAULT = "2024-11-05"
SHIM_VERSION = "0.1.0"

_NO_PROXY_OPENER = urllib_request.build_opener(urllib_request.ProxyHandler({}))


def _is_loopback_url(url: str) -> bool:
    """Return True only for plain HTTP URLs targeting IPv4 loopback 127.0.0.1."""
    if not isinstance(url, str) or not url:
        return False
    parsed = urllib_parse.urlsplit(url)
    return parsed.scheme == "http" and parsed.hostname == "127.0.0.1"


def post_bridge(
    url: str,
    token: str,
    payload: dict[str, Any],
    *,
    timeout: float = BRIDGE_TIMEOUT_SECONDS,
    wire_limit: int = WIRE_LIMIT,
) -> dict[str, Any]:
    """POST one JSON RPC payload to the local loopback bridge without proxies."""
    if not _is_loopback_url(url):
        raise ValueError("Bridge URL must be an http://127.0.0.1 loopback address")
    if not token:
        raise ValueError("Bridge bearer token is missing")

    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    if len(body) > wire_limit:
        raise ValueError("Request payload exceeds the wire limit")

    req = urllib_request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {token}",
        },
    )
    with _NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
        raw = resp.read(wire_limit + 1)
    if len(raw) > wire_limit:
        raise ValueError("Tool result exceeds the wire limit")
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError("Bridge returned a non-object JSON payload")
    return parsed


def _normalize_call_result(payload: Any) -> dict[str, Any]:
    """Normalize a bridge tool response into an MCP ``tools/call`` result object."""
    if isinstance(payload, dict):
        if isinstance(payload.get("content"), list):
            return {
                "content": payload["content"],
                "isError": bool(payload.get("isError", False)),
            }
        if isinstance(payload.get("_mcp_content"), list):
            return {
                "content": payload["_mcp_content"],
                "isError": bool(payload.get("isError", False)),
            }
    return {
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "isError": isinstance(payload, dict) and bool(payload.get("error")),
    }


def _error_call_result(message: str) -> dict[str, Any]:
    return {
        "content": [{"type": "text", "text": json.dumps({"error": message}, ensure_ascii=False)}],
        "isError": True,
    }


def handle_request(
    message: dict[str, Any],
    *,
    bridge_url: str,
    bridge_token: str,
    server_name: str = DEFAULT_SERVER_NAME,
    wire_limit: int = WIRE_LIMIT,
) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message; returns None for notifications."""
    method = message.get("method")
    if method == "notifications/initialized" or "id" not in message:
        return None

    req_id = message["id"]
    params = message.get("params")
    if not isinstance(params, dict):
        params = {}

    response: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id}

    if method == "initialize":
        protocol_version = params.get("protocolVersion") or PROTOCOL_VERSION_DEFAULT
        response["result"] = {
            "protocolVersion": str(protocol_version),
            "capabilities": {"tools": {}},
            "serverInfo": {"name": server_name, "version": SHIM_VERSION},
        }
        return response

    if method == "ping":
        response["result"] = {}
        return response

    if method == "tools/list":
        try:
            payload = post_bridge(
                bridge_url,
                bridge_token,
                {"op": "catalog"},
                wire_limit=wire_limit,
            )
            tools = payload.get("tools")
            response["result"] = {"tools": tools if isinstance(tools, list) else []}
        except (OSError, ValueError, urllib_error.URLError):
            response["result"] = {"tools": []}
        return response

    if method == "tools/call":
        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name.strip():
            response["result"] = _error_call_result("Missing required tool name")
            return response
        raw_args = params.get("arguments")
        if raw_args is None:
            arguments: dict[str, Any] = {}
        elif isinstance(raw_args, dict):
            arguments = raw_args
        else:
            response["result"] = _error_call_result("Tool arguments must be a JSON object")
            return response

        call_payload: dict[str, Any] = {
            "op": "call",
            "name": tool_name,
            "arguments": arguments,
        }
        if req_id is not None:
            call_payload["call_id"] = str(req_id)

        try:
            payload = post_bridge(
                bridge_url,
                bridge_token,
                call_payload,
                wire_limit=wire_limit,
            )
            response["result"] = _normalize_call_result(payload)
        except urllib_error.HTTPError as exc:
            response["result"] = _error_call_result(
                f"Hermes tool bridge returned HTTP {exc.code}"
            )
        except (OSError, ValueError, urllib_error.URLError) as exc:
            response["result"] = _error_call_result(
                f"Hermes tool bridge error: {exc}"
            )
        return response

    response["error"] = {"code": -32601, "message": f"Unknown method: {method}"}
    return response


def main() -> int:
    """Run the newline-delimited JSON-RPC 2.0 MCP stdio loop."""
    bridge_url = os.environ.get("HERMES_ACP_BRIDGE_URL", "").strip()
    bridge_token = os.environ.get("HERMES_ACP_BRIDGE_TOKEN", "").strip()
    server_name = (
        os.environ.get("HERMES_ACP_SERVER_NAME", "").strip() or DEFAULT_SERVER_NAME
    )

    stdin_buf = sys.stdin.buffer
    stdout_buf = sys.stdout.buffer

    while True:
        line = stdin_buf.readline(WIRE_LIMIT + 1)
        if not line:
            break
        if len(line) > WIRE_LIMIT:
            break
        stripped = line.strip()
        if not stripped:
            continue
        try:
            message = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            continue
        if not isinstance(message, dict):
            continue

        reply = handle_request(
            message,
            bridge_url=bridge_url,
            bridge_token=bridge_token,
            server_name=server_name,
            wire_limit=WIRE_LIMIT,
        )
        if reply is None:
            continue

        encoded = (json.dumps(reply, ensure_ascii=False) + "\n").encode("utf-8")
        stdout_buf.write(encoded)
        stdout_buf.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
