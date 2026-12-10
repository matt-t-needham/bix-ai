#!/usr/bin/env python3
"""Stdio MCP server for Pro turns: a forwarder, nothing more.

The `claude` CLI starts it per run (streaming/pro.py passes the config
inline). It answers the MCP handshake itself and forwards tools/list and
tools/call to ai-router's /internal/mcp/* routes, sending the run's token
(BIX_RUN_TOKEN) so the app knows which conversation and reply the call
belongs to. The tools themselves live in apptools.py. Stdlib only: it runs
inside the CLI's process tree, not the FastAPI app.
"""
import json
import os
import sys
import urllib.request

TOKEN   = os.environ.get("BIX_RUN_TOKEN", "")
URL     = os.environ.get("BIX_MCP_URL", "")
TIMEOUT = float(os.environ.get("BIX_MCP_TIMEOUT", "120"))


def _request(path: str, payload: dict | None = None) -> dict:
    req = urllib.request.Request(
        URL + path, data=json.dumps(payload).encode() if payload is not None else None,
        headers={"X-Bix-Run-Token": TOKEN, "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read())


def _tool_error(msg: str) -> dict:
    return {"content": [{"type": "text", "text": msg}], "isError": True}


def _handle(req: dict) -> dict | None:
    method = req.get("method", "")
    if method == "initialize":
        return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                "serverInfo": {"name": "bix-mcp", "version": "2.0"}}
    if method.startswith("notifications/"):
        return None
    if method == "tools/list":
        # A failure here is a JSON-RPC error, never a quietly empty list.
        return {"tools": _request("/internal/mcp/tools")["tools"] if TOKEN else []}
    if method == "tools/call":
        params = req.get("params") or {}
        try:
            reply = _request("/internal/mcp/tool", {"name": params.get("name", ""),
                                                   "arguments": params.get("arguments") or {}})
        except (OSError, ValueError) as e:   # URLError is an OSError
            return _tool_error(f"Not run: ai.Bix's tool route failed: {e}")
        if reply.get("is_error"):
            return _tool_error(str(reply.get("text", "")))
        return {"content": [{"type": "text", "text": str(reply.get("text", ""))}]}
    return {}


def main() -> None:
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            print(json.dumps({"jsonrpc": "2.0", "id": None,
                              "error": {"code": -32700, "message": "parse error"}}), flush=True)
            continue
        req_id = req.get("id")
        try:
            result = _handle(req)
        except Exception as e:
            if req_id is not None:
                print(json.dumps({"jsonrpc": "2.0", "id": req_id,
                                  "error": {"code": -32603, "message": str(e)}}), flush=True)
            print(f"bix-mcp: {method_of(req)} failed: {e}", file=sys.stderr, flush=True)
            continue
        if result is not None and req_id is not None:
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}), flush=True)


def method_of(req: dict) -> str:
    return str(req.get("method", "?"))


if __name__ == "__main__":
    main()
