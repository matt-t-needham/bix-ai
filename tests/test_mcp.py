"""bix_mcp.py, the stdio MCP server the claude CLI starts on Pro turns: it
forwards tools/list and tools/call to ai-router with the run's token."""
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

MCP_SCRIPT = str(Path(__file__).parent.parent / "bix_mcp.py")


def stub_router(seen):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            return None   # keep test output clean

        def _reply(self, payload):
            data = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            seen.append(("GET", self.path, self.headers.get("X-Bix-Run-Token"), None))
            self._reply({"tools": [{"name": "mark_question_answered", "description": "d",
                                    "inputSchema": {"type": "object"}}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(("POST", self.path, self.headers.get("X-Bix-Run-Token"), body))
            self._reply({"text": "marked", "is_error": False})

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def rpc(proc, req):
    proc.stdin.write(json.dumps(req) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_tools_are_listed_and_called_through_ai_router_with_the_run_token():
    seen: list = []
    server = stub_router(seen)
    env = {**os.environ, "BIX_RUN_TOKEN": "tok-123",
           "BIX_MCP_URL": f"http://127.0.0.1:{server.server_port}"}
    proc = subprocess.Popen([sys.executable, MCP_SCRIPT], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    try:
        assert rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize"})["result"]["serverInfo"]["name"] == "bix-mcp"
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")
        tools = rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]
        assert [t["name"] for t in tools] == ["mark_question_answered"]
        result = rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                            "params": {"name": "mark_question_answered", "arguments": {"id": 4}}})["result"]
        assert result == {"content": [{"type": "text", "text": "marked"}]}
    finally:
        proc.stdin.close()
        proc.wait(timeout=5)
        server.shutdown()
    assert seen == [
        ("GET", "/internal/mcp/tools", "tok-123", None),
        ("POST", "/internal/mcp/tool", "tok-123", {"name": "mark_question_answered", "arguments": {"id": 4}}),
    ]
