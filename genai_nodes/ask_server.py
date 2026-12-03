"""The MCP server (stdio) an agent CLI asks for permission through.

AgentTask names this server's tool with the CLI's '--permission-prompt-tool'.
Each permission request the CLI makes is sent, with the run's token, to the
listener the node opened on the loopback address; the node's answer is
returned to the CLI. The server holds nothing: no answer, no channel, means
the call is refused.

Run as ``python -I ask_server.py``: the standard library only. The address
and the token come from the environment (NONOHA_ASK_ADDRESS host:port,
NONOHA_ASK_TOKEN), set in the MCP configuration file the node writes.
"""

import hashlib
import hmac
import json
import os
import socket
import sys
import threading

TOOL = "ask"
CLOSED = "The asking channel is closed: the call is refused."
_WRITE = threading.Lock()


def _send(obj):
    # Requests are answered from their own threads (one may wait for a person while another is decided)
    with _WRITE:
        sys.stdout.write(json.dumps(obj) + "\n")
        sys.stdout.flush()


def _call(mid, arguments: dict):
    answer = _answer_of(arguments)
    _send({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": json.dumps(answer)}]}})


def _answer_of(arguments: dict) -> dict:
    """The node's answer to one request: {behavior: allow, updatedInput} or {behavior: deny, message}."""
    host, _, port = os.environ.get("NONOHA_ASK_ADDRESS", "").rpartition(":")
    request = {
        "token": os.environ.get("NONOHA_ASK_TOKEN", ""),
        "tool": arguments.get("tool_name", ""),
        "input": arguments.get("input") if isinstance(arguments.get("input"), dict) else {},
        "tool_use_id": arguments.get("tool_use_id", ""),
    }
    try:
        with socket.create_connection((host, int(port))) as conn:
            conn.sendall((json.dumps(request) + "\n").encode("utf-8"))
            reply = conn.makefile("r", encoding="utf-8").readline()
        answer = json.loads(reply)
    except (OSError, ValueError):
        return {"behavior": "deny", "message": CLOSED}
    if not isinstance(answer, dict):
        return {"behavior": "deny", "message": CLOSED}
    allow = answer.get("allow") is True
    expected = hmac.new(request["token"].encode("utf-8"), f"{request['tool_use_id']}\n{'allow' if allow else 'deny'}".encode("utf-8"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(str(answer.get("mac", "")), expected):
        # Not the node that holds this run's token (another listener on the address): refused
        return {"behavior": "deny", "message": CLOSED}
    if allow:
        return {"behavior": "allow", "updatedInput": request["input"]}
    message = answer.get("message") if isinstance(answer, dict) else ""
    return {"behavior": "deny", "message": str(message or "The call was not allowed.")}


def main():
    # The CLI speaks UTF-8; a pipe on Windows is read in the system's code page otherwise (see asking.py)
    for stream in (sys.stdin, sys.stdout):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except ValueError:
            continue
        method, mid = message.get("method"), message.get("id")
        if method == "initialize":
            version = (message.get("params") or {}).get("protocolVersion") or "2025-06-18"
            _send({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": version, "capabilities": {"tools": {}},
                "serverInfo": {"name": "nonoha-ask", "version": "1"},
            }})
        elif method == "tools/list":
            _send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{
                "name": TOOL,
                "description": "Decides whether a tool call that needs permission may run",
                "inputSchema": {
                    "type": "object",
                    "properties": {"tool_name": {"type": "string"}, "input": {"type": "object"}, "tool_use_id": {"type": "string"}},
                    "required": ["tool_name", "input"],
                },
            }]}})
        elif method == "tools/call":
            params = message.get("params") or {}
            if params.get("name") != TOOL:
                _send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {params.get('name')!r}"}})
                continue
            threading.Thread(target=_call, args=(mid, params.get("arguments") or {}), daemon=True).start()
        elif mid is not None:
            _send({"jsonrpc": "2.0", "id": mid, "result": {}})


if __name__ == "__main__":
    main()
