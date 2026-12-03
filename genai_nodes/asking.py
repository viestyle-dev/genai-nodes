"""The channel an agent CLI asks for permission through, for one run.

The node opens a listener on the loopback address and gives the CLI an MCP
configuration (as JSON on its command line: a file could be rewritten by an
agent that may write in the temporary folder) that starts ``ask_server.py``
with the listener's address and a token made for this run. Any process of the
same user may read that command line; what keeps the agent out is that its
commands cannot reach the loopback address (the CLI's sandbox). The CLI is told to use that server's tool for its
permission prompts. Each prompt arrives here; it is answered at once when the
node can tell (``decide_now``), else it is passed on (``on_open``) and waits
for ``answer`` until the time limit. Whatever is not answered when the run
ends is refused.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import pathlib
import secrets
import socket
import sys
import uuid
from collections.abc import Callable


SERVER = "nonoha_ask"
TOOL = f"mcp__{SERVER}__ask"
_SERVER_SCRIPT = str(pathlib.Path(__file__).with_name("ask_server.py"))
_REQUEST_BYTES = 8 * 1024 * 1024  # a request carries the call's input (a file to write may be large)
NO_ANSWER = "Nobody answered in time: the call is refused. Do not retry it."
RUN_ENDED = "The run ended before an answer: the call is refused."


def signature(token: str, tool_use_id: str, allow: bool) -> str:
    """What proves an answer comes from the node that holds the run's token."""
    return hmac.new(token.encode("utf-8"), f"{tool_use_id}\n{'allow' if allow else 'deny'}".encode("utf-8"), hashlib.sha256).hexdigest()


class AskChannel:
    """One run's permission prompts: received on the loopback address, answered by the node."""

    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        timeout_s: float,
        on_open: Callable[[str, str, dict], None],
        on_closed: Callable[[str, str], None],
        decide_now: Callable[[str], tuple[bool, str] | None],
    ):
        self._loop = loop
        self._timeout_s = timeout_s
        self._on_open = on_open
        self._on_closed = on_closed
        self._decide_now = decide_now
        self._token = secrets.token_urlsafe(32)
        self._pending: dict[str, asyncio.Future] = {}
        self._timers: dict[str, asyncio.TimerHandle] = {}
        self._server: asyncio.AbstractServer | None = None
        self._sock: socket.socket | None = None
        self._closed = False

    def start(self) -> str:
        """Listen; returns the MCP configuration (JSON) whose server reports here."""
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(16)  # connections wait in the backlog until the server below takes them
        sock.setblocking(False)
        self._sock = sock
        port = sock.getsockname()[1]
        config = {"mcpServers": {SERVER: {
            "command": sys.executable,
            # UTF-8 whatever the system's code page (a Windows pipe is read in cp932 or cp1252 otherwise, and -I
            # ignores PYTHONUTF8): the CLI sends UTF-8, and an input read otherwise is never the one decided
            "args": ["-X", "utf8", "-I", _SERVER_SCRIPT],
            "env": {"NONOHA_ASK_ADDRESS": f"127.0.0.1:{port}", "NONOHA_ASK_TOKEN": self._token},
        }}}
        self._loop.create_task(self._listen(sock))
        return json.dumps(config)

    async def _listen(self, sock: socket.socket):
        if self._closed:
            sock.close()
            return
        server = await asyncio.start_server(self._serve, sock=sock, limit=_REQUEST_BYTES)
        if self._closed:  # the run ended while the server started
            server.close()
            return
        self._server = server

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        try:
            line = await reader.readline()
            request = json.loads(line or b"{}")
        except (ValueError, asyncio.LimitOverrunError, ConnectionError):
            request = {}
        if not isinstance(request, dict) or not hmac.compare_digest(str(request.get("token", "")), self._token):
            await self._reply(writer, "", False, "Not this run's channel.")
            return
        use_id = str(request.get("tool_use_id") or "")
        tool = str(request.get("tool") or "")
        call_input = request.get("input") if isinstance(request.get("input"), dict) else {}
        now = self._decide_now(tool)
        if now is not None:
            await self._reply(writer, use_id, *now)
            return
        if self._closed:
            await self._reply(writer, use_id, False, RUN_ENDED)
            return
        ask_id = uuid.uuid4().hex
        answer = self._loop.create_future()
        self._pending[ask_id] = answer
        self._timers[ask_id] = self._loop.call_later(self._timeout_s, self._expire, ask_id)
        self._on_open(ask_id, tool, call_input)
        allow, message = await answer
        await self._reply(writer, use_id, allow, message)

    async def _reply(self, writer: asyncio.StreamWriter, use_id: str, allow: bool, message: str = ""):
        reply = {"allow": allow, "mac": signature(self._token, use_id, allow), **({"message": message} if message else {})}
        try:
            writer.write((json.dumps(reply) + "\n").encode("utf-8"))
            await writer.drain()
            writer.close()
        except ConnectionError:
            pass

    def _settle(self, ask_id: str, allow: bool, message: str) -> bool:
        answer = self._pending.pop(ask_id, None)
        timer = self._timers.pop(ask_id, None)
        if timer is not None:
            timer.cancel()
        if answer is None or answer.done():
            return False
        answer.set_result((allow, message))
        return True

    def _expire(self, ask_id: str):
        if self._settle(ask_id, False, NO_ANSWER):
            self._on_closed(ask_id, "no answer in time")

    def answer(self, ask_id: str, allow: bool, message: str = "") -> bool:
        """Answer a question this channel waits on; False when it waits on none such."""
        return self._settle(ask_id, allow, "" if allow else (message or "The call was not allowed."))

    def close(self, tell: bool = True):
        """Refuse what still waits and stop listening."""
        self._closed = True
        for ask_id in list(self._pending):
            if self._settle(ask_id, False, RUN_ENDED) and tell:
                self._on_closed(ask_id, "the run ended")
        # The socket is the listening task's until its server takes it (that task closes it when it sees the channel
        # closed): closing it here, while the loop may watch it, would leave the loop watching a number the next
        # socket of the process gets (the engine's own server then never accepts)
        if self._server is not None:
            self._server.close()
