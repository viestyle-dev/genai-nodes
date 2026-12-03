"""Run an agent CLI as a child process and report what it prints.

One run is one child process. The prompt goes to its standard input; each
line it prints is handed to ``on_line``, the end of the process to
``on_exit``. The child gets exactly the environment it is given, nothing of
the engine's own.

The process is started and read on worker threads; both callbacks are called
on the event loop (``call_soon_threadsafe``), so a node can dispatch from them.
"""

from __future__ import annotations

import asyncio
import collections
import logging
import os
import signal
import subprocess
import sys
import threading
from typing import Callable

logger = logging.getLogger(__name__)

STDERR_LINES = 40  # the tail kept for the error message


class AgentProcess:
    def __init__(
        self,
        argv: list[str],
        cwd: str,
        env: dict[str, str],
        prompt: str,
        loop: asyncio.AbstractEventLoop,
        on_line: Callable[[str], None],
        on_exit: Callable[[int | None, str, bool], None],
        stop_grace: float = 15.0,
    ):
        self._argv, self._cwd, self._env, self._prompt = argv, cwd, env, prompt
        self._loop, self._on_line, self._on_exit = loop, on_line, on_exit
        self._stop_grace = stop_grace
        self._proc: subprocess.Popen | None = None
        self.started = ""  # when the child started, as the OS reports it (process_start)
        self._lock = threading.Lock()
        self._stopped = False  # stop() was called: the end is not a failure of the run
        self._silenced = False  # no more callbacks (the node is gone)
        self._stderr: collections.deque[str] = collections.deque(maxlen=STDERR_LINES)

    @property
    def pid(self) -> int | None:
        proc = self._proc
        return proc.pid if proc is not None else None

    def start(self):
        threading.Thread(target=self._run, name="agent-process", daemon=True).start()

    # -- worker threads --------------------------------------------------------

    def _post(self, callback, *args):
        if self._silenced:
            return
        try:
            self._loop.call_soon_threadsafe(callback, *args)
        except RuntimeError:  # the loop is closed: the engine is going down
            pass

    def _run(self):
        try:
            with self._lock:
                if self._stopped:
                    self._post(self._on_exit, None, "", True)
                    return
                options: dict = {}
                if sys.platform == "win32":
                    # Its own group, so that CTRL_BREAK reaches it and not the engine
                    options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                else:
                    # Its own session: signals go to the CLI and to what it started
                    options["start_new_session"] = True
                self._proc = subprocess.Popen(
                    self._argv,
                    cwd=self._cwd,
                    env=self._env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    **options,
                )
            proc = self._proc
        except OSError as e:
            self._post(self._on_exit, None, f"cannot start {self._argv[0]!r}: {e}", False)
            return
        self.started = process_start(proc.pid)  # before the first line is posted

        threading.Thread(target=self._drain_stderr, args=(proc,), name="agent-stderr", daemon=True).start()
        try:
            assert proc.stdin is not None and proc.stdout is not None
            try:
                proc.stdin.write(self._prompt)
                proc.stdin.close()
            except OSError:  # the child left before reading: its exit says why
                pass
            for line in proc.stdout:
                line = line.strip()
                if line:
                    self._post(self._on_line, line)
            code = proc.wait()
        except Exception as e:  # never leave the node waiting for an end that does not come
            logger.warning("agent process: reading failed: %s", e)
            proc.kill()
            code = proc.wait()
        self._post(self._on_exit, code, "\n".join(self._stderr), self._stopped)

    def _drain_stderr(self, proc: subprocess.Popen):
        assert proc.stderr is not None
        for line in proc.stderr:
            line = line.rstrip()
            if line:
                self._stderr.append(line)

    # -- stopping --------------------------------------------------------------

    def stop(self, silent: bool = False):
        """Ask the child to finish its turn, then end it. Returns at once.

        ``silent``: the callbacks are not called any more (the node is finalized).
        """
        with self._lock:
            self._stopped = True
            self._silenced = self._silenced or silent
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        _interrupt(proc)
        threading.Thread(target=self._escalate, args=(proc,), name="agent-stop", daemon=True).start()

    def wait_ended(self):
        """After ``stop``: block until the child has left (it finishes its
        turn within the grace period, or is ended after it). Returns at once
        for a run whose child was never started. Not for the event loop's
        thread."""
        with self._lock:
            proc = self._proc
        if proc is not None:
            proc.wait()

    def _escalate(self, proc: subprocess.Popen):
        try:
            proc.wait(self._stop_grace)
            return
        except subprocess.TimeoutExpired:
            pass
        _terminate(proc)
        try:
            proc.wait(5.0)
        except subprocess.TimeoutExpired:
            _kill(proc)


def _interrupt(proc: subprocess.Popen):
    """The signal a terminal's Ctrl-C sends: the CLI ends its turn and saves the session."""
    try:
        if sys.platform == "win32":
            proc.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(proc.pid, signal.SIGINT)
    except (OSError, ValueError):
        pass


def _terminate(proc: subprocess.Popen):
    try:
        if sys.platform == "win32":
            proc.terminate()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        pass


def _kill(proc: subprocess.Popen):
    try:
        if sys.platform == "win32":
            proc.kill()
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def cli_version(command: str, env: dict[str, str], timeout: float = 15.0) -> tuple[str, str]:
    """What ``command --version`` prints (its first line) and "", or "" and why it gave none.

    Blocks for as long as the CLI takes to answer: call it off the event loop.
    """
    try:
        done = subprocess.run(
            [command, "--version"],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return "", f"{command!r} did not answer --version within {timeout:.0f} s"
    except OSError as e:
        return "", f"cannot start {command!r}: {e}"
    lines = done.stdout.strip().splitlines()
    if done.returncode == 0 and lines:
        return lines[0].strip(), ""
    tail = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else ""
    return "", f"{command!r} --version ended with code {done.returncode}" + (f": {tail}" if tail else "")


def listed_servers(text: str) -> list[dict[str, str]]:
    """The servers in what ``command mcp list`` prints: one ``<name>: <where> - <mark> <state>`` line each.

    The state is the CLI's own words in lower case ("connected", "needs authentication", …).
    Lines of another shape (the heading, an empty list) are left out.
    """
    servers = []
    for line in text.splitlines():
        head, dash, state = line.rpartition(" - ")
        name, colon, _ = head.partition(": ")
        state = state.strip()
        while state and not state[0].isalnum():  # the mark in front of the words
            state = state[1:]
        if dash and colon and name.strip() and state:
            servers.append({"name": name.strip(), "state": state.lower()})
    return servers


def cli_mcp_servers(command: str, env: dict[str, str], timeout: float = 60.0) -> tuple[list[dict[str, str]], str]:
    """The MCP servers the CLI has for the user with the state of each, and "", or [] and why it gave none.

    Runs ``command mcp list`` in the user's home directory, never in a working
    directory: the CLI starts the servers it lists to see whether they answer.
    Blocks for as long as that takes: call it off the event loop.
    """
    try:
        done = subprocess.run(
            [command, "mcp", "list"], cwd=os.path.expanduser("~"),
            env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return [], f"{command!r} did not list its MCP servers within {timeout:.0f} s"
    except OSError as e:
        return [], f"cannot start {command!r}: {e}"
    if done.returncode != 0:
        tail = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else ""
        return [], f"{command!r} mcp list ended with code {done.returncode}" + (f": {tail}" if tail else "")
    return listed_servers(done.stdout), ""


def process_start(pid: int) -> str:
    """When process ``pid`` started, as the OS reports it; "" when there is none (always "" on Windows)."""
    if sys.platform == "win32":
        return ""
    try:
        return subprocess.run(
            ["ps", "-o", "lstart=", "-p", str(pid)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5.0,
            env={**os.environ, "LC_ALL": "C"},
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def end_leftover(pid: int, started: str) -> bool:
    """End a child left by an engine that was killed, if it is still that child.
    Asks the OS about the process: not for the event loop's thread.

    A process id is reused by the OS: the process is ended only when it
    started at ``started`` (what ``process_start`` said when the child was
    recorded). The command line cannot tell: the CLI replaces its own.
    It is killed at once, with what it started: nobody reads its output any
    more, and the run that continues its session must not share it (the CLI
    was seen to live on for minutes after SIGTERM).
    POSIX only; elsewhere nothing is done and False is returned.
    """
    if not started or process_start(pid) != started:
        return False
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        return False
    return True
