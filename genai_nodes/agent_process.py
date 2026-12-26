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
import time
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
                    # Its own group, so that CTRL_BREAK reaches it and not the engine; no console window of its own (an
                    # engine an app started has none to share, and each run would open one)
                    options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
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
        if sys.platform == "win32":
            # What the CLI starts (MCP servers, a dev server, Git Bash) ends with it: a job that ends its processes
            # when it is ended, or when its last handle closes (the engine's end, even a kill)
            proc._agent_job = _windows_job(proc)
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
        if sys.platform == "win32":
            _end_job(proc)  # what the run started and left running ends with it
        else:
            _end_group(proc)  # the same: what it started in its session and left running (a server, a test run)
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
            if not _end_job(proc):
                proc.terminate()
        else:
            os.killpg(proc.pid, signal.SIGTERM)
    except OSError:
        pass


def _kill(proc: subprocess.Popen):
    try:
        if sys.platform == "win32":
            if not _end_job(proc):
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
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        return [], f"{command!r} did not list its MCP servers within {timeout:.0f} s"
    except OSError as e:
        return [], f"cannot start {command!r}: {e}"
    if done.returncode != 0:
        tail = done.stderr.strip().splitlines()[-1] if done.stderr.strip() else ""
        return [], f"{command!r} mcp list ended with code {done.returncode}" + (f": {tail}" if tail else "")
    return listed_servers(done.stdout), ""


def _windows_job(proc: subprocess.Popen):
    """A job object holding the process (and what it starts), ended with it; None when one cannot be made (the
    process then ends alone, as before). Windows only."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

        class Counters(ctypes.Structure):
            _fields_ = [(name, ctypes.c_uint64) for name in ("ReadOps", "WriteOps", "OtherOps", "ReadBytes", "WriteBytes", "OtherBytes")]

        class Extended(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", Basic), ("IoInfo", Counters), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = Extended()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) or \
                not kernel32.AssignProcessToJobObject(job, int(proc._handle)):  # 9: JobObjectExtendedLimitInformation
            kernel32.CloseHandle(job)
            return None
        return job
    except (OSError, AttributeError, ValueError):
        return None


def _end_group(proc: subprocess.Popen, grace: float = 3.0):
    """End what is left of the CLI's process group once the CLI has ended (POSIX): asked to end, then killed. Its
    temporary folder can go then (what a run started does not write there after it)."""
    try:
        os.killpg(proc.pid, 0)
    except OSError:
        return  # nothing of it is left
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        ends = time.monotonic() + grace
        while time.monotonic() < ends:
            time.sleep(0.05)
            os.killpg(proc.pid, 0)
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        pass


def _end_job(proc: subprocess.Popen) -> bool:
    """End the process's job, with everything it holds; False when it has none. Windows only."""
    job = getattr(proc, "_agent_job", None)
    if not job:
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        ended = bool(kernel32.TerminateJobObject(job, 1))
        kernel32.CloseHandle(job)
        proc._agent_job = None
        return ended
    except (OSError, AttributeError):
        return False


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
    POSIX only; elsewhere nothing is done and False is returned (on Windows, the job each run is in ends what is
    left when the engine ends: _windows_job).
    """
    if not started or process_start(pid) != started:
        return False
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        return False
    return True
