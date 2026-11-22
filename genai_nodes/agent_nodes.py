"""AgentTask: run an agent CLI (Claude Code) on a working directory.

The node starts the CLI the user installed, as it is, and keeps it inside
what the node's properties allow: the child gets only the environment values
named in ``pass_env``, its settings come from the sources named in
``setting_sources`` (never from the working directory unless asked), only the
MCP servers of ``mcp_config_env`` are connected, and its shell commands run in
the CLI's sandbox unless ``sandbox`` is turned off.

Where programs are on this machine is not in the graph: the environment value
that ``path_env`` names holds the folders, and they go in front of the PATH
the child gets. The CLI and the commands it runs are looked up there. An
engine that an app started has the PATH of the desktop, not the one of a
terminal, so without the value neither the CLI nor the user's tools are found.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import pathlib
import shutil
import sys
import sysconfig
import threading
import uuid

import numpy as np

from nonoha_core import environment
from nonoha_core.data_type import PropertyDataType
from nonoha_core.node import BaseNode, EnvDoc, NodeDoc
from nonoha_core.port import PortValue

from .agent_process import AgentProcess, cli_version, end_leftover
from .nodes import ANY, BOOL, STR, _in, _out, _text

logger = logging.getLogger(__name__)

# What a program needs to run at all; everything else must be named in pass_env
_BASE_ENV = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ", "TERM")
_BASE_ENV_WINDOWS = (
    "PATH", "PATHEXT", "COMSPEC", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "USERPROFILE", "USERNAME",
    "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "TEMP", "TMP",
)
_SANDBOX_SETTINGS = {"sandbox": {"enabled": True, "allowUnsandboxedCommands": False, "failIfUnavailable": True}}
_PATH_ENV = "AGENT_PATH"
# The folder of the engine's own virtual environment (None when it runs in none): on the engine's
# PATH when the engine was started through it, and never the agent's business
_ENGINE_SCRIPTS = os.path.realpath(sysconfig.get_path("scripts")) if sys.prefix != sys.base_prefix else None
_PROGRESS_CHARS = 300
_LEFTOVER_FILE = "genai-nodes-agents.json"


def _names(text) -> list[str]:
    """Names from a comma- or space-separated list."""
    return [part for part in str(text or "").replace(",", " ").split() if part]


def _merged(base: dict, over: dict) -> dict:
    """``over`` laid on ``base``, objects merged key by key."""
    out = dict(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merged(out[key], value)
        else:
            out[key] = value
    return out


def _filled(value, places: dict[str, str]):
    """Every string of a settings value with its placeholders (``${cwd}``, ``${data}``) replaced."""
    if isinstance(value, str):
        for name, path in places.items():
            value = value.replace(name, path)
        return value
    if isinstance(value, list):
        return [_filled(item, places) for item in value]
    if isinstance(value, dict):
        return {key: _filled(item, places) for key, item in value.items()}
    return value


def _parse_settings(text) -> dict:
    text = str(text or "").strip()
    if not text:
        return {}
    try:
        settings = json.loads(text)
    except ValueError as e:
        raise ValueError(f"settings is not valid JSON: {e}") from e
    if not isinstance(settings, dict):
        raise ValueError("settings must be a JSON object")
    return settings


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _PROGRESS_CHARS else text[: _PROGRESS_CHARS - 1] + "…"


def progress_lines(event: dict) -> list[str]:
    """What an 'assistant' event of the CLI's stream says, one short line per block."""
    if event.get("type") != "assistant":
        return []
    lines = []
    for block in (event.get("message") or {}).get("content") or []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            text = _clip(str(block.get("text") or ""))
            if text:
                lines.append(text)
        elif block.get("type") == "tool_use":
            name = str(block.get("name") or "tool")
            first = next((str(v) for v in (block.get("input") or {}).values() if isinstance(v, (str, int, float))), "")
            lines.append(_clip(f"{name}: {first}" if first else name))
    return lines


class AgentTaskNode(BaseNode):
    """Run an agent CLI on a working directory with a prompt."""

    @classmethod
    def describe(cls, properties=None):
        props = properties or {}
        env = [EnvDoc(name, "Passed to the agent CLI") for name in _names(props.get("pass_env", "ANTHROPIC_API_KEY"))]
        path_env = str(props.get("path_env", _PATH_ENV))
        if path_env:
            env.append(EnvDoc(
                path_env,
                "This machine's folders of programs for the agent: what a terminal's PATH holds ('echo $PATH'). The agent CLI "
                "and the commands it runs are looked up there first. Needed when the engine's PATH lacks them, as when an app started the engine",
            ))
        if props.get("working_directory_env"):
            env.append(EnvDoc(str(props["working_directory_env"]), "Folder the working directories are under (per machine)"))
        if props.get("mcp_config_env"):
            env.append(EnvDoc(str(props["mcp_config_env"]), "Path of the MCP configuration file given to the agent CLI (per machine)"))
        return NodeDoc(
            description=(
                "Runs an agent CLI (Claude Code: the 'claude' command the user installed) on a "
                "working directory with a prompt and outputs its result. One run at a time: a "
                "trigger while a run is in progress is refused. The CLI and the commands it runs are looked up "
                "in the folders of the environment value 'path_env' names, then on the engine's PATH. By default the agent reads files in "
                "the working directory and 'add_dirs' and changes nothing. The child process gets only the "
                "environment values named in 'pass_env'; its settings come from 'setting_sources' "
                "and 'settings', its MCP servers only from 'mcp_config_env'; with 'sandbox' on, its "
                "shell commands run in the CLI's sandbox (no network, writes only in the working "
                "directory) and a CLI that cannot sandbox refuses to start. Desktop only."
            ),
            category="AI",
            inputs={
                "prompt": "The task (the latest one is sent on 'trigger')",
                "session": "Session id to continue; empty = a new session",
                "trigger": "Any value: start a run now",
                "cancel": "Any value: stop the run in progress",
                "check": "Any value: say on 'status' whether the CLI is there, without a run",
            },
            outputs={
                "text": "The agent's result",
                "session": "Session id of the run (sent when the run starts)",
                "progress": "What the agent is doing, one short line at a time",
                "usage": "Cost, turns and duration of the run, as JSON",
                "busy": "True while a run is in progress",
                "error": "Why the last run gave no result",
                "status": "Answer to 'check' as JSON: {found, command (its file), version, error (why it is not found or does not answer)}",
            },
            env=tuple(env),
        )

    PROPERTIES = {
        "command": {
            "description": "The agent CLI to run: a name looked up on the PATH the agent gets, or a path",
            "data_type": "str",
            "default_value": "claude",
        },
        "path_env": {
            "description": "Name of the environment value holding this machine's folders of programs (a terminal's PATH); they go in front of the PATH the agent gets. Empty = only the engine's PATH",
            "data_type": "str",
            "default_value": _PATH_ENV,
        },
        "working_directory_env": {
            "description": "Name of the environment value holding the folder working directories are under; empty = 'working_directory' is absolute",
            "data_type": "str",
            "default_value": "",
        },
        "working_directory": {
            "description": "Working directory: a path under the folder of 'working_directory_env', an absolute path, or '${data}/…' (under the graph's data folder)",
            "data_type": "str",
            "default_value": "",
        },
        "create_working_directory": {
            "description": "Create the working directory when it does not exist",
            "data_type": "bool",
            "default_value": False,
        },
        "add_dirs": {
            "description": "More directories the agent may use (comma-separated; like 'working_directory'); one that does not exist is left out. A name with '*' stands for every directory that matches (e.g. '${data}/../../proj_*.vng/data/notes')",
            "data_type": "str",
            "default_value": "",
        },
        "tools": {
            "description": "Built-in tools the agent has: a comma-separated list, 'default' (all) or 'none'",
            "data_type": "str",
            "default_value": "Read,Grep,Glob",
        },
        "allowed_tools": {
            "description": "Tools that run without asking (permission rules, comma-separated); what would ask is refused. Reading needs no rule inside the working directory and 'add_dirs'; a bare 'Read' allows reading every file the user can read",
            "data_type": "str",
            "default_value": "",
        },
        "permission_mode": {"description": "The CLI's permission mode", "data_type": "str", "default_value": "default"},
        "system": {"description": "Instruction appended to the agent's system prompt", "data_type": "str", "default_value": ""},
        "model": {"description": "Model; empty = the CLI's default", "data_type": "str", "default_value": ""},
        "max_budget_usd": {"description": "Cost limit of one run in USD; 0 = none", "data_type": "f64", "default_value": 0.0},
        "timeout_s": {"description": "Seconds before a run is stopped", "data_type": "f64", "default_value": 1800.0},
        "stop_grace_s": {
            "description": "Seconds a stopped run gets to finish its turn before it is ended",
            "data_type": "f64",
            "default_value": 15.0,
        },
        "pass_env": {
            "description": "Names of the environment values the agent CLI gets (comma-separated); nothing else of the engine's environment is passed",
            "data_type": "str",
            "default_value": "ANTHROPIC_API_KEY",
        },
        "mcp_config_env": {
            "description": "Name of the environment value holding the path of an MCP configuration file; empty = no MCP servers",
            "data_type": "str",
            "default_value": "",
        },
        "setting_sources": {
            "description": "Where the CLI reads settings from: user, project, local (comma-separated) or 'none'. Leave 'project' and 'local' out when the working directory is written by agents; with 'user', the user's own permission rules and hooks apply to the run",
            "data_type": "str",
            "default_value": "user",
        },
        "sandbox": {
            "description": "Run the agent's shell commands in the CLI's sandbox (macOS, Linux, WSL2); a CLI that cannot sandbox does not start",
            "data_type": "bool",
            "default_value": True,
        },
        "settings": {
            "description": "Settings for the run as JSON, laid over the sandbox defaults ('${cwd}' = the working directory, '${data}' = the graph's data folder)",
            "data_type": "str",
            "default_value": "",
        },
    }

    def __init__(self, name: str):
        super().__init__(name, "AgentTask")
        _in(self, "prompt", STR, self._on_prompt)
        _in(self, "session", STR, self._on_session)
        _in(self, "trigger", ANY, self._on_trigger)
        _in(self, "cancel", ANY, self._on_cancel)
        _in(self, "check", ANY, self._on_check)
        self._outs = {name: _out(self, name, STR) for name in ("text", "session", "progress", "usage", "error", "status")}
        self._outs["busy"] = _out(self, "busy", BOOL)
        self._prompt = ""
        self._session = ""
        self._loop: asyncio.AbstractEventLoop | None = None
        self._run: AgentProcess | None = None
        self._run_session = ""
        self._result: dict | None = None
        self._reason = ""  # why the run was stopped (timeout, cancel)
        self._secrets: list[str] = []
        self._pid_recorded = False
        self._timer: asyncio.TimerHandle | None = None

    # -- lifecycle -------------------------------------------------------------

    def activate(self):
        self._loop = asyncio.get_running_loop()
        self._end_leftover()

    def finalize(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._run is not None:
            self._run.stop(silent=True)  # returns at once; the child gets its grace period
            self._run = None
        self._loop = None

    # -- inputs ----------------------------------------------------------------

    def _on_prompt(self, values: list[PortValue]):
        self._prompt = str(values[0][-1])

    def _on_session(self, values: list[PortValue]):
        self._session = str(values[0][-1])

    def _on_cancel(self, values: list[PortValue]):
        if self._run is not None:
            self._reason = "cancelled"
            self._run.stop()

    def _on_check(self, values: list[PortValue]):
        """Whether the CLI is there for a run, as a run would find it; no run is started."""
        loop = self._loop
        if loop is None:
            return
        env, _ = self._child_env()
        try:
            command = self._command(env.get("PATH", ""))
        except ValueError as e:
            # Inside the check's dispatch: its originator commits this
            self._outs["status"].dispatch(_text(json.dumps({"found": False, "error": str(e)})))
            return

        def ask():
            version, error = cli_version(command, env)
            try:
                loop.call_soon_threadsafe(self._on_version, {"found": True, "command": command, "version": version, **({"error": error} if error else {})})
            except RuntimeError:  # the loop is closed: the engine is going down
                pass

        threading.Thread(target=ask, name="agent-check", daemon=True).start()

    def _on_version(self, status: dict):
        if self._loop is None:  # finalized while the CLI answered
            return
        self._outs["status"].dispatch(_text(json.dumps(status)))
        self._flush()

    def _on_trigger(self, values: list[PortValue]):
        if self._loop is None:
            self._error("not running (node is not active)")
            return
        if self._run is not None:
            self._error("a run is in progress (cancel it first)")
            return
        if not self._prompt:
            self._error("no prompt received yet")
            return
        try:
            cwd_path = self._directory(str(self.properties["working_directory"]))
            if not cwd_path.is_dir():
                if not self.properties["create_working_directory"]:
                    raise ValueError(f"working directory does not exist: {cwd_path}")
                cwd_path.mkdir(parents=True, exist_ok=True)
            cwd = str(cwd_path)
            add_dirs = [str(d) for name in _names(self.properties["add_dirs"]) for d in self._directories(name) if d.is_dir()]
            env, secrets = self._child_env()
            command = self._command(env.get("PATH", ""))
            session, resumed = (self._session, True) if self._session else (str(uuid.uuid4()), False)
            argv = self._argv(command, cwd, add_dirs, session, resumed)
        except ValueError as e:
            self._error(str(e))
            return
        self._run_session, self._result, self._reason = session, None, ""
        self._secrets = secrets
        self._pid_recorded = False
        self._run = AgentProcess(
            argv, cwd, env, self._prompt, self._loop, self._on_line, self._on_exit,
            stop_grace=float(self.properties["stop_grace_s"]),
        )
        self._remember_child(None)
        self._timer = self._loop.call_later(float(self.properties["timeout_s"]), self._on_timeout)
        # Inside the trigger's dispatch: its originator commits these
        self._outs["session"].dispatch(_text(session))
        self._outs["busy"].dispatch([np.array([True])])
        self._run.start()

    # -- the child's command line and environment ---------------------------------

    def _data_dir(self) -> pathlib.Path | None:
        graph = self.parent_graph
        persist = graph.persist if graph is not None else None
        return persist.data_dir_path if persist is not None else None

    def _directory(self, path: str) -> pathlib.Path:
        """The directory a property names: '${data}/…', under the folder of working_directory_env, or absolute."""
        if path.startswith("${data}"):
            data = self._data_dir()
            if data is None:
                raise ValueError("'${data}' needs a graph with a data folder")
            return (data / path[len("${data}") :].lstrip("/")).resolve()
        root_env = str(self.properties["working_directory_env"])
        if root_env:
            root_value = environment.get(root_env)
            if not root_value:
                raise ValueError(f"{root_env} is not set (the folder working directories are under)")
            root = pathlib.Path(root_value).expanduser().resolve()
            target = (root / path).resolve()
            if target != root and root not in target.parents:
                raise ValueError(f"working directory {path!r} is outside the folder of {root_env}")
        else:
            target = pathlib.Path(path).expanduser()
            if not path or not target.is_absolute():
                raise ValueError("working_directory must be absolute when working_directory_env is empty")
            target = target.resolve()
        return target

    def _directories(self, path: str) -> list[pathlib.Path]:
        """The directories an 'add_dirs' entry names: one, or with '*' every one that matches (in order)."""
        parts = path.split("/")
        first = next((i for i, part in enumerate(parts) if "*" in part), None)
        if first is None:
            return [self._directory(path)]
        pattern = parts[first:]
        if ".." in pattern:
            raise ValueError(f"add_dirs: {path!r} goes up ('..') after a '*'")
        base = self._directory("/".join(parts[:first]))
        return sorted(match.resolve() for match in base.glob("/".join(pattern)))

    def _child_env(self) -> tuple[dict[str, str], list[str]]:
        """The environment the child gets, and the values in it that must not be shown."""
        env = {}
        for name in _BASE_ENV_WINDOWS if sys.platform == "win32" else _BASE_ENV:
            value = os.environ.get(name)
            if value is not None:
                env[name] = value
        # The engine's PATH is that of whatever started the engine: this machine's folders go first.
        # The engine's own Python environment is left out: a project's 'python' is not the engine's.
        name = str(self.properties["path_env"])
        folders = [os.path.expanduser(part) for part in (environment.get(name) or "").split(os.pathsep) if part] if name else []
        folders += [part for part in env.pop("PATH", "").split(os.pathsep) if part and os.path.realpath(part) != _ENGINE_SCRIPTS]
        if folders:
            env["PATH"] = os.pathsep.join(folders)
        secrets = []
        for name in _names(self.properties["pass_env"]):
            value = environment.get(name)
            if value:
                env[name] = value
                secrets.append(value)
        return env, secrets

    def _command(self, search_path: str) -> str:
        """The CLI's file: 'command' looked up on the PATH the child gets.

        Resolved here and not by the OS when the child starts: Windows would
        search the engine's PATH, not the child's. A CLI that is not there is
        refused before a run starts, with what to set.
        """
        command = str(self.properties["command"])
        found = shutil.which(command, path=search_path)
        if found is None:
            name = str(self.properties["path_env"])
            if not name:
                what = "name an environment value for this machine's folders of programs in 'path_env'"
            elif environment.get(name):
                what = f"add its folder to the environment value {name}"
            else:
                what = f"set the environment value {name} to the PATH of a terminal on this machine"
            raise ValueError(f"the agent CLI {command!r} was not found on the PATH the agent gets: {what}")
        return found

    def _argv(self, command: str, cwd: str, add_dirs: list[str], session: str, resumed: bool) -> list[str]:
        p = self.properties
        argv = [command, "-p", "--output-format", "stream-json", "--verbose"]
        argv += ["--resume", session] if resumed else ["--session-id", session]
        argv += ["--permission-mode", str(p["permission_mode"])]
        tools = str(p["tools"]).strip()
        if tools != "default":
            argv += ["--tools", "" if tools == "none" else tools]
        if str(p["allowed_tools"]).strip():
            argv += ["--allowedTools", str(p["allowed_tools"]).strip()]
        if p["system"]:
            argv += ["--append-system-prompt", str(p["system"])]
        if p["model"]:
            argv += ["--model", str(p["model"])]
        if float(p["max_budget_usd"]) > 0:
            argv += ["--max-budget-usd", f"{float(p['max_budget_usd']):g}"]
        sources = _names(p["setting_sources"])
        if sources:
            argv += ["--setting-sources", "" if sources == ["none"] else ",".join(sources)]
        settings = _parse_settings(p["settings"])
        if p["sandbox"]:
            settings = _merged(_SANDBOX_SETTINGS, settings)
        if settings:
            data = self._data_dir()
            places = {"${cwd}": cwd, "${data}": str(data.resolve()) if data is not None else ""}
            argv += ["--settings", json.dumps(_filled(settings, places), ensure_ascii=False)]
        # Only the MCP servers named here, whatever the user's or the directory's files say
        argv.append("--strict-mcp-config")
        mcp_env = str(p["mcp_config_env"])
        if mcp_env:
            mcp_path = environment.get(mcp_env)
            if not mcp_path:
                raise ValueError(f"{mcp_env} is not set (the MCP configuration file)")
            argv += ["--mcp-config", mcp_path]
        for directory in add_dirs:
            argv += ["--add-dir", directory]
        return argv

    # -- the child's output (on the event loop; the node commits) ---------------------

    def _on_line(self, line: str):
        try:
            event = json.loads(line)
        except ValueError:
            return
        if not isinstance(event, dict):
            return
        if event.get("type") == "result":
            self._result = event
            return
        if not self._pid_recorded and self._run is not None and self._run.pid is not None:
            self._pid_recorded = True
            self._remember_child(self._run.pid)
        lines = progress_lines(event)
        if lines:
            for text in lines:
                self._outs["progress"].dispatch(_text(self._masked(text)))
            self._flush()

    def _on_exit(self, code: int | None, stderr: str, stopped: bool):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._run = None
        self._forget_child()
        result = self._result
        if result is not None:
            usage = {
                "session": result.get("session_id") or self._run_session,
                "cost_usd": result.get("total_cost_usd"),
                "turns": result.get("num_turns"),
                "duration_ms": result.get("duration_ms"),
            }
            self._outs["usage"].dispatch(_text(json.dumps(usage)))
        if result is not None and not result.get("is_error") and not self._reason:
            self._outs["text"].dispatch(_text(str(result.get("result") or "")))
        else:
            self._error(self._failure(code, stderr, stopped, result))
        self._outs["busy"].dispatch([np.array([False])])
        self._flush()

    def _failure(self, code: int | None, stderr: str, stopped: bool, result: dict | None) -> str:
        if self._reason:
            return self._reason
        if stopped:
            return "stopped"
        if result is not None:
            return str(result.get("result") or result.get("subtype") or "the agent reported an error")
        if code is None:
            return stderr or "the agent CLI did not start"
        tail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
        return f"the agent CLI ended with code {code}" + (f": {tail}" if tail else "")

    def _on_timeout(self):
        self._timer = None
        if self._run is not None:
            self._reason = f"timed out after {float(self.properties['timeout_s']):.0f} s"
            self._run.stop()

    def _masked(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def _error(self, message: str):
        message = self._masked(message)
        logger.warning("%s: %s", self.name, message)
        self._outs["error"].dispatch(_text(message))

    def _flush(self):
        if self.parent_graph is not None:
            self.parent_graph.flush_outputs()

    # -- a child left by an engine that was killed ----------------------------------

    def _leftover_path(self) -> pathlib.Path | None:
        data = self._data_dir()
        return data / _LEFTOVER_FILE if data is not None else None

    def _write_leftovers(self, change):
        path = self._leftover_path()
        if path is None:
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            change(data)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        except (ValueError, OSError):
            logger.warning("genai-nodes: cannot write %s", path)

    def _remember_child(self, pid: int | None):
        started = self._run.started if self._run is not None and pid is not None else ""
        self._write_leftovers(lambda data: data.__setitem__(self.name, {"pid": pid, "started": started}))

    def _forget_child(self):
        self._write_leftovers(lambda data: data.pop(self.name, None))

    def _end_leftover(self):
        path = self._leftover_path()
        if path is None or not path.exists():
            return
        try:
            entry = json.loads(path.read_text(encoding="utf-8")).get(self.name)
        except (ValueError, OSError):
            return
        if not entry:
            return
        pid = entry.get("pid")
        if isinstance(pid, int) and end_leftover(pid, str(entry.get("started") or "")):
            logger.warning("%s: ended the agent process an earlier run left behind (pid %s)", self.name, pid)
        self._forget_child()

    # -- properties -------------------------------------------------------------

    def set_properties(self, properties: dict[str, PropertyDataType]):
        for key, desc in self.PROPERTIES.items():
            if key not in properties:
                continue
            kind = type(desc["default_value"])
            value = kind(properties[key])
            if key == "settings":
                _parse_settings(value)  # refuses what the CLI would not read
            if key in ("timeout_s", "stop_grace_s", "max_budget_usd") and value < 0:
                raise ValueError(f"{key} must not be negative")
            self.properties[key] = value
        if self.parent_graph is not None:
            self.parent_graph.notify_node_updated(self)
