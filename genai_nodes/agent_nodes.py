"""AgentTask: run an agent CLI (Claude Code) on a working directory.

The node starts the CLI the user installed, as it is, and keeps it inside
what the node's properties allow: the child gets only the environment values
named in ``pass_env``, its settings come from the sources named in
``setting_sources`` (never from the working directory unless asked), only the
MCP servers of ``mcp_config_env`` are connected, and its shell commands run in
the CLI's sandbox unless ``sandbox`` is turned off.

The user's own MCP servers (those of the account the CLI is signed in to; with
the setting source ``user`` also those of the user's configuration) are a fact
of the user, not of the graph: the graph names an environment value
(``user_mcp_tools_env``), and the user lists there which tools of those
servers the agent may use. Without the value those servers are not connected.

With ``ask`` on, a call that needs permission is not refused: it is sent on
the 'ask' output, and the answer that comes back on 'answer' decides it
(the CLI's permission prompts, through a small MCP server of this plugin).

Where programs are on this machine is not in the graph: the environment value
that ``path_env`` names holds the folders, and they go in front of the PATH
the child gets. The CLI and the commands it runs are looked up there. An
engine that an app started has the PATH of the desktop, not the one of a
terminal, so without the value neither the CLI nor the user's tools are found.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import logging
import os
import pathlib
import re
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

from . import asking
from .agent_process import AgentProcess, cli_mcp_servers, cli_version, end_leftover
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
_MCP_RULE = "mcp__"
# The permission modes in which a tool outside the allow rules never runs unasked
_ASKING_MODES = ("default", "acceptEdits", "dontAsk", "plan")
# What the CLI's 'init' event says of a server whose tools the run will not have
_UNUSABLE = ("failed", "needs-auth", "disabled")
_NOT_IN_A_TOOL_NAME = re.compile(r"[^A-Za-z0-9_-]")
_STDIO_IDLE_MS = 1_800_000  # the CLI's default idle limit for a call to a local MCP server
# Tools that run commands: asking for them is refused when the commands are not in the sandbox
_COMMAND_TOOLS = ("Bash", "PowerShell")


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


def _runs_commands(tools: str) -> bool:
    """Whether a run with the 'tools' property has a tool that runs commands."""
    tools = tools.strip()
    return tools == "default" or any(name in _names(tools) for name in _COMMAND_TOOLS)


def _rule_path(folder: pathlib.Path) -> str:
    """An absolute folder as a permission rule names it: '//' and the POSIX form, a Windows
    drive as its lower-case letter ('C:\\x' is '//c/x'; the CLI's permission rules)."""
    drive = folder.drive
    if drive:
        return f"//{drive.rstrip(':').lower()}{folder.as_posix()[len(drive):]}"
    return f"/{folder.as_posix()}"


def _filled(value, places: dict[str, str]):
    """Every string of a settings value with its placeholders (``${cwd}``, ``${data}``, ``${graphs}``) replaced."""
    if isinstance(value, str):
        for name, path in places.items():
            value = value.replace(name, path)
        return value
    if isinstance(value, list):
        return [_filled(item, places) for item in value]
    if isinstance(value, dict):
        return {key: _filled(item, places) for key, item in value.items()}
    return value


def _filled_settings(settings: dict, places: dict[str, pathlib.PurePath | None]) -> dict:
    """The settings with their placeholders replaced. In a permission rule a path takes the CLI's
    rule form, so '/${data}/x' is '//c/…/x' on Windows (as _rule_path); elsewhere the path as it is."""
    native = {name: str(path) if path is not None else "" for name, path in places.items()}
    rule = {name: _rule_path(path)[1:] if path is not None else "" for name, path in places.items()}
    filled = _filled({key: value for key, value in settings.items() if key != "permissions"}, native)
    permissions = settings.get("permissions")
    if isinstance(permissions, dict):
        filled["permissions"] = {key: _filled(value, rule if key in ("allow", "deny", "ask") else native) for key, value in permissions.items()}
    elif "permissions" in settings:
        filled["permissions"] = permissions
    return filled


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


def unusable_servers(event: dict, rules: list[str]) -> list[str]:
    """Of the MCP servers the allow rules name, those the CLI's 'init' event reports as not usable: 'name (why)'.

    A rule is 'mcp__<server>__<tool>' or 'mcp__<server>'; the CLI writes a server's name into
    tool names with every other character than letters, digits, '-' and '_' replaced by '_'.
    """
    states = {
        _NOT_IN_A_TOOL_NAME.sub("_", str(server.get("name") or "")): (str(server.get("name") or ""), str(server.get("status") or ""))
        for server in event.get("mcp_servers") or [] if isinstance(server, dict)
    }
    out = []
    for key in dict.fromkeys(rule[len(_MCP_RULE):].split("__")[0] for rule in rules):
        name, status = states.get(key, (key, "not there"))
        if status in _UNUSABLE or key not in states:
            out.append(f"{name} ({status})")
    return out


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
            env.append(EnvDoc(str(props["mcp_config_env"]), "MCP servers of this machine given to the agent CLI (e.g. a browser): the path of a configuration file or the JSON itself (not set = none)"))
        if props.get("user_mcp_tools_env"):
            env.append(EnvDoc(
                str(props["user_mcp_tools_env"]),
                "The tools of your own MCP servers (the connectors of the account the agent CLI is signed in to) the agent may use: "
                "permission rules, comma-separated, each starting with 'mcp__' "
                "(e.g. 'mcp__claude_ai_Slack__slack_read_channel'). Not set = those servers are not connected",
            ))
        return NodeDoc(
            description=(
                "Runs an agent CLI (Claude Code: the 'claude' command the user installed) on a "
                "working directory with a prompt and outputs its result. One run at a time: a "
                "trigger while a run is in progress is refused. The CLI and the commands it runs are looked up "
                "in the folders of the environment value 'path_env' names, then on the engine's PATH. By default the agent reads files in "
                "the working directory and 'add_dirs' and changes nothing. The child process gets only the "
                "environment values named in 'pass_env'; its settings come from 'setting_sources' "
                "and 'settings', its MCP servers only from 'mcp_config_env' and, of the user's own, the tools the "
                "environment value 'user_mcp_tools_env' names lists; with 'sandbox' on and a tool that runs commands, its "
                "shell commands run in the CLI's sandbox (no network, writes only in the working "
                "directory) and a CLI that cannot sandbox refuses to start. A working directory or an added "
                "directory that holds the graph's data folder is refused. Desktop only."
            ),
            category="AI",
            inputs={
                "prompt": "The task (the latest one is sent on 'trigger')",
                "session": "Session id to continue; empty = a new session (a session is continued in the directory it was started in)",
                "directory": "Directory of the next run, a path under 'working_directory'; empty = 'working_directory' itself",
                "trigger": "Any value: start a run now",
                "cancel": "Any value: stop the run in progress",
                "check": "Any value: say on 'status' whether the CLI is there, without a run",
                "answer": "With 'ask': the answer to a question of 'ask', as JSON {id, allow, message?}; answers to other ids are left alone",
            },
            outputs={
                "text": "The agent's result",
                "session": "Session id of the run (sent when the run starts)",
                "progress": "What the agent is doing, one short line at a time",
                "usage": "Cost, turns and duration of the run, as JSON",
                "busy": "True while a run is in progress",
                "error": "Why the last run gave no result",
                "ask": (
                    "With 'ask': a tool call of the run that needs permission, as JSON {id, state: 'open', tool, input, session, "
                    "node}; the run waits for 'answer'. {id, state: 'closed', why} when no answer is needed any more"
                ),
                "status": (
                    "Answer to 'check' as JSON: {found, command (its file), version, error (why it is not found or does not answer)}; "
"with 'user_mcp_tools_env', also user_mcp_tools (the rules a run would allow) or user_mcp_tools_error, and a second "
                    "answer with servers: [{name, state}] (the user's MCP servers as the CLI lists them; state in the CLI's words, "
                    "lower case: 'connected', 'needs authentication', …) or servers_error"
                ),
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
            "description": "Name of the environment value holding this machine's MCP configuration (servers such as a browser): the path of a file, or the JSON itself ({\"mcpServers\": …}); empty, or the value not set = none",
            "data_type": "str",
            "default_value": "",
        },
        "user_mcp_tools_env": {
            "description": (
                "Name of the environment value listing the tools of the user's own MCP servers this agent may use (permission rules, "
                "each starting with 'mcp__'). The user's servers are those of the account the CLI is signed in to and, with the setting "
                "source 'user', those of the user's own configuration. With a value, they are connected, the listed tools run without asking, every other tool of them is "
                "refused (asked about, with 'ask'), and with a list in 'tools' the CLI's ToolSearch is added so that their definitions load on demand. Empty "
                "or not set = they are not connected. Refused with the setting source 'project' (the working directory's .mcp.json "
                "would be started) and with a permission mode that runs tools unasked"
            ),
            "data_type": "str",
            "default_value": "",
        },
        "ask": {
            "description": (
                "Ask on 'ask' about every call that needs permission (instead of refusing it), and decide it by 'answer'. "
                "A tool of an MCP server the agent has not been given (not in 'user_mcp_tools_env', not in the file of "
                "'mcp_config_env') is refused without asking"
            ),
            "data_type": "bool",
            "default_value": False,
        },
        "ask_timeout_s": {
            "description": "Seconds a question waits for 'answer' before the call is refused; less than 'timeout_s'",
            "data_type": "f64",
            "default_value": 300.0,
        },
        "ask_tools": {
            "description": (
                "With 'ask': the tools that may be asked about (names or patterns with *, comma-separated). Every other call "
                "that needs permission is refused by the node, whatever answers 'ask' would say: a built-in tool outside the "
                "agent's places, a command's network request"
            ),
            "data_type": "str",
            "default_value": "mcp__*",
        },
        "setting_sources": {
            "description": "Where the CLI reads settings from: user, project, local (comma-separated) or 'none'. Leave 'project' and 'local' out when the working directory is written by agents; with 'user', the user's own permission rules and hooks apply to the run",
            "data_type": "str",
            "default_value": "user",
        },
        "sandbox": {
            "description": "Run the agent's shell commands in the CLI's sandbox (macOS, Linux, WSL2); a CLI that cannot sandbox does not start. Only for runs with a tool that runs commands",
            "data_type": "bool",
            "default_value": True,
        },
        "settings": {
            "description": (
                "Settings for the run as JSON, laid over the sandbox defaults ('${cwd}' = the working directory, '${data}' = the graph's "
                "data folder, '${graphs}' = the folder of the flow's graphs). In permission rules write '/${data}/…': the path takes the "
                "CLI's rule form ('//c/…' on Windows)"
            ),
            "data_type": "str",
            "default_value": "",
        },
    }

    def __init__(self, name: str):
        super().__init__(name, "AgentTask")
        _in(self, "prompt", STR, self._on_prompt)
        _in(self, "session", STR, self._on_session)
        _in(self, "directory", STR, self._on_directory)
        _in(self, "trigger", ANY, self._on_trigger)
        _in(self, "cancel", ANY, self._on_cancel)
        _in(self, "check", ANY, self._on_check)
        _in(self, "answer", STR, self._on_answer)
        self._outs = {name: _out(self, name, STR) for name in ("text", "session", "progress", "usage", "error", "status", "ask")}
        self._outs["busy"] = _out(self, "busy", BOOL)
        self._prompt = ""
        self._session = ""
        self._under = ""  # the 'directory' input: where under the working directory the next run is
        self._loop: asyncio.AbstractEventLoop | None = None
        self._run: AgentProcess | None = None
        self._run_session = ""
        self._result: dict | None = None
        self._reason = ""  # why the run was stopped (timeout, cancel)
        self._secrets: list[str] = []
        self._user_rules: list[str] = []  # the run's allow rules for the user's MCP servers
        self._pid_recorded = False
        self._timer: asyncio.TimerHandle | None = None
        self._asking: asking.AskChannel | None = None
        self._ask_servers: tuple[str, ...] = ()  # the MCP servers this run's agent was given
        self._run_servers: tuple[str, ...] = ()  # the MCP servers the run's CLI reported, as in tool names

    # -- lifecycle -------------------------------------------------------------

    def activate(self):
        self._loop = asyncio.get_running_loop()
        self._end_leftover()

    def finalize(self):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._asking is not None:
            self._asking.close(tell=False)
            self._asking = None
        if self._run is not None:
            self._run.stop(silent=True)  # returns at once; the child gets its grace period
            self._run = None
        self._loop = None

    # -- inputs ----------------------------------------------------------------

    def _on_prompt(self, values: list[PortValue]):
        self._prompt = str(values[0][-1])

    def _on_session(self, values: list[PortValue]):
        self._session = str(values[0][-1])

    def _on_directory(self, values: list[PortValue]):
        self._under = str(values[0][-1])

    def _on_cancel(self, values: list[PortValue]):
        if self._run is not None:
            self._reason = "cancelled"
            self._run.stop()

    def _on_check(self, values: list[PortValue]):
        """Whether the CLI is there for a run, as a run would find it; no run is started.

        A node that names the user's MCP tools also says which of them a run would allow, and
        answers once more with the user's servers: the CLI takes seconds to list them.
        """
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

        lists_servers = bool(self.properties["user_mcp_tools_env"])
        tools = {}
        if lists_servers:
            try:
                tools = {"user_mcp_tools": self._user_mcp_rules()}
            except ValueError as e:
                tools = {"user_mcp_tools_error": str(e)}

        def tell(status: dict):
            try:
                loop.call_soon_threadsafe(self._on_version, status)
            except RuntimeError:  # the loop is closed: the engine is going down
                pass

        def ask():
            version, error = cli_version(command, env)
            status = {"found": True, "command": command, "version": version, **({"error": error} if error else {}), **tools}
            tell(status)
            if lists_servers and not error:
                servers, why = cli_mcp_servers(command, env)
                tell({**status, **({"servers_error": why} if why else {"servers": servers})})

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
            cwd_path = self._run_directory()
            self._require_apart_from_data(cwd_path, "the working directory")
            if not cwd_path.is_dir():
                if not self.properties["create_working_directory"]:
                    raise ValueError(f"working directory does not exist: {cwd_path}")
                cwd_path.mkdir(parents=True, exist_ok=True)
            cwd = str(cwd_path)
            add_dirs = [str(d) for name in _names(self.properties["add_dirs"]) for d in self._directories(name) if d.is_dir()]
            for directory in add_dirs:
                self._require_apart_from_data(pathlib.Path(directory), "the added directory")
            user_rules = self._user_mcp_rules()
            env, secrets = self._child_env(user_servers=bool(user_rules))
            command = self._command(env.get("PATH", ""))
            session, resumed = (self._session, True) if self._session else (str(uuid.uuid4()), False)
            machine_mcp = self._machine_mcp_config()
            argv = self._argv(command, cwd, add_dirs, session, resumed, user_rules, machine_mcp)
            if self.properties["ask"]:
                self._require_asking_is_sound()
                self._ask_servers = self._given_servers(user_rules, machine_mcp)
                self._run_servers = ()
                self._asking = asking.AskChannel(
                    self._loop, float(self.properties["ask_timeout_s"]), self._on_ask_open, self._on_ask_closed, self._decide_now,
                )
                argv += ["--mcp-config", self._asking.start(), "--permission-prompt-tool", asking.TOOL, "--disallowedTools", asking.TOOL]
                waits_ms = int((float(self.properties["ask_timeout_s"]) + 60) * 1000)
                if waits_ms > _STDIO_IDLE_MS:
                    # The CLI gives up on a local server that says nothing for 30 minutes: a question may wait longer
                    env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] = str(waits_ms)
        except (ValueError, OSError) as e:
            if self._asking is not None:
                self._asking.close(tell=False)
                self._asking = None
            self._error(str(e))
            return
        self._run_session, self._result, self._reason = session, None, ""
        self._secrets = secrets
        self._user_rules = user_rules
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
        tools_env = str(self.properties["user_mcp_tools_env"])
        if tools_env and not user_rules:
            # Said where the run is watched: the agent itself cannot see why it has no such tools
            self._outs["progress"].dispatch(_text(f"No tools of the user's MCP servers in this run: the environment value {tools_env} is not set"))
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

    def _run_directory(self) -> pathlib.Path:
        """The run's working directory: 'working_directory', or the directory under it the 'directory' input names."""
        base = self._directory(str(self.properties["working_directory"]))
        if not self._under:
            return base
        target = (base / self._under).resolve()
        if target != base and base not in target.parents:
            raise ValueError(f"directory {self._under!r} is outside the working directory")
        return target

    def _require_apart_from_data(self, directory: pathlib.Path, what: str):
        """Refuse a directory that is the graph's data folder or holds it.

        The agent may write where it works (and, with edit tools, in the added
        directories): there it could change the graph's data. A directory inside
        the data folder (a folder of its own) is fine.
        """
        data = self._data_dir()
        if data is None:
            return
        data = data.resolve()
        if directory == data or directory in data.parents:
            raise ValueError(f"{what} {directory} holds this graph's data folder: choose a folder that does not contain {data}")

    def _user_mcp_rules(self) -> list[str]:
        """The allow rules for the user's own MCP servers: what the environment value 'user_mcp_tools_env' names lists.

        None = those servers stay unconnected. With rules, nothing else of the user's servers may
        run unasked, and a confined run (in the sandbox, or without a command tool) starts no server
        its working directory names: what would undo that is refused. A run that runs commands
        outside the sandbox runs that directory's code anyway: for it the project's servers are
        what the CLI's own approval of them says, as in a terminal.
        """
        name = str(self.properties["user_mcp_tools_env"])
        rules = _names(environment.get(name) or "") if name else []
        if not rules:
            return []
        for rule in rules:
            if not rule.startswith(_MCP_RULE) or len(rule) == len(_MCP_RULE):
                raise ValueError(f"{name}: {rule!r} is not a tool of an MCP server (a rule there starts with 'mcp__')")
        mode = str(self.properties["permission_mode"])
        if mode not in _ASKING_MODES:
            raise ValueError(f"{name} lists the tools that may run: permission_mode {mode!r} would run others of the user's MCP servers unasked")
        confined = bool(self.properties["sandbox"]) or not _runs_commands(str(self.properties["tools"]))
        if confined and "project" in _names(self.properties["setting_sources"]):
            raise ValueError(
                f"{name} cannot be used with the setting source 'project' in a confined run: the working directory's .mcp.json would be started"
            )
        return rules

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

    def _child_env(self, user_servers: bool = False) -> tuple[dict[str, str], list[str]]:
        """The environment the child gets, and the values in it that must not be shown."""
        env = {}
        if user_servers:
            # The CLI fetches the account's servers while it starts and does not wait for them by itself:
            # the first request then leaves without their tools (seen with 2.1.330). This makes it wait.
            env["MCP_CONNECTION_NONBLOCKING"] = "0"
        for name in _BASE_ENV_WINDOWS if sys.platform == "win32" else _BASE_ENV:
            value = os.environ.get(name)
            if value is not None:
                env[name] = value
        # The engine's PATH is that of whatever started the engine: this machine's folders go first.
        # The engine's own Python environment is left out: a project's 'python' is not the engine's.
        # Only absolute folders: a relative one is looked up from the working directory, where the
        # agent writes, so a program it put there would run as 'git' or 'npm'
        name = str(self.properties["path_env"])
        given = [os.path.expanduser(part) for part in (environment.get(name) or "").split(os.pathsep) if part] if name else []
        relative = [part for part in given if not os.path.isabs(part)]
        if relative:
            logger.warning("%s: relative folders in %s are left out of the agent's PATH: %s", self.name, name, ", ".join(relative))
        folders = [part for part in given if os.path.isabs(part)]
        folders += [
            part for part in env.pop("PATH", "").split(os.pathsep)
            if part and os.path.isabs(part) and os.path.realpath(part) != _ENGINE_SCRIPTS
        ]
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

    def _machine_mcp_config(self) -> str:
        """The MCP configuration 'mcp_config_env' names: the path of a file or the JSON itself (both are
        what the CLI takes); "" when none is named or set on this machine."""
        name = str(self.properties["mcp_config_env"])
        return (environment.get(name) or "").strip() if name else ""

    def _argv(
        self, command: str, cwd: str, add_dirs: list[str], session: str, resumed: bool, user_rules: list[str], machine_mcp: str,
    ) -> list[str]:
        p = self.properties
        argv = [command, "-p", "--output-format", "stream-json", "--verbose"]
        argv += ["--resume", session] if resumed else ["--session-id", session]
        argv += ["--permission-mode", str(p["permission_mode"])]
        tools = str(p["tools"]).strip()
        if tools != "default":
            names = [] if tools == "none" else _names(tools)
            if user_rules and "ToolSearch" not in names:
                # Without it the CLI puts every tool definition of every server into each request
                names.append("ToolSearch")
            argv += ["--tools", ",".join(names)]
        allowed = [rule for rule in (str(p["allowed_tools"]).strip(), ",".join(user_rules)) if rule]
        if allowed:
            argv += ["--allowedTools", ",".join(allowed)]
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
        if p["sandbox"] and _runs_commands(str(p["tools"])):
            # The sandbox confines commands only: a run without them needs none (and starts where
            # the CLI has no sandbox, e.g. Windows)
            settings = _merged(_SANDBOX_SETTINGS, settings)
        if settings:
            data = self._data_dir()
            # ${graphs}: the folder holding the flow's graphs (<flow>/graphs/<graph>.vng/data)
            places = {
                "${cwd}": pathlib.Path(cwd) if cwd else None,
                "${data}": data.resolve() if data is not None else None,
                "${graphs}": data.resolve().parent.parent if data is not None else None,
            }
            argv += ["--settings", json.dumps(_filled_settings(settings, places), ensure_ascii=False)]
        if not user_rules:
            # Only the MCP servers named here, whatever the user's or the directory's files say
            argv.append("--strict-mcp-config")
        if machine_mcp:
            argv += ["--mcp-config", machine_mcp]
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
        if self._asking is not None and event.get("type") == "system" and event.get("subtype") == "init":
            self._run_servers = tuple(
                _NOT_IN_A_TOOL_NAME.sub("_", str(server.get("name") or ""))
                for server in event.get("mcp_servers") or [] if isinstance(server, dict)
            )
        if self._user_rules and event.get("type") == "system" and event.get("subtype") == "init":
            unusable = unusable_servers(event, self._user_rules)
            if unusable:
                logger.warning("%s: MCP servers without tools in this run: %s", self.name, ", ".join(unusable))
                self._outs["progress"].dispatch(_text(_clip("MCP servers without tools in this run: " + ", ".join(unusable))))
                self._flush()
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
        if self._asking is not None:
            self._asking.close()
            self._asking = None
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

    # -- questions about tool calls (on the event loop) ---------------------------------

    def _require_asking_is_sound(self):
        """Refuse 'ask' where it cannot work. With commands outside the sandbox, the agent's commands
        can do whatever the user can (another run of the CLI included): asking then holds back the
        agent's own calls, not an agent turned against its owner."""
        p = self.properties
        if float(p["ask_timeout_s"]) >= float(p["timeout_s"]):
            raise ValueError("ask_timeout_s must be shorter than timeout_s: a question would outlive its run")
        if getattr(sys, "frozen", False):
            raise ValueError("'ask' needs a Python interpreter to run its server; this engine is a built app")

    def _given_servers(self, user_rules: list[str], machine_mcp: str) -> tuple[str, ...]:
        """The MCP servers the agent was given, as their names appear in tool names."""
        keys = {rule[len(_MCP_RULE):].split("__")[0] for rule in user_rules}
        if machine_mcp:
            try:
                text = machine_mcp if machine_mcp.startswith("{") else pathlib.Path(machine_mcp).read_text(encoding="utf-8")
                servers = json.loads(text).get("mcpServers") or {}
            except (OSError, ValueError, AttributeError):
                servers = {}
            keys |= {_NOT_IN_A_TOOL_NAME.sub("_", str(name)) for name in servers}
        return tuple(sorted(keys))

    def _decide_now(self, tool: str) -> tuple[bool, str] | None:
        """A question the node answers itself.

        Refused: a call outside 'ask_tools', and a tool of an MCP server the agent was not given.
        The server is the longest one of the run's servers whose name starts the tool's name (a
        server's name may hold '__').
        """
        if not any(fnmatch.fnmatchcase(tool, pattern) for pattern in _names(self.properties["ask_tools"])):
            return False, "This call is not one this agent may ask about: it is refused. Do not retry it."
        if tool.startswith(_MCP_RULE):
            known = set(self._ask_servers) | set(self._run_servers)
            owners = [key for key in known if tool.startswith(f"{_MCP_RULE}{key}__")]
            if not owners or max(owners, key=len) not in self._ask_servers:
                return False, "This tool's MCP server is not one this agent was given: the call is refused. Do not retry it."
        return None

    def _on_ask_open(self, ask_id: str, tool: str, call_input: dict):
        question = {"id": ask_id, "state": "open", "tool": tool, "input": call_input, "session": self._run_session, "node": self.name}
        self._outs["ask"].dispatch(_text(self._masked(json.dumps(question, ensure_ascii=False))))
        self._flush()  # a connection's callback: nobody else commits it

    def _on_ask_closed(self, ask_id: str, why: str):
        self._outs["ask"].dispatch(_text(json.dumps({"id": ask_id, "state": "closed", "why": why})))
        self._flush()

    def _on_answer(self, values: list[PortValue]):
        try:
            answer = json.loads(str(values[0][-1]))
        except ValueError:
            return
        if not isinstance(answer, dict) or self._asking is None:
            return
        self._asking.answer(str(answer.get("id") or ""), answer.get("allow") is True, str(answer.get("message") or ""))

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
            if key in ("timeout_s", "stop_grace_s", "max_budget_usd", "ask_timeout_s") and value < 0:
                raise ValueError(f"{key} must not be negative")
            self.properties[key] = value
        if self.parent_graph is not None:
            self.parent_graph.notify_node_updated(self)
