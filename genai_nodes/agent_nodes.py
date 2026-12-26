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
An agent with nothing of its own to run (``ask_any_server``) may be asked
about a tool of any server the CLI has: whoever answers decides each call.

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


from nonoha_core import environment
from nonoha_core.data_type import PropertyDataType
from nonoha_core.node import BaseNode, EnvDoc, NodeDoc
from nonoha_core.port import PortValue

from . import asking
from .agent_process import AgentProcess, cli_mcp_servers, cli_version, end_leftover
from .nodes import ANY, STR, _in, _out, _text

logger = logging.getLogger(__name__)

# What a program needs to run at all; everything else must be named in pass_env
_BASE_ENV = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ", "TERM")
_BASE_ENV_WINDOWS = (
    "PATH", "PATHEXT", "COMSPEC", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "USERPROFILE", "USERNAME",
    "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "TEMP", "TMP",
    # What tools find each other by (node-gyp finds Visual Studio, PowerShell its modules, the CLI Git Bash)
    "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "COMMONPROGRAMFILES(X86)", "COMMONPROGRAMW6432",
    "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PSMODULEPATH", "CLAUDE_CODE_GIT_BASH_PATH",
)
def which(command: str, search_path: str) -> str | None:
    """The program a name stands for on this PATH (absolute folders only), as shutil.which finds it, but never in the
    current directory: on Windows shutil.which looks there first, and the engine's is the workspace."""
    folders = os.pathsep.join(part for part in search_path.split(os.pathsep) if part and os.path.isabs(part))
    if os.path.dirname(command):
        return shutil.which(command)
    if sys.platform != "win32":
        return shutil.which(command, path=folders)
    extensions = [""] if os.path.splitext(command)[1] else [ext.lower() for ext in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";") if ext]
    for folder in folders.split(os.pathsep):
        for ext in extensions:
            candidate = os.path.join(folder, command + ext)
            if os.path.isfile(candidate):
                return candidate
    return None


_SANDBOX_SETTINGS = {"sandbox": {"enabled": True, "allowUnsandboxedCommands": False, "failIfUnavailable": True}}
_PATH_ENV = "AGENT_PATH"
_NAMED_ROOT = "${named}"  # in 'add_dirs': the folder of 'named_dirs_env'
# The folder of the engine's own virtual environment (None when it runs in none): on the engine's
# PATH when the engine was started through it, and never the agent's business
_ENGINE_SCRIPTS = os.path.realpath(sysconfig.get_path("scripts")) if sys.prefix != sys.base_prefix else None
_PROGRESS_CHARS = 300
# What this node itself says of a run on 'progress' (waiting for Chrome, MCP servers without tools) begins so: a page
# tells it from the agent's own words and operations (desk-nodes' JobStep: AGENT_NOTE)
NOTE = "(agent) "
_LEFTOVER_FILE = "genai-nodes-agents.json"
_MCP_RULE = "mcp__"
# The server --chrome connects, as its name appears in tool names
_CHROME_SERVER = "claude-in-chrome"
# The runs that drive the user's Chrome ('chrome'), in the order they started: the first runs, the others wait for the
# ones before them to end. One line for every graph of the engine (one process): the extension drives one browser, and
# two runs at once would act in each other's tabs
_CHROME_RUNS: list["AgentTaskNode"] = []
# The permission modes in which a tool outside the allow rules never runs unasked
_ASKING_MODES = ("default", "acceptEdits", "dontAsk", "plan")
# What the CLI's 'init' event says of a server whose tools the run will not have
_UNUSABLE = ("failed", "needs-auth", "disabled")
_NOT_IN_A_TOOL_NAME = re.compile(r"[^A-Za-z0-9_-]")
_STDIO_IDLE_MS = 1_800_000  # the CLI's default idle limit for a call to a local MCP server
# Tools that run commands: asking for them is refused when the commands are not in the sandbox
_COMMAND_TOOLS = ("Bash", "PowerShell")
_EFFORTS = ("low", "medium", "high", "xhigh", "max")  # what the CLI's --effort takes
_OPTION_KEYS = ("model", "effort", "max_budget_usd", "timeout_s", "fallback_model", "read_only", "temp_dir")
_TEMP_NAMES = ("TMPDIR", "TEMP", "TMP")  # where programs put their temporary files


def run_options(raw) -> dict:
    """A run's options as a dict of known keys with checked values; raises ValueError."""
    value = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw or {})
    if not isinstance(value, dict):
        raise ValueError("options must be a JSON object")
    unknown = sorted(set(value) - set(_OPTION_KEYS))
    if unknown:
        raise ValueError(f"options: unknown {unknown} (known: {list(_OPTION_KEYS)})")
    options = {}
    for key in ("model", "effort", "fallback_model"):
        if value.get(key):
            options[key] = str(value[key])
    if options.get("effort") and options["effort"] not in _EFFORTS:
        raise ValueError(f"options: effort {options['effort']!r} is not one of {list(_EFFORTS)}")
    for key in ("max_budget_usd", "timeout_s"):
        if key in value and value[key] is not None:
            number = float(value[key])
            if number < 0 or (key == "timeout_s" and number == 0):
                raise ValueError(f"options: {key} must be positive")
            options[key] = number
    if "read_only" in value:
        if not isinstance(value["read_only"], bool):
            raise ValueError("options: read_only is true or false")
        if value["read_only"]:
            # This run edits no file of its folders (a reply that only reads, beside a run that writes): their edits denied
            options["read_only"] = True
    if value.get("temp_dir"):
        # The run's own temporary folder (made when it starts; its driver removes it): what the run's programs leave
        # there goes with it, not into the machine's temporary folder
        if not isinstance(value["temp_dir"], str) or not os.path.isabs(value["temp_dir"]):
            raise ValueError("options: temp_dir is an absolute path")
        options["temp_dir"] = value["temp_dir"]
    return options


_RUN_KEYS = ("prompt", "session", "directory", "options", "dirs", "schema")
_SCHEMA_CHARS = 64_000  # the JSON Schema of a run's answer, at most (it goes on the command line)


def run_schema(raw) -> dict | None:
    """The JSON Schema a run's answer must follow (the CLI's --json-schema: it keeps the answer to the form and
    returns it as 'structured_output'), as a dict, or None; raises ValueError."""
    if raw in (None, "", {}):
        return None
    value = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(value, dict) or value.get("type") != "object":
        raise ValueError("schema must be a JSON Schema of an object (type: object)")
    if len(json.dumps(value, ensure_ascii=False)) > _SCHEMA_CHARS:
        raise ValueError(f"schema is longer than {_SCHEMA_CHARS} characters")
    return value


def run_request(raw) -> dict:
    """A run as 'run' asks for it: a text is its prompt; JSON (an object) is its whole request {prompt, session?,
    directory?, options?, dirs?, schema?}. Each value checked; raises ValueError."""
    text = str(raw or "")
    if text.lstrip().startswith("{"):
        try:
            value = json.loads(text)
        except ValueError as e:
            raise ValueError(f"run: not a JSON object ({e})") from None
        if not isinstance(value, dict):
            raise ValueError("run: not a JSON object")
        unknown = sorted(set(value) - set(_RUN_KEYS))
        if unknown:
            raise ValueError(f"run: unknown {unknown} (known: {list(_RUN_KEYS)})")
    else:
        value = {"prompt": text}
    prompt = str(value.get("prompt") or "")
    if not prompt.strip():
        raise ValueError("run: no prompt")
    dirs = value.get("dirs") or []
    if not isinstance(dirs, list) or not all(isinstance(path, str) and path for path in dirs):
        raise ValueError("run: dirs must be a list of paths")
    for path in dirs:
        parts = pathlib.PurePosixPath(path).parts
        if pathlib.PurePosixPath(path).is_absolute() or ".." in parts or not parts:
            raise ValueError(f"run: dirs: {path!r} is not a path inside the data folder")
    try:
        schema = run_schema(value.get("schema"))
    except ValueError as e:
        raise ValueError(f"run: {e}") from None
    return {"prompt": prompt, "session": str(value.get("session") or ""), "directory": str(value.get("directory") or ""),
            "options": run_options(value.get("options") or {}), "dirs": list(dirs), "schema": schema}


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


def _deny_only(settings: dict) -> bool:
    """Settings that only refuse (permission deny rules), and nothing else."""
    permissions = settings.get("permissions") if isinstance(settings.get("permissions"), dict) else {}
    return set(settings) <= {"permissions"} and set(permissions) <= {"deny"}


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


def _limits_said(event: dict) -> dict:
    """The account's usage limits an event of the CLI states: its 'rate_limit_event' (at the start of a run), or the
    error of a run the limit refused. {status, resets_at, type, windows: {name: {utilization, resets_at, status}}};
    {} when the event says nothing of them."""
    info = event.get("rate_limit_info") if event.get("type") == "rate_limit_event" else (event.get("apiErrorParams") or {}).get("rate_limit_info")
    if not isinstance(info, dict):
        return {}
    windows = {
        str(name): {"utilization": window.get("utilization"), "resets_at": window.get("resetsAt"), "status": window.get("status")}
        for name, window in (info.get("unifiedWindows") or {}).items() if isinstance(window, dict)
    }
    return {"status": info.get("status"), "resets_at": info.get("resetsAt"), "type": info.get("rateLimitType"), "windows": windows}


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
                "working directory with a prompt and outputs its result. One run is asked for with one value on 'run' (a prompt, or "
                "a run's whole request as JSON) and ends with one 'outcome'. One run at a time: a run asked for while one is in "
                "progress is refused, except while a cancelled run stops: then the run "
                "starts when that one has ended, and the cancelled one gives no outcome. The CLI and the commands it runs are looked up "
                "in the folders of the environment value 'path_env' names, then on the engine's PATH. By default the agent reads files in "
                "the working directory and 'add_dirs' and changes nothing. The child process gets only the "
                "environment values named in 'pass_env'; its settings come from 'setting_sources' "
                "and 'settings', its MCP servers only from 'mcp_config_env' and, of the user's own, the tools the "
                "environment value 'user_mcp_tools_env' names lists (with 'user_servers', all of the user's servers, "
                "their tools allowed by 'allowed_tools' or asked about; with 'ask_any_server', every tool of the user's "
                "servers, each call asked about; with 'chrome', Claude in Chrome); with 'sandbox' on and a tool that runs commands, its "
                "shell commands run in the CLI's sandbox (no network, writes only in the working "
                "directory) and a CLI that cannot sandbox refuses to start. A working directory or an added "
                "directory that holds the graph's data folder is refused. Desktop only."
            ),
            category="AI",
            inputs={
                "run": (
                    "Start a run now. A text is its prompt (a new session, the properties). JSON is the run's whole request: "
                    "{prompt, session? (to continue; a session is continued in the directory it was started in), directory? (a "
                    "path under 'working_directory'), options? ({model?, effort?, max_budget_usd?, timeout_s?, fallback_model?, read_only?, temp_dir? (an absolute "
                    "folder made for the run: its TMPDIR, TEMP and TMP, unless its commands are in the sandbox)} instead of the "
                    "properties), dirs? (folders the run may also use: paths inside the graph's data folder, e.g. "
                    "[\"inbox/job-1\"]; one that does not exist is left out), schema? (a JSON Schema of an object: the CLI keeps "
                    "the answer to that form, and the answer's text is that object as JSON)}. Nothing is kept from one run to the next"
                ),
                "named_dirs": (
                    "Folders the next runs may also use, as a JSON list of names under the folder of 'named_dirs_env' (e.g. "
                    "[\"other_project\"]); one that does not exist, or leads outside that folder, is left out; the latest value "
                    "holds ([] = none)"
                ),
                "cancel": "Any value: stop the run in progress (its outcome says 'cancelled', unless a run is asked for before it has ended) and a run asked for meanwhile",
                "check": "Any value: say on 'status' whether the CLI is there, without a run",
                "answer": "With 'ask': the answer to a question of 'ask', as JSON {id, allow, message?}; answers to other ids are left alone",
            },
            outputs={
                "text": "The agent's result (also in 'outcome')",
                "outcome": (
                    "How the run ended, one JSON a run: {session, text} or {session?, error}, with 'usage' when the CLI ran: its "
                    "cost, turns and duration, the model it ran ('model', and 'models' when it used more), the effort asked for, "
                    "the tools it called ('tools': {name: [calls, failures]}, and 'tool_error': what the last failed call said), "
                    "'stopped_by': 'budget' when it reached its cost limit, 'context_tokens' and 'context_max_tokens' (how large "
                    "the conversation's context was at the run's last request and at its largest; a helper agent's not counted), "
                    "'limits' (the account's usage limits as the CLI last said them: {status, resets_at, windows: "
                    "{five_hour|seven_day: {utilization, resets_at, status}}})"
                ),
                "session": "Session id of the run (sent when the run starts)",
                "progress": f"What the agent is doing, one short line at a time: its words, its operations ('<Tool>: <first value>'), and what this node says of the run, beginning '{NOTE}'",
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
            "description": "More directories the agent may use (comma-separated; like 'working_directory'); one that does not exist is left out. A name with '*' stands for every directory that matches (e.g. '${data}/../../proj_*.vng/data/notes'). '${named}/…' is under the folder of 'named_dirs_env' (e.g. '${named}/*': every folder there; none while that value is not set)",
            "data_type": "str",
            "default_value": "",
        },
        "read_only_dirs": {
            "description": (
                "Directories the agent may read but not edit (comma-separated; written as 'add_dirs'). Each is added, and the "
                "run's permissions deny edits in it ('Edit(<folder>/**)': a deny wins over any allow, and the CLI's Edit rules "
                "hold for Write too). One that is the working directory or an 'add_dirs' folder, or inside one, is left out (it "
                "is writable); one that holds a writable folder is refused. A command tool's commands are not bound by it"
            ),
            "data_type": "str",
            "default_value": "",
        },
        "named_dirs_env": {
            "description": "Name of the environment value holding the folder the 'named_dirs' input's names are under; empty = that input gives no folders",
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
        "effort": {"description": "Effort of the model (low, medium, high, xhigh, max); empty = the CLI's default", "data_type": "str", "default_value": ""},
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
        "user_servers": {
            "description": (
                "Connect the user's own MCP servers (the connectors of the account the CLI is signed in to and, with the "
                "setting source 'user', those of the user's own configuration), whichever they are: nothing to list. What "
                "'allowed_tools' names runs unasked; every other tool of them is asked about with 'ask' (each server the CLI "
                "connects counts as given) and refused without it. With a list in 'tools' the CLI's ToolSearch is added so "
                "that their definitions load on demand. Refused with the setting source 'project' in a confined run (the "
                "working directory's .mcp.json would be started) and with a permission mode that runs tools unasked"
            ),
            "data_type": "bool",
            "default_value": False,
        },
        "chrome": {
            "description": (
                "Turn on Claude in Chrome (the CLI's --chrome): the user's own Chrome through its extension, with the "
                "user's sign-ins. Its tools are 'mcp__claude-in-chrome__…': what 'allowed_tools' names runs unasked, "
                "the others are asked about with 'ask'. Such runs take turns across the engine's graphs: one waits for "
                "those before it to end (said on 'progress'), and its time ('timeout_s') runs from its start"
            ),
            "data_type": "bool",
            "default_value": False,
        },
        "user_mcp_tools_only": {
            "description": (
                "Of the rules the value of 'user_mcp_tools_env' lists, only these are used: full tool names "
                "('mcp__<server>__<tool>'), comma-separated. A rule of the value that is not one of them (another tool, a "
                "pattern with '*') is left out. With names here and none of them in the value, a run does not start (error). "
                "Empty = every rule of the value"
            ),
            "data_type": "str",
            "default_value": "",
        },
        "ask": {
            "description": (
                "Ask on 'ask' about every call that needs permission (instead of refusing it), and decide it by 'answer'. "
                "A tool of an MCP server the agent has not been given (not in 'user_mcp_tools_env', not in the file of "
                "'mcp_config_env') is refused without asking, unless 'ask_any_server'"
            ),
            "data_type": "bool",
            "default_value": False,
        },
        "ask_any_server": {
            "description": (
                "With 'ask': a tool of any MCP server the CLI has (the account's, and those of 'mcp_config_env') may be asked "
                "about, not only those of the servers the agent was given; the user's servers are connected and ToolSearch is "
                "added. For an agent whose every call is decided by whoever answers 'ask' (one exact call): it needs 'tools' "
                "none, no 'allowed_tools', no 'user_mcp_tools_env', 'setting_sources' none and a permission mode that asks, "
                "or a run does not start"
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
        _in(self, "run", STR, self._on_run)
        _in(self, "named_dirs", STR, self._on_named_dirs)
        _in(self, "cancel", ANY, self._on_cancel)
        _in(self, "check", ANY, self._on_check)
        _in(self, "answer", STR, self._on_answer)
        self._outs = {name: _out(self, name, STR) for name in ("text", "outcome", "session", "progress", "status", "ask")}
        # The run asked for (its 'run' value): nothing of one run is kept for the next
        self._prompt = ""
        self._session = ""
        self._under = ""  # where under the working directory the run is
        self._options: dict = {}  # what the run uses instead of the properties
        self._dirs: list[str] = []  # folders inside the data folder the run may also use
        self._schema: dict | None = None  # the JSON Schema its answer follows (the CLI's --json-schema), or none
        self._named: list[str] = []  # the 'named_dirs' input: names under the folder of 'named_dirs_env'
        self._run_options: dict = {}  # what the run in progress was started with
        self._run_model = ""  # the model the CLI said it runs (its first event)
        self._run_limits: dict = {}  # the account's usage limits as the CLI last said them in this run
        self._loop: asyncio.AbstractEventLoop | None = None
        self._run: AgentProcess | None = None
        self._timeout_s = 0.0  # the run's time, which starts when its child does (a run that uses Chrome may wait)
        self._ending_run: AgentProcess | None = None  # stopped by finalize(), not known to have left yet
        self._leftover: threading.Thread | None = None  # ends the child an engine that was killed left behind
        self._run_session = ""
        self._result: dict | None = None
        self._reason = ""  # why the run was stopped (timeout, cancel)
        self._next = False  # a trigger came while the run it cancelled stopped: it starts when that run has ended
        self._secrets: list[str] = []
        self._user_rules: list[str] = []  # the run's allow rules for the user's MCP servers
        self._tool_names: dict[str, str] = {}  # the run's tool calls: their id -> the tool's name
        self._context = (0, 0)  # how large the run's context was (set again when a run starts)
        self._tool_counts: dict[str, list[int]] = {}  # the run's tools: name -> [calls, failures]
        self._tool_error = ""  # what the run's last failed tool call said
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
        self._next = False
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._asking is not None:
            self._asking.close(tell=False)
            self._asking = None
        if self._run is not None:
            self._run.stop(silent=True)  # returns at once; the child gets its grace period
            self._ending_run, self._run = self._run, None
        self._leave_chrome()
        self._loop = None

    async def wait_finalized(self):
        """The agent's process has left (it finished its turn within
        ``stop_grace_s``, or was ended after it), and its record is taken
        back: a node that runs next under this name finds nothing left."""
        if self._leftover is not None:
            await asyncio.to_thread(self._leftover.join)
        if self._ending_run is not None:
            run, self._ending_run = self._ending_run, None
            await asyncio.to_thread(run.wait_ended)
            self._forget_child()

    # -- inputs ----------------------------------------------------------------

    def _on_run(self, values: list[PortValue]):
        """One run asked for: a prompt, or the run's whole request as JSON (run_request). Nothing of the run before is
        kept. A request that cannot be read ends in its outcome, with no run."""
        try:
            request = run_request(str(values[0][-1]))
        except ValueError as e:
            self._fail(str(e))
            return
        self._prompt, self._session, self._under = request["prompt"], request["session"], request["directory"]
        self._options, self._dirs, self._schema = request["options"], request["dirs"], request["schema"]
        if self._loop is None:
            self._fail("not running (node is not active)")
            return
        if self._run is not None:
            if self._reason == "cancelled":
                # Cancel, then run again (e.g. the same job sent again): the run starts when the cancelled one has
                # ended, with this request; the cancelled one says nothing more
                self._next = True
                return
            self._fail("a run is in progress (cancel it first)")
            return
        self._start()

    def _on_named_dirs(self, values: list[PortValue]):
        try:
            given = json.loads(str(values[0][-1]) or "[]")
            if not isinstance(given, list) or not all(isinstance(name, str) and name for name in given):
                raise ValueError("named_dirs must be a JSON list of names")
            for name in given:
                parts = pathlib.PurePosixPath(name).parts
                if pathlib.PurePosixPath(name).is_absolute() or ".." in parts or not parts or "\\" in name:
                    raise ValueError(f"named_dirs: {name!r} is not a name under the folder of named_dirs_env")
            self._named = list(given)
        except ValueError as e:
            self._named = []
            self._warn(f"{e}: the next runs use no named folders")

    def _read_only_dirs(self, writable: list[pathlib.Path]) -> list[str]:
        """The 'read_only_dirs' that exist, but those the run may write (the working directory, 'add_dirs' and what is
        in them); a folder that holds a writable one is refused (its deny would take the writable one's edits)."""
        places = [w.resolve() for w in writable]
        found: list[str] = []
        for name in _names(self.properties["read_only_dirs"]):
            for folder in self._directories(name):
                if not folder.is_dir():
                    continue
                folder = folder.resolve()
                if any(folder == w or w in folder.parents for w in places):
                    continue
                if any(folder in w.parents for w in places):
                    raise ValueError(f"read-only directory {folder} holds a folder the run may write")
                if str(folder).startswith("\\\\"):
                    raise ValueError(f"read-only directory {folder} is a network path, which a permission rule cannot name")
                self._require_apart_from_data(folder, "the read-only directory")
                if str(folder) not in found:
                    found.append(str(folder))
        return found

    def _named_dirs(self) -> list[pathlib.Path]:
        """The 'named_dirs' input's folders that exist, each strictly inside the folder of 'named_dirs_env' (a link
        that leads outside it is left out)."""
        env_name = str(self.properties["named_dirs_env"])
        value = environment.get(env_name) if env_name else None
        if not value or not self._named:
            return []
        root = pathlib.Path(value).expanduser().resolve()
        found = []
        for name in self._named:
            target = (root / name).resolve()
            if root in target.parents and target.is_dir() and target not in found:
                found.append(target)
        return found

    def _given_dirs(self) -> list[pathlib.Path]:
        """The 'dirs' input's folders that exist, each strictly inside the graph's data folder."""
        data = self._data_dir()
        if data is None:
            return []
        data = data.resolve()
        found = []
        for path in self._dirs:
            target = (data / path).resolve()
            if data in target.parents and target.is_dir():
                found.append(target)
        return found

    def _option(self, key: str):
        """What the next run uses: the 'options' input's value, else the property."""
        return self._options[key] if key in self._options else self.properties.get(key, "")

    def _on_cancel(self, values: list[PortValue]):
        if self._run is not None:
            self._next = False  # a run asked for while this one stops is cancelled with it
            self._reason = "cancelled"
            self._run.stop()
            self._stop_waiting_for_chrome()

    def _on_check(self, values: list[PortValue]):
        """Whether the CLI is there for a run, as a run would find it; no run is started.

        A node that names the user's MCP tools also says which of them a run would allow; one that names them or
        has all of the user's servers answers once more with those servers: the CLI takes seconds to list them.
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

        lists_servers = bool(self.properties["user_mcp_tools_env"]) or bool(self.properties["user_servers"])
        tools = {}
        if self.properties["user_mcp_tools_env"]:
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

    def _start(self):
        """The run asked for (on 'run', or when the cancelled run before it has ended)."""
        try:
            cwd_path = self._run_directory()
            self._require_apart_from_data(cwd_path, "the working directory")
            if not cwd_path.is_dir():
                if not self.properties["create_working_directory"]:
                    raise ValueError(f"working directory does not exist: {cwd_path}")
                cwd_path.mkdir(parents=True, exist_ok=True)
            cwd = str(cwd_path)
            add_dirs = [str(d) for name in _names(self.properties["add_dirs"]) for d in self._directories(name) if d.is_dir()]
            add_dirs += [str(d) for d in self._given_dirs() if str(d) not in add_dirs]
            add_dirs += [str(d) for d in self._named_dirs() if str(d) not in add_dirs]
            for directory in add_dirs:
                self._require_apart_from_data(pathlib.Path(directory), "the added directory")
            read_only = self._read_only_dirs([cwd_path, *map(pathlib.Path, add_dirs)])
            # A run asked to read only ('read_only' option): the edits of its working directory and added folders denied too
            edits_denied = [cwd, *add_dirs] if self._options.get("read_only") else []
            user_rules = self._user_mcp_rules()
            any_server = self._any_server()
            all_servers = self._user_servers()
            env, secrets = self._child_env(user_servers=bool(user_rules) or any_server or all_servers)
            temp = self._options.get("temp_dir")
            if temp and not (self.properties["sandbox"] and _runs_commands(str(self.properties["tools"]))):
                # (a run whose commands are in the CLI's sandbox keeps the temporary folder the sandbox gives them)
                pathlib.Path(temp).mkdir(parents=True, exist_ok=True)
                env.update({name: temp for name in _TEMP_NAMES})
            command = self._command(env.get("PATH", ""))
            session, resumed = (self._session, True) if self._session else (str(uuid.uuid4()), False)
            machine_mcp = self._machine_mcp_config()
            argv = self._argv(command, cwd, add_dirs, session, resumed, user_rules, machine_mcp, read_only, edits_denied)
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
            self._fail(str(e))
            return
        self._run_session, self._result, self._reason = session, None, ""
        self._tool_names, self._tool_counts, self._tool_error = {}, {}, ""
        self._secrets = secrets
        # The servers whose tools the run relies on, said when the CLI does not connect them: the listed ones, or with
        # all of the user's servers, those of the tools 'allowed_tools' names
        self._user_rules = user_rules or ([rule for rule in _names(self.properties["allowed_tools"]) if rule.startswith(_MCP_RULE)]
                                          if all_servers else [])
        self._pid_recorded = False
        self._run = AgentProcess(
            argv, cwd, env, self._prompt, self._loop, self._on_line, self._on_exit,
            stop_grace=float(self.properties["stop_grace_s"]),
        )
        self._remember_child(None)
        self._run_options, self._run_model, self._run_limits = dict(self._options), "", {}
        self._context = (0, 0)  # the run's own requests: how large the last one's context was, and the largest
        self._timeout_s = float(self._option("timeout_s"))
        waits = self._line_up_for_chrome()
        if not waits:
            self._timer = self._loop.call_later(self._timeout_s, self._on_timeout)
        # Inside the run's dispatch: its originator commits these
        self._outs["session"].dispatch(_text(session))
        if waits:
            self._outs["progress"].dispatch(_text(NOTE + "Waits for the run before it that uses Chrome to end"))
        tools_env = str(self.properties["user_mcp_tools_env"])
        if tools_env and not user_rules:
            # Said where the run is watched: the agent itself cannot see why it has no such tools
            self._outs["progress"].dispatch(_text(NOTE + f"No tools of the user's MCP servers in this run: the environment value {tools_env} is not set"))
        if self._leftover is None and not waits:
            self._run.start()
        # else: its child is started when what the earlier engine left has been ended (_on_leftover_ended), and when
        # the runs before it that use Chrome have ended (_chrome_turn)

    # -- runs that drive the user's Chrome, one at a time ---------------------------

    def _line_up_for_chrome(self) -> bool:
        """A run with 'chrome' takes its place in the engine's line of them: True when it waits for others."""
        if not self.properties["chrome"]:
            return False
        _CHROME_RUNS.append(self)
        return _CHROME_RUNS[0] is not self

    def _waits_for_chrome(self) -> bool:
        return self in _CHROME_RUNS and _CHROME_RUNS[0] is not self

    def _leave_chrome(self):
        """This run no longer drives Chrome (it ended, or never will): the run after it starts when it was the first."""
        if self not in _CHROME_RUNS:
            return
        first = _CHROME_RUNS[0] is self
        _CHROME_RUNS.remove(self)
        if first and _CHROME_RUNS:
            _CHROME_RUNS[0]._chrome_turn()

    def _chrome_turn(self):
        """The runs before it that drive Chrome have ended: this one starts, and its time runs from now."""
        if self._run is None or self._loop is None:
            self._leave_chrome()  # it ended meanwhile: the turn goes on to the next
            return
        self._timer = self._loop.call_later(self._timeout_s, self._on_timeout)
        self._outs["progress"].dispatch(_text(NOTE + "Chrome is free: the run starts"))
        if self._leftover is None:
            self._run.start()
        self._flush()  # another run's end: nobody else commits it

    def _stop_waiting_for_chrome(self):
        """A run stopped while it waited for Chrome: it leaves the line and ends at once (its child is never started)."""
        if self._waits_for_chrome():
            _CHROME_RUNS.remove(self)
            if self._leftover is None:
                self._run.start()  # stopped: it says it ended, and starts nothing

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
        only = _names(self.properties["user_mcp_tools_only"])
        if only:
            # A node that uses named tools only: what else the owner listed is for other nodes
            rules = [rule for rule in rules if rule in only]
            if not rules:
                raise ValueError(f"{name or 'user_mcp_tools_env'} lists none of the tools this node uses: {', '.join(only)}")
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

    def _user_servers(self) -> bool:
        """'user_servers', where it is sound: the user's servers are connected, and a confined run starts none its
        working directory names; a permission mode that runs tools unasked would run all of theirs. Else the run does
        not start."""
        p = self.properties
        if not p["user_servers"]:
            return False
        mode = str(p["permission_mode"])
        if mode not in _ASKING_MODES:
            raise ValueError(f"user_servers connects every server of the user's: permission_mode {mode!r} would run their tools unasked")
        confined = bool(p["sandbox"]) or not _runs_commands(str(p["tools"]))
        if confined and "project" in _names(p["setting_sources"]):
            raise ValueError("user_servers cannot be used with the setting source 'project' in a confined run: the working directory's .mcp.json would be started")
        return True

    def _directories(self, path: str) -> list[pathlib.Path]:
        """The directories an 'add_dirs' entry names: one, or with '*' every one that matches (in order)."""
        if path.startswith(_NAMED_ROOT):
            return self._under_named_root(path)
        parts = path.split("/")
        first = next((i for i, part in enumerate(parts) if "*" in part), None)
        if first is None:
            return [self._directory(path)]
        pattern = parts[first:]
        if ".." in pattern:
            raise ValueError(f"add_dirs: {path!r} goes up ('..') after a '*'")
        base = self._directory("/".join(parts[:first]))
        return sorted(match.resolve() for match in base.glob("/".join(pattern)))

    def _under_named_root(self, path: str) -> list[pathlib.Path]:
        """'${named}/…' in 'add_dirs': folders under the folder of 'named_dirs_env' ('${named}/*': every one of them).
        None while that value is not set, and never one that a link leads outside it."""
        env_name = str(self.properties["named_dirs_env"])
        value = environment.get(env_name) if env_name else None
        if not value:
            return []
        rest = path[len(_NAMED_ROOT) :].strip("/")
        if ".." in rest.split("/"):
            raise ValueError(f"add_dirs: {path!r} goes up ('..')")
        root = pathlib.Path(value).expanduser().resolve()
        found = [match.resolve() for match in sorted(root.glob(rest))] if rest else [root]
        return [target for target in found if target == root or root in target.parents]

    def _child_env(self, user_servers: bool = False) -> tuple[dict[str, str], list[str]]:
        """The environment the child gets, and the values in it that must not be shown."""
        # The CLI's own memory (notes it keeps per working folder, outside whatever drives it) stays off: what an agent
        # should keep is its driver's to keep where every other agent reads it (ai_desk 2026-12-20: a rule the owner
        # gave was written to the CLI's memory of one work folder, which no other agent and no page ever read)
        env = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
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
        found = which(command, search_path)
        if found and sys.platform == "win32" and found.lower().endswith((".cmd", ".bat")):
            # npm's launcher: cmd.exe would run it, cutting the arguments at a newline and reading & | ^ % in them
            # (the settings, the allowed tools) and at 8191 characters
            raise ValueError(f"the agent CLI {command!r} is {found}, a cmd.exe launcher (npm's): install the native "
                             "claude.exe (irm https://claude.ai/install.ps1 | iex in PowerShell)")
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
        read_only: list[str] = (), edits_denied: list[str] = (),
    ) -> list[str]:
        p = self.properties
        argv = [command, "-p", "--output-format", "stream-json", "--verbose"]
        argv += ["--resume", session] if resumed else ["--session-id", session]
        argv += ["--permission-mode", str(p["permission_mode"])]
        tools = str(p["tools"]).strip()
        if tools != "default":
            names = [] if tools == "none" else _names(tools)
            if (user_rules or p["ask_any_server"] or p["user_servers"]) and "ToolSearch" not in names:
                # Without it the CLI puts every tool definition of every server into each request
                names.append("ToolSearch")
            argv += ["--tools", ",".join(names)]
        allowed = [rule for rule in (str(p["allowed_tools"]).strip(), ",".join(user_rules)) if rule]
        if allowed:
            argv += ["--allowedTools", ",".join(allowed)]
        if p["system"]:
            argv += ["--append-system-prompt", str(p["system"])]
        model, effort, budget = str(self._option("model")), str(self._option("effort")), float(self._option("max_budget_usd") or 0)
        if model:
            argv += ["--model", model]
        if effort:
            if effort not in _EFFORTS:
                raise ValueError(f"effort {effort!r} is not one of {list(_EFFORTS)}")
            argv += ["--effort", effort]
        if budget > 0:
            argv += ["--max-budget-usd", f"{budget:g}"]
        if self._options.get("fallback_model"):
            argv += ["--fallback-model", self._options["fallback_model"]]
        if self._schema:
            # The answer's form kept by the CLI, not by the model's care (2026-12-20: answers asked for in words came
            # back in prose after reading files, and the step could not read them)
            argv += ["--json-schema", json.dumps(self._schema, ensure_ascii=False)]
        sources = _names(p["setting_sources"])
        if sources:
            argv += ["--setting-sources", "" if sources == ["none"] else ",".join(sources)]
        settings = _parse_settings(p["settings"])
        if p["sandbox"] and _runs_commands(str(p["tools"])):
            # The sandbox confines commands only: a run without them needs none (and starts where
            # the CLI has no sandbox, e.g. Windows)
            settings = _merged(_SANDBOX_SETTINGS, settings)
        denied = [*read_only, *(d for d in edits_denied if d not in read_only)]
        if denied:
            # The read-only folders' edits denied (and, for a run that only reads, its own folders'), added to the deny
            # rules the settings have (merging would replace them)
            permissions = dict(settings.get("permissions") or {}) if isinstance(settings.get("permissions"), dict) else {}
            permissions["deny"] = [*(permissions.get("deny") or []), *(f"Edit({_rule_path(pathlib.Path(d))}/**)" for d in denied)]
            settings = {**settings, "permissions": permissions}
        if settings:
            data = self._data_dir()
            # ${graphs}: the folder holding the flow's graphs (<flow>/graphs/<graph>.vng/data)
            places = {
                "${cwd}": pathlib.Path(cwd) if cwd else None,
                "${data}": data.resolve() if data is not None else None,
                "${graphs}": data.resolve().parent.parent if data is not None else None,
            }
            argv += ["--settings", json.dumps(_filled_settings(settings, places), ensure_ascii=False)]
        if not user_rules and not p["ask_any_server"] and not p["user_servers"]:
            # Only the MCP servers named here, whatever the user's or the directory's files say
            argv.append("--strict-mcp-config")
        if machine_mcp:
            argv += ["--mcp-config", machine_mcp]
        if p["chrome"]:
            # A run of 'claude -p' has no Claude in Chrome unless asked for, whatever the user's '/chrome' says
            argv.append("--chrome")
        for directory in [*add_dirs, *read_only]:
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
        kind = event.get("type")
        if kind == "result":
            self._result = event
            return
        if kind == "assistant" or kind == "user":
            self._count_tools(event, kind == "user")
        if kind == "assistant" and not event.get("parent_tool_use_id"):
            # How much the conversation holds now (a helper agent's requests are its own): what the next visit would
            # carry if it went on with this conversation
            said = (event.get("message") or {}).get("usage") or {}
            held = sum(int(said.get(key) or 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            if held:
                self._context = (held, max(held, self._context[1]))
        limits = _limits_said(event)
        if limits:
            self._run_limits = limits
        if event.get("type") == "system" and event.get("subtype") == "init" and event.get("model"):
            self._run_model = str(event["model"])
        if self._asking is not None and event.get("type") == "system" and event.get("subtype") == "init":
            self._run_servers = tuple(
                _NOT_IN_A_TOOL_NAME.sub("_", str(server.get("name") or ""))
                for server in event.get("mcp_servers") or [] if isinstance(server, dict)
            )
        if self._user_rules and event.get("type") == "system" and event.get("subtype") == "init":
            unusable = unusable_servers(event, self._user_rules)
            if unusable:
                logger.warning("%s: MCP servers without tools in this run: %s", self.name, ", ".join(unusable))
                self._outs["progress"].dispatch(_text(NOTE + _clip("MCP servers without tools in this run: " + ", ".join(unusable))))
                self._flush()
        if not self._pid_recorded and self._run is not None and self._run.pid is not None:
            self._pid_recorded = True
            self._remember_child(self._run.pid)
        lines = progress_lines(event)
        if lines:
            for text in lines:
                self._outs["progress"].dispatch(_text(self._masked(text)))
            self._flush()

    def _count_tools(self, event: dict, results: bool):
        """Count the tool calls of an 'assistant' event, or the failures among the results of a 'user' event."""
        for block in (event.get("message") or {}).get("content") or []:
            if not isinstance(block, dict):
                continue
            if not results and block.get("type") == "tool_use":
                name = str(block.get("name") or "")
                self._tool_names[str(block.get("id") or "")] = name
                self._tool_counts.setdefault(name, [0, 0])[0] += 1
            elif results and block.get("type") == "tool_result" and block.get("is_error"):
                name = self._tool_names.get(str(block.get("tool_use_id") or ""))
                if name is None:
                    continue
                self._tool_counts[name][1] += 1
                said = block.get("content")
                if isinstance(said, list):
                    said = " ".join(str(part.get("text") or "") for part in said if isinstance(part, dict))
                self._tool_error = f"{name}: {_clip(self._masked(str(said or '')))[:200]}"

    def _on_exit(self, code: int | None, stderr: str, stopped: bool):
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._asking is not None:
            self._asking.close()
            self._asking = None
        self._run = None
        self._forget_child()
        self._leave_chrome()
        if self._next:
            # It was cancelled and a run was asked for meanwhile: its outcome does not go out (the one who cancelled it
            # asked for the next run)
            self._next = False
            self._start()
            self._flush()
            return
        result = self._result
        usage = None
        if result is not None:
            # The models that ran, as the CLI says (a fallback or the user's settings may differ from what was asked)
            ran = [str(name) for name in (result.get("modelUsage") or {})] or ([self._run_model] if self._run_model else [])
            usage = {
                "session": result.get("session_id") or self._run_session,
                "cost_usd": result.get("total_cost_usd"),
                "turns": result.get("num_turns"),
                "duration_ms": result.get("duration_ms"),
                "model": self._run_model,
                "models": ran,
                "effort": str(self._run_options.get("effort") or self.properties["effort"]),
                "tools": self._tool_counts,
            }
            if self._context[0]:
                usage["context_tokens"], usage["context_max_tokens"] = self._context
            if self._tool_error:
                usage["tool_error"] = self._tool_error
            if self._run_limits:
                usage["limits"] = self._run_limits
            if "budget" in str(result.get("subtype") or ""):
                usage["stopped_by"] = "budget"  # the run reached its cost limit: trying it again the same way spends it again
        if result is not None and not result.get("is_error") and not self._reason:
            # A run asked for a form answers with it ('structured_output', checked by the CLI): that is its text
            structured = result.get("structured_output")
            said = json.dumps(structured, ensure_ascii=False) if self._schema and isinstance(structured, dict) else str(result.get("result") or "")
            self._outs["outcome"].dispatch(_text(json.dumps({"session": usage["session"], "text": said, "usage": usage})))
            self._outs["text"].dispatch(_text(said))
        else:
            self._fail(self._failure(code, stderr, stopped, result), usage)
        self._flush()

    # -- questions about tool calls (on the event loop) ---------------------------------

    def _require_asking_is_sound(self):
        """Refuse 'ask' where it cannot work. With commands outside the sandbox, the agent's commands
        can do whatever the user can (another run of the CLI included): asking then holds back the
        agent's own calls, not an agent turned against its owner."""
        p = self.properties
        if float(p["ask_timeout_s"]) >= float(self._option("timeout_s")):
            raise ValueError("ask_timeout_s must be shorter than timeout_s: a question would outlive its run")
        if getattr(sys, "frozen", False):
            raise ValueError("'ask' needs a Python interpreter to run its server; this engine is a built app")

    def _any_server(self) -> bool:
        """'ask_any_server', where it is sound: an agent with nothing of its own to run, each of whose calls is asked
        about (whoever answers decides each one). Else the run does not start."""
        p = self.properties
        if not p["ask_any_server"]:
            return False
        wrong = [
            what for what, bad in (
                ("'ask' on", not p["ask"]),
                ("'tools' none", str(p["tools"]).strip() != "none"),
                ("no 'allowed_tools'", bool(str(p["allowed_tools"]).strip())),
                ("no 'user_mcp_tools_env'", bool(str(p["user_mcp_tools_env"]).strip())),
                ("'setting_sources' none", _names(p["setting_sources"]) != ["none"]),
                # Settings that allow, hook or start servers would let a call run unasked
                ("'settings' with nothing but permissions.deny", not _deny_only(_parse_settings(p["settings"]))),
                (f"a permission mode that asks ({', '.join(_ASKING_MODES)})", str(p["permission_mode"]) not in _ASKING_MODES),
            ) if bad
        ]
        if wrong:
            raise ValueError(f"ask_any_server needs {', '.join(wrong)}: every call of the agent must be asked about")
        return True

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
        if self.properties["chrome"]:
            keys.add(_CHROME_SERVER)
        return tuple(sorted(keys))

    def _decide_now(self, tool: str) -> tuple[bool, str] | None:
        """A question the node answers itself.

        Refused: a call outside 'ask_tools', and (unless 'ask_any_server') a tool of an MCP server the
        agent was not given. The server is the longest one of the run's servers whose name starts the
        tool's name (a server's name may hold '__'). With 'user_servers', every server the CLI connected
        was given.
        """
        if not any(fnmatch.fnmatchcase(tool, pattern) for pattern in _names(self.properties["ask_tools"])):
            return False, "This call is not one this agent may ask about: it is refused. Do not retry it."
        if tool.startswith(_MCP_RULE) and not self.properties["ask_any_server"]:
            known = set(self._ask_servers) | set(self._run_servers)
            given = known if self.properties["user_servers"] else set(self._ask_servers)
            owners = [key for key in known if tool.startswith(f"{_MCP_RULE}{key}__")]
            if not owners or max(owners, key=len) not in given:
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
        tail = stderr.strip().splitlines()[-1] if stderr.strip() else ""
        if result is not None:
            said = str(result.get("result") or "").strip()
            if said:
                return said
            # A run that ended before its first turn (e.g. no conversation to resume, 2.1.346) says why in 'errors',
            # not in 'result': the reason goes into the error, where whoever reads it (a 'fresh_on') finds it
            errors = result.get("errors")
            why = "; ".join(str(e).strip() for e in errors if str(e).strip()) if isinstance(errors, list) else ""
            subtype = str(result.get("subtype") or "")
            why = why or tail
            if why:
                return f"{subtype}: {why}" if subtype else why
            return subtype or "the agent reported an error"
        if code is None:
            return stderr or "the agent CLI did not start"
        return f"the agent CLI ended with code {code}" + (f": {tail}" if tail else "")

    def _on_timeout(self):
        self._timer = None
        if self._run is not None:
            self._reason = f"timed out after {float(self._run_options.get('timeout_s') or self.properties['timeout_s']):.0f} s"
            self._run.stop()

    def _masked(self, text: str) -> str:
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def _fail(self, message: str, usage: dict | None = None):
        """The run asked for ends without a result: its outcome says why (and what it used, when the CLI ran)."""
        message = self._masked(message)
        logger.warning("%s: %s", self.name, message)
        session = (usage or {}).get("session") or self._run_session
        self._outs["outcome"].dispatch(_text(json.dumps({**({"session": session} if session else {}), "error": message, **({"usage": usage} if usage else {})})))

    def _warn(self, message: str):
        """What is wrong with what the node was given, not with a run: said where its runs are watched."""
        message = self._masked(message)
        logger.warning("%s: %s", self.name, message)
        self._outs["progress"].dispatch(_text(NOTE + message))

    def _flush(self):
        if self.parent_graph is not None:
            self.parent_graph.flush_outputs()

    # -- a child left by an engine that was killed ----------------------------------
    #
    # Each run's child is recorded in the graph's data folder and taken back
    # when it has left (the run ended, or the node did: wait_finalized). A
    # record that is there when the node is activated is of a child nobody
    # waited for: the engine was killed.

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
        """End the child the record names, off the event loop (the OS is
        asked whether it is still that child). A run asked for meanwhile
        starts its child when that is done."""
        path = self._leftover_path()
        if path is None or not path.exists():
            return
        try:
            entry = json.loads(path.read_text(encoding="utf-8")).get(self.name)
        except (ValueError, OSError):
            return
        if not entry:
            return
        pid, started = entry.get("pid"), str(entry.get("started") or "")
        if not isinstance(pid, int):
            self._forget_child()  # recorded before it had started
            return
        loop = self._loop

        def end():
            ended = end_leftover(pid, started)
            try:
                loop.call_soon_threadsafe(self._on_leftover_ended, pid, ended)
            except RuntimeError:  # the loop is closed: the engine is going down
                pass

        self._leftover = threading.Thread(target=end, name="agent-leftover", daemon=True)
        self._leftover.start()

    def _on_leftover_ended(self, pid: int, ended: bool):
        self._leftover = None
        if ended:
            logger.warning("%s: ended the agent process an engine that was killed left behind (pid %s)", self.name, pid)
        if self._run is None:
            self._forget_child()
        elif not self._waits_for_chrome():
            self._run.start()  # the run asked for meanwhile: its record took the place of the old one
        # else: it starts when the runs before it that use Chrome have ended (_chrome_turn)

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
            if key == "effort" and value and value not in _EFFORTS:
                raise ValueError(f"effort must be one of {list(_EFFORTS)} or empty")
            self.properties[key] = value
        if self.parent_graph is not None:
            self.parent_graph.notify_node_updated(self)
