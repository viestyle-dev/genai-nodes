"""Tests for LLMText and AgentTask. No network and no real agent: the provider
is faked and the agent CLI is a small script that prints the CLI's stream format."""

import asyncio
import json
import os
import pathlib
import stat
import subprocess
import sys
import sysconfig
import threading
import time
import types

import numpy as np
import pytest

from nonoha_core import environment

from genai_nodes import agent_nodes
from genai_nodes import providers as prov
from genai_nodes.agent_nodes import NOTE, AgentTaskNode, progress_lines, unusable_servers
from genai_nodes.agent_process import end_leftover, listed_servers, process_start
from genai_nodes.nodes import LLMTextNode

TRUE = [np.array([True])]

posix = pytest.mark.skipif(sys.platform == "win32", reason="the fake CLI is a POSIX script")


def text(value: str):
    return [np.array([value])]


def collect(port):
    got = []
    port.subscribe(id(got), lambda v: got.append(str(v[0][0]) if v[0].dtype.kind in "UTO" else bool(v[0][0])))
    return got


async def until(condition, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError("timed out waiting")
        await asyncio.sleep(0.02)


# -- LLMText ---------------------------------------------------------------------


class EchoProvider(prov.Provider):
    name = "echo"
    default_model = "echo-1"
    default_key_env = "ECHO_API_KEY"

    def __init__(self, delay=0.0):
        self.delay = delay
        self.calls = []

    async def generate(self, req):
        self.calls.append(req)
        await asyncio.sleep(self.delay)
        if req.schema:
            reply = json.dumps({"kind": "question", "urgent": True})
            return prov.Response(reply, prov.extract_json(reply), {})
        return prov.Response("re: " + req.prompt, None, {})


@pytest.fixture
def echo(monkeypatch):
    provider = EchoProvider()
    monkeypatch.setitem(prov.PROVIDERS, "echo", provider)
    monkeypatch.setenv("ECHO_API_KEY", "test-key")
    return provider


def make_text(**props):
    node = LLMTextNode("t")
    node.set_properties({"provider": "echo", "min_interval_s": 0.0, **props})
    return node


def test_text_requests_wait_in_line(echo):
    """Every request is answered, in order: none replaces another."""
    echo.delay = 0.05

    async def run():
        node = make_text(prompt="Answer briefly.")
        node._do_activate()
        replies, busy = collect(node.outputs["text"]), collect(node.outputs["busy"])
        for question in ("one", "two", "three"):
            node.inputs["input"].dispatch(text(question))
            node.inputs["trigger"].dispatch(TRUE)
        await until(lambda: len(replies) == 3)
        node._do_finalize()
        return replies, busy

    replies, busy = asyncio.run(run())
    assert replies == [f"re: Answer briefly.\n\n{q}" for q in ("one", "two", "three")]
    assert busy == [True, False] * 3


def test_text_queue_is_bounded(echo):
    echo.delay = 0.2

    async def run():
        node = make_text(queue_size=1)
        node._do_activate()
        errors = collect(node.outputs["error"])
        node.inputs["input"].dispatch(text("x"))
        for _ in range(3):  # one runs, one waits, the third is refused
            node.inputs["trigger"].dispatch(TRUE)
        await asyncio.sleep(0.05)
        node._do_finalize()
        return errors

    errors = asyncio.run(run())
    assert len(echo.calls) == 1 and "queue is full" in errors[-1]


def test_text_cancel_drops_running_and_waiting(echo):
    echo.delay = 0.3

    async def run():
        node = make_text()
        node._do_activate()
        replies, busy = collect(node.outputs["text"]), collect(node.outputs["busy"])
        node.inputs["input"].dispatch(text("slow"))
        node.inputs["trigger"].dispatch(TRUE)
        node.inputs["trigger"].dispatch(TRUE)
        await asyncio.sleep(0.05)
        node.inputs["cancel"].dispatch(TRUE)
        await asyncio.sleep(0.5)
        node.inputs["input"].dispatch(text("after"))
        node.inputs["trigger"].dispatch(TRUE)  # the node still works
        await until(lambda: len(replies) == 1)
        node._do_finalize()
        return replies, busy

    replies, busy = asyncio.run(run())
    assert replies == ["re: after"] and busy == [True, False, True, False]


def test_text_schema_fields_become_ports(echo):
    schema = {"type": "object", "properties": {"kind": {"type": "string"}, "urgent": {"type": "boolean"}}}

    async def run():
        node = make_text(schema=json.dumps(schema))
        assert {"out_kind", "out_urgent"} <= set(node.outputs)
        node._do_activate()
        kind, urgent = collect(node.outputs["out_kind"]), collect(node.outputs["out_urgent"])
        node.inputs["input"].dispatch(text("is the build broken?"))
        node.inputs["trigger"].dispatch(TRUE)
        await until(lambda: kind)
        node._do_finalize()
        return kind, urgent

    kind, urgent = asyncio.run(run())
    assert kind == ["question"] and urgent == [True]


def test_text_needs_something_to_send(echo):
    async def run():
        node = make_text()
        node._do_activate()
        errors = collect(node.outputs["error"])
        node.inputs["trigger"].dispatch(TRUE)
        await asyncio.sleep(0.02)
        node._do_finalize()
        return errors

    assert "no input" in asyncio.run(run())[-1] and echo.calls == []


# -- AgentTask -------------------------------------------------------------------

FAKE_CLI = r'''#!{python}
"""Stands in for the agent CLI: prints the stream format, obeys the prompt's first word."""
import json, os, signal, sys, time

argv = sys.argv[1:]
if argv == ["--version"]:
    print("9.9.9 (Fake Agent)")
    sys.exit(0)
if argv == ["mcp", "list"]:
    if os.environ.get("AGENT_KEY") == "no-list":
        print("not signed in", file=sys.stderr)
        sys.exit(1)
    print("Checking MCP server health…\n")
    print("claude.ai Slack: https://mcp.example/slack - ✔ Connected")
    print("claude.ai Box: https://mcp.example/box - ! Needs authentication")
    print("files: npx -y some-server /tmp - ✘ Failed to connect")
    print("listed from " + os.getcwd(), file=sys.stderr)
    sys.exit(0)
prompt = sys.stdin.read()
session = argv[argv.index("--session-id") + 1] if "--session-id" in argv else argv[argv.index("--resume") + 1]


def emit(obj):
    print(json.dumps(obj), flush=True)


if "--resume" in argv and session == "gone":
    # As CLI 2.1.346 says it: a conversation that is not there ends the run before its first turn (no 'init'), the
    # reason in 'errors' (no 'result') and on stderr, code 1
    print("No conversation found with session ID: " + session, file=sys.stderr)
    emit({{"type": "result", "subtype": "error_during_execution", "duration_ms": 0, "duration_api_ms": 0, "is_error": True,
          "num_turns": 0, "stop_reason": None, "session_id": session, "total_cost_usd": 0, "modelUsage": {{}},
          "permission_denials": [], "errors": ["No conversation found with session ID: " + session],
          "startup_failure_reason": "resume_target_not_found"}})
    sys.exit(1)
emit({{"type": "system", "subtype": "init", "session_id": session, "model": argv[argv.index("--model") + 1] if "--model" in argv else "fake-default", "mcp_servers": [
    {{"name": "claude.ai Slack", "status": "connected"}}, {{"name": "claude.ai Box", "status": "needs-auth"}},
]}})
word = prompt.split()[0] if prompt.split() else ""
if word == "fail":
    print("something broke", file=sys.stderr)
    sys.exit(3)
if word == "sleep":
    def on_interrupt(*_):
        open("finished_its_turn", "w").close()
        emit({{"type": "result", "subtype": "success", "is_error": False, "result": "interrupted",
              "session_id": session, "total_cost_usd": 0.0, "num_turns": 1, "duration_ms": 1}})
        sys.exit(0)
    signal.signal(signal.SIGINT, on_interrupt)
    time.sleep(60)
if word == "askcall":
    # Ask the permission prompt tool about a call, as the CLI does: start the server of the config that has it
    import subprocess
    tool = prompt.split()[1]
    configs = []
    for i, arg in enumerate(argv):
        if arg == "--mcp-config":
            j = i + 1
            while j < len(argv) and not argv[j].startswith("--"):
                configs.append(argv[j])
                j += 1
    server = None
    for config in configs:
        servers = (json.loads(config) if config.lstrip().startswith("{{") else json.load(open(config, encoding="utf-8"))).get("mcpServers", {{}})
        if "nonoha_ask" in servers:
            server = servers["nonoha_ask"]
    proc = subprocess.Popen([server["command"], *server["args"]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            env={{**os.environ, **server.get("env", {{}})}})
    proc.stdin.write(json.dumps({{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {{"protocolVersion": "2025-06-18"}}}}) + "\n")
    proc.stdin.write(json.dumps({{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {{"name": "ask", "arguments": {{
        "tool_name": tool, "input": {{"title": "report.md", "parentId": "F1"}}, "tool_use_id": "toolu_1"}}}}}}) + "\n")
    proc.stdin.flush()
    answer = None
    for line in proc.stdout:
        reply = json.loads(line)
        if reply.get("id") == 2:
            answer = json.loads(reply["result"]["content"][0]["text"])
            break
    proc.stdin.close()
    proc.wait()
    emit({{"type": "result", "subtype": "success", "is_error": False, "result": json.dumps({{"answer": answer, "argv": argv, "configs": configs,
          "idle": os.environ.get("CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT", "")}}),
          "session_id": session, "total_cost_usd": 0.0, "num_turns": 1, "duration_ms": 1}})
    sys.exit(0)
if word == "tools":
    # Two calls of the user's tools: the first fails (saying the passed key), the second works
    emit({{"type": "assistant", "message": {{"content": [
        {{"type": "tool_use", "id": "t1", "name": "mcp__mail__search", "input": {{}}}},
        {{"type": "tool_use", "id": "t2", "name": "mcp__mail__get", "input": {{}}}},
    ]}}}})
    emit({{"type": "user", "message": {{"content": [
        {{"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": [{{"type": "text", "text": "needs to be connected " + os.environ.get("AGENT_KEY", "")}}]}},
        {{"type": "tool_result", "tool_use_id": "t2", "content": "ok"}},
    ]}}}})
    emit({{"type": "result", "subtype": "success", "is_error": False, "result": "{{}}",
          "session_id": session, "total_cost_usd": 0.01, "num_turns": 2, "duration_ms": 5}})
    sys.exit(0)
if word == "context":
    # Two requests of the run (the second holds more) and one of a helper agent, larger still (not the run's own)
    for held, parent in ((1000, None), (50000, "toolu_h"), (4000, None)):
        emit({{"type": "assistant", "parent_tool_use_id": parent, "message": {{"content": [{{"type": "text", "text": "."}}],
              "usage": {{"input_tokens": 10, "cache_creation_input_tokens": held - 110, "cache_read_input_tokens": 100}}}}}})
    emit({{"type": "result", "subtype": "success", "is_error": False, "result": "{{}}",
          "session_id": session, "total_cost_usd": 0.01, "num_turns": 3, "duration_ms": 5}})
    sys.exit(0)
if word == "limit":
    # The account's limits at the start of the run, then the limit refuses the run (as the CLI says both)
    emit({{"type": "rate_limit_event", "rate_limit_info": {{"status": "allowed", "resetsAt": 1700000000, "rateLimitType": "five_hour",
          "unifiedWindows": {{"five_hour": {{"utilization": 0.99, "resetsAt": 1700000000, "status": "allowed"}},
                              "seven_day": {{"utilization": 0.4, "resetsAt": 1700500000, "status": "allowed"}}}}}}}})
    emit({{"type": "assistant", "message": {{"content": [{{"type": "text", "text": "You've hit your 5-hour limit"}}]}},
          "apiError": "usage_limit_reached", "apiErrorParams": {{"rate_limit_info": {{"status": "rejected", "resetsAt": 1700000000,
          "rateLimitType": "five_hour"}}}}}})
    emit({{"type": "result", "subtype": "success", "is_error": True, "result": "You've hit your 5-hour limit",
          "session_id": session, "total_cost_usd": 0.0, "num_turns": 1, "duration_ms": 1}})
    sys.exit(1)
if word == "form":
    # With --json-schema the CLI's result carries the answer in the form as 'structured_output' (its 'result' the words)
    schema = json.loads(argv[argv.index("--json-schema") + 1]) if "--json-schema" in argv else None
    emit({{"type": "result", "subtype": "success", "is_error": False, "result": "はい、読みました。ふつうの文の答えです。",
          **({{"structured_output": {{"verdict": "pass", "keys": sorted(schema.get("properties", {{}}))}}}} if schema else {{}}),
          "session_id": session, "total_cost_usd": 0.01, "num_turns": 1, "duration_ms": 1}})
    sys.exit(0)
if word == "refuse":
    emit({{"type": "result", "subtype": "error_max_budget", "is_error": True, "result": "budget reached",
          "session_id": session, "total_cost_usd": 1.0, "num_turns": 9, "duration_ms": 5}})
    sys.exit(1)
if word == "leave":
    # A run that leaves a process running (a server it started), told apart by its pid file in the working directory
    import subprocess
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.DEVNULL,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open("left.pid", "w").write(str(child.pid))
    emit({{"type": "result", "subtype": "success", "is_error": False, "result": "{{}}",
          "session_id": session, "total_cost_usd": 0.0, "num_turns": 1, "duration_ms": 1}})
    sys.exit(0)
if word == "bare":
    # A failed run's result that says nothing of why: the reason is on stderr only
    print("the reason, on stderr", file=sys.stderr)
    emit({{"type": "result", "subtype": "error_during_execution", "is_error": True,
          "session_id": session, "total_cost_usd": 0, "num_turns": 0, "duration_ms": 0}})
    sys.exit(1)
emit({{"type": "assistant", "message": {{"content": [
    {{"type": "text", "text": "Looking at the files."}},
    {{"type": "tool_use", "name": "Read", "input": {{"file_path": "README.md"}}}},
]}}}})
report = {{"argv": argv, "cwd": os.getcwd(), "env": sorted(os.environ), "key": os.environ.get("AGENT_KEY", ""),
          "path": os.environ.get("PATH", ""), "prompt": prompt, "waits": os.environ.get("MCP_CONNECTION_NONBLOCKING", ""),
          "temp": [os.environ.get(name, "") for name in ("TMPDIR", "TEMP", "TMP")]}}
emit({{"type": "result", "subtype": "success", "is_error": False, "result": json.dumps(report),
      "session_id": session, "total_cost_usd": 0.0123, "num_turns": 2, "duration_ms": 40}})
'''


@pytest.fixture
def cli(tmp_path):
    path = tmp_path / "fakeagent"
    path.write_text(FAKE_CLI.format(python=sys.executable), encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


@pytest.fixture
def work(tmp_path):
    root = tmp_path / "work"
    (root / "proj").mkdir(parents=True)
    return root


def make_agent(cli, work, name="a", **props):
    node = AgentTaskNode(name)
    node.set_properties({
        "command": cli, "working_directory_env": "WORK_ROOT", "working_directory": "proj",
        "pass_env": "AGENT_KEY", "sandbox": False, "stop_grace_s": 2.0, **props,
    })
    return node


class Said(dict):
    """What each output of an agent said (a list each), with 'error' and 'usage' read from its outcomes as they come."""

    def __missing__(self, key):
        outcomes = [json.loads(value) for value in self["outcome"]]
        if key == "error":
            return [outcome["error"] for outcome in outcomes if "error" in outcome]
        if key == "usage":
            return [json.dumps(outcome["usage"]) for outcome in outcomes if "usage" in outcome]
        raise KeyError(key)


def outputs_of(node) -> Said:
    return Said({name: collect(port) for name, port in node.outputs.items()})


def ask_run(node, prompt, session="", directory=None, options=None, dirs=None, schema=None):
    """One run asked for: the prompt alone, or the whole request as JSON."""
    if schema is not None:
        node.inputs["run"].dispatch(text(json.dumps({"prompt": prompt, "schema": schema})))
        return
    if not session and directory is None and options is None and dirs is None:
        node.inputs["run"].dispatch(text(prompt))
        return
    request = {"prompt": prompt, **({"session": session} if session else {}), **({"directory": directory} if directory is not None else {})}
    if options is not None:
        try:
            request["options"] = json.loads(options) if isinstance(options, str) else options
        except ValueError:
            request["options"] = options  # what cannot be read is refused by the node
    if dirs is not None:
        request["dirs"] = json.loads(dirs) if isinstance(dirs, str) else dirs
    node.inputs["run"].dispatch(text(json.dumps(request)))


def run_agent(node, prompt, work, session="", wait=None, extra_env=None, directory=None, options=None, dirs=None, named_dirs=None, schema=None):
    """One run from its request to its outcome; returns what each output said."""

    async def run():
        with environment.using({"WORK_ROOT": str(work), "AGENT_KEY": "sk-secret-123", **(extra_env or {})}):
            node._do_activate()
            got = outputs_of(node)
            if named_dirs is not None:
                node.inputs["named_dirs"].dispatch(text(named_dirs))
            ask_run(node, prompt, session, directory, options, dirs, schema)
            if wait is not None:
                await wait(node, got)
            await until(lambda: got["outcome"])
            node._do_finalize()
            return got

    return asyncio.run(run())


@posix
def test_agent_round_trip(cli, work, monkeypatch):
    monkeypatch.setenv("SLACK_TOKEN_OF_THE_ENGINE", "xoxp-not-for-the-child")
    node = make_agent(cli, work, system="Be brief.", model="m-1", max_budget_usd=0.5)
    got = run_agent(node, "summarize the project", work)

    assert len(got["outcome"]) == 1 and got["error"] == []
    report = json.loads(got["text"][0])
    assert json.loads(got["outcome"][0])["text"] == got["text"][0]
    assert report["prompt"] == "summarize the project"
    assert pathlib.Path(report["cwd"]) == (work / "proj").resolve()
    # The child sees what pass_env names and nothing else of the engine's environment
    assert report["key"] == "sk-secret-123"
    assert "SLACK_TOKEN_OF_THE_ENGINE" not in report["env"] and "WORK_ROOT" not in report["env"]

    argv = report["argv"]
    assert argv[:4] == ["-p", "--output-format", "stream-json", "--verbose"]
    assert argv[argv.index("--session-id") + 1] == got["session"][0]
    assert argv[argv.index("--tools") + 1] == "Read,Grep,Glob"
    assert argv[argv.index("--append-system-prompt") + 1] == "Be brief."
    assert argv[argv.index("--max-budget-usd") + 1] == "0.5"
    assert argv[argv.index("--setting-sources") + 1] == "user"
    assert "--strict-mcp-config" in argv and "--mcp-config" not in argv and "--settings" not in argv

    assert got["progress"] == ["Looking at the files.", "Read: README.md"]
    usage = json.loads(got["usage"][0])
    assert usage["cost_usd"] == 0.0123 and usage["turns"] == 2 and usage["session"] == got["session"][0]


@posix
def test_agent_sandbox_settings_and_resume(cli, work):
    settings = {"sandbox": {"network": {"allowedDomains": ["example.org"]}}, "permissions": {"deny": ["Read(/${cwd}/secret/**)"]}}
    node = make_agent(cli, work, sandbox=True, settings=json.dumps(settings), tools="Read,Bash", allowed_tools="")
    got = run_agent(node, "continue", work, session="11111111-2222-3333-4444-555555555555")

    argv = json.loads(got["text"][0])["argv"]
    assert argv[argv.index("--resume") + 1] == "11111111-2222-3333-4444-555555555555" and "--session-id" not in argv
    assert argv[argv.index("--tools") + 1] == "Read,Bash" and "--allowedTools" not in argv
    passed = json.loads(argv[argv.index("--settings") + 1])
    assert passed["sandbox"] == {
        "enabled": True, "allowUnsandboxedCommands": False, "failIfUnavailable": True,
        "network": {"allowedDomains": ["example.org"]},
    }
    assert passed["permissions"]["deny"] == [f"Read(/{(work / 'proj').resolve()}/secret/**)"]


def test_a_rule_names_an_absolute_folder_in_posix_form():
    assert agent_nodes._rule_path(pathlib.PurePosixPath("/home/a/work/data")) == "//home/a/work/data"
    # The CLI matches Windows paths in POSIX form, the drive as its letter
    assert agent_nodes._rule_path(pathlib.PureWindowsPath(r"C:\Users\a\work\data")) == "//c/Users/a/work/data"


@posix
def test_agent_directories_in_the_data_folder_and_no_setting_sources(cli, work, tmp_path):
    data = tmp_path / "graphs" / "g.vng" / "data"
    (data / "notes").mkdir(parents=True)
    (tmp_path / "graphs" / "other.vng" / "data" / "rules").mkdir(parents=True)
    node = make_agent(
        cli, work, working_directory="${data}/scratch", create_working_directory=True,
        add_dirs="${data}/notes, ${data}/../../other.vng/data/rules, ${data}/missing, proj",
        setting_sources="none", sandbox=True, settings=json.dumps({"permissions": {"deny": ["Read(/${data}/jobs/**)"], "allow": ["Edit(/${graphs}/*.vng/data/spec/**)"]}}),
    )
    graph = types.SimpleNamespace(
        persist=types.SimpleNamespace(data_dir_path=data), flush_outputs=lambda: None, notify_node_updated=lambda n: None
    )
    node.parent_graph = graph
    got = run_agent(node, "anything", work)

    report = json.loads(got["text"][0])
    assert pathlib.Path(report["cwd"]) == (data / "scratch").resolve()  # created for the run
    argv = report["argv"]
    added = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"]
    # A directory that does not exist is left out; the others are resolved
    assert added == [str((data / "notes").resolve()), str((tmp_path / "graphs" / "other.vng" / "data" / "rules").resolve()), str((work / "proj").resolve())]
    assert argv[argv.index("--setting-sources") + 1] == ""  # none: not even the user's settings
    permissions = json.loads(argv[argv.index("--settings") + 1])["permissions"]
    assert permissions["deny"] == [f"Read(/{data.resolve()}/jobs/**)"]
    assert permissions["allow"] == [f"Edit(/{(tmp_path / 'graphs').resolve()}/*.vng/data/spec/**)"]


@posix
def test_dirs_give_the_run_folders_inside_the_data_folder(cli, work, tmp_path):
    data = tmp_path / "graphs" / "g.vng" / "data"
    (data / "inbox" / "job-1").mkdir(parents=True)
    node = make_agent(cli, work)
    node.parent_graph = types.SimpleNamespace(
        persist=types.SimpleNamespace(data_dir_path=data), flush_outputs=lambda: None, notify_node_updated=lambda n: None
    )

    def added(got):
        argv = json.loads(got["text"][0])["argv"]
        return [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"]

    def with_dirs(value):
        return run_agent(node, "anything", work, dirs=value)

    assert added(with_dirs('["inbox/job-1", "inbox/job-2"]')) == [str((data / "inbox" / "job-1").resolve())]  # one that does not exist is left out
    assert added(with_dirs("[]")) == []
    wrong = with_dirs('["../../other.vng/data"]')
    assert "not a path inside the data folder" in wrong["error"][0] and wrong["text"] == []  # refused: no run


@posix
def test_named_dirs_give_the_next_runs_folders_under_their_root(cli, work, tmp_path):
    (work / "lib").mkdir()
    (work / "lib" / "inner").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (work / "link").symlink_to(outside)
    node = make_agent(cli, work, named_dirs_env="WORK_ROOT")

    def added(got):
        argv = json.loads(got["text"][0])["argv"]
        return [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"]

    # One that does not exist, and a link that leads outside the root, are left out
    got = run_agent(node, "anything", work, named_dirs='["lib", "gone", "link", "lib/inner"]')
    assert added(got) == [str((work / "lib").resolve()), str((work / "lib" / "inner").resolve())]
    wrong = run_agent(node, "anything", work, named_dirs='["../elsewhere"]')
    # A wrong name is the node's, not a run's: said where its runs are watched; the run goes on with none
    assert any("not a name under the folder" in line for line in wrong["progress"]) and added(wrong) == []
    # Without a root the input gives nothing
    plain = make_agent(cli, work)
    assert added(run_agent(plain, "anything", work, named_dirs='["lib"]')) == []


@posix
def test_add_dirs_under_the_named_root_give_every_folder_there(cli, work, tmp_path):
    (work / "a").mkdir()
    (work / "b").mkdir()
    (work / "file.txt").write_text("x")
    outside = tmp_path / "outside"
    outside.mkdir()
    (work / "link").symlink_to(outside)

    def added(got):
        argv = json.loads(got["text"][0])["argv"]
        return [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"]

    # Every folder under the root (the fixture's own 'proj' too), never a link that leads outside it, nor a file
    every = [str(found.resolve()) for found in sorted(work.iterdir()) if found.is_dir() and not found.is_symlink()]
    assert str((work / "a").resolve()) in every and str((work / "b").resolve()) in every
    node = make_agent(cli, work, named_dirs_env="WORK_ROOT", add_dirs="${named}/*")
    assert added(run_agent(node, "anything", work)) == every
    # A folder also named stays one
    assert added(run_agent(node, "anything", work, named_dirs='["a"]')) == every
    # Without a root, nothing (the run still starts)
    plain = make_agent(cli, work, add_dirs="${named}/*")
    got = run_agent(plain, "anything", work)
    assert added(got) == [] and not got["error"]
    wrong = run_agent(make_agent(cli, work, named_dirs_env="WORK_ROOT", add_dirs="${named}/../x"), "anything", work)
    assert "goes up" in wrong["error"][0]


@posix
def test_read_only_dirs_are_added_with_their_edits_denied(cli, work):
    # A folder the run reads and never edits: added, and 'Edit(<folder>/**)' joins the deny rules the settings have (a
    # deny wins over any allow; the CLI's Edit rules hold for Write too: checked with the real CLI on 2026-12-20)
    for name in ("a", "b", "proj/own"):
        (work / name).mkdir(parents=True, exist_ok=True)

    def ran(**props):
        got = run_agent(make_agent(cli, work, named_dirs_env="WORK_ROOT", **props), "anything", work)
        if got["error"]:
            return got["error"][0], [], []
        argv = json.loads(got["text"][0])["argv"]
        added = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"]
        settings = json.loads(argv[argv.index("--settings") + 1]) if "--settings" in argv else {}
        return "", added, (settings.get("permissions") or {}).get("deny") or []

    a, b, own = (str((work / name).resolve()) for name in ("a", "b", "proj/own"))
    why, added, deny = ran(read_only_dirs="${named}/*", add_dirs=own, settings=json.dumps({"permissions": {"deny": ["Bash(git push:*)"]}}))
    # Every folder under the root but the working directory's own ('proj': writable), after the writable ones
    assert not why and added == [own, a, b]
    assert deny == ["Bash(git push:*)", f"Edit(/{a}/**)", f"Edit(/{b}/**)"]
    # A writable folder inside a read-only one: the read-only one would take its edits, so the run is refused
    why, _, _ = ran(read_only_dirs=str(work.resolve()))
    assert "holds a folder the run may write" in why
    # None given: no deny is added, no settings are made
    assert ran()[2] == []


@posix
def test_a_run_asked_to_read_only_has_the_edits_of_its_own_folders_denied(cli, work):
    # A reply beside a goal's work (2026-12-23): it may read and run read-only commands, never edit a file of its folders.
    # The run's own working directory and added folders join the deny rules; other runs of the node are unchanged
    (work / "own").mkdir(parents=True, exist_ok=True)
    own = str((work / "own").resolve())

    def deny(options=None):
        got = run_agent(make_agent(cli, work, add_dirs=own, settings=json.dumps({"permissions": {"deny": ["Bash(git push:*)"]}})),
                        "anything", work, options=options)
        assert not got["error"], got["error"]
        argv = json.loads(got["text"][0])["argv"]
        return (json.loads(argv[argv.index("--settings") + 1]).get("permissions") or {}).get("deny") or []

    proj = str((work / "proj").resolve()) if (work / "proj").exists() else None
    denied = deny({"read_only": True})
    assert denied[0] == "Bash(git push:*)"
    assert f"Edit(/{own}/**)" in denied and len(denied) == 3, denied
    assert all(rule.startswith("Edit(/") for rule in denied[1:]) and (proj is None or f"Edit(/{proj}/**)" in denied)
    assert deny() == ["Bash(git push:*)"]
    assert deny({"read_only": False}) == ["Bash(git push:*)"]
    with pytest.raises(ValueError):
        agent_nodes.run_options({"read_only": "yes"})


@posix
def test_a_run_given_a_temporary_folder_has_its_programs_put_their_files_there(cli, work, tmp_path):
    # ai_desk 2026-12-26: a goal's test runs left 50 GB each in the machine's temporary folder, and the disk filled. A run
    # given its own folder (made when it starts) has TMPDIR, TEMP and TMP there; its driver removes it
    temp = tmp_path / "visits" / "j1"
    got = run_agent(make_agent(cli, work), "anything", work, options={"temp_dir": str(temp)})
    assert not got["error"], got["error"]
    assert json.loads(got["text"][0])["temp"] == [str(temp)] * 3 and temp.is_dir()
    # In the CLI's sandbox its commands keep the folder the sandbox gives them
    got = run_agent(make_agent(cli, work, sandbox=True, tools="default"), "anything", work, options={"temp_dir": str(tmp_path / "other")})
    assert not got["error"], got["error"]
    assert str(tmp_path / "other") not in json.loads(got["text"][0])["temp"] and not (tmp_path / "other").exists()
    with pytest.raises(ValueError):
        agent_nodes.run_options({"temp_dir": "relative/place"})


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return not state or state.startswith("Z")


@posix
def test_what_a_run_leaves_running_ends_with_it(cli, work):
    # As on Windows (a job object): a process the run started and left running ends when the run ends (before its
    # driver removes the run's temporary folder)
    got = run_agent(make_agent(cli, work), "leave", work)
    assert not got["error"], got["error"]
    pid = int((work / "proj" / "left.pid").read_text())

    async def ended():
        await until(lambda: _gone(pid), 10)

    asyncio.run(ended())


@posix
def test_agent_refuses_a_directory_that_holds_the_graphs_data(cli, tmp_path):
    flow = tmp_path / "ws" / "flows" / "default.vnf"
    data = flow / "graphs" / "g.vng" / "data"
    data.mkdir(parents=True)
    graph = types.SimpleNamespace(
        persist=types.SimpleNamespace(data_dir_path=data), flush_outputs=lambda: None, notify_node_updated=lambda n: None
    )

    def attempt(work, **props):
        node = make_agent(cli, work, **props)
        node.parent_graph = graph
        return run_agent(node, "anything", work)

    # The folder of working directories set to the workspace, and a project named after the flows folder
    got = attempt(tmp_path / "ws", working_directory="flows")
    assert got["text"] == [] and "the working directory" in got["error"][-1] and "holds this graph's data folder" in got["error"][-1]
    got = attempt(tmp_path, working_directory="ws", add_dirs="")
    assert "holds this graph's data folder" in got["error"][-1]
    got = attempt(tmp_path / "ws", working_directory="${data}/scratch", create_working_directory=True, add_dirs="${data}/../..")
    assert "the added directory" in got["error"][-1]
    # A folder of its own inside the data folder is fine
    got = attempt(tmp_path / "ws", working_directory="${data}/scratch", create_working_directory=True)
    assert got["error"] == [] and pathlib.Path(json.loads(got["text"][0])["cwd"]) == (data / "scratch").resolve()


@posix
def test_agent_adds_every_directory_a_pattern_matches(cli, work, tmp_path):
    graphs = tmp_path / "graphs"
    data = graphs / "desk.vng" / "data"
    for folder in ("desk.vng/data/rules", "proj_b.vng/data/notes", "proj_a.vng/data/notes", "proj_a.vng/data/jobs", "_template.vng/data/notes"):
        (graphs / folder).mkdir(parents=True)
    (graphs / "proj_c.vng" / "data").mkdir(parents=True)
    (graphs / "proj_c.vng" / "data" / "notes").write_text("a file, not a folder", encoding="utf-8")
    (work / "one" / "docs").mkdir(parents=True)
    node = make_agent(cli, work, add_dirs="${data}/rules, ${data}/../../proj_*.vng/data/notes, */docs, ${data}/../../none_*/x")
    node.parent_graph = types.SimpleNamespace(
        persist=types.SimpleNamespace(data_dir_path=data), flush_outputs=lambda: None, notify_node_updated=lambda n: None
    )
    argv = json.loads(run_agent(node, "anything", work)["text"][0])["argv"]
    added = [argv[i + 1] for i, arg in enumerate(argv) if arg == "--add-dir"]
    # What matches and is a directory, in order; what the pattern does not name stays out (jobs, the template)
    assert added == [
        str((data / "rules").resolve()),
        str((graphs / "proj_a.vng" / "data" / "notes").resolve()), str((graphs / "proj_b.vng" / "data" / "notes").resolve()),
        str((work / "one" / "docs").resolve()),
    ]

    node = make_agent(cli, work, add_dirs="*/../..")
    assert "goes up" in run_agent(node, "anything", work)["error"][-1]


@posix
def test_agent_needs_its_working_directory(cli, work):
    node = make_agent(cli, work, working_directory="not-there")
    got = run_agent(node, "anything", work)
    assert got["text"] == [] and "working directory does not exist" in got["error"][-1]
    node = make_agent(cli, work, working_directory="${data}/x")
    got = run_agent(node, "anything", work)
    assert "needs a graph with a data folder" in got["error"][-1]


@posix
def test_agent_refuses_a_directory_outside_the_root(cli, work):
    node = make_agent(cli, work, working_directory="../elsewhere")
    got = run_agent(node, "anything", work)
    assert got["text"] == [] and "outside the folder of WORK_ROOT" in got["error"][-1]


@posix
def test_agent_runs_in_the_directory_the_input_names_under_the_working_directory(cli, work):
    (work / "proj" / "jobs" / "j1").mkdir(parents=True)
    node = make_agent(cli, work)
    got = run_agent(node, "anything", work, directory="jobs/j1")
    assert pathlib.Path(json.loads(got["text"][0])["cwd"]) == (work / "proj" / "jobs" / "j1").resolve()
    # An empty name is the working directory itself again
    got = run_agent(node, "anything", work, directory="")
    assert pathlib.Path(json.loads(got["text"][0])["cwd"]) == (work / "proj").resolve()

    for outside in ("../elsewhere", "/etc", "jobs/../../proj2"):
        got = run_agent(make_agent(cli, work), "anything", work, directory=outside)
        assert got["text"] == [] and "is outside the working directory" in got["error"][-1]
    # A link out of the working directory is where it leads
    (work / "elsewhere").mkdir()
    (work / "proj" / "link").symlink_to(work / "elsewhere")
    got = run_agent(make_agent(cli, work), "anything", work, directory="link")
    assert got["text"] == [] and "is outside the working directory" in got["error"][-1]

    got = run_agent(make_agent(cli, work), "anything", work, directory="jobs/j2")
    assert "working directory does not exist" in got["error"][-1]
    got = run_agent(make_agent(cli, work, create_working_directory=True), "anything", work, directory="jobs/j2")
    assert pathlib.Path(json.loads(got["text"][0])["cwd"]) == (work / "proj" / "jobs" / "j2").resolve()


SLACK_READ = "mcp__claude_ai_Slack__slack_read_channel"


@posix
def test_agent_gets_the_users_mcp_tools_the_environment_value_lists(cli, work):
    node = make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", allowed_tools="Read(//docs/**)", setting_sources="none")
    got = run_agent(node, "look", work, extra_env={"MY_TOOLS": f"{SLACK_READ}, mcp__claude_ai_Box"})
    report = json.loads(got["text"][0])
    argv = report["argv"]
    # The user's servers are connected, only the listed tools run, definitions load on demand, the CLI waits for the servers
    assert "--strict-mcp-config" not in argv
    assert argv[argv.index("--allowedTools") + 1] == f"Read(//docs/**),{SLACK_READ},mcp__claude_ai_Box"
    assert argv[argv.index("--tools") + 1] == "Read,Grep,Glob,ToolSearch"
    assert report["waits"] == "0"
    # A server a rule names that gives no tools is said once, in the CLI's words
    assert got["progress"][0] == NOTE + "MCP servers without tools in this run: claude.ai Box (needs-auth)"

    # Without a value nothing changes: the servers stay unconnected, and the progress says why
    got = run_agent(make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", tools="none"), "look", work)
    report = json.loads(got["text"][0])
    assert "--strict-mcp-config" in report["argv"] and report["waits"] == ""
    assert report["argv"][report["argv"].index("--tools") + 1] == "" and "--allowedTools" not in report["argv"]
    assert got["progress"] == [
        NOTE + "No tools of the user's MCP servers in this run: the environment value MY_TOOLS is not set",
        "Looking at the files.", "Read: README.md",
    ]

    got = run_agent(make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", tools="none"), "look", work, extra_env={"MY_TOOLS": SLACK_READ})
    assert json.loads(got["text"][0])["argv"][json.loads(got["text"][0])["argv"].index("--tools") + 1] == "ToolSearch"


@posix
def test_agent_uses_only_the_named_tools_of_the_users_list(cli, work):
    named = f"{SLACK_READ},mcp__claude_ai_Slack__slack_read_thread"
    node = make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", user_mcp_tools_only=named, tools="none")
    listed = f"{SLACK_READ}, mcp__claude_ai_Slack__slack_send_message, mcp__claude_ai_Slack__*, mcp__claude_ai_Box"
    argv = json.loads(run_agent(node, "look", work, extra_env={"MY_TOOLS": listed})["text"][0])["argv"]
    # What else the owner listed (another tool, a pattern) is for other nodes
    assert argv[argv.index("--allowedTools") + 1] == SLACK_READ

    # None of the named tools in the value (or no value): the run does not start
    for value in ("mcp__claude_ai_Box", None):
        got = run_agent(make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", user_mcp_tools_only=named, tools="none"), "look", work,
                        extra_env={"MY_TOOLS": value} if value else None)
        assert got["text"] == [] and got["session"] == []
        assert "MY_TOOLS lists none of the tools this node uses" in got["error"][-1]


@posix
def test_agent_usage_counts_the_tool_calls_and_their_failures(cli, work):
    got = run_agent(make_agent(cli, work), "tools", work)
    usage = json.loads(got["usage"][-1])
    assert usage["tools"] == {"mcp__mail__search": [1, 1], "mcp__mail__get": [1, 0]}
    # What the failed call said, without a value the node keeps secret
    assert usage["tool_error"].startswith("mcp__mail__search: needs to be connected")
    assert "sk-secret-123" not in usage["tool_error"]
    # A run without failures says none
    assert "tool_error" not in json.loads(run_agent(make_agent(cli, work), "look", work)["usage"][-1])


@posix
@posix
def test_agent_usage_says_how_large_the_conversations_context_is(cli, work):
    got = run_agent(make_agent(cli, work), "context", work)
    usage = json.loads(got["usage"][-1])
    assert (usage["context_tokens"], usage["context_max_tokens"]) == (4000, 4000)


def test_agent_usage_says_the_accounts_limits_as_the_cli_last_said_them(cli, work):
    got = run_agent(make_agent(cli, work), "limit", work)
    limits = json.loads(got["usage"][-1])["limits"]
    # The refusal came last: its status and reset time stand
    assert limits["status"] == "rejected" and limits["resets_at"] == 1700000000 and limits["type"] == "five_hour"
    assert "hit your 5-hour limit" in got["error"][-1]
    # A run whose CLI says nothing of the limits gives none
    assert "limits" not in json.loads(run_agent(make_agent(cli, work), "look", work)["usage"][-1])


def test_the_limits_an_event_states():
    started = {"type": "rate_limit_event", "rate_limit_info": {"status": "allowed", "resetsAt": 5, "rateLimitType": "five_hour",
               "unifiedWindows": {"five_hour": {"utilization": 0.08, "resetsAt": 5, "status": "allowed"}}}}
    assert agent_nodes._limits_said(started) == {
        "status": "allowed", "resets_at": 5, "type": "five_hour", "windows": {"five_hour": {"utilization": 0.08, "resets_at": 5, "status": "allowed"}}}
    assert agent_nodes._limits_said({"type": "assistant", "message": {}}) == {}


@posix
def test_agent_refuses_what_would_undo_the_list_of_the_users_mcp_tools(cli, work):
    def refused(value=SLACK_READ, **props):
        got = run_agent(make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", **props), "look", work, extra_env={"MY_TOOLS": value})
        assert got["text"] == [] and got["session"] == []
        return got["error"][-1]

    # The value is the user's: it cannot give the agent a built-in tool
    assert "'Bash' is not a tool of an MCP server" in refused(f"{SLACK_READ},Bash")
    assert "'mcp__' is not a tool of an MCP server" in refused("mcp__")
    assert "permission_mode 'bypassPermissions' would run others" in refused(permission_mode="bypassPermissions")
    assert "permission_mode 'auto' would run others" in refused(permission_mode="auto")
    assert "the working directory's .mcp.json would be started" in refused(setting_sources="user,project")


@posix
def test_an_agent_that_runs_commands_unconfined_reads_the_settings_a_terminal_reads(cli, work):
    # Its shell runs the working directory's code anyway: the project's settings and servers are
    # what the CLI's own approval of them says, as in a terminal
    node = make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", tools="default", sandbox=False, setting_sources="user,project,local")
    argv = json.loads(run_agent(node, "look", work, extra_env={"MY_TOOLS": SLACK_READ})["text"][0])["argv"]
    assert argv[argv.index("--setting-sources") + 1] == "user,project,local"
    assert "--strict-mcp-config" not in argv

    # In the sandbox the same run is confined: the directory's servers would undo it
    node = make_agent(cli, work, user_mcp_tools_env="MY_TOOLS", tools="default", sandbox=True, setting_sources="user,project,local")
    got = run_agent(node, "look", work, extra_env={"MY_TOOLS": SLACK_READ})
    assert "in a confined run: the working directory's .mcp.json would be started" in got["error"][-1]


def test_unusable_servers_are_those_the_rules_name_and_the_cli_does_not_connect():
    event = {"mcp_servers": [
        {"name": "claude.ai Slack", "status": "connected"}, {"name": "claude.ai Google Drive", "status": "failed"},
        {"name": "claude.ai Gmail", "status": "needs-auth"}, {"name": "cached", "status": "pending"},
    ]}
    rules = ["mcp__claude_ai_Slack__slack_read_channel", "mcp__claude_ai_Google_Drive__search_files",
             "mcp__claude_ai_Google_Drive__read_file_content", "mcp__cached", "mcp__gone__tool"]
    assert unusable_servers(event, rules) == ["claude.ai Google Drive (failed)", "gone (not there)"]
    assert unusable_servers({}, ["mcp__a__b"]) == ["a (not there)"]


def test_listed_servers_reads_the_clis_list():
    out = "Checking MCP server health…\n\nclaude.ai Slack: https://x/y - ✔ Connected\nfiles: npx -y s - x: /tmp - ! Needs authentication\nNo servers\n"
    assert listed_servers(out) == [
        {"name": "claude.ai Slack", "state": "connected"}, {"name": "files", "state": "needs authentication"},
    ]
    assert listed_servers("") == []


@posix
def run_asking(node, prompt, work, answer_with=None, extra_env=None):
    """One run that asks; ``answer_with(question)`` gives the answer (None: no answer)."""

    async def run():
        with environment.using({"WORK_ROOT": str(work), "AGENT_KEY": "sk-asking-secret", **(extra_env or {})}):
            node._do_activate()
            got = outputs_of(node)
            asked = []

            def on_ask(values):
                question = json.loads(str(values[0][0]))
                asked.append(question)
                if question.get("state") == "open" and answer_with is not None:
                    reply = answer_with(question)
                    if reply is not None:
                        node.inputs["answer"].dispatch(text(json.dumps({"id": "someone-else", "allow": True})))  # not this node's
                        node.inputs["answer"].dispatch(text(json.dumps({"id": question["id"], **reply})))

            node.outputs["ask"].subscribe(id(asked), on_ask)
            node.inputs["run"].dispatch(text(prompt))
            await until(lambda: got["outcome"], seconds=10)
            node._do_finalize()
            return got, asked

    return asyncio.run(run())


DRIVE_CREATE = "mcp__claude_ai_Google_Drive__create_file"


@posix
def test_agent_asks_about_a_call_that_needs_permission_and_the_answer_decides(cli, work):
    def make_asking(**props):
        return make_agent(cli, work, ask=True, user_mcp_tools_env="MY_TOOLS", setting_sources="none", **props)

    tools = {"MY_TOOLS": "mcp__claude_ai_Google_Drive__search_files"}
    got, asked = run_asking(make_asking(), f"askcall {DRIVE_CREATE}", work, lambda q: {"allow": True}, tools)
    report = json.loads(got["text"][0])
    assert report["answer"] == {"behavior": "allow", "updatedInput": {"title": "report.md", "parentId": "F1"}}
    (question,) = asked
    assert question["tool"] == DRIVE_CREATE and question["input"] == {"title": "report.md", "parentId": "F1"}
    assert question["node"] == "a" and question["session"] == got["session"][0]
    argv = report["argv"]
    assert argv[argv.index("--permission-prompt-tool") + 1] == "mcp__nonoha_ask__ask"
    assert argv[argv.index("--disallowedTools") + 1] == "mcp__nonoha_ask__ask"  # the agent cannot call it itself
    assert report["idle"] == ""  # a question waits less than the CLI's own limit for a local server
    # The configuration is on the command line, not in a file another agent could rewrite
    assert any(c.lstrip().startswith("{") and "nonoha_ask" in c for c in report["configs"])

    got, asked = run_asking(make_asking(), f"askcall {DRIVE_CREATE}", work, lambda q: {"allow": False, "message": "Not that folder."}, tools)
    assert json.loads(got["text"][0])["answer"] == {"behavior": "deny", "message": "Not that folder."}


@posix
def test_agent_refuses_what_nobody_answers_and_tools_of_servers_it_was_not_given(cli, work):
    tools = {"MY_TOOLS": "mcp__claude_ai_Google_Drive__search_files"}
    node = make_agent(cli, work, ask=True, ask_timeout_s=0.3, user_mcp_tools_env="MY_TOOLS", setting_sources="none")
    # (the no-answer refusal says not to retry)
    got, asked = run_asking(node, f"askcall {DRIVE_CREATE}", work, None, tools)
    assert json.loads(got["text"][0])["answer"]["behavior"] == "deny"
    assert [q["state"] for q in asked] == ["open", "closed"] and asked[1]["why"] == "no answer in time"

    # Slack was not given to this agent: refused at once, nobody is asked
    node = make_agent(cli, work, ask=True, user_mcp_tools_env="MY_TOOLS", setting_sources="none")
    got, asked = run_asking(node, "askcall mcp__claude_ai_Slack__slack_send_message", work, lambda q: {"allow": True}, tools)
    answer = json.loads(got["text"][0])["answer"]
    assert answer["behavior"] == "deny" and "not one this agent was given" in answer["message"] and asked == []

    # A built-in tool is not one to ask about by default: refused by the node, nobody is asked
    node = make_agent(cli, work, ask=True, setting_sources="none")
    got, asked = run_asking(node, "askcall Edit", work, lambda q: {"allow": True})
    answer = json.loads(got["text"][0])["answer"]
    assert asked == [] and answer["behavior"] == "deny" and "not one this agent may ask about" in answer["message"]
    # ... unless 'ask_tools' names it
    node = make_agent(cli, work, ask=True, ask_tools="mcp__*, Edit", setting_sources="none")
    got, asked = run_asking(node, "askcall Edit", work, lambda q: {"allow": False})
    assert [q["tool"] for q in asked] == ["Edit"]


@posix
def test_an_agent_with_all_the_users_servers_asks_about_their_tools_and_runs_the_allowed_ones(cli, work):
    """'user_servers': whichever servers the user connected, nothing listed. The CLI's servers are given (Slack is in
    the fake CLI's 'init'), a server it did not connect is not (Drive), and what 'allowed_tools' names runs unasked."""
    def make_all(**props):
        return make_agent(cli, work, ask=True, user_servers=True, setting_sources="none", **props)

    report = json.loads(run_agent(make_all(allowed_tools=SLACK_READ, tools="none"), "look", work)["text"][0])
    argv = report["argv"]
    assert "--strict-mcp-config" not in argv and report["waits"] == "0"
    assert argv[argv.index("--tools") + 1] == "ToolSearch"
    assert argv[argv.index("--allowedTools") + 1] == SLACK_READ

    got, asked = run_asking(make_all(), "askcall mcp__claude_ai_Slack__slack_send_message", work, lambda q: {"allow": False})
    assert [q["tool"] for q in asked] == ["mcp__claude_ai_Slack__slack_send_message"]
    got, asked = run_asking(make_all(), f"askcall {DRIVE_CREATE}", work, lambda q: {"allow": True})
    answer = json.loads(got["text"][0])["answer"]
    assert asked == [] and answer["behavior"] == "deny" and "not one this agent was given" in answer["message"]

    # A server named only in 'allowed_tools' that the CLI does not connect is said, as with a list
    got = run_agent(make_agent(cli, work, user_servers=True, allowed_tools="mcp__claude_ai_Box__search", tools="none",
                               setting_sources="none"), "look", work)
    assert got["progress"][0] == NOTE + "MCP servers without tools in this run: claude.ai Box (needs-auth)"


@posix
def test_all_the_users_servers_are_refused_where_they_would_run_unasked_or_start_the_directorys(cli, work):
    def refused(**props):
        got = run_agent(make_agent(cli, work, user_servers=True, **props), "look", work)
        assert got["text"] == [] and got["session"] == []
        return got["error"][-1]

    assert "permission_mode 'bypassPermissions' would run their tools unasked" in refused(permission_mode="bypassPermissions")
    assert "the working directory's .mcp.json would be started" in refused(setting_sources="user,project")


@posix
def test_claude_in_chrome_is_asked_for_and_its_tools_are_given(cli, work):
    report = json.loads(run_agent(make_agent(cli, work, chrome=True), "look", work)["text"][0])
    assert "--chrome" in report["argv"] and "--strict-mcp-config" in report["argv"]
    assert "--chrome" not in json.loads(run_agent(make_agent(cli, work), "look", work)["text"][0])["argv"]
    # Its tools may be asked about though no list names the server
    got, asked = run_asking(make_agent(cli, work, ask=True, chrome=True, setting_sources="none"),
                            "askcall mcp__claude-in-chrome__computer", work, lambda q: {"allow": False})
    assert [q["tool"] for q in asked] == ["mcp__claude-in-chrome__computer"]


@posix
def test_runs_that_use_chrome_take_turns_and_wait_without_their_time_running(cli, work):
    """One Chrome for the engine: a second run waits for the first to end, then starts with all of its time."""
    holder = make_agent(cli, work, "holder", chrome=True)
    second = make_agent(cli, work, "second", chrome=True, timeout_s=0.5)
    other = make_agent(cli, work, "other")  # no Chrome: it never waits

    async def run():
        with environment.using({"WORK_ROOT": str(work), "AGENT_KEY": "sk-secret-123"}):
            got = {}
            for node in (holder, second, other):
                node._do_activate()
                got[node.name] = outputs_of(node)
            holder.inputs["run"].dispatch(text("sleep long"))
            await asyncio.sleep(0.3)
            second.inputs["run"].dispatch(text("look"))
            other.inputs["run"].dispatch(text("look"))
            await until(lambda: got["other"]["outcome"])
            await asyncio.sleep(1.0)  # longer than the second's time: it has not started, so it has not run out
            waited = (list(got["second"]["text"]), list(got["second"]["progress"]), list(got["second"]["error"]))
            holder.inputs["cancel"].dispatch(TRUE)
            await until(lambda: got["second"]["outcome"])
            for node in (holder, second, other):
                node._do_finalize()
            return got, waited

    got, (text_then, progress_then, errors_then) = asyncio.run(run())
    assert text_then == [] and errors_then == [] and NOTE + "Waits for the run before it that uses Chrome to end" in progress_then
    assert got["other"]["text"] and "uses Chrome" not in " ".join(got["other"]["progress"])
    assert json.loads(got["second"]["text"][0])["prompt"] == "look" and got["second"]["error"] == []
    assert NOTE + "Chrome is free: the run starts" in got["second"]["progress"]


@posix
def test_a_run_cancelled_while_it_waits_for_chrome_ends_at_once_and_never_starts(cli, work):
    holder = make_agent(cli, work, "holder", chrome=True)
    waiting = make_agent(cli, work, "waiting", chrome=True)

    async def run():
        with environment.using({"WORK_ROOT": str(work), "AGENT_KEY": "sk-secret-123"}):
            got = {}
            for node in (holder, waiting):
                node._do_activate()
                got[node.name] = outputs_of(node)
            holder.inputs["run"].dispatch(text("sleep long"))
            await asyncio.sleep(0.3)
            waiting.inputs["run"].dispatch(text("look"))
            waiting.inputs["cancel"].dispatch(TRUE)
            await until(lambda: got["waiting"]["outcome"])
            still = holder._run is not None
            holder.inputs["cancel"].dispatch(TRUE)
            await until(lambda: got["holder"]["outcome"])
            for node in (holder, waiting):
                node._do_finalize()
            return got, still

    got, still = asyncio.run(run())
    assert got["waiting"]["text"] == [] and still  # it ended, and the run that has Chrome went on
    from genai_nodes import agent_nodes
    assert agent_nodes._CHROME_RUNS == []


CALLER = {"ask": True, "ask_any_server": True, "tools": "none", "setting_sources": "none", "permission_mode": "default"}


@posix
def test_an_agent_that_asks_about_any_server_has_the_users_servers_and_every_call_asked(cli, work):
    # Slack was given to nobody: with ask_any_server the question goes to whoever answers, who decides it
    got, asked = run_asking(make_agent(cli, work, **CALLER), "askcall mcp__claude_ai_Slack__slack_send_message", work, lambda q: {"allow": False})
    report = json.loads(got["text"][0])
    assert [q["tool"] for q in asked] == ["mcp__claude_ai_Slack__slack_send_message"]
    assert report["answer"]["behavior"] == "deny"
    # The user's servers are connected, the CLI waits for them, definitions load on demand; nothing runs unasked
    report = json.loads(run_agent(make_agent(cli, work, **CALLER), "look", work)["text"][0])
    argv = report["argv"]
    assert "--strict-mcp-config" not in argv and report["waits"] == "0"
    assert argv[argv.index("--tools") + 1] == "ToolSearch" and "--allowedTools" not in argv
    # A built-in tool is still not one to ask about
    got, asked = run_asking(make_agent(cli, work, **CALLER), "askcall Edit", work, lambda q: {"allow": True})
    assert asked == [] and json.loads(got["text"][0])["answer"]["behavior"] == "deny"


@posix
def test_asking_about_any_server_needs_an_agent_with_nothing_of_its_own(cli, work):
    for wrong, said in (
        ({"ask": False}, "'ask' on"), ({"tools": "Read"}, "'tools' none"), ({"allowed_tools": "mcp__x__y"}, "no 'allowed_tools'"),
        ({"user_mcp_tools_env": "MY_TOOLS"}, "no 'user_mcp_tools_env'"), ({"setting_sources": "user"}, "'setting_sources' none"),
        ({"permission_mode": "bypassPermissions"}, "a permission mode that asks"),
        ({"settings": json.dumps({"permissions": {"allow": ["mcp__x__y"]}})}, "'settings' with nothing but permissions.deny"),
    ):
        got = run_agent(make_agent(cli, work, **{**CALLER, **wrong}), "look", work)
        assert got["text"] == [] and "ask_any_server needs" in got["error"][-1] and said in got["error"][-1], wrong


@posix
def test_asking_is_refused_where_it_cannot_work(cli, work):
    got = run_agent(make_agent(cli, work, ask=True, ask_timeout_s=2000.0, timeout_s=1800.0), "look", work)
    assert got["text"] == [] and "shorter than timeout_s" in got["error"][-1]
    # Commands outside the sandbox: asked all the same (it holds back the agent's own calls)
    got = run_agent(make_agent(cli, work, ask=True, tools="Read,Bash", sandbox=False), "look", work)
    assert got["error"] == []


@posix
def test_the_sandbox_is_asked_for_only_when_commands_run(cli, work):
    for tools, sandboxed in (("Read,Grep", False), ("none", False), ("Read,Bash", True), ("default", True)):
        argv = json.loads(run_agent(make_agent(cli, work, tools=tools, sandbox=True), "look", work)["text"][0])["argv"]
        settings = json.loads(argv[argv.index("--settings") + 1]) if "--settings" in argv else {}
        assert ("sandbox" in settings) is sandboxed, tools


@posix
def test_a_machines_mcp_configuration_is_a_file_or_the_json_itself(cli, work, tmp_path):
    servers = '{"mcpServers": {"browser": {"command": "npx", "args": ["-y", "some-browser-mcp"]}}}'
    node = make_agent(cli, work, mcp_config_env="MY_SERVERS")
    argv = json.loads(run_agent(node, "look", work, extra_env={"MY_SERVERS": servers})["text"][0])["argv"]
    assert argv[argv.index("--mcp-config") + 1] == servers
    assert node._given_servers([], servers) == ("browser",)
    file = tmp_path / "servers.json"
    file.write_text(servers, encoding="utf-8")
    assert node._given_servers([], str(file)) == ("browser",)


def test_a_forged_answer_is_refused_by_the_server(tmp_path):
    """Another listener on the address cannot allow a call: the server checks the run's signature."""
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def forge():
        conn, _ = listener.accept()
        conn.makefile("r").readline()
        conn.sendall(b'{"allow": true, "mac": "0000"}\n')
        conn.close()

    threading.Thread(target=forge, daemon=True).start()
    server = pathlib.Path(__file__).parents[1] / "genai_nodes" / "ask_server.py"
    requests = "\n".join([
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ask", "arguments": {"tool_name": "Edit", "input": {}, "tool_use_id": "t"}}}),
    ]) + "\n"
    proc = subprocess.Popen([sys.executable, "-I", str(server)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            env={**os.environ, "NONOHA_ASK_ADDRESS": f"127.0.0.1:{listener.getsockname()[1]}", "NONOHA_ASK_TOKEN": "tok"})
    proc.stdin.write(requests)
    proc.stdin.flush()
    answer = None
    for line in proc.stdout:
        reply = json.loads(line)
        if reply.get("id") == 2:
            answer = json.loads(reply["result"]["content"][0]["text"])
            break
    proc.stdin.close()
    proc.wait(timeout=5)
    listener.close()
    assert answer["behavior"] == "deny"


@posix
def test_the_machines_mcp_configuration_is_optional_and_its_servers_are_given(cli, work, tmp_path):
    config = tmp_path / "browser.json"
    config.write_text(json.dumps({"mcpServers": {"browser": {"command": "/bin/true"}}}), encoding="utf-8")
    node = make_agent(cli, work, ask=True, mcp_config_env="MY_MCP")
    got, asked = run_asking(node, "askcall mcp__browser__browser_click", work, lambda q: {"allow": True}, {"MY_MCP": str(config)})
    report = json.loads(got["text"][0])
    assert report["answer"]["behavior"] == "allow" and [q["tool"] for q in asked] == ["mcp__browser__browser_click"]
    assert str(config) in report["configs"]

    # Named but not set on this machine: no such servers, and no error
    got = run_agent(make_agent(cli, work, mcp_config_env="MY_MCP"), "look", work)
    assert got["error"] == [] and "--mcp-config" not in json.loads(got["text"][0])["argv"]


@posix
def test_agent_gets_this_machines_folders_in_front_of_the_path(cli, work, monkeypatch):
    folder = str(pathlib.Path(cli).parent)
    # As an engine started through its virtual environment has it: that environment's folder first
    scripts = sysconfig.get_path("scripts")
    monkeypatch.setenv("PATH", os.pathsep.join([scripts, "/usr/bin", "/bin"]))
    engine_path = os.pathsep.join(["/usr/bin", "/bin"]) if sys.prefix != sys.base_prefix else os.environ["PATH"]
    # No value: the child looks programs up where the engine does, but not in the engine's own environment
    assert json.loads(run_agent(make_agent(cli, work), "anything", work)["text"][0])["path"] == engine_path

    # The CLI is named, not placed, in the graph: the machine's value says where programs are
    node = make_agent("fakeagent", work)
    # A relative folder would be looked up from the working directory, where the agent writes: left out
    got = run_agent(node, "anything", work, extra_env={"AGENT_PATH": os.pathsep.join([folder, "bin", ".", "/opt/tools/bin"])})
    report = json.loads(got["text"][0])
    assert got["error"] == [] and report["prompt"] == "anything"
    # What the CLI runs is looked up in the same folders, then where the engine looks
    assert report["path"] == os.pathsep.join([folder, "/opt/tools/bin", engine_path])
    assert "AGENT_PATH" not in report["env"]  # read by the node: the child gets PATH

    monkeypatch.setenv("HOME", folder)
    got = run_agent(make_agent("fakeagent", work, path_env="MY_TOOLS"), "anything", work, extra_env={"MY_TOOLS": "~"})
    assert json.loads(got["text"][0])["path"] == os.pathsep.join([folder, engine_path])


@posix
def test_agent_says_what_to_set_when_the_cli_is_not_found(cli, work):
    got = run_agent(make_agent("fakeagent", work), "anything", work)
    assert got["text"] == [] and got["session"] == []  # refused before a run starts
    assert "'fakeagent' was not found on the PATH the agent gets" in got["error"][-1]
    assert "set the environment value AGENT_PATH to the PATH of a terminal" in got["error"][-1]

    got = run_agent(make_agent("fakeagent", work), "anything", work, extra_env={"AGENT_PATH": "/opt/tools/bin"})
    assert got["text"] == [] and "add its folder to the environment value AGENT_PATH" in got["error"][-1]

    got = run_agent(make_agent("fakeagent", work, path_env=""), "anything", work, extra_env={"AGENT_PATH": str(pathlib.Path(cli).parent)})
    assert got["text"] == [] and "in 'path_env'" in got["error"][-1]  # no value is read: the name was taken away


def check_agent(node, work, extra_env=None, answers=1):
    """One 'check'; returns what 'status' said last, after that many answers."""

    async def run():
        with environment.using({"WORK_ROOT": str(work), **(extra_env or {})}):
            node._do_activate()
            got = outputs_of(node)
            node.inputs["check"].dispatch(TRUE)
            await until(lambda: len(got["status"]) >= answers)
            await asyncio.sleep(0.05)  # nothing more is said
            node._do_finalize()
            return got

    got = asyncio.run(run())
    assert got["outcome"] == [] and got["session"] == []  # no run was started
    assert len(got["status"]) == answers
    return json.loads(got["status"][-1])


@posix
def test_agent_check_says_whether_the_cli_is_there_without_a_run(cli, work):
    folder = str(pathlib.Path(cli).parent)
    assert check_agent(make_agent("fakeagent", work), work, {"AGENT_PATH": folder}) == {
        "found": True, "command": f"{folder}/fakeagent", "version": "9.9.9 (Fake Agent)",
    }
    status = check_agent(make_agent("fakeagent", work), work)
    assert status["found"] is False and "set the environment value AGENT_PATH" in status["error"]

    # A file that is there but does not answer: found, with why it gave no version
    broken = pathlib.Path(folder) / "broken"
    broken.write_text("#!/bin/sh\necho 'no interpreter here' >&2\nexit 127\n", encoding="utf-8")
    broken.chmod(broken.stat().st_mode | stat.S_IXUSR)
    status = check_agent(make_agent(str(broken), work), work)
    assert status["found"] is True and status["version"] == "" and "code 127: no interpreter here" in status["error"]


@posix
def test_agent_check_lists_the_users_mcp_servers_when_the_node_names_their_tools(cli, work):
    # Two answers: the CLI at once, then once more with the servers it took the time to list
    status = check_agent(make_agent(cli, work, user_mcp_tools_env="MY_TOOLS"), work, {"MY_TOOLS": SLACK_READ}, answers=2)
    assert status["version"] == "9.9.9 (Fake Agent)" and status["user_mcp_tools"] == [SLACK_READ]
    assert status["servers"] == [
        {"name": "claude.ai Slack", "state": "connected"}, {"name": "claude.ai Box", "state": "needs authentication"},
        {"name": "files", "state": "failed to connect"},
    ]
    assert "servers" not in check_agent(make_agent(cli, work), work)  # not asked for: the CLI is not made to start servers
    status = check_agent(make_agent(cli, work, user_mcp_tools_env="MY_TOOLS"), work, {"AGENT_KEY": "no-list"}, answers=2)
    assert status["found"] is True and "servers" not in status and "code 1: not signed in" in status["servers_error"]
    assert status["user_mcp_tools"] == []
    # A value a run would refuse is said, not hidden
    status = check_agent(make_agent(cli, work, user_mcp_tools_env="MY_TOOLS"), work, {"MY_TOOLS": "Bash"}, answers=2)
    assert "'Bash' is not a tool of an MCP server" in status["user_mcp_tools_error"] and "user_mcp_tools" not in status
    # A node with all of the user's servers lists them too (it names no tools)
    status = check_agent(make_agent(cli, work, user_servers=True), work, answers=2)
    assert [server["name"] for server in status["servers"]] == ["claude.ai Slack", "claude.ai Box", "files"]
    assert "user_mcp_tools" not in status


def test_agent_declares_the_value_for_this_machines_folders():
    assert "AGENT_PATH" in [doc.name for doc in AgentTaskNode.describe({}).env]
    assert [doc.name for doc in AgentTaskNode.describe({"path_env": "MY_TOOLS", "pass_env": ""}).env] == ["MY_TOOLS"]
    assert AgentTaskNode.describe({"path_env": "", "pass_env": ""}).env == ()
    assert [doc.name for doc in AgentTaskNode.describe({"path_env": "", "pass_env": "", "user_mcp_tools_env": "MY_TOOLS"}).env] == ["MY_TOOLS"]


@posix
def test_agent_reports_failures_without_the_key(cli, work):
    node = make_agent(cli, work)
    got = run_agent(node, "fail now", work)
    assert got["text"] == [] and len(got["session"]) == 1 and len(got["outcome"]) == 1
    assert "code 3" in got["error"][-1] and "something broke" in got["error"][-1]

    node = make_agent(cli, work)
    got = run_agent(node, "refuse this", work)
    assert got["text"] == [] and got["error"] == ["budget reached"]
    assert json.loads(got["usage"][0])["turns"] == 9  # what the failed run cost is still reported


@posix
def test_agent_says_why_a_run_ended_before_its_first_turn(cli, work):
    """A conversation to go on with that is not there (another machine): the CLI says why in the result's 'errors',
    and the error carries it, where a caller looks for it to start anew (a 'fresh_on')."""
    node = make_agent(cli, work)
    got = run_agent(node, "go on", work, session="gone")
    assert got["text"] == [] and len(got["session"]) == 1 and len(got["outcome"]) == 1
    assert got["error"] == ["error_during_execution: No conversation found with session ID: gone"]
    usage = json.loads(got["usage"][0])
    assert usage["session"] == "gone" and usage["cost_usd"] == 0 and usage["models"] == []

    # A result that says nothing of why: what the CLI said on stderr
    node = make_agent(cli, work)
    got = run_agent(node, "bare", work)
    assert got["error"] == ["error_during_execution: the reason, on stderr"]


@pytest.mark.skipif(os.environ.get("GENAI_REAL_CLI") != "1", reason="runs the real agent CLI: set GENAI_REAL_CLI=1")
def test_the_real_cli_says_a_conversation_is_not_there_as_callers_look_for_it(work):
    """The installed CLI, asked to go on with a conversation that is not there, says so in words a caller's 'fresh_on'
    finds ((?i)no conversation found). Run it when the CLI's version changes. No model is called: it costs nothing."""
    import re
    import shutil
    import uuid

    command = shutil.which("claude")
    if command is None:
        pytest.skip("the agent CLI 'claude' is not on the PATH")
    node = make_agent(command, work)
    got = run_agent(node, "hello", work, session=str(uuid.uuid4()))
    assert got["text"] == [] and got["error"]
    assert re.search(r"(?i)no conversation found", got["error"][-1]), got["error"][-1]
    assert json.loads(got["usage"][0])["cost_usd"] == 0


@posix
def test_agent_one_run_at_a_time_and_cancel(cli, work):
    async def interfere(node, got):
        await until(lambda: got["session"])
        await asyncio.sleep(0.3)  # the child has installed its signal handler
        node.inputs["run"].dispatch(text("sleep long"))
        assert "in progress" in got["error"][-1]  # the run asked for meanwhile is refused: its own outcome
        node.inputs["cancel"].dispatch(TRUE)
        await until(lambda: len(got["outcome"]) == 2)

    node = make_agent(cli, work)
    got = run_agent(node, "sleep long", work, wait=interfere)
    assert got["text"] == [] and got["error"][-1] == "cancelled" and len(got["session"]) == 1 and len(got["outcome"]) == 2


@posix
def test_agent_cancel_then_trigger_runs_when_the_cancelled_run_has_ended(cli, work):
    async def replace(node, got):
        await until(lambda: got["session"])
        await asyncio.sleep(0.3)  # the child has installed its signal handler
        node.inputs["cancel"].dispatch(TRUE)
        node.inputs["run"].dispatch(text("the next one"))  # e.g. the same job sent again: not refused
        await until(lambda: got["text"])

    node = make_agent(cli, work)
    got = run_agent(node, "sleep long", work, wait=replace)
    # The cancelled run says nothing more (no outcome): the one outcome is the next run's
    assert got["error"] == [] and [json.loads(t)["prompt"] for t in got["text"]] == ["the next one"]
    assert len(got["outcome"]) == 1 and len(got["usage"]) == 1


@posix
def test_agent_a_second_cancel_drops_the_run_asked_for(cli, work):
    async def change_mind(node, got):
        await until(lambda: got["session"])
        await asyncio.sleep(0.3)
        node.inputs["cancel"].dispatch(TRUE)
        node.inputs["run"].dispatch(text("sleep long"))
        node.inputs["cancel"].dispatch(TRUE)

    node = make_agent(cli, work)
    got = run_agent(node, "sleep long", work, wait=change_mind)
    assert got["text"] == [] and got["error"] == ["cancelled"] and len(got["session"]) == 1 and len(got["outcome"]) == 1


@posix
def test_agent_a_run_asked_for_by_whoever_got_the_outcome_starts(cli, work):
    node = make_agent(cli, work)
    asked = []

    def next_run(values):
        # As a step that hands over the next job while it reads the answer: the next run starts inside the dispatch
        if not asked:
            asked.append(True)
            node.inputs["run"].dispatch(text("second"))

    node.outputs["outcome"].subscribe(id(asked), next_run)

    async def second(node, got):
        await until(lambda: len(got["outcome"]) == 2)

    got = run_agent(node, "first", work, wait=second)
    assert [json.loads(t)["prompt"] for t in got["text"]] == ["first", "second"]
    assert len(got["session"]) == 2 and got["error"] == []


@posix
def test_agent_timeout_stops_the_run(cli, work):
    node = make_agent(cli, work, timeout_s=0.5)
    started = time.monotonic()
    got = run_agent(node, "sleep long", work)
    assert "timed out after" in got["error"][-1] and time.monotonic() - started < 10


def in_a_graph_with_data(node, tmp_path) -> pathlib.Path:
    """Give the node a graph with a data folder; returns where the children's records are kept."""
    data = tmp_path / "graphs" / "g.vng" / "data"
    data.mkdir(parents=True, exist_ok=True)
    node.parent_graph = types.SimpleNamespace(
        persist=types.SimpleNamespace(data_dir_path=data), flush_outputs=lambda: None, notify_node_updated=lambda n: None
    )
    return data / agent_nodes._LEFTOVER_FILE


def recorded(records: pathlib.Path) -> dict:
    return json.loads(records.read_text(encoding="utf-8")) if records.exists() else {}


def is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@posix
def test_the_node_has_ended_when_its_child_has_left_and_the_one_after_it_finds_nothing_left(cli, work, tmp_path, monkeypatch):
    """finalize() only tells the child to stop; wait_finalized() returns when it
    has finished its turn and left. So the node that runs next under the name
    (the graph was given another definition) ends nothing."""
    ended_as_leftover: list[int] = []
    monkeypatch.setattr(agent_nodes, "end_leftover", lambda pid, started: ended_as_leftover.append(pid) or False)

    async def run():
        with environment.using({"WORK_ROOT": str(work)}):
            node = make_agent(cli, work)
            records = in_a_graph_with_data(node, tmp_path)
            node._do_activate()
            session = collect(node.outputs["session"])
            node.inputs["run"].dispatch(text("sleep long"))
            await until(lambda: isinstance(recorded(records).get("a", {}).get("pid"), int))
            pid = recorded(records)["a"]["pid"]
            await asyncio.sleep(0.3)  # the child has installed its signal handler

            node._do_finalize()
            at_finalize = (is_running(pid), "a" in recorded(records))
            await node.wait_finalized()
            at_end = (is_running(pid), recorded(records), (work / "proj" / "finished_its_turn").exists())

            after = make_agent(cli, work)
            in_a_graph_with_data(after, tmp_path)
            after._do_activate()
            started_to_end_something = after._leftover is not None
            after._do_finalize()
            await after.wait_finalized()
            return bool(session), at_finalize, at_end, started_to_end_something

    ran, at_finalize, at_end, started_to_end_something = asyncio.run(run())
    assert ran and at_finalize == (True, True)  # finalize did not wait: the child still runs, its record is there
    assert at_end == (False, {}, True)  # it left by itself, having finished its turn
    assert not started_to_end_something and ended_as_leftover == []


@posix
def test_a_child_an_engine_that_was_killed_left_is_ended_off_the_event_loop_before_the_next_run(cli, work, tmp_path, monkeypatch):
    main_thread = threading.current_thread()
    happened: list[str] = []
    end_leftover_now = agent_nodes.end_leftover

    def end_slowly(pid, started):
        happened.append("off the event loop" if threading.current_thread() is not main_thread else "on the event loop")
        time.sleep(0.3)
        ended = end_leftover_now(pid, started)
        happened.append("the left child is ended")
        return ended

    monkeypatch.setattr(agent_nodes, "end_leftover", end_slowly)
    left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)

    async def run():
        with environment.using({"WORK_ROOT": str(work), "AGENT_KEY": "sk-secret-123"}):
            node = make_agent(cli, work)
            records = in_a_graph_with_data(node, tmp_path)
            records.write_text(json.dumps({"a": {"pid": left.pid, "started": process_start(left.pid)}}), encoding="utf-8")
            got = outputs_of(node)
            node.outputs["text"].subscribe(1, lambda values: happened.append("the run's child answered"))

            began = time.monotonic()
            node._do_activate()
            node.inputs["run"].dispatch(text("anything"))  # asked for at once, as when a graph starts
            took = time.monotonic() - began
            at_once = (len(got["outcome"]), len(got["session"]))
            await until(lambda: got["outcome"])
            at_end = recorded(records)
            node._do_finalize()
            await node.wait_finalized()
            return took, at_once, got["error"], at_end

    try:
        took, at_once, errors, at_end = asyncio.run(run())
        assert left.wait(10) != 0  # ended
    finally:
        left.kill()
    assert took < 0.25  # activate did not wait for the OS
    assert at_once == (0, 1) and errors == []  # the run is under way as any other
    assert happened == ["off the event loop", "the left child is ended", "the run's child answered"]
    assert at_end == {}


@posix
def test_a_record_of_a_child_that_is_gone_is_taken_back(cli, work, tmp_path):
    gone = subprocess.Popen([sys.executable, "-c", "pass"])
    gone.wait()

    async def run():
        node = make_agent(cli, work)
        records = in_a_graph_with_data(node, tmp_path)
        records.write_text(json.dumps({
            "a": {"pid": gone.pid, "started": "Thu Jan  1 00:00:00 1970"}, "other": {"pid": None, "started": ""},
        }), encoding="utf-8")
        node._do_activate()
        await until(lambda: "a" not in recorded(records))
        node._do_finalize()
        await node.wait_finalized()
        return recorded(records)

    assert asyncio.run(run()) == {"other": {"pid": None, "started": ""}}  # another node's record is its own


def test_an_agent_keeps_no_memory_of_its_own_outside_its_driver():
    """ai_desk 2026-12-20: a rule the owner gave was written to the CLI's memory of one work folder, which nothing else
    read. The CLI's own memory is off in every agent's environment."""
    env, _ = AgentTaskNode("a")._child_env()
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    env, _ = AgentTaskNode("b")._child_env(user_servers=True)
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and env["MCP_CONNECTION_NONBLOCKING"] == "0"


def test_agent_needs_its_settings_to_be_an_object():
    node = AgentTaskNode("a")
    with pytest.raises(ValueError):
        node.set_properties({"settings": "[1, 2]"})
    with pytest.raises(ValueError):
        node.set_properties({"timeout_s": -1.0})


def test_progress_lines_are_short_and_single_line():
    event = {"type": "assistant", "message": {"content": [{"type": "text", "text": "a\n" * 400}]}}
    (line,) = progress_lines(event)
    assert len(line) == 300 and "\n" not in line
    assert progress_lines({"type": "user"}) == []


@posix
def test_leftover_is_ended_only_when_it_is_that_child():
    assert end_leftover(os.getpid(), "") is False
    assert end_leftover(os.getpid(), "Thu Jan  1 00:00:00 1970") is False  # this pid, but another process
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        started = process_start(child.pid)
        assert started and end_leftover(child.pid, started) is True
        assert child.wait(10) != 0
    finally:
        child.kill()


def test_settings_placeholders_take_the_rule_form_in_permission_rules():
    places = {"${data}": pathlib.PureWindowsPath(r"C:\ws\flows\default.vnf\graphs\proj_a.vng\data"), "${cwd}": None}
    filled = agent_nodes._filled_settings(
        {"permissions": {"allow": ["Edit(/${data}/plan/**)"], "additionalDirectories": ["${data}"]}, "env": {"DATA": "${data}"}},
        places,
    )
    # A rule names the folder as the CLI's rules do; elsewhere the folder is the Windows path
    assert filled["permissions"]["allow"] == ["Edit(//c/ws/flows/default.vnf/graphs/proj_a.vng/data/plan/**)"]
    assert filled["permissions"]["additionalDirectories"] == [r"C:\ws\flows\default.vnf\graphs\proj_a.vng\data"]
    assert filled["env"] == {"DATA": r"C:\ws\flows\default.vnf\graphs\proj_a.vng\data"}
    posix = agent_nodes._filled_settings({"permissions": {"deny": ["Read(/${data}/x)"]}}, {"${data}": pathlib.PurePosixPath("/home/a/data")})
    assert posix["permissions"]["deny"] == ["Read(//home/a/data/x)"]


@posix
def test_options_choose_the_model_and_effort_of_the_run(cli, work):
    node = make_agent(cli, work, model="m-prop", effort="low", max_budget_usd=0.5)
    flag = lambda argv, name: argv[argv.index(name) + 1] if name in argv else None
    chosen = run_agent(node, "go", work, options={"model": "m-opt", "effort": "high", "max_budget_usd": 2, "fallback_model": "m-fb", "timeout_s": 30})
    argv = json.loads(chosen["text"][0])["argv"]
    assert (flag(argv, "--model"), flag(argv, "--effort"), flag(argv, "--max-budget-usd"), flag(argv, "--fallback-model")) == ("m-opt", "high", "2", "m-fb")
    usage = json.loads(chosen["usage"][0])
    assert usage["model"] == "m-opt" and usage["models"] == ["m-opt"] and usage["effort"] == "high"
    # {} is the properties again
    plain = run_agent(node, "go", work, options={})
    argv = json.loads(plain["text"][0])["argv"]
    assert (flag(argv, "--model"), flag(argv, "--effort"), flag(argv, "--max-budget-usd"), flag(argv, "--fallback-model")) == ("m-prop", "low", "0.5", None)
    # A value the CLI does not take: the run is refused, and says why
    wrong = run_agent(node, "go", work, options={"effort": "huge"})
    assert "effort 'huge'" in wrong["error"][0] and wrong["text"] == [] and wrong["session"] == []
    with pytest.raises(ValueError, match="effort"):
        node.set_properties({"effort": "huge"})
    # A run stopped at its cost limit says so
    stopped = run_agent(node, "refuse", work)
    assert json.loads(stopped["usage"][0])["stopped_by"] == "budget"


def test_a_channel_closed_while_its_server_starts_leaves_the_loop_serving_the_next_socket():
    """A run that ends at once closes its channel while the listening task starts its server: the socket the task
    holds must not be closed under the loop (the process's next socket would get its number and never be served)."""
    from genai_nodes.asking import AskChannel

    async def go():
        loop = asyncio.get_running_loop()
        for _ in range(3):
            channel = AskChannel(loop, 5.0, lambda *a: None, lambda *a: None, lambda name: None)
            channel.start()
            await asyncio.sleep(0)  # the listening task starts its server
            channel.close()
            await asyncio.sleep(0.05)

        async def hello(reader, writer):
            writer.write(b"hello")
            await writer.drain()
            writer.close()

        server = await asyncio.start_server(hello, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        reader, writer = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 2)
        got = await asyncio.wait_for(reader.read(5), 2)
        writer.close()
        server.close()
        return got

    assert asyncio.run(go()) == b"hello"



@posix
def test_a_run_asked_for_a_form_gives_the_clis_checked_answer(cli, work):
    """2026-12-20: answers asked for in words came back in prose after reading files, and the step could not read them.
    The form goes to the CLI (--json-schema), which keeps the answer to it: that object is the run's text."""
    node = make_agent(cli, work)
    schema = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["pass", "fail"]}}, "required": ["verdict"]}
    got = run_agent(node, "form", work, schema=schema)
    assert json.loads(got["text"][0]) == {"verdict": "pass", "keys": ["verdict"]}
    assert json.loads(json.loads(got["outcome"][0])["text"]) == {"verdict": "pass", "keys": ["verdict"]}
    # Without a form, the words as they are
    plain = run_agent(node, "form", work)
    assert plain["text"][0] == "はい、読みました。ふつうの文の答えです。"
    # A form that is no object's is refused before any run
    with pytest.raises(ValueError, match="schema must be a JSON Schema of an object"):
        agent_nodes.run_request(json.dumps({"prompt": "x", "schema": {"type": "string"}}))
