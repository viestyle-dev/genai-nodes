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
import time
import types

import numpy as np
import pytest

from nonoha_core import environment

from genai_nodes import providers as prov
from genai_nodes.agent_nodes import AgentTaskNode, progress_lines
from genai_nodes.agent_process import end_leftover, process_start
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
prompt = sys.stdin.read()
session = argv[argv.index("--session-id") + 1] if "--session-id" in argv else argv[argv.index("--resume") + 1]


def emit(obj):
    print(json.dumps(obj), flush=True)


emit({{"type": "system", "subtype": "init", "session_id": session}})
word = prompt.split()[0] if prompt.split() else ""
if word == "fail":
    print("something broke", file=sys.stderr)
    sys.exit(3)
if word == "sleep":
    def on_interrupt(*_):
        emit({{"type": "result", "subtype": "success", "is_error": False, "result": "interrupted",
              "session_id": session, "total_cost_usd": 0.0, "num_turns": 1, "duration_ms": 1}})
        sys.exit(0)
    signal.signal(signal.SIGINT, on_interrupt)
    time.sleep(60)
if word == "refuse":
    emit({{"type": "result", "subtype": "error_max_budget", "is_error": True, "result": "budget reached",
          "session_id": session, "total_cost_usd": 1.0, "num_turns": 9, "duration_ms": 5}})
    sys.exit(1)
emit({{"type": "assistant", "message": {{"content": [
    {{"type": "text", "text": "Looking at the files."}},
    {{"type": "tool_use", "name": "Read", "input": {{"file_path": "README.md"}}}},
]}}}})
report = {{"argv": argv, "cwd": os.getcwd(), "env": sorted(os.environ), "key": os.environ.get("AGENT_KEY", ""),
          "path": os.environ.get("PATH", ""), "prompt": prompt}}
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


def make_agent(cli, work, **props):
    node = AgentTaskNode("a")
    node.set_properties({
        "command": cli, "working_directory_env": "WORK_ROOT", "working_directory": "proj",
        "pass_env": "AGENT_KEY", "sandbox": False, "stop_grace_s": 2.0, **props,
    })
    return node


def run_agent(node, prompt, work, session="", wait=None, extra_env=None):
    """One run from trigger to the end; returns what each output said."""

    async def run():
        with environment.using({"WORK_ROOT": str(work), "AGENT_KEY": "sk-secret-123", **(extra_env or {})}):
            node._do_activate()
            got = {name: collect(port) for name, port in node.outputs.items()}
            node.inputs["prompt"].dispatch(text(prompt))
            if session:
                node.inputs["session"].dispatch(text(session))
            node.inputs["trigger"].dispatch(TRUE)
            if wait is not None:
                await wait(node, got)
            await until(lambda: got["busy"][-1:] == [False] or (got["error"] and not got["busy"]))
            node._do_finalize()
            return got

    return asyncio.run(run())


@posix
def test_agent_round_trip(cli, work, monkeypatch):
    monkeypatch.setenv("SLACK_TOKEN_OF_THE_ENGINE", "xoxp-not-for-the-child")
    node = make_agent(cli, work, system="Be brief.", model="m-1", max_budget_usd=0.5)
    got = run_agent(node, "summarize the project", work)

    assert got["busy"] == [True, False] and got["error"] == []
    report = json.loads(got["text"][0])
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
    settings = {"sandbox": {"network": {"allowedDomains": ["example.org"]}}, "permissions": {"deny": ["Read(${cwd}/secret/**)"]}}
    node = make_agent(cli, work, sandbox=True, settings=json.dumps(settings), tools="none", allowed_tools="")
    got = run_agent(node, "continue", work, session="11111111-2222-3333-4444-555555555555")

    argv = json.loads(got["text"][0])["argv"]
    assert argv[argv.index("--resume") + 1] == "11111111-2222-3333-4444-555555555555" and "--session-id" not in argv
    assert argv[argv.index("--tools") + 1] == "" and "--allowedTools" not in argv
    passed = json.loads(argv[argv.index("--settings") + 1])
    assert passed["sandbox"] == {
        "enabled": True, "allowUnsandboxedCommands": False, "failIfUnavailable": True,
        "network": {"allowedDomains": ["example.org"]},
    }
    assert passed["permissions"]["deny"] == [f"Read({(work / 'proj').resolve()}/secret/**)"]


@posix
def test_agent_directories_in_the_data_folder_and_no_setting_sources(cli, work, tmp_path):
    data = tmp_path / "graphs" / "g.vng" / "data"
    (data / "notes").mkdir(parents=True)
    (tmp_path / "graphs" / "other.vng" / "data" / "rules").mkdir(parents=True)
    node = make_agent(
        cli, work, working_directory="${data}/scratch", create_working_directory=True,
        add_dirs="${data}/notes, ${data}/../../other.vng/data/rules, ${data}/missing, proj",
        setting_sources="none", sandbox=True, settings=json.dumps({"permissions": {"deny": ["Read(/${data}/jobs/**)"]}}),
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
    assert json.loads(argv[argv.index("--settings") + 1])["permissions"]["deny"] == [f"Read(/{data.resolve()}/jobs/**)"]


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
    got = run_agent(node, "anything", work, extra_env={"AGENT_PATH": f"{folder}{os.pathsep}/opt/tools/bin"})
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
    assert got["text"] == [] and got["busy"] == []  # refused before a run starts
    assert "'fakeagent' was not found on the PATH the agent gets" in got["error"][-1]
    assert "set the environment value AGENT_PATH to the PATH of a terminal" in got["error"][-1]

    got = run_agent(make_agent("fakeagent", work), "anything", work, extra_env={"AGENT_PATH": "/opt/tools/bin"})
    assert got["text"] == [] and "add its folder to the environment value AGENT_PATH" in got["error"][-1]

    got = run_agent(make_agent("fakeagent", work, path_env=""), "anything", work, extra_env={"AGENT_PATH": str(pathlib.Path(cli).parent)})
    assert got["text"] == [] and "in 'path_env'" in got["error"][-1]  # no value is read: the name was taken away


def check_agent(node, work, extra_env=None):
    """One 'check'; returns what 'status' said."""

    async def run():
        with environment.using({"WORK_ROOT": str(work), **(extra_env or {})}):
            node._do_activate()
            got = {name: collect(port) for name, port in node.outputs.items()}
            node.inputs["check"].dispatch(TRUE)
            await until(lambda: got["status"])
            node._do_finalize()
            return got

    got = asyncio.run(run())
    assert got["busy"] == [] and got["error"] == [] and got["session"] == []  # no run was started
    return json.loads(got["status"][0])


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


def test_agent_declares_the_value_for_this_machines_folders():
    assert "AGENT_PATH" in [doc.name for doc in AgentTaskNode.describe({}).env]
    assert [doc.name for doc in AgentTaskNode.describe({"path_env": "MY_TOOLS", "pass_env": ""}).env] == ["MY_TOOLS"]
    assert AgentTaskNode.describe({"path_env": "", "pass_env": ""}).env == ()


@posix
def test_agent_reports_failures_without_the_key(cli, work):
    node = make_agent(cli, work)
    got = run_agent(node, "fail now", work)
    assert got["text"] == [] and got["busy"] == [True, False]
    assert "code 3" in got["error"][-1] and "something broke" in got["error"][-1]

    node = make_agent(cli, work)
    got = run_agent(node, "refuse this", work)
    assert got["text"] == [] and got["error"] == ["budget reached"]
    assert json.loads(got["usage"][0])["turns"] == 9  # what the failed run cost is still reported


@posix
def test_agent_one_run_at_a_time_and_cancel(cli, work):
    async def interfere(node, got):
        await until(lambda: got["session"])
        await asyncio.sleep(0.3)  # the child has installed its signal handler
        node.inputs["trigger"].dispatch(TRUE)
        assert "in progress" in got["error"][-1]
        node.inputs["cancel"].dispatch(TRUE)

    node = make_agent(cli, work)
    got = run_agent(node, "sleep long", work, wait=interfere)
    assert got["text"] == [] and got["error"][-1] == "cancelled" and got["busy"] == [True, False]


@posix
def test_agent_timeout_stops_the_run(cli, work):
    node = make_agent(cli, work, timeout_s=0.5)
    started = time.monotonic()
    got = run_agent(node, "sleep long", work)
    assert "timed out after" in got["error"][-1] and time.monotonic() - started < 10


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
