"""How the agent CLI is found: on the PATH the child gets (absolute folders only), never in the current directory (on
Windows shutil.which looks there first, and an engine's current directory is the workspace), and never as npm's
cmd.exe launcher on Windows (cmd.exe would cut and read the arguments)."""

import os
import sys

import pytest

from genai_nodes import agent_nodes
from genai_nodes.agent_nodes import AgentTaskNode


def program(folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(0o755)
    return path


@pytest.mark.skipif(sys.platform == "win32", reason="a program without an extension is found on POSIX only")
def test_the_current_directory_and_relative_folders_are_never_searched(tmp_path, monkeypatch):
    here = tmp_path / "workspace"
    program(here, "claude")
    monkeypatch.chdir(here)
    assert agent_nodes.which("claude", f".{os.pathsep}relative") is None
    found = program(tmp_path / "bin", "claude")
    assert agent_nodes.which("claude", f".{os.pathsep}{tmp_path / 'bin'}") == str(found)


def test_on_windows_the_extensions_are_tried_in_order_and_a_cmd_launcher_is_refused(tmp_path, monkeypatch):
    npm = tmp_path / "npm"
    native = tmp_path / "local"
    program(npm, "claude.cmd")
    program(native, "claude.exe")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("PATHEXT", ".COM;.EXE;.BAT;.CMD")
    assert agent_nodes.which("claude", f"{native}{os.pathsep}{npm}") == str(native / "claude.exe")
    assert agent_nodes.which("claude", str(npm)) == str(npm / "claude.cmd")
    node = AgentTaskNode("agent")
    node.properties["command"] = "claude"
    with pytest.raises(ValueError, match="cmd.exe launcher"):
        node._command(str(npm))
    assert node._command(f"{native}{os.pathsep}{npm}") == str(native / "claude.exe")
