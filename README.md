# genai-nodes

A nonoha-engine plugin that calls generative AI models: LLMs describe images
or interpret signals and features. Requests are event-driven (only on
`trigger`), paced, and capped per day, so a graph never calls an API in a
loop.

[genai-nodes on nonoha Hub](https://hub.nonoha.dev/plugins/official/nonoha-official/genai-nodes/): the published versions, and the engine versions and platforms they support.

## Overview

The nodes call models over HTTPS (cloud APIs or servers you run), so the
plugin stays light and runs wherever the engine runs. Running models inside
the engine process (ONNX, PyTorch, llama.cpp bindings) is out of scope.

## Nodes

- **LLMDescribeImage**: sends the latest encoded image (JPEG/PNG bytes, e.g.
  from cv-nodes' `Imencode`) with a prompt and outputs the reply. With a JSON
  Schema in `schema`, it also outputs the parsed JSON.
- **LLMInterpret**: sends named feature values (plus optional context text
  and image) and outputs the interpretation. Every top-level
  number/string/boolean field of `schema` becomes an output port `out_<field>`.

- **LLMText**: sends a text with an instruction and outputs the reply; with
  `schema`, the reply is JSON and its fields become `out_<field>` ports.
  Unlike the two nodes above, where a new request replaces a waiting one, every
  request is answered: requests that arrive while one runs wait in line
  (`queue_size`); `cancel` drops them.
- **AgentTask**: runs an agent CLI on a working directory with a prompt and
  outputs its result (see [Running an agent CLI](#running-an-agent-cli)).
  Desktop only.

The LLM nodes have `text`, `json`, `busy`, `error` and `usage` outputs. Without
a key, or when the provider is unreachable, they only report on `error`; the
rest of the graph keeps running.

Every property also has an input port (`@<name>`, for example `@send_images`), so another node's output can set it.

## Providers and API keys

| `provider` | Key name (default) | Get a key | Cost | Your data |
| --- | --- | --- | --- | --- |
| `gemini` (default) | `GEMINI_API_KEY` | <https://aistudio.google.com/apikey> | Free tier with small, changing limits | Google may use free-tier inputs to improve its products |
| `openrouter` | `OPENROUTER_API_KEY` | <https://openrouter.ai/settings/keys> | Free `:free` models (50 requests a day) | Some providers train on inputs; opt out in OpenRouter's settings |
| `anthropic` | `ANTHROPIC_API_KEY` | <https://platform.claude.com/settings/keys> | Paid (prepaid API credits, separate from Claude plans) | API inputs are not used for training by default |

The key is an **environment value**: the graph stores only its *name*
(`api_key_env`, empty = the default above), never the key.

Set the value in one of these places:

- **While the engine runs**: in the editor, open *Environment settings* from
  the top-right menu. The next request uses the new key, with no restart.
- **While the engine is stopped**: in the nonoha Hub's workspace page
  (*Environment values*), or with `nonoha ws env set <workspace> GEMINI_API_KEY`
  (it asks for the value; never put it on the command line).
- **By hand**: in the workspace's `.env` file (`GEMINI_API_KEY="..."`). The
  file is never published, exported or copied into a build. Keep it out of
  git (`.env` in `.gitignore`).
- **OS environment variable**: it takes precedence over `.env` (useful for
  systemd or CI), but it applies to every workspace of that user.

To use different keys within one workspace, give each node its own name in
`api_key_env` (e.g. `GEMINI_API_KEY_SUB`).

## Costs and limits

- `min_interval_s` spaces requests; `max_requests_per_day` caps them per UTC
  day. One counted request is one HTTP call: the SDKs' own retries (and
  Gemini's automatic continuation) are turned off, and a rate-limited
  request is re-sent once, after the pause the provider asks for.
- With a paid provider the worst case per day is `max_requests_per_day` ×
  the cost of one request (`max_tokens` caps its output); `usage` reports
  each request's token counts. Also set a spending limit on the provider's
  console.
- The daily count is kept in the graph's data folder
  (`<graph>.vng/data/genai-nodes-usage.json`). It is per machine: exclude it
  from publishing in the workspace's `pyproject.toml`:

  ```toml
  [tool.nonoha-hub.publish]
  exclude = ["flows/default.vnf/graphs/app.vng/data/genai-nodes-usage.json"]
  ```

## Privacy

- LLMDescribeImage sends the image it received (turn `send_images` off to
  block it); LLMInterpret includes an image only with `send_images` on. Do
  not send live camera images of people to a free tier.
- Gemini requests are sent with `store` off, so the provider keeps no
  interaction for later retrieval.
- Keys never appear in outputs, errors or logs: error texts are masked.

## Running an agent CLI

AgentTask starts the `claude` command (Claude Code) that you installed, as it
is: the plugin does not bundle or modify it. One run is one child process
(`claude -p`) and is asked for with one value on `run`: a text is its prompt
(a new session, the properties), and JSON is the run's whole request
`{prompt, session?, directory?, options?, dirs?}`. Nothing is kept from one run
to the next, so a run never depends on the order values came in. The prompt
goes to the child's standard input; `session` (as the run starts) and
`progress` report the run, and one `outcome` ends it: `{session, text, usage}`
or `{session?, error, usage?}` (`text` also carries the result alone, for a
graph wired by hand). One run at a time: a run asked for during a run is
refused (its own outcome says so), `cancel` stops it (the CLI gets the time of
`stop_grace_s` to finish its turn). When the node is removed or its graph is
stopped during a run, the CLI is stopped the same way, and the node has
ended when the CLI has left: an engine that waits for a node's end
(nonoha-engine 1.3) starts the graph again only then, so two runs never
share a session. A request's `session` continues that
session. A request's `directory` makes the run work in that directory
under `working_directory` (one node, one directory per case); a path that
leads out of it is refused.

Where programs are on a machine is not part of a graph. The CLI is named
(`command`, `claude` by default) and looked up on the PATH the agent gets:
the folders an environment value holds (`path_env` names the value,
`AGENT_PATH` by default), then the engine's PATH. The commands the agent
runs are looked up on the same PATH. An engine that a desktop app started has
the PATH of the desktop, not the one of your terminal, so there the value is
needed: enter what `echo $PATH` prints in a terminal. Without it, neither the
CLI nor tools such as Node.js, uv or what Homebrew installed are found. A CLI
that is not found is reported on `error` before a run starts, with the name
of the value to set.

The folder of the engine's own virtual environment is never on the agent's
PATH: the `python` of a project the agent works on is not the engine's.

`check` asks whether the CLI is there without starting a run: `status` answers
`{"found": true, "command": "<its file>", "version": "<what --version prints>"}`,
or `found: false` with an `error` that names the value to set. No model is
called. An app can show it on a settings page. A node that names
`user_mcp_tools_env` also says `user_mcp_tools` (the rules a run would allow;
`user_mcp_tools_error` when a run would refuse the value); one that names it or
has `user_servers` answers a second time with `servers`: the user's MCP servers as the CLI lists them
(`claude mcp list`, run in the home directory, which takes seconds), each with
its state in the CLI's words (`connected`, `needs authentication`, …).

Your own MCP servers are not part of a graph either. They are the connectors
of the account the CLI is signed in to (Slack, Google Drive, …: what you
connected at claude.ai) and, when `setting_sources` has `user`, the servers
of your own configuration (`claude mcp add --scope user`). A graph
names an environment value (`user_mcp_tools_env`), and you list there which
of their tools the agent may use, as permission rules:

```text
mcp__claude_ai_Slack__slack_read_channel,mcp__claude_ai_Slack__slack_search_public,mcp__claude_ai_Google_Drive__search_files
```

With a value, those servers are connected for the run, the listed tools run
without asking and every other tool of them is refused. Without one they are
not connected, as before. What the node does and refuses with a value:

- A rule must start with `mcp__`: the value cannot give the agent a built-in
  tool such as `Bash`.
- With a list in `tools`, the CLI's `ToolSearch` is added. Without it every
  definition of every server goes into each request (measured: about twelve
  times the cost for the same steps).
- The CLI is made to wait for the servers before the first request
  (`MCP_CONNECTION_NONBLOCKING=0`); left alone, a short run ends before they
  are connected.
- A server that a rule names and that gives no tools (not authorized, failed,
  not there) is said once on `progress`.
- The setting source `project` is refused: a `.mcp.json` in the working
  directory would be started, and an agent may have written it.
- A permission mode that runs tools unasked (`bypassPermissions`, `auto`) is
  refused: the list would no longer be the limit.

A graph can also take all of your servers, whichever you connected, with
nothing listed: `user_servers` on. They are connected as with a value (with
`ToolSearch`, and the CLI made to wait for them); what `allowed_tools` names
runs unasked, and every other tool of them is asked about with `ask` (each
server the CLI connects counts as given) or refused without it. The setting
source `project` in a confined run and a permission mode that runs tools
unasked are refused, as with a value. Whoever answers `ask` decides each call:
an app can, for example, allow what only reads by the tool's name and ask a
person about the rest.

`chrome` on turns on Claude in Chrome (the CLI's `--chrome`): the user's own
Chrome through its extension, with the user's sign-ins. `claude -p` has it
only when asked for, whatever `/chrome` says for the terminal. Its tools are
`mcp__claude-in-chrome__…`: what `allowed_tools` names runs unasked, the
others are asked about with `ask`. The extension drives one browser, so runs
with `chrome` take turns across the engine's graphs: a run waits for those
before it to end (it says so on `progress`), and its `timeout_s` runs from its
start. A run cancelled while it waits ends at once.

With `ask` on, a call that needs permission is not refused but asked about:
the node sends it on `ask` as `{id, state: "open", tool, input, session, node}`
and the run waits for `answer` (`{id, allow, message?}`) up to `ask_timeout_s`
(300 s by default); then the call is refused and `ask` says `{id, state: "closed", why}`.
What still waits when the run ends is refused too. How it works: the node
listens on the loopback address with a token made for the run, and gives the
CLI a small MCP server of this plugin (`ask_server.py`, the standard library
only) as its permission prompt tool (`--permission-prompt-tool`). The agent
itself cannot call that tool. A tool of an MCP server the agent was not given
(not in `user_mcp_tools_env`, not in `mcp_config_env`, not connected with
`user_servers`, not Claude in Chrome with `chrome`) is refused without
asking. With tools that run commands outside the sandbox, the agent's commands
can do whatever the user can (another run of the CLI included): asking then
holds back the agent's own calls, not an agent turned against its owner. Wire `ask` to whatever decides (a policy, a person) and its
answers back to `answer`; answers to other ids are left alone, so one answer
wire can go to several nodes.

The connectors exist only for a CLI signed in with a claude.ai subscription,
not with an API key. Give the tools that read to an agent that has no web tool
and no shell: what it reads there is written by other people, and a tool that
reaches the outside would carry it away.

What the agent may do is set on the node, not left to the prompt:

| Property | What it limits |
| --- | --- |
| `working_directory_env`, `working_directory`, `add_dirs` | Where the agent works and what else it may read. A path is under the folder an environment value names, absolute, or `${data}/…` (the graph's data folder). An `add_dirs` name with `*` stands for every directory that matches, and `${named}/…` is under the folder of `named_dirs_env` (`${named}/*`: every folder there; nothing while that value is not set; `..` is refused, and a link that leads outside that folder is left out). A directory that holds the graph's data folder is refused: the agent may write where it works, and could change the graph's data there |
| `read_only_dirs` | Folders the agent may read but not edit, written as `add_dirs`. Each is added, and the run's permissions deny its edits (`Edit(<folder>/**)`, joined to the deny rules of `settings`: a deny wins over any allow, and the CLI's Edit rules hold for Write too). One that is the working directory or an `add_dirs` folder, or inside one, is left out (it is writable); one that holds a writable folder is refused. A command tool (Bash) is not bound by it |
| `tools`, `allowed_tools`, `permission_mode` | The tools the agent has, and the ones that run without asking. Nobody can answer a question in a run, so what would ask is refused. By default the agent reads inside its directories and changes nothing |
| `command`, `path_env` | The CLI that runs, by name, and the environment value holding this machine's folders of programs: where the CLI and the agent's commands are looked up. Only absolute folders are used (a relative one would be looked up where the agent writes) |
| `pass_env` | The environment values the child gets. Nothing else of the engine's environment (other keys, tokens) is passed |
| `setting_sources`, `settings` | Which settings files the CLI reads (`none` for none), and settings for the run (`${cwd}`, `${data}`, `${graphs}` stand for those folders; in a permission rule write `/${data}/…`, which becomes the CLI's rule form, `//c/…` on Windows). Leave `project` and `local` out when agents write the working directory |
| `sandbox` | The agent's shell commands run in the CLI's sandbox: writes only in the working directory, no network (not even to this machine). A CLI that cannot sandbox does not start. Checked with this node on macOS (the CLI also sandboxes on Linux and WSL2; recent CLIs describe a sandbox of their own for Windows, not checked here). Asked for only when the run has a tool that runs commands, so runs without one also start where the CLI cannot sandbox |
| `mcp_config_env` | The MCP servers of this machine the run connects to, e.g. a browser: an environment value holding the path of a configuration file or the JSON itself (`{"mcpServers": …}`); empty, or the value not set = none |
| `ask`, `ask_timeout_s` | Calls that need permission are asked about on `ask` instead of refused, and wait for `answer` |
| `user_mcp_tools_env` | The environment value where the user lists the tools of their own MCP servers the agent may use; empty or not set = those servers are not connected |
| `user_servers` | Connect all of the user's own MCP servers, nothing listed: what `allowed_tools` names runs unasked, the rest is asked about with `ask` (or refused) |
| `chrome` | Claude in Chrome (`--chrome`): the user's own Chrome with their sign-ins; such runs take turns across the engine |
| `user_mcp_tools_only` | Of what that value lists, only these tools (full names, comma-separated): a node that needs a few tools of the user's list takes those and no other rule of it (another tool, a pattern with `*`). None of them in the value: the run does not start |
| `timeout_s`, `max_budget_usd` | The limits of one run |
| `model`, `effort` | The model (`--model`, which wins over the model of the settings the CLI reads) and the effort (`--effort`: `low`, `medium`, `high`, `xhigh`, `max`); empty = the CLI's own |

What a run uses can also come from the graph, run by run: a request's
`options` is `{model?, effort?, max_budget_usd?, timeout_s?, fallback_model?,
read_only?, temp_dir?}` in place of the properties (none = the properties).
`fallback_model` is passed as `--fallback-model` (the model the CLI turns to
when the first one cannot be used). `temp_dir` (an absolute path) is made and
given to the run as `TMPDIR`, `TEMP` and `TMP`, so the files its programs leave
there go when the caller removes the folder (a sandboxed run with a command
tool keeps the sandbox's own). A value the node does not take (an effort that is not one of the five,
a key it does not know) refuses the run, and its outcome says why. The
outcome's `usage` says what ran: `model`, `models` (every model the CLI
used in the run, for example after a fallback), the `effort`, the tools it
called (`tools`: `{name: [calls, failures]}`, and `tool_error`: what the last
failed call said, without the values the node keeps secret), and
`stopped_by: "budget"` when the run ended at `max_budget_usd`, and `limits`:
the account's usage limits as the CLI last said them in the run (from its
`rate_limit_event`, or from the error of a run the limit refused):
`{status, resets_at, type, windows: {five_hour|seven_day: {utilization,
resets_at, status}}}`, left out when the CLI said nothing of them. With the
text or the error in the same outcome, whoever reads it can tell an answer
written without its tools (a tool that failed, a connector that needs signing
in again) from one that used them.

A request's `dirs` gives the run more folders to use, inside the graph's
data folder only (a list of paths such as `["inbox/job-1"]`; one that does not
exist is left out; one outside the data folder refuses the run). They are
added as `--add-dir` like `add_dirs`, for one case at a time (for example the
files given with one job).

The `named_dirs` input gives the next runs folders by name under the folder an
environment value names (`named_dirs_env`), for example the work folders of the
projects related to this one (`["lib"]` is `$DESK_WORK_ROOT/lib`). A name is a
relative path without `..`; one that does not exist, or a link that leads
outside that folder, is left out; the latest value holds, `[]` = none (a value
that cannot be read is said on `progress`, and the runs use none). With
`named_dirs_env` empty the input gives nothing. To give every folder there to
every run, write `${named}/*` in `add_dirs`.

- Authentication is the CLI's own. With `ANTHROPIC_API_KEY` in `pass_env` (the
  default) and set as an environment value, the run uses that key; otherwise
  the CLI uses its own sign-in. Use an API key for runs that serve other
  people or run unattended all day: a personal plan is for your own use.
- The sandbox covers shell commands. Reading and editing tools are limited by
  the permission rules above; web tools are not limited by the sandbox, so
  give `WebFetch` only to runs that hold nothing private.
- A child the engine could not stop (the engine was killed) is ended when the
  node next starts, before a run continues its session. Not on Windows.
- `max_budget_usd` needs a CLI that has `--max-budget-usd`.

## Mobile and embedded hosts

The vendor SDKs are not installed on Android/iOS. An app should not embed a
developer's key; call your own relay server instead. A key the user enters is
stored by the app (Keychain/Keystore) and handed to the runtime as an
environment value.

## Installation

### From the Repository

```sh
pip install git+https://github.com/viestyle-dev/genai-nodes.git
```

Requires Python 3.11+ and a nonoha engine with environment values (1.1 or
later). `nonoha-core` is provided by the host runtime (the nonoha engine), so
it is not a runtime dependency of this package.

### As a Dependency in nonoha-engine Workspace

1. Add `genai-nodes` to your workspace's `pyproject.toml`:

   ```toml
   [project]
   dependencies = [
       "genai-nodes",
       # other dependencies...
   ]

   [tool.uv.sources]
   genai-nodes = { path = "./plugins/genai-nodes", editable = false }
   ```

2. Install dependencies using uv:

   ```bash
   uv sync
   ```

## Requirements

- Python >= 3.11
- nonoha-core >= 1.1 (nonoha-engine core library, provided by the host)
- AgentTask: the `claude` command (Claude Code), in a folder of the
  environment value `AGENT_PATH` or on the PATH of the engine
- httpx2 (OpenRouter)
- google-genai (Gemini) and anthropic (Claude), except on Android/iOS

## Development

```bash
uv sync        # also installs the dev dependency group (pytest, nonoha-core)
uv run pytest  # no network: providers and SDK modules are faked
```

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
Pull requests require signing the [nonoha CLA](CLA.md) (a one-time
comment on your first PR, shared across the nonoha repositories).

## Security

See [SECURITY.md](SECURITY.md) for how to report vulnerabilities.

## License

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
