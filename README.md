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
(`claude -p`); the prompt goes to its standard input, and `text`, `session`,
`progress`, `usage`, `busy` and `error` report the run. One run at a time: a
`trigger` during a run is refused, `cancel` stops it (the CLI gets the time of
`stop_grace_s` to finish its turn). A session id on `session` continues that
session.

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
called. An app can show it on a settings page.

What the agent may do is set on the node, not left to the prompt:

| Property | What it limits |
| --- | --- |
| `working_directory_env`, `working_directory`, `add_dirs` | Where the agent works and what else it may read. A path is under the folder an environment value names, absolute, or `${data}/…` (the graph's data folder). An `add_dirs` name with `*` stands for every directory that matches |
| `tools`, `allowed_tools`, `permission_mode` | The tools the agent has, and the ones that run without asking. Nobody can answer a question in a run, so what would ask is refused. By default the agent reads inside its directories and changes nothing |
| `command`, `path_env` | The CLI that runs, by name, and the environment value holding this machine's folders of programs: where the CLI and the agent's commands are looked up |
| `pass_env` | The environment values the child gets. Nothing else of the engine's environment (other keys, tokens) is passed |
| `setting_sources`, `settings` | Which settings files the CLI reads (`none` for none), and settings for the run. Leave `project` and `local` out when agents write the working directory |
| `sandbox` | The agent's shell commands run in the CLI's sandbox: writes only in the working directory, no network (not even to this machine). A CLI that cannot sandbox does not start. macOS, Linux and WSL2 |
| `mcp_config_env` | The only MCP servers the run connects to; empty = none |
| `timeout_s`, `max_budget_usd` | The limits of one run |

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
