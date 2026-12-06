# fih

[![Linux CI](https://github.com/mhif8082-lang/fih/actions/workflows/ci.yml/badge.svg)](https://github.com/mhif8082-lang/fih/actions/workflows/ci.yml)

**A careful local AI agent for small GPUs: sandboxed, checkpointed, offline-first.**

fih is a terminal workspace and coding/research agent that runs entirely on your
machine through [Ollama](https://ollama.com). It is built for 6–8 GB laptop GPUs:
it sizes context to fit free memory, loads one model at a time, and stops
generation if RAM or GPU temperature reach their limits. No cloud and no API keys.

![fih terminal workspace](docs/screenshots/welcome.gif)

## What it does

- **Agent with real tools:** it can read, search (regex and glob), edit, multi-edit
  atomically, run shell commands and tests, search your imported documents, and,
  with host access, search and fetch the web. It runs up to 30 steps per task by
  default.
- **Safety is enforced by the app, not the model:**

  | Access | What the agent can do |
  |---|---|
  | `read` | Inspect files only |
  | `workspace` | Shell commands run in a bubblewrap sandbox: no network, no home directory. Git hooks and git config stay read-only. |
  | `full` | Runs as your user, but shell commands, workflows and writes outside the project need your approval: allow once, always for the session, or deny |

- **Every file edit is checkpointed.** `fih checkpoint diff ID` shows a change and
  `restore` undoes it. Concurrent edits are refused rather than overwritten.
- **Terminal UI:**
  - Ten themes: greyscale Graphite by default, plus Onyx, Paper, Aurora, Ember and more.
  - Live native "thinking" preview.
  - Tool cards that show the actual command.
  - RAM, GPU and context meters.
  - Searchable sessions and models, and copy of the last code block.
- **Local knowledge:** import documents (text and code formats, plus PDF) for
  hybrid FTS5 and vector search with citations.
- **Durable jobs and schedules** that survive restarts and never blindly retry a side
  effect whose outcome is unknown.
- An optional **local web UI** on `127.0.0.1:8787`:
  - Greyscale design.
  - An ambient particle field that speeds up while the model is generating.
  - A boot reveal, message entrance animations and a live streaming edge.
  - **Alt+M** toggles motion. `prefers-reduced-motion` turns it all off.

  ![fih web UI](docs/screenshots/web.png)

| Approval prompt | Theme picker |
|---|---|
| ![approval](docs/screenshots/approval.png) | ![themes](docs/screenshots/theme-picker.png) |

## Install

FIH supports Linux and requires Python 3.11 or newer, with the `venv`
module available. Install and start [Ollama](https://ollama.com/download)
first. Install `bubblewrap` for sandboxed workspace mode
(`sudo apt install bubblewrap` on Debian and Ubuntu).

```sh
git clone https://github.com/mhif8082-lang/fih.git
cd fih
./setup.sh
```

Setup installs FIH into `~/.local/share/fih/venv`, reuses an installed
`qwen3.5:4b` or downloads it from the Ollama registry, and runs diagnostics.
Launch with `~/.local/share/fih/venv/bin/fih`. Use the same command with
`--help` to see the available options. Alternatively, install the app
with `pipx install git+https://github.com/mhif8082-lang/fih` and pull the
model separately with `ollama pull qwen3.5:4b`.

The [GitHub release](https://github.com/mhif8082-lang/fih/releases/latest)
also provides an installable Python wheel. With Ollama running, fetch the
starter model separately if you install from the wheel.

FIH creates application data when it first runs. The repository ships without
model weights or a populated database. Data defaults to `~/.local/share/fih`.
Use `--data-dir` or `FIH_DATA_DIR` to select another instance. The default Ollama
endpoint is `http://127.0.0.1:11434`; set `FIH_OLLAMA_URL` to use another
local endpoint.

### Optional model: Candid Reasoning 4B

Candid Reasoning 4B is the same text-only Q4_K_M build tested in FIH on a
6 GB laptop GPU. It is a third-party Huihui derivative of Qwen3.5 4B with
native thinking and tool calling. It is separate from FIH's default model.

```sh
fih models install candid-reasoning-4b
fih ask --model forge-candid-reasoning-4b:latest "Explain this in three steps."
```

The installer downloads a pinned 2.71 GB GGUF from Hugging Face, verifies its
SHA-256, and checks the imported Ollama manifest. Allow about 6.5 GB of free
disk space for downloading and importing it. Its answers and refusal behavior
can vary by prompt. Use an Ollama runtime that
supports the native Qwen3.5 parser and renderer. The model has a separate
[Apache 2.0 license](fih/licenses/forge-candid-reasoning-4b-Apache-2.0.txt).
[Upstream model card](https://huggingface.co/huihui-ai/Huihui-Qwen3.5-4B-Claude-4.6-Opus-abliterated).

## Use

[Short demos](docs/demos.md) · [Troubleshooting](docs/troubleshooting.md) ·
[Benchmarks and hardware](docs/benchmarks.md)

```sh
fih                                         # terminal workspace (F1 help, Ctrl+K commands)
fih ask "Explain this error" --model qwen3.5:4b
fih run "Fix the failing test and verify it" --workspace ./project --access workspace
fih run "What changed in the latest Python release? Cite sources." --access full
fih sessions list && fih sessions resume 3
fih knowledge import ./docs --recursive
fih start                                   # optional web UI at http://127.0.0.1:8787
```

Useful keys and commands in the TUI:

| Key / command | Action |
|---|---|
| F3 | Models |
| F4 | Settings |
| F5 | Theme |
| F2 | Tool and thinking activity |
| F8 | Copy last code block |
| Ctrl+O | Sessions |
| `/access read\|workspace\|full` | Change access level |
| `/approvals on\|off` | Toggle approval prompts |
| `/seed random\|N` | Vary or pin sampling |
| `/context 32768` | Set the context window |
| `/motion on\|off` | Toggle the logo and status animations |
| `!cmd` | Run a shell command yourself |

## Web research

With `--access full`, the agent gets three web tools:

| Tool | What it does |
|---|---|
| `web_research` | Searches, reads the top sources in parallel, and returns the passages relevant to the question, with URLs. One call instead of many steps, which helps small models most. |
| `web_search` | Filters by time (`day`, `week`, `month`, `year`), site (e.g. `docs.python.org`), region (e.g. `us-en`) and result count. |
| `web_fetch` | Extracts the main article text, or a PDF's text. `find` returns only matching passages, and `offset` pages through long documents. Pages are cached for 15 minutes. |

Search engines are tried in order, and fih falls back to the next when one fails
or declines automated access:

1. Brave Search API, if `FIH_BRAVE_API_KEY` is set (it has a free tier).
2. Your own SearXNG, if `FIH_SEARXNG_URL` is set.
3. DuckDuckGo HTML.
4. DuckDuckGo Lite.
5. Wikipedia.

fih identifies itself honestly. Set `FIH_CONTACT` to your URL or email, which some
sites such as Wikipedia require from automated clients. Local and private network
addresses are always refused, and fetched pages are treated as untrusted evidence.

## Honest limits

- Output quality is limited by the local model. 4–12B models make mistakes, so
  verify important answers.
- Context counts are estimates. Ollama exposes no tokenizer endpoint.
- The workspace sandbox is Linux-only. Full access runs as your OS user, behind
  the approval prompt.
- The web UI is for a single local user and has no authentication. Do not expose it
  beyond localhost.
- Without a Brave API key or SearXNG, search depends on DuckDuckGo and Wikipedia,
  which may throttle automated clients. For dependable search, configure one of the two.

## Development

```sh
git clone https://github.com/mhif8082-lang/fih && cd fih
uv venv && uv pip install -e '.[dev]'
.venv/bin/pytest -q
```

`requirements.lock` pins the exact versions the test suite was verified with.
Architecture notes are in [docs/architecture.md](docs/architecture.md), and the
security model is in [docs/security.md](docs/security.md).

## License

FIH is source-available under the [FIH Noncommercial Source License](LICENSE).
You may use, modify, and redistribute it for noncommercial purposes. Using it
to generate income or profit requires prior written permission from the
copyright holder. Request permission through the
[maintainer's GitHub profile](https://github.com/mhif8082-lang).
Third-party software and separately downloaded models retain their own licenses.
