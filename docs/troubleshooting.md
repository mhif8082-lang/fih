# Troubleshooting FIH

## Ollama is unreachable

Run `ollama list` and `fih doctor`. Start the local Ollama service if the first
command fails. FIH uses `http://127.0.0.1:11434` by default. If your Ollama service
uses another loopback port, set `FIH_OLLAMA_URL` before starting FIH.

## A model cannot load or a long prompt fails

Start with `ollama pull qwen3.5:4b` and a small context, then raise it as needed:

```sh
fih ask --model qwen3.5:4b --profile quiet --context 4096 "Explain this error."
```

Context counts include instructions, conversation history, and tool results.
Try a fresh session or smaller prompt if a request exceeds the available
context. Reduce the explicit context or select a smaller model if FIH reports
insufficient memory. Native model context and available RAM/VRAM are separate
constraints.

## Workspace shell commands fail

Workspace mode needs Linux bubblewrap and kernel support for its namespaces.
Check `fih doctor` and your distribution's bubblewrap package. Read mode still
allows inspection. Avoid switching to host access solely to get around a
workspace error; host access runs commands with your account's privileges.

## The browser page is unavailable

Run `fih status`, then `fih start` if needed. Open
`http://127.0.0.1:8787` on the same computer. Use `fih start --port 8788` if the
default port is in use. The UI is intended for a single local user.

## Search returns few useful results

The terminal agent needs explicit host access for web tools. Providers can
rate-limit requests or return different results. Configure a Brave key or your
SearXNG endpoint if you need a consistent provider, then rerun the same query.
The model can still misread a source; open the cited URLs when accuracy matters.
