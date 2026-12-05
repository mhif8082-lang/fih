#!/bin/sh
set -eu

project_dir=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
install_dir="${XDG_DATA_HOME:-$HOME/.local/share}/fih"
model=qwen3.5:4b

if [ "$(uname -s)" != Linux ]; then
    echo 'This setup script supports Linux.' >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1 ||
    ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo 'Install Python 3.11 or newer and its venv module.' >&2
    exit 1
fi

if ! command -v ollama >/dev/null 2>&1; then
    echo 'Install and start Ollama from https://ollama.com/download first.' >&2
    exit 1
fi

# Read the endpoint the same way the packaged application resolves it.
runtime_url=$(PYTHONPATH="$project_dir" python3 - <<'PY'
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

config = Path.home() / ".config" / "fih" / "runtime.json"
url = os.environ.get("FIH_OLLAMA_URL") or os.environ.get("FORGE_OLLAMA_URL")
if not url:
    url = json.loads(config.read_text())["url"] if config.is_file() else "http://127.0.0.1:11434"
endpoint = urlsplit(url)
if (endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
        or endpoint.username or endpoint.password or endpoint.path not in {"", "/"}
        or endpoint.query or endpoint.fragment):
    raise SystemExit("FIH requires an HTTP loopback Ollama endpoint.")
print(url.rstrip("/"))
PY
)
if ! OLLAMA_HOST="$runtime_url" ollama list >/dev/null; then
    echo "Start Ollama at $runtime_url and rerun setup." >&2
    exit 1
fi

mkdir -p "$install_dir"
python3 -m venv "$install_dir/venv"
"$install_dir/venv/bin/python" -m pip install "$project_dir"

if ! OLLAMA_HOST="$runtime_url" ollama show "$model" >/dev/null 2>&1; then
    OLLAMA_HOST="$runtime_url" ollama pull "$model"
fi

if ! command -v bwrap >/dev/null 2>&1; then
    echo 'Install bubblewrap to enable sandboxed workspace mode.' >&2
fi

"$install_dir/venv/bin/fih" doctor
printf '\nStart FIH with: %s/venv/bin/fih\n' "$install_dir"
