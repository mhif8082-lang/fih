"""Run acceptance in an isolated network namespace, leaving the laptop online.

Requires Linux bubblewrap and the already-installed Ollama/models. No downloads.
python -m forge.offline_check --output docs/forge/evidence/offline.json
"""

from __future__ import annotations
import argparse, json, os, shutil, socket, subprocess, sys, time, uuid
from pathlib import Path
import httpx
from .storage import utcnow


def inside(root):
    from .validation import run

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "home").mkdir(exist_ok=True)
    interfaces = socket.if_nameindex()
    probe = socket.socket()
    probe.settimeout(1)
    try:
        probe.connect(("1.1.1.1", 443))
        blocked = False
    except OSError as e:
        blocked = True
        reason = str(e)
    finally:
        probe.close()
    assert blocked and {name for _, name in interfaces} <= {"lo"}, "External networking is not isolated"
    environment = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": str(root / "home"),
        "OLLAMA_MODELS": str(Path.home() / ".ollama/models"),
        "OLLAMA_HOST": "127.0.0.1:11434",
        "OLLAMA_NO_CLOUD": "true",
        "OLLAMA_NUM_PARALLEL": "1",
        "OLLAMA_MAX_LOADED_MODELS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "FORGE_OLLAMA_URL": "http://127.0.0.1:11434",
    }
    processes = []

    def wait(url, process):
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("Offline service exited; inspect offline logs")
            try:
                if httpx.get(url, timeout=0.5, trust_env=False).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        raise TimeoutError("Offline service failed to become ready")

    try:
        with (root / "ollama.log").open("w") as log:
            runtime = subprocess.Popen(
                [shutil.which("ollama"), "serve"], env=environment, stdout=log, stderr=log
            )
            processes.append(runtime)
        wait("http://127.0.0.1:11434/api/version", runtime)
        with (root / "app.log").open("w") as log:
            app = subprocess.Popen(
                [sys.executable, "-m", "fih", "--data-dir", str(root / "data"), "serve", "--port", "8788"],
                env=environment,
                stdout=log,
                stderr=log,
            )
            processes.append(app)
        wait("http://127.0.0.1:8788/api/health", app)
        evidence = run(
            "http://127.0.0.1:8788",
            root / "data",
            root / "acceptance.json",
            restart=False,
            defer_sandbox=True,
        )
        evidence["network_isolation"] = {
            "method": "Inference and app in one bubblewrap network namespace; generated code in a separate bubblewrap network namespace because the OS rejects nested unprivileged namespaces. Host networking remains unchanged.",
            "interfaces": interfaces,
            "external_connect_blocked": blocked,
            "external_connect_error": reason,
            "ollama_models": "existing local artifacts; no acquisition attempted",
        }
        (root / "acceptance.json").write_text(json.dumps(evidence, indent=2))
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inside")
    p.add_argument("--output", default="docs/forge/evidence/offline.json")
    a = p.parse_args()
    if a.inside:
        return inside(a.inside)
    if not shutil.which("bwrap"):
        raise SystemExit("bubblewrap is required for the offline verification")
    response = httpx.post("http://127.0.0.1:8787/api/models/unload", timeout=30, trust_env=False)
    response.raise_for_status()
    root = (Path.cwd() / ".forge" / ("offline-" + uuid.uuid4().hex[:8])).resolve()
    root.mkdir(parents=True)
    command = [
        "bwrap",
        "--unshare-net",
        "--unshare-pid",
        "--die-with-parent",
        "--ro-bind",
        "/",
        "/",
        "--proc",
        "/proc",
        "--dev-bind",
        "/dev",
        "/dev",
        "--tmpfs",
        "/tmp",
        "--bind",
        str(root),
        str(root),
        sys.executable,
        "-m",
        "fih.offline_check",
        "--inside",
        str(root),
    ]
    result = subprocess.run(command)
    if result.returncode == 0:
        from .tools import run_python

        evidence = json.loads((root / "acceptance.json").read_text())
        check = next(c for c in evidence["checks"] if c["name"] == "generated_code_executed_tests")
        details = check["details"]
        execution = run_python(details["code"], details["tests"])
        check["passed"] = execution["exit_code"] == 0 and details["nonce"] in execution["stdout"].splitlines()
        check["details"]["execution"] = execution
        evidence["passed"] = all(c["passed"] is True for c in evidence["checks"])
        evidence["finished_at"] = utcnow()
        (root / "acceptance.json").write_text(json.dumps(evidence, indent=2))
    if (root / "acceptance.json").exists():
        output = Path(a.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / "acceptance.json", output)
    if result.returncode:
        raise SystemExit(result.returncode)
    if not evidence["passed"]:
        raise SystemExit("An offline acceptance check failed")
    print("Offline acceptance passed; evidence:", a.output)


if __name__ == "__main__":
    main()
