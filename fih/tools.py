"""Bounded, application-owned tools. Model output never grants permissions."""

from __future__ import annotations
import ast, json, math, operator, os, shutil, signal, subprocess, tempfile, time
from pathlib import Path

DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a bounded numeric expression without files or network.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "maxLength": 500}},
                "required": ["expression"],
                "additionalProperties": False,
            },
        },
    }
]


def calculate(expression):
    if not isinstance(expression, str) or len(expression) > 500:
        raise ValueError("Expression is limited to 500 characters")
    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }

    def visit(node, depth=0):
        if depth > 20:
            raise ValueError("Expression is too deeply nested")
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            v = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = visit(node.operand, depth + 1) * (1 if isinstance(node.op, ast.UAdd) else -1)
        elif isinstance(node, ast.BinOp) and type(node.op) in binary:
            a, b = visit(node.left, depth + 1), visit(node.right, depth + 1)
            if isinstance(node.op, ast.Pow) and abs(b) > 100:
                raise ValueError("Exponent is limited to 100")
            v = binary[type(node.op)](a, b)
        else:
            raise ValueError("Only numeric arithmetic is permitted")
        if not isinstance(v, (float, int)) or not math.isfinite(v) or abs(v) > 1e100:
            raise ValueError("Result exceeds numeric limits")
        return v

    try:
        return {"value": visit(ast.parse(expression, mode="eval").body), "expression": expression}
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError) as e:
        raise ValueError(str(e)) from e


def run_python(code, tests="", timeout=10):
    if len(code) + len(tests) > 100000:
        raise ValueError("Code and tests are limited to 100 KB")
    if not shutil.which("bwrap"):
        raise RuntimeError(
            "Sandbox unavailable: install bubblewrap. Code execution is disabled until isolation works."
        )
    timeout = max(1, min(int(timeout), 20))
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="forge-sandbox-") as tmp:
        root = Path(tmp)
        (root / "main.py").write_text(code + "\n\n" + tests)
        wrapper = """import resource,runpy,os,json
resource.setrlimit(resource.RLIMIT_AS,(536870912,536870912))
resource.setrlimit(resource.RLIMIT_CPU,(20,20))
resource.setrlimit(resource.RLIMIT_FSIZE,(1048576,1048576))
resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
resource.setrlimit(resource.RLIMIT_NOFILE,(64,64))
try:
 runpy.run_path('/work/main.py',run_name='__main__')
finally:
 artifacts=[]
 for name in os.listdir('/work')[:128]:
  path='/work/'+name
  if name!='main.py' and not os.path.islink(path) and os.path.isfile(path) and os.path.getsize(path)<=65536:
   with open(path,'rb') as source: artifacts.append({'name':name,'text':source.read(65536).decode(errors='replace')})
  if len(artifacts)>=10: break
 with os.fdopen(ARTIFACT_FD,'w') as output: json.dump(artifacts,output)
"""
        args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--ro-bind", "/usr", "/usr"]
        for location in ["/lib", "/lib64"]:
            if Path(location).exists():
                args += ["--ro-bind", location, location]
        args += [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--size",
            "8388608",
            "--tmpfs",
            "/dev/shm",
            "--remount-ro",
            "/dev",
            "--size",
            "8388608",
            "--tmpfs",
            "/tmp",
            "--size",
            "4194304",
            "--tmpfs",
            "/work",
            "--ro-bind",
            str(root / "main.py"),
            "/work/main.py",
            "--remount-ro",
            "/",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/bin",
            "--setenv",
            "HOME",
            "/tmp",
        ]
        timed_out = False
        # Captures have no pathname inside /work. Never reopen a child-controlled
        # path in the parent namespace, where symlinks resolve against the host.
        with (
            tempfile.TemporaryFile() as out,
            tempfile.TemporaryFile() as err,
            tempfile.TemporaryFile() as artifact_output,
        ):
            args += [
                "/usr/bin/python3",
                "-I",
                "-c",
                wrapper.replace("ARTIFACT_FD", str(artifact_output.fileno())),
            ]
            process = subprocess.Popen(
                args, stdout=out, stderr=err, pass_fds=(artifact_output.fileno(),), start_new_session=True
            )
            try:
                process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            out.seek(0)
            err.seek(0)
            stdout = out.read(65536).decode(errors="replace")
            stderr = err.read(65536).decode(errors="replace")
            artifact_output.seek(0)
            try:
                candidates = json.loads(artifact_output.read(1048576))
            except (ValueError, UnicodeError):
                candidates = []
            artifacts = []
            for item in candidates[:10] if isinstance(candidates, list) else []:
                if (
                    isinstance(item, dict)
                    and isinstance(item.get("name"), str)
                    and Path(item["name"]).name == item["name"]
                    and isinstance(item.get("text"), str)
                    and len(item["text"]) <= 65536
                ):
                    artifacts.append({"name": item["name"], "text": item["text"]})
        return {
            "exit_code": process.returncode,
            "stdout": stdout,
            "stderr": stderr,
            "timed_out": timed_out,
            "duration_seconds": time.monotonic() - started,
            "scope": {
                "filesystem": "temporary /work 4MiB, /tmp 8MiB, /dev/shm 8MiB; system libraries read-only; no home",
                "network": "none",
                "memory_mib": 512,
                "child_processes": "disabled",
                "timeout_seconds": timeout,
            },
            "artifacts": artifacts,
        }
