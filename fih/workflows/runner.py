from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .config import FinanceConfig, MLConfig, MathConfig

MAX_DATA_BYTES = 32 * 1024 * 1024
MAX_ROWS = 50000


def _hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _csv_data(path: Path):
    if not path.is_file() or path.stat().st_size > MAX_DATA_BYTES:
        raise ValueError("dataset must be a regular CSV file <= 32 MiB")
    with path.open("rb") as file:
        raw = file.read(MAX_DATA_BYTES + 1)
    if len(raw) > MAX_DATA_BYTES:
        raise ValueError("dataset exceeds 32 MiB")
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
        names = reader.fieldnames or []
        if not names or len(names) > 100 or len(set(names)) != len(names):
            raise ValueError("CSV must have 1..100 unique column names")
        rows = []
        for row in reader:
            if len(rows) >= MAX_ROWS:
                raise ValueError("dataset exceeds 50000 rows")
            if None in row or any(value is None for value in row.values()):
                raise ValueError("CSV row does not match header")
            rows.append(row)
    except (UnicodeError, csv.Error) as exc:
        raise ValueError(f"Invalid UTF-8 CSV: {exc}") from exc
    return raw, rows


def _run(kind, source, output_dir=None, cancel=None):
    if cancel is not None and cancel.is_set():
        raise ValueError("Workflow cancelled before execution")
    source = Path(source).expanduser().resolve(strict=True)
    if source.stat().st_size > 256 * 1024:
        raise ValueError("config exceeds 256 KiB")
    raw = source.read_bytes()
    config = {"math": MathConfig, "ml": MLConfig, "finance": FinanceConfig}[kind].model_validate_json(raw)
    payload = {"kind": kind, "config": config.model_dump()}
    provenance = {
        "config_path": str(source),
        "config_sha256": _hash(raw),
        "python": platform.python_version(),
        "offline": True,
        "synthetic": config.synthetic,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    data_raw = None
    if kind != "math":
        dataset = Path(config.dataset).expanduser()
        if not dataset.is_absolute():
            dataset = source.parent / dataset
        dataset = dataset.resolve(strict=True)
        data_raw, rows = _csv_data(dataset)
        payload["rows"] = rows
        provenance.update(
            dataset_path=str(dataset),
            dataset_sha256=_hash(data_raw),
            dataset_bytes=len(data_raw),
            dataset_rows=len(rows),
        )
    versions = {}
    for dependency in ("numpy", "scipy", "sympy", "scikit-learn"):
        try:
            versions[dependency] = importlib.metadata.version(dependency)
        except importlib.metadata.PackageNotFoundError:
            versions[dependency] = "unavailable"
    provenance["dependencies"] = versions
    provenance["workflow_code_sha256"] = _hash(
        b"".join(p.name.encode() + p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
    )
    env = {k: v for k, v in os.environ.items() if k in {"PATH", "LANG", "LC_ALL", "TZ", "SYSTEMROOT"}}
    env.update(
        PYTHONPATH=str(Path(__file__).resolve().parents[2]),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    proc = subprocess.Popen(
        [sys.executable, "-m", "fih.workflows.worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + config.timeout_seconds
        pending = json.dumps(payload)
        while True:
            if cancel is not None and cancel.is_set():
                raise ValueError("Workflow cancelled; owned worker terminated")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise subprocess.TimeoutExpired(proc.args, config.timeout_seconds)
            try:
                stdout, stderr = proc.communicate(pending, timeout=min(0.2, remaining))
                break
            except subprocess.TimeoutExpired:
                pending = None
        if cancel is not None and cancel.is_set():
            raise ValueError("Workflow cancelled before artifact creation")
    except BaseException as exc:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        if isinstance(exc, subprocess.TimeoutExpired):
            raise ValueError(
                f"Workflow exceeded {config.timeout_seconds} seconds; owned worker was terminated"
            ) from exc
        raise
    if proc.returncode:
        try:
            reason = json.loads(stdout).get("error")
        except (ValueError, AttributeError):
            reason = (stderr or "computation worker failed")[-3000:]
        raise ValueError(reason)
    result = json.loads(stdout)
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else source.parent
        / "forge-runs"
        / f'{kind}-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")}-{uuid.uuid4().hex[:8]}'
    )
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    # Exclusive creation prevents overwriting a previous run or user artifacts.
    (output / "source-config.json").write_bytes(raw)
    replay_config = config.model_dump()
    if data_raw is not None:
        replay_config["dataset"] = "dataset.csv"
    (output / "config.json").write_text(json.dumps(replay_config, indent=2) + "\n")
    if data_raw is not None:
        (output / "dataset.csv").write_bytes(data_raw)
    artifacts = {
        "report": str(output / "report.json"),
        "config": str(output / "config.json"),
        "source_config": str(output / "source-config.json"),
    }
    if data_raw is not None:
        artifacts["dataset"] = str(output / "dataset.csv")
    for name, rows in result.pop("tables", {}).items():
        if name not in {"predictions", "equity", "trades"}:
            raise ValueError("unknown computation artifact")
        path = output / f"{name}.csv"
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]) if rows else ["empty"])
            writer.writeheader()
            writer.writerows(rows)
        artifacts[name] = str(path)
    report = {
        "schema_version": 1,
        "workflow": kind,
        "status": "completed",
        "provenance": provenance,
        "settings": config.model_dump(),
        **result,
        "artifacts": artifacts,
    }
    report["artifact_sha256"] = {
        name: _hash(Path(path).read_bytes()) for name, path in artifacts.items() if name != "report"
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


def run_math(config, output_dir=None, *, cancel=None):
    return _run("math", config, output_dir, cancel)


def run_ml(config, output_dir=None, *, cancel=None):
    return _run("ml", config, output_dir, cancel)


def run_backtest(config, output_dir=None, *, cancel=None):
    return _run("finance", config, output_dir, cancel)
