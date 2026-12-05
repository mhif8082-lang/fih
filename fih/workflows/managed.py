"""Application ownership and backup references for deterministic workflows."""

from __future__ import annotations
import hashlib, json, time, uuid
from pathlib import Path
from ..jobs import JobStore
from .runner import run_math, run_ml, run_backtest


def run_managed(store, kind, config, output_dir=None, cancel=None):
    runners = {"math": run_math, "ml": run_ml, "finance": run_backtest}
    if kind not in runners:
        raise ValueError("Unknown workflow kind")
    jobs = JobStore(store)
    row = jobs.create(
        "workflow",
        {
            "kind": kind,
            "config": str(Path(config).expanduser().resolve()),
            "output_dir": str(output_dir) if output_dir else None,
        },
    )
    token = jobs.claim(row["id"])
    managed = output_dir is None
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else store.managed_path("managed/experiments/" + kind + "-" + uuid.uuid4().hex)
    )

    class Cancellation:
        last = 0
        requested = False

        def is_set(self):
            if time.monotonic() - self.last > 0.25:
                self.requested = jobs.heartbeat(row["id"], token)
                self.last = time.monotonic()
            return self.requested or bool(cancel and cancel.is_set())

    control = Cancellation()
    try:
        jobs.checkpoint(
            row["id"],
            token,
            {"next_action": "Run bounded computation", "output": str(output)},
            side_effect="pending",
        )
        report = runners[kind](config, output_dir=output, cancel=control)
        report["job_id"] = row["id"]
        report["managed_artifacts"] = {}
        if managed:
            with store.managed_lock:
                report["managed_artifacts"] = {
                    name: str(Path(path).relative_to(store.data_dir))
                    for name, path in report["artifacts"].items()
                }
                Path(report["artifacts"]["report"]).write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n"
                )
                with store.connect() as connection:
                    connection.execute("BEGIN IMMEDIATE")
                    for name, relative in report["managed_artifacts"].items():
                        data = store.managed_path(relative).read_bytes()
                        connection.execute(
                            "INSERT INTO managed_files(path,size_bytes,sha256,kind,state) VALUES (?,?,?,'experiment','ready')",
                            (relative, len(data), hashlib.sha256(data).hexdigest()),
                        )
        jobs.checkpoint(
            row["id"],
            token,
            {
                "next_action": "Inspect completed report",
                "report": report["artifacts"]["report"],
                "managed_artifacts": report["managed_artifacts"],
            },
            side_effect="committed",
        )
        jobs.finish(
            row["id"],
            token,
            "completed",
            {
                "report": report["artifacts"]["report"],
                "managed_artifacts": report["managed_artifacts"],
                "provenance": report["provenance"],
            },
        )
        return report
    except BaseException as exc:
        cancelled = (
            isinstance(exc, KeyboardInterrupt) or control.requested or bool(cancel and cancel.is_set())
        )
        jobs.finish(
            row["id"], token, "cancelled" if cancelled else "failed", {"output": str(output)}, str(exc)
        )
        raise
