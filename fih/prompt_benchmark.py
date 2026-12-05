"""Foreground, cancellable prompt comparison with durable observation records.

python -m forge.prompt_benchmark --model forge-qwen35-4b:latest --repetitions 3
"""

from __future__ import annotations
import argparse, asyncio, hashlib, json, os
from pathlib import Path
from .storage import Store, utcnow
from .jobs import JobStore
from .runtime import OllamaProvider, InferenceManager
from .prompting import run_evaluations


async def run(args):
    store = Store(Path(args.data_dir))
    jobs = JobStore(store)
    row = jobs.create(
        "prompt_benchmark", {"model": args.model, "repetitions": args.repetitions, "cases": args.cases}
    )
    token = jobs.claim(row["id"])
    cancel = asyncio.Event()
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    observations = output.with_suffix(".ndjson")
    if output.exists() or observations.exists():
        jobs.finish(row["id"], token, "failed", error="Evidence output already exists")
        raise ValueError("Choose a new output path; previous evidence is preserved")
    provider = OllamaProvider()
    manager = InferenceManager(provider, store.data_dir)

    async def heartbeat():
        while True:
            if jobs.heartbeat(row["id"], token):
                cancel.set()
            await asyncio.sleep(0.25)

    watcher = asyncio.create_task(heartbeat())
    count = 0
    print(
        json.dumps({"job_id": row["id"], "status": "running", "observations": str(observations)}), flush=True
    )

    def record(value):
        nonlocal count
        count += 1
        with observations.open("a") as f:
            f.write(json.dumps(value, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        jobs.checkpoint(
            row["id"],
            token,
            {
                "observations": count,
                "path": str(observations),
                "last_case": value["case_id"],
                "last_variant": value["variant"],
            },
        )
        print(
            json.dumps(
                {
                    "job_id": row["id"],
                    "observation": count,
                    "case": value["case_id"],
                    "variant": value["variant"],
                    "success": value["task_success"],
                }
            ),
            flush=True,
        )

    try:
        models = await provider.models()
        report = await run_evaluations(
            manager,
            models,
            model=args.model,
            profile="maximum",
            repetitions=args.repetitions,
            case_ids=args.cases or None,
            max_tokens=384,
            cancel=cancel,
            on_record=record,
        )
        report.update(
            created_at=utcnow(),
            runtime=await provider.health(),
            job_id=row["id"],
            source_sha256=hashlib.sha256(
                b"".join(p.name.encode() + p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
            ).hexdigest(),
        )
        output.write_text(json.dumps(report, indent=2) + "\n")
        jobs.finish(
            row["id"],
            token,
            "cancelled" if cancel.is_set() else "completed",
            {"report": str(output), "observations": count, "evaluation_status": report["status"]},
        )
        return report
    except BaseException as exc:
        jobs.finish(
            row["id"],
            token,
            "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed",
            error=str(exc),
        )
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        await provider.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=".forge")
    p.add_argument("--model", required=True)
    p.add_argument("--repetitions", type=int, default=3)
    p.add_argument("--cases", nargs="+")
    p.add_argument("--output", default="docs/forge/evidence/prompt-evaluation.json")
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
