"""Visible foreground runner for explicitly submitted local agent jobs.

python -m forge.runner --data-dir .forge --once
No daemon, automatic retry or schedule is installed by importing this module.
"""

import argparse, asyncio, json, os
from pathlib import Path
from .agent import Agent
from .jobs import JobStore
from .storage import Store, utcnow


def prepare_payload(
    store, objective, workspace, access="workspace", model="auto", profile="maximum", max_steps=8, timeout=300
):
    if not objective.strip() or len(objective) > 50000:
        raise ValueError("Objective must contain1–50,000 characters")
    if access not in {"read", "workspace", "full"}:
        raise ValueError("Unknown access mode")
    if profile not in {"quiet", "balanced", "maximum"}:
        raise ValueError("Unknown performance profile")
    if not 1 <= max_steps <= 24 or not 1 <= timeout <= 1800:
        raise ValueError("Job step or time budget is out of bounds")
    workspace = str(Path(workspace).expanduser().resolve(strict=True))
    scope = {"workspace": workspace, "access": access, "uid": os.getuid(), "native_runner": True}
    grant = store.execute(
        "INSERT INTO permission_grants(tool_name,scope,decision) VALUES ('runner.agent',?,'allow')",
        (json.dumps(scope, sort_keys=True),),
    )
    return dict(
        scope,
        objective=objective,
        model=model,
        profile=profile,
        max_steps=max_steps,
        timeout=timeout,
        grant_id=grant,
    )


def enqueue(
    store, objective, workspace, access="workspace", model="auto", profile="maximum", max_steps=8, timeout=300
):
    return JobStore(store).create(
        "agent", prepare_payload(store, objective, workspace, access, model, profile, max_steps, timeout)
    )


async def work_once(store, emit=None):
    jobs = JobStore(store)
    jobs.recover()
    queued = store.query(
        "SELECT * FROM jobs WHERE kind='agent' AND status='queued' AND conversation_id IS NULL ORDER BY id LIMIT1".replace(
            "LIMIT1", "LIMIT 1"
        )
    )
    if not queued:
        return None
    row = queued[0]
    payload = json.loads(row["payload_json"])
    grant = store.query("SELECT * FROM permission_grants WHERE id=?", (payload.get("grant_id"),))
    valid = (
        grant
        and grant[0]["tool_name"] == "runner.agent"
        and grant[0]["decision"] == "allow"
        and not grant[0]["revoked_at"]
        and (not grant[0]["expires_at"] or grant[0]["expires_at"] > utcnow())
    )
    expected = {k: payload.get(k) for k in ("workspace", "access", "uid", "native_runner")}
    if not valid or json.loads(grant[0]["scope"]) != expected or expected["uid"] != os.getuid():
        token = jobs.claim(row["id"])
        if token:
            jobs.finish(
                row["id"],
                token,
                "failed",
                error="Runner grant unavailable, expired or changed; no task executed",
            )
        return {"id": row["id"], "status": "failed", "error": "Invalid runner grant"}
    agent = Agent(
        store,
        payload["workspace"],
        access=payload["access"],
        model=payload["model"],
        profile=payload["profile"],
        max_steps=payload["max_steps"],
        timeout=payload["timeout"],
    )
    # Atomic claim occurs inside Agent.run; competing workers cannot execute twice.
    try:
        final = None
        async for event in agent.run(payload["objective"], job_id=row["id"]):
            final = event
            if emit:
                emit(event)
        return final
    finally:
        await agent.close()


async def serve(store, once=False):
    from .schedules import Schedules

    while True:
        for id in Schedules(store).tick():
            print(json.dumps({"type": "scheduled", "job_id": id}), flush=True)
        await work_once(store, lambda e: print(json.dumps(e, ensure_ascii=False), flush=True))
        if once:
            return
        await asyncio.sleep(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", default=os.environ.get("FORGE_DATA_DIR", ".forge"))
    p.add_argument("--once", action="store_true")
    a = p.parse_args()
    try:
        asyncio.run(serve(Store(Path(a.data_dir)), a.once))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
