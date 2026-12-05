import concurrent.futures, json, time
import pytest
from fih.storage import Store


def test_only_one_owner_can_claim_and_cancel_is_durable(tmp_path):
    from fih.jobs import JobStore

    store = Store(tmp_path)
    jobs = JobStore(store)
    job = jobs.create("agent", {"objective": "inspect"})
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: JobStore(Store(tmp_path)).claim(job["id"]), range(4)))
    winners = [x for x in results if x]
    assert len(winners) == 1
    assert jobs.cancel(job["id"])["cancel_requested"]
    assert jobs.cancelled(job["id"])
    jobs.finish(job["id"], winners[0], "cancelled", {"verified": False})
    assert jobs.get(job["id"])["status"] == "cancelled"


def test_dead_owner_external_side_effect_is_not_retried(tmp_path):
    from fih.jobs import JobStore

    store = Store(tmp_path)
    j = JobStore(store)
    row = j.create("agent", {})
    token = j.claim(row["id"])
    j.checkpoint(row["id"], token, {"next_action": "verify shell result"}, side_effect="pending")
    store.execute("UPDATE jobs SET owner_pid=99999999,lease_until=0 WHERE id=?", (row["id"],))
    j.recover()
    r = j.get(row["id"])
    assert r["status"] == "interrupted" and r["side_effect_state"] == "unknown"
    assert not j.claim(row["id"])
    assert "verify shell result" in r["state_json"]


def test_session_single_writer_and_owner_checked_updates(tmp_path):
    from fih.jobs import JobStore

    store = Store(tmp_path)
    j = JobStore(store)
    session = store.create_conversation("test")["id"]
    a = j.create("agent", {}, conversation_id=session)
    with pytest.raises(ValueError, match="active"):
        j.create("agent", {}, conversation_id=session)
    t = j.claim(a["id"])
    with pytest.raises(PermissionError):
        j.finish(a["id"], "wrong", "completed", {})
    j.finish(a["id"], t, "completed", {})
    assert j.create("agent", {}, conversation_id=session)["id"] > a["id"]


def test_running_agent_can_be_cancelled_from_another_store(tmp_path):
    import asyncio
    from fih.jobs import JobStore
    from fih.agent import Agent
    from fih.tests.test_agent import Provider

    class Waiting(Provider):
        async def stream(self, payload, cancel):
            yield {"message": {"content": "started"}}
            await cancel.wait()

    async def run():
        a = Agent(Store(tmp_path / "data"), tmp_path, provider=Waiting())
        events = []
        async for e in a.run("wait"):
            events.append(e)
            if e["type"] == "token":
                JobStore(Store(tmp_path / "data")).cancel(a.job_id)
        assert events[-1]["status"] == "cancelled"
        assert JobStore(a.store).get(a.job_id)["status"] == "cancelled"

    asyncio.run(run())


def test_runner_requires_unchanged_active_grant(tmp_path):
    import asyncio
    from fih.runner import enqueue, work_once

    store = Store(tmp_path / "data")
    row = enqueue(store, "Do nothing", tmp_path)
    grant = json.loads(row["payload_json"])["grant_id"]
    store.execute("UPDATE permission_grants SET revoked_at=? WHERE id=?", ("2026-01-01", grant))
    result = asyncio.run(work_once(store))
    assert result["status"] == "failed"
    assert store.query("SELECT * FROM tool_calls") == []
