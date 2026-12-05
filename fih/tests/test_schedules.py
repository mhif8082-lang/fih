from concurrent.futures import ThreadPoolExecutor
import pytest
from fih.storage import Store
from fih.jobs import JobStore


def test_schedules_are_disabled_until_enabled_and_due_claim_is_atomic(tmp_path):
    from fih.schedules import Schedules

    store = Store(tmp_path / "data")
    schedules = Schedules(store)
    row = schedules.create("Inspect project", tmp_path, every_seconds=60, access="read")
    assert not row["enabled"] and schedules.tick(now=1000) == []
    schedules.enable(row["id"], now=1000)
    assert schedules.tick(now=1059) == []
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda _: Schedules(Store(store.data_dir)).tick(now=1060), range(4)))
    ids = [job for rows in results for job in rows]
    assert len(ids) == 1 and JobStore(store).get(ids[0])["status"] == "queued"
    assert schedules.tick(now=9999) == []  # Never overlap an unfinished run.
    schedules.disable(row["id"], cancel=True)
    assert JobStore(store).get(ids[0])["status"] == "cancelled"


def test_uncertain_effect_disables_schedule_instead_of_repeating(tmp_path):
    from fih.schedules import Schedules

    store = Store(tmp_path / "data")
    s = Schedules(store)
    r = s.create("Task", tmp_path, every_seconds=60)
    s.enable(r["id"], now=1000)
    job = s.tick(now=1060)[0]
    jobs = JobStore(store)
    token = jobs.claim(job)
    jobs.checkpoint(job, token, {}, side_effect="pending")
    jobs.finish(job, token, "interrupted")
    assert s.tick(now=1120) == []
    row = s.get(r["id"])
    assert not row["enabled"] and "reconcile" in row["last_error"]
    with pytest.raises(ValueError, match="reconcile"):
        s.enable(r["id"])


def test_revoked_schedule_grant_does_not_queue_work(tmp_path):
    from fih.schedules import Schedules
    import json

    store = Store(tmp_path / "data")
    s = Schedules(store)
    r = s.create("Task", tmp_path, every_seconds=60)
    payload = json.loads(r["payload_json"])
    store.execute("UPDATE permission_grants SET decision='deny' WHERE id=?", (payload["grant_id"],))
    s.enable(r["id"], now=1000)
    assert s.tick(now=1060) == [] and not s.get(r["id"])["enabled"]
    assert store.query("SELECT * FROM jobs") == []
