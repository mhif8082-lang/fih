"""Opt-in interval schedules serviced only by the visible foreground runner."""

import json, time, uuid
from .jobs import JobStore
from .storage import utcnow


class Schedules:
    def __init__(self, store):
        self.store = store

    def list(self):
        return self.store.query("SELECT * FROM schedules ORDER BY id")

    def get(self, id):
        rows = self.store.query("SELECT * FROM schedules WHERE id=?", (int(id),))
        if not rows:
            raise ValueError("Schedule not found")
        return rows[0]

    def create(self, objective, workspace, every_seconds, **options):
        if type(every_seconds) is not int or not 60 <= every_seconds <= 31536000:
            raise ValueError("Interval must be60–31536000 seconds")
        from .runner import prepare_payload

        payload = prepare_payload(self.store, objective, workspace, **options)
        id = self.store.execute(
            "INSERT INTO schedules(objective,payload_json,every_seconds) VALUES (?,?,?)",
            (objective, json.dumps(payload), every_seconds),
        )
        self.store.audit("schedule.created_disabled", {"id": id})
        return self.get(id)

    def _unresolved(self, job):
        return job and (
            job["side_effect_state"] == "unknown" or job["status"] in {"interrupted", "waiting_for_input"}
        )

    def enable(self, id, now=None):
        row = self.get(id)
        previous = JobStore(self.store).get(row["last_job_id"]) if row["last_job_id"] else None
        if self._unresolved(previous):
            raise ValueError(
                "Inspect and reconcile the unresolved job; create a new schedule only after deciding repetition is appropriate"
            )
        self.store.execute(
            "UPDATE schedules SET enabled=1,next_run=?,last_error=NULL,updated_at=? WHERE id=?",
            ((time.time() if now is None else now) + row["every_seconds"], utcnow(), id),
        )
        self.store.audit("schedule.enabled", {"id": id})
        return self.get(id)

    def disable(self, id, cancel=False):
        row = self.get(id)
        self.store.execute("UPDATE schedules SET enabled=0,updated_at=? WHERE id=?", (utcnow(), id))
        if cancel and row["last_job_id"]:
            JobStore(self.store).cancel(row["last_job_id"])
        self.store.audit("schedule.disabled", {"id": id, "cancel_active": cancel})
        return self.get(id)

    def tick(self, now=None):
        now = time.time() if now is None else now
        created = []
        with self.store.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            for row in c.execute(
                "SELECT * FROM schedules WHERE enabled=1 AND next_run<=? ORDER BY id", (now,)
            ).fetchall():
                previous = (
                    c.execute("SELECT * FROM jobs WHERE id=?", (row["last_job_id"],)).fetchone()
                    if row["last_job_id"]
                    else None
                )
                if self._unresolved(previous):
                    c.execute(
                        "UPDATE schedules SET enabled=0,last_error='Inspect and reconcile unresolved side effects before repetition',updated_at=? WHERE id=?",
                        (utcnow(), row["id"]),
                    )
                    continue
                if previous and previous["status"] in {"queued", "running"}:
                    continue
                payload = json.loads(row["payload_json"])
                grant = c.execute(
                    "SELECT * FROM permission_grants WHERE id=?", (payload["grant_id"],)
                ).fetchone()
                expected = {k: payload.get(k) for k in ("workspace", "access", "uid", "native_runner")}
                valid = (
                    grant
                    and grant["tool_name"] == "runner.agent"
                    and grant["decision"] == "allow"
                    and not grant["revoked_at"]
                    and (not grant["expires_at"] or grant["expires_at"] > utcnow())
                    and json.loads(grant["scope"]) == expected
                )
                if not valid:
                    c.execute(
                        "UPDATE schedules SET enabled=0,last_error='Schedule grant unavailable or revoked',updated_at=? WHERE id=?",
                        (utcnow(), row["id"]),
                    )
                    continue
                payload["schedule_id"] = row["id"]
                job = c.execute(
                    "INSERT INTO jobs(kind,status,payload_json,run_id,max_attempts) VALUES ('agent','queued',?,?,1)",
                    (json.dumps(payload), uuid.uuid4().hex),
                ).lastrowid
                c.execute(
                    "UPDATE schedules SET last_job_id=?,next_run=?,last_error=NULL,updated_at=? WHERE id=?",
                    (job, now + row["every_seconds"], utcnow(), row["id"]),
                )
                created.append(job)
        return created
