"""Shared job ownership, cooperative cancellation and non-retrying recovery."""

from __future__ import annotations
import json, os, sqlite3, time, uuid
import psutil
from .storage import utcnow

TERMINAL = {"cancelled", "failed", "interrupted", "completed"}
STATES = TERMINAL | {"queued", "running", "waiting_for_input"}


class JobStore:
    def __init__(self, store):
        self.store = store

    def list(self, limit=100):
        return [
            {k: v for k, v in r.items() if k != "owner_token"}
            for r in self.store.query(
                "SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (max(1, min(int(limit), 1000)),)
            )
        ]

    def get(self, id):
        rows = self.store.query("SELECT * FROM jobs WHERE id=?", (int(id),))
        if not rows:
            raise ValueError("Job not found")
        return rows[0]

    def create(self, kind, payload, conversation_id=None, max_attempts=1):
        if not isinstance(payload, dict) or len(json.dumps(payload).encode()) > 131072:
            raise ValueError("Job payload must be an object within128KiB")
        self.recover()
        run = uuid.uuid4().hex
        try:
            id = self.store.execute(
                "INSERT INTO jobs(kind,status,payload_json,run_id,conversation_id,max_attempts) VALUES (?,?,?,?,?,?)",
                (kind, "queued", json.dumps(payload), run, conversation_id, max_attempts),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError("This session already has an active task; wait, cancel or branch it") from exc
        self.store.audit("job.created", {"id": id, "run_id": run, "kind": kind})
        return self.get(id)

    def claim(self, id):
        token = uuid.uuid4().hex
        with self.store.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            changed = c.execute(
                "UPDATE jobs SET status='running',owner_pid=?,owner_started=?,owner_token=?,lease_until=?,attempts=attempts+1,started_at=?,updated_at=? WHERE id=? AND status='queued' AND cancel_requested=0 AND attempts<max_attempts",
                (
                    os.getpid(),
                    psutil.Process().create_time(),
                    token,
                    time.time() + 15,
                    utcnow(),
                    utcnow(),
                    id,
                ),
            ).rowcount
        return token if changed else None

    def _owned(self, c, id, token):
        r = c.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone()
        if not r or r["owner_token"] != token or r["status"] not in {"running", "waiting_for_input"}:
            raise PermissionError("Job lease belongs to another owner or the job has ended")
        return r

    def heartbeat(self, id, token):
        with self.store.connect() as c:
            r = self._owned(c, id, token)
            c.execute(
                "UPDATE jobs SET lease_until=?,updated_at=? WHERE id=?", (time.time() + 15, utcnow(), id)
            )
            return bool(r["cancel_requested"])

    def cancelled(self, id):
        return bool(self.get(id)["cancel_requested"])

    def cancel(self, id):
        self.get(id)
        with self.store.connect() as c:
            c.execute(
                "UPDATE jobs SET cancel_requested=1,status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,updated_at=? WHERE id=? AND status IN ('queued','running','waiting_for_input')",
                (utcnow(), id),
            )
        row = self.get(id)
        return {"id": id, "status": row["status"], "cancel_requested": bool(row["cancel_requested"])}

    def checkpoint(self, id, token, state, side_effect=None):
        raw = json.dumps(state, ensure_ascii=False, allow_nan=False)
        if len(raw.encode()) > 65536:
            raise ValueError("Task state exceeds64KiB; store large data as artifacts")
        with self.store.connect() as c:
            self._owned(c, id, token)
            if side_effect is not None and side_effect not in {"none", "pending", "committed", "unknown"}:
                raise ValueError("Invalid side-effect state")
            c.execute(
                "UPDATE jobs SET state_json=?,side_effect_state=COALESCE(?,side_effect_state),updated_at=? WHERE id=?",
                (raw, side_effect, utcnow(), id),
            )
            seq = c.execute(
                "SELECT COALESCE(MAX(sequence),-1)+1 FROM checkpoints WHERE job_id=?", (id,)
            ).fetchone()[0]
            c.execute("INSERT INTO checkpoints(job_id,sequence,state_json) VALUES (?,?,?)", (id, seq, raw))

    def finish(self, id, token, status, result=None, error=None):
        if status not in TERMINAL | {"waiting_for_input"}:
            raise ValueError("Invalid final job state")
        with self.store.connect() as c:
            r = self._owned(c, id, token)
            if r["cancel_requested"] and status == "completed":
                status = "cancelled"
            c.execute(
                "UPDATE jobs SET status=?,progress=?,result_json=?,error=?,finished_at=?,updated_at=?,lease_until=NULL,side_effect_state=CASE WHEN side_effect_state='pending' THEN 'unknown' ELSE side_effect_state END WHERE id=?",
                (
                    status,
                    int(status == "completed"),
                    json.dumps(result or {}, allow_nan=False),
                    error,
                    utcnow(),
                    utcnow(),
                    id,
                ),
            )
        self.store.audit("job.finished", {"id": id, "status": status})
        return self.get(id)

    def recover(self):
        recovered = []
        for row in self.store.query(
            "SELECT * FROM jobs WHERE owner_token IS NOT NULL AND status IN ('running','waiting_for_input')"
        ):
            try:
                alive = abs(psutil.Process(row["owner_pid"]).create_time() - row["owner_started"]) < 0.01
            except (psutil.Error, TypeError):
                alive = False
            # A slow live owner is never silently replaced, even after its lease expires.
            if alive:
                continue
            with self.store.connect() as c:
                c.execute(
                    "UPDATE jobs SET status='interrupted',error='Owner exited; inspect task checkpoint and reconcile unknown side effects before retrying',side_effect_state=CASE WHEN side_effect_state='pending' THEN 'unknown' ELSE side_effect_state END,finished_at=?,updated_at=?,lease_until=NULL WHERE id=? AND owner_token=? AND status IN ('running','waiting_for_input')",
                    (utcnow(), utcnow(), row["id"], row["owner_token"]),
                )
            recovered.append(row["id"])
        return recovered
