CREATE TABLE schedules (
 id INTEGER PRIMARY KEY,
 objective TEXT NOT NULL CHECK(length(objective) BETWEEN 1 AND 50000),
 payload_json TEXT NOT NULL CHECK(json_valid(payload_json)),
 every_seconds INTEGER NOT NULL CHECK(every_seconds BETWEEN 60 AND 31536000),
 enabled INTEGER NOT NULL DEFAULT 0 CHECK(enabled IN (0,1)),
 next_run REAL,
 last_job_id INTEGER REFERENCES jobs(id) ON DELETE SET NULL,
 last_error TEXT,
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
 updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX schedules_due ON schedules(enabled,next_run);
