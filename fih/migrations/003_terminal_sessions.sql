CREATE TABLE terminal_sessions (
 conversation_id INTEGER PRIMARY KEY REFERENCES conversations(id) ON DELETE CASCADE,
 workspace TEXT NOT NULL, access TEXT NOT NULL CHECK(access IN ('read','workspace','full')),
 model TEXT NOT NULL DEFAULT 'auto', profile TEXT NOT NULL DEFAULT 'balanced',
 max_steps INTEGER NOT NULL DEFAULT 8, metadata_json TEXT NOT NULL DEFAULT '{}',
 updated_at TEXT NOT NULL
);
CREATE TABLE file_checkpoints (
 id INTEGER PRIMARY KEY, conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
 path TEXT NOT NULL, before_blob BLOB, before_mode INTEGER, after_sha256 TEXT NOT NULL,
 created_at TEXT NOT NULL, restored_at TEXT
);
CREATE INDEX file_checkpoints_conversation ON file_checkpoints(conversation_id,id);
