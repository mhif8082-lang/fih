CREATE TABLE hardware_profiles (
 id INTEGER PRIMARY KEY, name TEXT NOT NULL DEFAULT 'local', detected_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
 cpu_json TEXT NOT NULL DEFAULT '{}', memory_bytes INTEGER, accelerators_json TEXT NOT NULL DEFAULT '[]', details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE runtime_installations (
 id INTEGER PRIMARY KEY, name TEXT NOT NULL, version TEXT, executable_path TEXT, endpoint TEXT,
 status TEXT NOT NULL DEFAULT 'unavailable', managed INTEGER NOT NULL DEFAULT 0, config_json TEXT NOT NULL DEFAULT '{}',
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE model_families (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, provider TEXT, description TEXT, metadata_json TEXT NOT NULL DEFAULT '{}');
CREATE TABLE licenses (id INTEGER PRIMARY KEY, name TEXT NOT NULL, identifier TEXT, url TEXT, text TEXT, restrictions_json TEXT NOT NULL DEFAULT '{}');
CREATE TABLE model_revisions (
 id INTEGER PRIMARY KEY, family_id INTEGER REFERENCES model_families(id), license_id INTEGER REFERENCES licenses(id),
 name TEXT NOT NULL, revision TEXT NOT NULL DEFAULT 'unknown', source_url TEXT, parameter_count INTEGER,
 context_length INTEGER, capabilities_json TEXT NOT NULL DEFAULT '[]', metadata_json TEXT NOT NULL DEFAULT '{}',
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), UNIQUE(name,revision)
);
CREATE TABLE managed_files (
 id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE CHECK(path LIKE 'managed/%' AND instr(path,'..')=0),
 size_bytes INTEGER NOT NULL CHECK(size_bytes>=0), sha256 TEXT NOT NULL CHECK(length(sha256)=64),
 kind TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'ready' CHECK(state IN ('ready','pending','deleted','missing')),
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE model_artifacts (
 id INTEGER PRIMARY KEY, model_revision_id INTEGER REFERENCES model_revisions(id), runtime_installation_id INTEGER REFERENCES runtime_installations(id),
 managed_file_id INTEGER REFERENCES managed_files(id), name TEXT NOT NULL, format TEXT, quantization TEXT,
 size_bytes INTEGER, sha256 TEXT, path TEXT, status TEXT NOT NULL DEFAULT 'available', metadata_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE downloads (
 id INTEGER PRIMARY KEY, model_artifact_id INTEGER REFERENCES model_artifacts(id), url TEXT NOT NULL,
 destination TEXT, status TEXT NOT NULL DEFAULT 'queued', bytes_received INTEGER NOT NULL DEFAULT 0, total_bytes INTEGER,
 expected_sha256 TEXT, error TEXT, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE configurations (
 id INTEGER PRIMARY KEY, name TEXT NOT NULL, runtime_installation_id INTEGER REFERENCES runtime_installations(id),
 model_revision_id INTEGER REFERENCES model_revisions(id), model_artifact_id INTEGER REFERENCES model_artifacts(id),
 parameters_json TEXT NOT NULL DEFAULT '{}', system_prompt TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE benchmark_cases (id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT NOT NULL DEFAULT 'general', prompt TEXT NOT NULL, expected TEXT, scoring_json TEXT NOT NULL DEFAULT '{}');
CREATE TABLE benchmark_runs (
 id INTEGER PRIMARY KEY, configuration_id INTEGER REFERENCES configurations(id), hardware_profile_id INTEGER REFERENCES hardware_profiles(id),
 model TEXT, status TEXT NOT NULL DEFAULT 'queued', started_at TEXT, finished_at TEXT, parameters_json TEXT NOT NULL DEFAULT '{}', result_json TEXT NOT NULL DEFAULT '{}', error TEXT
);
CREATE TABLE benchmark_measurements (
 id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
 case_id INTEGER REFERENCES benchmark_cases(id), name TEXT NOT NULL, value REAL, unit TEXT, details_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE projects (
 id INTEGER PRIMARY KEY, name TEXT NOT NULL, description TEXT NOT NULL DEFAULT '',
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE conversations (
 id INTEGER PRIMARY KEY, title TEXT NOT NULL, project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE messages (
 id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
 role TEXT NOT NULL CHECK(role IN ('user','assistant','system','tool')), content TEXT NOT NULL,
 model TEXT, model_revision TEXT, configuration_id INTEGER REFERENCES configurations(id), input_tokens INTEGER, output_tokens INTEGER,
 latency_ms REAL, citations_json TEXT NOT NULL DEFAULT '[]', metadata_json TEXT NOT NULL DEFAULT '{}',
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE INDEX messages_conversation ON messages(conversation_id,id);
CREATE TABLE documents (
 id INTEGER PRIMARY KEY, project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE, filename TEXT NOT NULL,
 current_revision_id INTEGER REFERENCES document_revisions(id) DEFERRABLE INITIALLY DEFERRED,
 status TEXT NOT NULL DEFAULT 'ready', created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE UNIQUE INDEX documents_identity ON documents(COALESCE(project_id,0),filename);
CREATE TABLE document_revisions (
 id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
 revision INTEGER NOT NULL, managed_file_id INTEGER NOT NULL REFERENCES managed_files(id), sha256 TEXT NOT NULL,
 extracted_text TEXT NOT NULL DEFAULT '', format TEXT NOT NULL, quality_json TEXT NOT NULL DEFAULT '{}', status TEXT NOT NULL DEFAULT 'ready',
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), UNIQUE(document_id,revision)
);
CREATE TABLE chunks (
 id INTEGER PRIMARY KEY, document_revision_id INTEGER NOT NULL REFERENCES document_revisions(id) ON DELETE CASCADE,
 ordinal INTEGER NOT NULL, text TEXT NOT NULL, page INTEGER, start_offset INTEGER NOT NULL, end_offset INTEGER NOT NULL,
 sha256 TEXT NOT NULL, UNIQUE(document_revision_id,ordinal)
);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text,content='chunks',content_rowid='id',tokenize='unicode61');
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN INSERT INTO chunks_fts(rowid,text) VALUES (new.id,new.text); END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN INSERT INTO chunks_fts(chunks_fts,rowid,text) VALUES ('delete',old.id,old.text); END;
CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN INSERT INTO chunks_fts(chunks_fts,rowid,text) VALUES ('delete',old.id,old.text); INSERT INTO chunks_fts(rowid,text) VALUES(new.id,new.text); END;
CREATE TABLE retrieval_indexes (
 id INTEGER PRIMARY KEY, model TEXT NOT NULL, revision TEXT NOT NULL, dimension INTEGER NOT NULL CHECK(dimension>0),
 status TEXT NOT NULL DEFAULT 'building' CHECK(status IN ('building','active','retired','failed','interrupted')),
 chunk_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), activated_at TEXT, error TEXT
);
CREATE UNIQUE INDEX one_active_retrieval_index ON retrieval_indexes(status) WHERE status='active';
CREATE TABLE embedding_records (
 id INTEGER PRIMARY KEY, chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
 retrieval_index_id INTEGER NOT NULL REFERENCES retrieval_indexes(id) ON DELETE CASCADE,
 vector_json TEXT NOT NULL, norm REAL NOT NULL CHECK(norm>0), UNIQUE(chunk_id,retrieval_index_id)
);
CREATE TABLE memory_items (
 id INTEGER PRIMARY KEY, project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
 conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL, kind TEXT NOT NULL DEFAULT 'note', content TEXT NOT NULL,
 source_message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL, approved INTEGER NOT NULL DEFAULT 0, metadata_json TEXT NOT NULL DEFAULT '{}',
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE jobs (
 id INTEGER PRIMARY KEY, kind TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued', progress REAL NOT NULL DEFAULT 0,
 payload_json TEXT NOT NULL DEFAULT '{}', result_json TEXT NOT NULL DEFAULT '{}', error TEXT,
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE checkpoints (
 id INTEGER PRIMARY KEY, job_id INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
 sequence INTEGER NOT NULL, state_json TEXT NOT NULL, managed_file_id INTEGER REFERENCES managed_files(id),
 created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), UNIQUE(job_id,sequence)
);
CREATE TABLE permission_grants (
 id INTEGER PRIMARY KEY, tool_name TEXT NOT NULL, scope TEXT NOT NULL, decision TEXT NOT NULL CHECK(decision IN ('allow','deny')),
 expires_at TEXT, revoked_at TEXT, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);
CREATE TABLE tool_calls (
 id INTEGER PRIMARY KEY, conversation_id INTEGER REFERENCES conversations(id) ON DELETE SET NULL,
 message_id INTEGER REFERENCES messages(id) ON DELETE SET NULL, permission_grant_id INTEGER REFERENCES permission_grants(id),
 tool_name TEXT NOT NULL, arguments_json TEXT NOT NULL DEFAULT '{}', result_json TEXT, status TEXT NOT NULL DEFAULT 'pending',
 error TEXT, created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')), finished_at TEXT
);
CREATE TABLE settings (key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
CREATE TABLE audit_events (id INTEGER PRIMARY KEY, action TEXT NOT NULL, details_json TEXT NOT NULL DEFAULT '{}', created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')));
