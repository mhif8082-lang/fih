ALTER TABLE documents ADD COLUMN source_key TEXT;
UPDATE documents SET source_key=filename;
DROP INDEX documents_identity;
CREATE UNIQUE INDEX documents_identity ON documents(COALESCE(project_id,0),source_key);
ALTER TABLE jobs ADD COLUMN owner_pid INTEGER;
ALTER TABLE jobs ADD COLUMN owner_started REAL;
