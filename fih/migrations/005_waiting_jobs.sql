DROP INDEX jobs_active_conversation;
CREATE UNIQUE INDEX jobs_active_conversation ON jobs(conversation_id) WHERE kind='agent' AND status IN ('queued','running') AND conversation_id IS NOT NULL;
