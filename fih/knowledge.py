"""Local ingestion, exact source citations, FTS5 and optional real embeddings."""

from __future__ import annotations

import hashlib
import fcntl
import heapq
import io
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import psutil
from typing import Callable

from .storage import Store, file_hash, utcnow

EmbeddingFunction = Callable[[list[str]], list[list[float]]]


def referenced_source_ids(text):
    """Read explicit source labels, including grouped citations, without inventing IDs."""
    groups = re.findall(r"\[(source:\d+(?:\s*,\s*(?:source:)?\d+)*)\]", text)
    return {int(number) for group in groups for number in re.findall(r"\d+", group)}


class Knowledge:
    MAX_INPUT_BYTES = 20 * 1024 * 1024
    MAX_EXTRACTED_CHARS = 8 * 1024 * 1024
    CHUNK_CHARS = 1400
    CHUNK_OVERLAP = 160
    TEXT_FORMATS = {
        ".txt",
        ".md",
        ".markdown",
        ".csv",
        ".tsv",
        ".json",
        ".jsonl",
        ".yaml",
        ".yml",
        ".toml",
        ".xml",
        ".html",
        ".htm",
        ".rst",
        ".log",
        ".py",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".css",
        ".scss",
        ".sql",
        ".sh",
        ".bash",
        ".zsh",
        ".c",
        ".h",
        ".cpp",
        ".hpp",
        ".java",
        ".rs",
        ".go",
        ".rb",
        ".php",
        ".swift",
        ".kt",
        ".r",
        ".tex",
        ".ini",
        ".cfg",
        ".conf",
    }
    MAX_INDEX_CHUNKS = 25000
    MAX_VECTOR_DIMENSION = 8192
    _active_jobs: set[tuple[str, int]] = set()
    _job_lock = threading.RLock()

    def __init__(
        self,
        store: Store,
        embed: EmbeddingFunction | None = None,
        embed_query: EmbeddingFunction | None = None,
    ):
        self.store = store
        self.embed = embed
        self.embed_query = embed_query
        # A committed document is always complete. Interrupted jobs can safely be
        # retried by supplying the original bytes; content hashes deduplicate them.
        with self._job_lock, self.store.connect() as conn:
            running = conn.execute(
                "SELECT id,owner_pid,owner_started FROM jobs WHERE kind IN ('ingest','reindex') AND status IN ('running','queued')"
            ).fetchall()
            for row in running:
                if (str(self.store.db_path), row["id"]) not in self._active_jobs and not self._owner_alive(
                    row
                ):
                    conn.execute(
                        "UPDATE jobs SET status='interrupted',error=?,updated_at=? WHERE id=?",
                        (
                            "Interrupted by restart; retry the operation to resume safely.",
                            utcnow(),
                            row["id"],
                        ),
                    )
            conn.execute(
                "UPDATE retrieval_indexes SET status='interrupted',error='Interrupted by restart; rebuild the index.' WHERE status='building' AND id NOT IN (SELECT CAST(json_extract(payload_json,'$.index_id') AS INTEGER) FROM jobs WHERE kind='reindex' AND status='running' AND json_extract(payload_json,'$.index_id') IS NOT NULL)"
            )
            conn.execute(
                "DELETE FROM embedding_records WHERE retrieval_index_id IN (SELECT id FROM retrieval_indexes WHERE status IN ('interrupted','failed'))"
            )

    @staticmethod
    def _owner_alive(row):
        if not row["owner_pid"] or not row["owner_started"]:
            return False
        try:
            return abs(psutil.Process(row["owner_pid"]).create_time() - row["owner_started"]) < 0.01
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    def _job_start(self, kind, payload):
        with self._job_lock:
            id_ = self.store.execute(
                "INSERT INTO jobs(kind,status,payload_json,owner_pid,owner_started) VALUES (?,'running',?,?,?)",
                (kind, json.dumps(payload), os.getpid(), psutil.Process().create_time()),
            )
            self._active_jobs.add((str(self.store.db_path), id_))
            self.store.execute(
                "INSERT INTO checkpoints(job_id,sequence,state_json) VALUES (?,0,?)",
                (id_, json.dumps({"stage": "started"})),
            )
            return id_

    def _job_finish(self, id_, result=None, error=None):
        with self._job_lock:
            self.store.execute(
                "UPDATE jobs SET status=?,progress=?,result_json=?,error=?,updated_at=? WHERE id=?",
                (
                    "failed" if error else "completed",
                    0 if error else 1,
                    json.dumps(result or {}),
                    str(error) if error else None,
                    utcnow(),
                    id_,
                ),
            )
            self._active_jobs.discard((str(self.store.db_path), id_))

    def _extract(self, filename: str, content: bytes):
        suffix = Path(filename).suffix.lower()
        quality = {"extractor": "utf-8", "ocr_performed": False, "warnings": []}
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as exc:
                raise ValueError(
                    "PDF ingestion requires the optional pypdf package. No OCR or PDF text extraction was performed."
                ) from exc
            reader = PdfReader(io.BytesIO(content))
            if reader.is_encrypted:
                raise ValueError("Encrypted PDFs must be decrypted before ingestion")
            if len(reader.pages) > 1000:
                raise ValueError("PDF exceeds the 1000 page extraction limit")
            pages = []
            total = 0
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text() or ""
                total += len(text)
                if total > self.MAX_EXTRACTED_CHARS:
                    raise ValueError("Extracted document exceeds the text size limit")
                pages.append((number, text))
            quality["extractor"] = "pypdf-native-text"
            quality["empty_pages"] = [page for page, text in pages if not text.strip()]
            if quality["empty_pages"]:
                quality["warnings"].append(
                    "Some pages contain no extractable text. Scanned images were not OCR processed."
                )
            return "pdf", pages, quality
        if suffix not in self.TEXT_FORMATS and suffix != "":
            raise ValueError(f'Unsupported document format: {suffix or "unknown"}')
        if b"\x00" in content:
            raise ValueError("Binary content cannot be indexed as a text document")
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = content.decode("utf-8-sig", errors="replace")
            quality["warnings"].append(
                "Invalid UTF-8 bytes were replaced during extraction; consult the original file for verification."
            )
            quality["replacement_characters"] = text.count("\ufffd")
        if len(text) > self.MAX_EXTRACTED_CHARS:
            raise ValueError("Extracted document exceeds the text size limit")
        return suffix.lstrip(".") or "txt", [(None, text)], quality

    def _chunk_pages(self, pages):
        chunks = []
        offset = 0
        for page, text in pages:
            start = 0
            while start < len(text):
                end = min(start + self.CHUNK_CHARS, len(text))
                if end < len(text):
                    boundary = max(
                        text.rfind("\n", start + self.CHUNK_CHARS // 2, end),
                        text.rfind(" ", start + self.CHUNK_CHARS // 2, end),
                    )
                    if boundary > start:
                        end = boundary + 1
                if text[start:end].strip():
                    passage = text[start:end]
                    chunks.append(
                        {
                            "text": passage,
                            "page": page,
                            "start_offset": offset + start,
                            "end_offset": offset + end,
                            "sha256": hashlib.sha256(passage.encode()).hexdigest(),
                        }
                    )
                if end == len(text):
                    break
                start = max(start + 1, end - self.CHUNK_OVERLAP)
            offset += len(text) + 2
        return chunks

    def usage(self):
        files = self.store.query(
            "SELECT COALESCE(SUM(size_bytes),0) AS n FROM managed_files WHERE kind='document' AND state='ready'"
        )[0]["n"]
        database = sum(
            p.stat().st_size
            for p in (self.store.db_path, Path(str(self.store.db_path) + "-wal"))
            if p.exists()
        )
        return {
            "budget_bytes": self.store.setting("knowledge_budget_bytes", 2_000_000_000),
            "document_bytes": files,
            "database_bytes": database,
            "used_bytes": files + database,
            "scope": "managed document files plus entire application database and WAL; model weights excluded",
            "documents": self.store.query("SELECT COUNT(*) AS n FROM documents")[0]["n"],
            "current_passages": self.store.query(
                "SELECT COUNT(*) AS n FROM chunks c JOIN documents d ON d.current_revision_id=c.document_revision_id"
            )[0]["n"],
        }

    def check_capacity(self, additional):
        import shutil

        usage = self.usage()
        if usage["used_bytes"] + additional > usage["budget_bytes"]:
            raise ValueError(
                f'Knowledge storage budget exceeded: {usage["used_bytes"]} used + {additional} estimated working bytes > {usage["budget_bytes"]}. Export/delete old documents or explicitly increase knowledge_budget_bytes.'
            )
        if shutil.disk_usage(self.store.data_dir).free < additional + 512 * 2**20:
            raise ValueError("Insufficient disk headroom for knowledge import and 512 MiB recovery reserve")

    def ingest_bytes(
        self, filename: str, content: bytes, project_id=None, source_key=None, provenance=None
    ) -> dict:
        # Serialize capacity admission across terminals and the web process.
        with self.store.managed_lock, (self.store.data_dir / ".knowledge.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                return self._ingest_bytes(filename, content, project_id, source_key, provenance)
            finally:
                fcntl.flock(lock, fcntl.LOCK_UN)

    def _ingest_bytes(
        self, filename: str, content: bytes, project_id=None, source_key=None, provenance=None
    ) -> dict:
        if not isinstance(content, bytes) or not content:
            raise ValueError("Provide nonempty document bytes")
        if len(content) > self.MAX_INPUT_BYTES:
            raise ValueError("Document exceeds the 20 MiB input limit")
        filename = Path(str(filename).replace("\\", "/")).name[:240]
        if filename in ("", ".", "..") or any(ord(char) < 32 for char in filename):
            raise ValueError("A valid filename is required")
        if project_id is not None and not self.store.query(
            "SELECT id FROM projects WHERE id=?", (project_id,)
        ):
            raise ValueError("Project does not exist")
        source_key = str(source_key or filename)
        if len(source_key) > 4096 or "\x00" in source_key:
            raise ValueError("Invalid source identity")
        digest = hashlib.sha256(content).hexdigest()
        current = self.store.query(
            "SELECT d.id AS document_id,r.id AS revision_id,r.sha256,r.quality_json,r.status FROM documents d JOIN document_revisions r ON r.id=d.current_revision_id WHERE d.source_key=? AND d.project_id IS ?",
            (source_key, project_id),
        )
        if current and current[0]["sha256"] == digest:
            row = current[0]
            return {
                "document_id": row["document_id"],
                "revision_id": row["revision_id"],
                "chunks": self.store.query(
                    "SELECT COUNT(*) AS n FROM chunks WHERE document_revision_id=?", (row["revision_id"],)
                )[0]["n"],
                "deduplicated": True,
                "status": row["status"],
                "quality": json.loads(row["quality_json"]),
            }
        job_id = self._job_start("ingest", {"filename": filename, "project_id": project_id, "sha256": digest})
        managed_locked = False
        try:
            format_, pages, quality = self._extract(filename, content)
            chunks = self._chunk_pages(pages)
            if provenance:
                if not isinstance(provenance, dict) or len(json.dumps(provenance).encode()) > 8192:
                    raise ValueError("Invalid or oversized source provenance")
                quality["provenance"] = provenance
            self.check_capacity(
                len(content) * 2
                + sum(len(c["text"].encode()) for c in chunks) * 6
                + len(chunks) * 2048
                + 2**20
            )
            self.store.execute(
                "INSERT INTO checkpoints(job_id,sequence,state_json) VALUES (?,1,?)",
                (job_id, json.dumps({"stage": "extracted", "chunks": len(chunks), "sha256": digest})),
            )
            active = self.store.query("SELECT * FROM retrieval_indexes WHERE status='active'")
            vectors = None
            if active and self.embed and chunks:
                try:
                    if len(chunks) * active[0]["dimension"] > 2_000_000:
                        raise ValueError(
                            "Per-document embedding working set exceeds its bounded allocation; use incremental reindex"
                        )
                    self.check_capacity(len(chunks) * active[0]["dimension"] * 32 + 2**20)
                    vectors = self._embed_batches(
                        self.embed, [chunk["text"] for chunk in chunks], active[0]["dimension"]
                    )
                except Exception as exc:
                    quality["warnings"].append(
                        f"Embedding unavailable; document is searchable lexically. Reindex to retry. {str(exc)[:200]}"
                    )
            elif active and chunks:
                quality["warnings"].append(
                    "New passages are searchable lexically; reindex with the configured embedding model to add vectors."
                )
            self.store.managed_lock.acquire()
            managed_locked = True
            relative = f"managed/documents/{digest}.{format_}"
            path = self.store.managed_path(relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                if not path.is_file() or file_hash(path) != digest:
                    raise ValueError("Existing managed document has a checksum mismatch")
            else:
                fd, temp_name = tempfile.mkstemp(prefix=".ingest-", dir=path.parent)
                try:
                    with os.fdopen(fd, "wb") as output:
                        output.write(content)
                        output.flush()
                        os.fsync(output.fileno())
                    os.replace(temp_name, path)
                finally:
                    if os.path.exists(temp_name):
                        os.unlink(temp_name)
            status = "ready" if chunks else "no_text"
            with self.store.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                # Recheck identity under the write lock for concurrent ingestion.
                document = conn.execute(
                    "SELECT id,current_revision_id FROM documents WHERE source_key=? AND project_id IS ?",
                    (source_key, project_id),
                ).fetchone()
                if document:
                    document_id = document["id"]
                    revision = conn.execute(
                        "SELECT COALESCE(MAX(revision),0)+1 FROM document_revisions WHERE document_id=?",
                        (document_id,),
                    ).fetchone()[0]
                    old = conn.execute(
                        "SELECT * FROM document_revisions WHERE id=?", (document["current_revision_id"],)
                    ).fetchone()
                    if old and old["sha256"] == digest:
                        result = {
                            "document_id": document_id,
                            "revision_id": old["id"],
                            "chunks": conn.execute(
                                "SELECT COUNT(*) FROM chunks WHERE document_revision_id=?", (old["id"],)
                            ).fetchone()[0],
                            "deduplicated": True,
                            "status": old["status"],
                            "quality": json.loads(old["quality_json"]),
                            "job_id": job_id,
                        }
                        conn.execute(
                            "UPDATE jobs SET status='completed',progress=1,result_json=?,updated_at=? WHERE id=?",
                            (json.dumps(result), utcnow(), job_id),
                        )
                        self._active_jobs.discard((str(self.store.db_path), job_id))
                        return result
                else:
                    document_id = conn.execute(
                        "INSERT INTO documents(project_id,filename,source_key) VALUES (?,?,?)",
                        (project_id, filename, source_key),
                    ).lastrowid
                    revision = 1
                conn.execute(
                    "INSERT INTO managed_files(path,size_bytes,sha256,kind) VALUES (?,?,?,'document') ON CONFLICT(path) DO UPDATE SET state='ready'",
                    (relative, len(content), digest),
                )
                managed_id = conn.execute(
                    "SELECT id FROM managed_files WHERE path=?", (relative,)
                ).fetchone()[0]
                revision_id = conn.execute(
                    "INSERT INTO document_revisions(document_id,revision,managed_file_id,sha256,extracted_text,format,quality_json,status) VALUES (?,?,?,?,?,?,?,?)",
                    (
                        document_id,
                        revision,
                        managed_id,
                        digest,
                        "\n\n".join(text for _, text in pages),
                        format_,
                        json.dumps(quality),
                        status,
                    ),
                ).lastrowid
                still_active = conn.execute(
                    "SELECT id FROM retrieval_indexes WHERE status='active'"
                ).fetchone()
                can_embed = vectors is not None and still_active and still_active["id"] == active[0]["id"]
                for ordinal, chunk in enumerate(chunks):
                    chunk_id = conn.execute(
                        "INSERT INTO chunks(document_revision_id,ordinal,text,page,start_offset,end_offset,sha256) VALUES (?,?,?,?,?,?,?)",
                        (
                            revision_id,
                            ordinal,
                            chunk["text"],
                            chunk["page"],
                            chunk["start_offset"],
                            chunk["end_offset"],
                            chunk["sha256"],
                        ),
                    ).lastrowid
                    if can_embed:
                        vector, norm = vectors[ordinal]
                        conn.execute(
                            "INSERT INTO embedding_records(chunk_id,retrieval_index_id,vector_json,norm) VALUES (?,?,?,?)",
                            (chunk_id, active[0]["id"], json.dumps(vector), norm),
                        )
                if can_embed:
                    conn.execute(
                        "UPDATE retrieval_indexes SET chunk_count=chunk_count+? WHERE id=?",
                        (len(chunks), active[0]["id"]),
                    )
                conn.execute(
                    "UPDATE documents SET current_revision_id=?,status=?,updated_at=? WHERE id=?",
                    (revision_id, status, utcnow(), document_id),
                )
                result = {
                    "document_id": document_id,
                    "revision_id": revision_id,
                    "revision": revision,
                    "chunks": len(chunks),
                    "deduplicated": False,
                    "status": status,
                    "quality": quality,
                    "job_id": job_id,
                }
                conn.execute(
                    "INSERT INTO checkpoints(job_id,sequence,state_json) VALUES (?,2,?)",
                    (job_id, json.dumps({"stage": "committed", "revision_id": revision_id})),
                )
                conn.execute(
                    "UPDATE jobs SET status='completed',progress=1,result_json=?,updated_at=? WHERE id=?",
                    (json.dumps(result), utcnow(), job_id),
                )
                conn.execute(
                    "INSERT INTO audit_events(action,details_json) VALUES (?,?)",
                    (
                        "document.ingested",
                        json.dumps(
                            {"document_id": document_id, "revision_id": revision_id, "sha256": digest}
                        ),
                    ),
                )
            with self._job_lock:
                self._active_jobs.discard((str(self.store.db_path), job_id))
            return result
        except Exception as exc:
            self._job_finish(job_id, error=exc)
            raise
        finally:
            if managed_locked:
                self.store.managed_lock.release()

    def delete_document(self, document_id) -> dict:
        """Delete every revision and citation, then reclaim unshared source bytes."""
        removed_files = 0
        reclaimed_bytes = 0
        with self.store.managed_lock:
            with self.store.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute("SELECT id FROM documents WHERE id=?", (document_id,)).fetchone():
                    raise KeyError(f"Document {document_id} does not exist")
                candidates = [
                    dict(row)
                    for row in conn.execute(
                        "SELECT DISTINCT f.* FROM managed_files f JOIN document_revisions r ON r.managed_file_id=f.id WHERE r.document_id=?",
                        (document_id,),
                    )
                ]
                conn.execute("UPDATE documents SET current_revision_id=NULL WHERE id=?", (document_id,))
                conn.execute("DELETE FROM documents WHERE id=?", (document_id,))
                unshared = []
                for candidate in candidates:
                    referenced = conn.execute(
                        "SELECT (SELECT COUNT(*) FROM document_revisions WHERE managed_file_id=?) + (SELECT COUNT(*) FROM model_artifacts WHERE managed_file_id=?) + (SELECT COUNT(*) FROM checkpoints WHERE managed_file_id=?)",
                        (candidate["id"],) * 3,
                    ).fetchone()[0]
                    if not referenced:
                        conn.execute(
                            "UPDATE managed_files SET state='deleted' WHERE id=?", (candidate["id"],)
                        )
                        unshared.append(candidate)
                conn.execute(
                    "UPDATE retrieval_indexes SET chunk_count=(SELECT COUNT(*) FROM embedding_records WHERE retrieval_index_id=retrieval_indexes.id)"
                )
                conn.execute(
                    "INSERT INTO audit_events(action,details_json) VALUES (?,?)",
                    ("document.deleted", json.dumps({"document_id": document_id})),
                )
            for candidate in unshared:
                path = self.store.managed_path(candidate["path"])
                if path.is_file():
                    reclaimed_bytes += path.stat().st_size
                    path.unlink()
                    removed_files += 1
        return {
            "document_id": document_id,
            "deleted": True,
            "removed_files": removed_files,
            "reclaimed_bytes": reclaimed_bytes,
        }

    def purge_orphans(self) -> dict:
        """Explicitly reclaim unreferenced managed document files after a crash."""
        removed_files = 0
        reclaimed_bytes = 0
        with self.store.managed_lock:
            referenced = {
                row["path"]
                for row in self.store.query(
                    "SELECT f.path FROM managed_files f WHERE EXISTS(SELECT 1 FROM document_revisions r WHERE r.managed_file_id=f.id) OR EXISTS(SELECT 1 FROM model_artifacts a WHERE a.managed_file_id=f.id) OR EXISTS(SELECT 1 FROM checkpoints c WHERE c.managed_file_id=f.id)"
                )
            }
            documents = self.store.managed_path("managed/documents")
            if documents.is_dir():
                for entry in documents.iterdir():
                    if entry.is_symlink() or not entry.is_file():
                        continue
                    relative = entry.relative_to(self.store.data_dir).as_posix()
                    if relative not in referenced:
                        reclaimed_bytes += entry.stat().st_size
                        entry.unlink()
                        removed_files += 1
                        self.store.execute(
                            "UPDATE managed_files SET state='deleted' WHERE path=?", (relative,)
                        )
            self.store.audit(
                "documents.orphans_purged",
                {"removed_files": removed_files, "reclaimed_bytes": reclaimed_bytes},
            )
        return {"removed_files": removed_files, "reclaimed_bytes": reclaimed_bytes}

    _PASSAGE_SQL = """SELECT c.id AS chunk_id,c.document_revision_id AS revision_id,c.ordinal,c.text,c.page,c.start_offset,c.end_offset,c.sha256 AS chunk_sha256,
        r.document_id,r.revision,r.sha256 AS document_sha256,r.quality_json,d.filename,d.project_id,d.current_revision_id,f.path
        FROM chunks c JOIN document_revisions r ON r.id=c.document_revision_id JOIN documents d ON d.id=r.document_id JOIN managed_files f ON f.id=r.managed_file_id"""

    @staticmethod
    def _citation(row: dict) -> dict:
        row = dict(row)
        row["quote"] = row["text"]
        row["quality"] = json.loads(row.pop("quality_json"))
        row["provenance"] = row["quality"].get("provenance", {})
        row["is_current_revision"] = row["revision_id"] == row.pop("current_revision_id")
        row["source"] = row["filename"]
        return row

    def passage(self, chunk_id) -> dict:
        rows = self.store.query(self._PASSAGE_SQL + " WHERE c.id=?", (chunk_id,))
        if not rows:
            raise KeyError(f"Passage {chunk_id} does not exist")
        return self._citation(rows[0])

    def conversation_search(self, query, project_id=None, limit=4):
        """Always local, no embedding load; shared sources plus this project only."""
        if re.match(r"^\s*(?:reply|respond|return|say)\s+(?:with\s+)?(?:only|exactly)\b", str(query), re.I):
            return []
        stop = {
            "a",
            "an",
            "the",
            "is",
            "are",
            "was",
            "were",
            "to",
            "in",
            "on",
            "of",
            "for",
            "and",
            "or",
            "it",
            "this",
            "that",
            "i",
            "you",
            "we",
            "my",
            "me",
            "our",
            "how",
            "what",
            "why",
            "when",
            "where",
            "can",
            "could",
            "please",
            "hello",
            "hi",
            "explain",
            "show",
            "tell",
            "use",
            "using",
            "with",
            "about",
            "do",
            "does",
        }
        stop.update(
            {"calculate", "compute", "report", "only", "verified", "number", "result", "reply", "exactly"}
        )
        words = [
            w
            for w in re.findall(r"[^\W_]+", str(query), flags=re.UNICODE)
            if w.casefold() not in stop and len(w) > 1 and not w.isdecimal()
        ][:24]
        if not words:
            return []
        return self.search(" ".join(words), project_id, limit, include_shared=True, lexical_only=True)

    def search(self, query, project_id=None, limit=6, include_shared=False, lexical_only=False) -> list[dict]:
        query = str(query).strip()[:4000]
        limit = max(1, min(int(limit), 50))
        if not query:
            return []
        tokens = re.findall(r"[^\W_]+", query, flags=re.UNICODE)[:32]
        if not tokens:
            return []
        match = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        scope = (
            (" AND (d.project_id=? OR d.project_id IS NULL)" if include_shared else " AND d.project_id=?")
            if project_id is not None
            else (" AND d.project_id IS NULL" if include_shared else "")
        )
        params = [match, *([project_id] if project_id is not None else []), max(40, limit * 4)]
        lexical = self.store.query(
            "SELECT c.id,bm25(chunks_fts) AS rank FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid JOIN document_revisions r ON r.id=c.document_revision_id JOIN documents d ON d.current_revision_id=r.id WHERE chunks_fts MATCH ?"
            + scope
            + " ORDER BY rank,c.id LIMIT ?",
            params,
        )
        scores = {row["id"]: 1 / (60 + rank) for rank, row in enumerate(lexical, 1)}
        vector_scores = {}
        active = self.store.query("SELECT * FROM retrieval_indexes WHERE status='active'")
        embedding_error = None
        used_vectors = False
        query_embedder = self.embed_query or self.embed
        if active and query_embedder and not lexical_only:
            index = active[0]
            try:
                vector, query_norm = self._embed_batches(query_embedder, [query], index["dimension"])[0]
                best = []
                count = 0
                with self.store.connect() as conn:
                    rows = conn.execute(
                        "SELECT e.chunk_id,e.vector_json,e.norm FROM embedding_records e JOIN chunks c ON c.id=e.chunk_id JOIN document_revisions r ON r.id=c.document_revision_id JOIN documents d ON d.current_revision_id=r.id WHERE e.retrieval_index_id=?"
                        + scope,
                        [index["id"], *([project_id] if project_id is not None else [])],
                    )
                    for row in rows:
                        count += 1
                        if count > self.MAX_INDEX_CHUNKS:
                            raise ValueError(
                                "Vector corpus exceeds the bounded exact-search limit; split it into projects or rebuild a smaller index"
                            )
                        stored = json.loads(row["vector_json"])
                        if len(stored) != index["dimension"]:
                            continue
                        similarity = sum(a * b for a, b in zip(vector, stored)) / (query_norm * row["norm"])
                        if math.isfinite(similarity) and similarity > 0:
                            heapq.heappush(best, (similarity, row["chunk_id"]))
                            if len(best) > max(40, limit * 4):
                                heapq.heappop(best)
                vector_scores = {chunk_id: similarity for similarity, chunk_id in best}
                ranked = sorted(vector_scores, key=lambda key: (-vector_scores[key], key))[
                    : max(40, limit * 4)
                ]
                for rank, chunk_id in enumerate(ranked, 1):
                    scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)
                used_vectors = bool(count)
            except Exception as exc:
                embedding_error = str(exc)[:200]
        ranked = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
        results = []
        for chunk_id in ranked:
            citation = self.passage(chunk_id)
            citation.update(
                {
                    "score": scores[chunk_id],
                    "retrieval_mode": "hybrid" if used_vectors else "lexical",
                    "vector_similarity": vector_scores.get(chunk_id),
                }
            )
            if used_vectors:
                citation.update(
                    {
                        "embedding_model": active[0]["model"],
                        "embedding_revision": active[0]["revision"],
                        "embedding_dimension": active[0]["dimension"],
                        "retrieval_index_id": active[0]["id"],
                    }
                )
            if embedding_error:
                citation["retrieval_warning"] = (
                    f"Embedding query failed; lexical results shown: {embedding_error}"
                )
            results.append(citation)
        return results

    @staticmethod
    def _embed_batches(embed, texts, dimension):
        all_vectors = []
        for offset in range(0, len(texts), 32):
            batch = texts[offset : offset + 32]
            vectors = embed(batch)
            if not isinstance(vectors, (list, tuple)) or len(vectors) != len(batch):
                raise ValueError("Embedding response count does not match the input batch")
            for vector in vectors:
                if not isinstance(vector, (list, tuple)) or len(vector) != dimension:
                    raise ValueError("Embedding dimension does not match the index configuration")
                if any(
                    isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    for value in vector
                ):
                    raise ValueError("Embedding contains nonfinite or nonnumeric values")
                norm = math.sqrt(sum(float(value) ** 2 for value in vector))
                if not math.isfinite(norm) or norm <= 0:
                    raise ValueError("Embedding must have a finite, nonzero norm")
                all_vectors.append(([float(value) for value in vector], norm))
        return all_vectors

    def reindex(
        self, embed: EmbeddingFunction, model: str, revision: str, dimension: int, cancel=None
    ) -> dict:
        if (
            not callable(embed)
            or not model.strip()
            or not revision.strip()
            or not isinstance(dimension, int)
            or dimension < 1
            or dimension > self.MAX_VECTOR_DIMENSION
        ):
            raise ValueError(
                "Reindex requires an embedding callable, model, exact revision, and valid dimension"
            )
        with self._job_lock:
            index_id = self.store.execute(
                "INSERT INTO retrieval_indexes(model,revision,dimension) VALUES (?,?,?)",
                (model, revision, dimension),
            )
            job_id = self._job_start(
                "reindex",
                {"index_id": index_id, "model": model, "revision": revision, "dimension": dimension},
            )

        def check_cancel():
            requested = cancel() if callable(cancel) else bool(cancel and cancel.is_set())
            requested = requested or bool(
                self.store.query("SELECT cancel_requested FROM jobs WHERE id=?", (job_id,))[0][
                    "cancel_requested"
                ]
            )
            if requested:
                raise ValueError("Reindex cancelled before activation; previous index preserved")

        try:
            check_cancel()
            chunk_ids = [
                row["id"]
                for row in self.store.query(
                    "SELECT c.id FROM chunks c JOIN documents d ON d.current_revision_id=c.document_revision_id ORDER BY c.id LIMIT ?",
                    (self.MAX_INDEX_CHUNKS + 1,),
                )
            ]
            if len(chunk_ids) > self.MAX_INDEX_CHUNKS:
                raise ValueError(
                    f"Exact vector indexing supports at most {self.MAX_INDEX_CHUNKS} current passages; reduce the corpus"
                )
            self.check_capacity(len(chunk_ids) * dimension * 32 + 2**20)
            for offset in range(0, len(chunk_ids), 32):
                check_cancel()
                batch_ids = chunk_ids[offset : offset + 32]
                placeholders = ",".join("?" for _ in batch_ids)
                chunks = self.store.query(
                    f"SELECT id,text FROM chunks WHERE id IN ({placeholders}) ORDER BY id", batch_ids
                )
                if [chunk["id"] for chunk in chunks] != batch_ids:
                    raise ValueError("Documents changed during reindex; retry to build a consistent index")
                vectors = self._embed_batches(embed, [chunk["text"] for chunk in chunks], dimension)
                check_cancel()
                with self.store.connect() as conn:
                    for chunk, (vector, norm) in zip(chunks, vectors):
                        conn.execute(
                            "INSERT INTO embedding_records(chunk_id,retrieval_index_id,vector_json,norm) VALUES (?,?,?,?)",
                            (chunk["id"], index_id, json.dumps(vector), norm),
                        )
                    conn.execute(
                        "UPDATE jobs SET progress=?,updated_at=? WHERE id=?",
                        ((offset + len(chunks)) / max(1, len(chunk_ids)), utcnow(), job_id),
                    )
                    conn.execute(
                        "INSERT INTO checkpoints(job_id,sequence,state_json) VALUES (?,?,?)",
                        (
                            job_id,
                            1 + offset // 32,
                            json.dumps(
                                {
                                    "stage": "embedded",
                                    "last_chunk_id": batch_ids[-1],
                                    "processed": offset + len(chunks),
                                }
                            ),
                        ),
                    )
            check_cancel()
            with self.store.connect() as conn:
                conn.execute("BEGIN IMMEDIATE")
                current_ids = [
                    row[0]
                    for row in conn.execute(
                        "SELECT c.id FROM chunks c JOIN documents d ON d.current_revision_id=c.document_revision_id ORDER BY c.id LIMIT ?",
                        (self.MAX_INDEX_CHUNKS + 1,),
                    )
                ]
                if current_ids != chunk_ids:
                    raise ValueError("Documents changed during reindex; retry to build a consistent index")
                indexed_ids = [
                    row[0]
                    for row in conn.execute(
                        "SELECT chunk_id FROM embedding_records WHERE retrieval_index_id=? ORDER BY chunk_id",
                        (index_id,),
                    )
                ]
                if indexed_ids != chunk_ids:
                    raise ValueError("Index is incomplete; activation was refused")
                conn.execute("UPDATE retrieval_indexes SET status='retired' WHERE status='active'")
                conn.execute(
                    "UPDATE retrieval_indexes SET status='active',chunk_count=?,activated_at=? WHERE id=?",
                    (len(chunk_ids), utcnow(), index_id),
                )
                result = {
                    "id": index_id,
                    "model": model,
                    "revision": revision,
                    "dimension": dimension,
                    "chunk_count": len(chunk_ids),
                    "status": "active",
                    "job_id": job_id,
                }
                conn.execute(
                    "UPDATE jobs SET status='completed',progress=1,result_json=?,updated_at=? WHERE id=?",
                    (json.dumps(result), utcnow(), job_id),
                )
                conn.execute(
                    "INSERT INTO checkpoints(job_id,sequence,state_json) VALUES (?,?,?)",
                    (
                        job_id,
                        math.ceil(len(chunk_ids) / 32) + 1,
                        json.dumps({"stage": "activated", "index_id": index_id}),
                    ),
                )
                conn.execute(
                    "INSERT INTO audit_events(action,details_json) VALUES (?,?)",
                    ("knowledge.reindexed", json.dumps(result)),
                )
            self.embed = embed
            with self._job_lock:
                self._active_jobs.discard((str(self.store.db_path), job_id))
            return result
        except Exception as exc:
            with self.store.connect() as conn:
                conn.execute("DELETE FROM embedding_records WHERE retrieval_index_id=?", (index_id,))
                conn.execute(
                    "UPDATE retrieval_indexes SET status='failed',error=? WHERE id=?", (str(exc), index_id)
                )
            self._job_finish(job_id, error=exc)
            if "cancelled" in str(exc).lower():
                self.store.execute(
                    "UPDATE jobs SET status='cancelled',cancel_requested=1 WHERE id=?", (job_id,)
                )
            raise
