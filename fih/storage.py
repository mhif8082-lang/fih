"""Transactional local state and portable, verified FORGE backups."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import sqlite3
import stat
import tempfile
import threading
import zipfile


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class Store:
    """Each operation opens a short-lived WAL connection with foreign keys on."""

    _migration_lock = threading.Lock()
    _managed_locks: dict[str, threading.RLock] = {}
    MAX_BACKUP_BYTES = 16 * 1024**3

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self._migration_lock:
            self.managed_lock = self._managed_locks.setdefault(str(self.data_dir), threading.RLock())
        self.managed_dir = self.data_dir / "managed"
        self.managed_dir.mkdir(exist_ok=True)
        if self.managed_dir.is_symlink():
            raise ValueError("Managed directory must not be a symlink")
        self.db_path = self.data_dir / "fih.sqlite3"
        self._migrate()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=30000")
        try:
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _migrate(self):
        with self._migration_lock, self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations (version INTEGER PRIMARY KEY, name TEXT NOT NULL, sha256 TEXT NOT NULL, applied_at TEXT NOT NULL)"
            )
            migrations = sorted((Path(__file__).parent / "migrations").glob("[0-9]*.sql"))
            versions = {int(path.name.split("_")[0]) for path in migrations}
            for row in conn.execute("SELECT version FROM schema_migrations"):
                if row["version"] not in versions:
                    raise ValueError("Database was created by a newer FORGE version")
            for path in migrations:
                version = int(path.name.split("_")[0])
                sql = path.read_text(encoding="utf-8")
                digest = hashlib.sha256(sql.encode()).hexdigest()
                existing = conn.execute(
                    "SELECT sha256 FROM schema_migrations WHERE version=?", (version,)
                ).fetchone()
                if existing:
                    if existing["sha256"] != digest:
                        raise ValueError(f"Migration checksum mismatch: {path.name}")
                    continue
                statement = ""
                for line in sql.splitlines(keepends=True):
                    statement += line
                    if sqlite3.complete_statement(statement):
                        conn.execute(statement)
                        statement = ""
                if statement.strip():
                    raise ValueError(f"Incomplete migration: {path.name}")
                conn.execute(
                    "INSERT INTO schema_migrations VALUES (?,?,?,?)", (version, path.name, digest, utcnow())
                )
                conn.execute(f"PRAGMA user_version={version}")

    def query(self, sql, params=()) -> list[dict]:
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(sql, params)]

    def execute(self, sql, params=()) -> int:
        with self.connect() as conn:
            return conn.execute(sql, params).lastrowid

    def setting(self, key, default=None):
        rows = self.query("SELECT value_json FROM settings WHERE key=?", (key,))
        return json.loads(rows[0]["value_json"]) if rows else default

    def set_setting(self, key, value):
        self.execute(
            "INSERT INTO settings(key,value_json,updated_at) VALUES (?,?,?) ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json,updated_at=excluded.updated_at",
            (key, json.dumps(value, allow_nan=False), utcnow()),
        )

    def audit(self, action, details):
        return self.execute(
            "INSERT INTO audit_events(action,details_json) VALUES (?,?)",
            (action, json.dumps(details, allow_nan=False)),
        )

    def create_conversation(self, title, project_id=None) -> dict:
        title = str(title).strip()[:500] or "New conversation"
        id_ = self.execute("INSERT INTO conversations(title,project_id) VALUES (?,?)", (title, project_id))
        return self.query("SELECT * FROM conversations WHERE id=?", (id_,))[0]

    def messages(self, conversation_id) -> list[dict]:
        return self.query("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,))

    def add_message(self, conversation_id, role, content, **kwargs) -> dict:
        allowed = {
            "model",
            "model_revision",
            "configuration_id",
            "input_tokens",
            "output_tokens",
            "latency_ms",
            "citations_json",
            "metadata_json",
        }
        for key in ("citations", "metadata"):
            if key in kwargs:
                kwargs[key + "_json"] = json.dumps(kwargs.pop(key), allow_nan=False)
        unknown = set(kwargs) - allowed
        if unknown:
            raise ValueError(f'Unknown message fields: {", ".join(sorted(unknown))}')
        fields = ["conversation_id", "role", "content", *kwargs]
        with self.connect() as conn:
            id_ = conn.execute(
                f'INSERT INTO messages({",".join(fields)}) VALUES ({",".join("?" for _ in fields)})',
                [conversation_id, role, content, *kwargs.values()],
            ).lastrowid
            conn.execute("UPDATE conversations SET updated_at=? WHERE id=?", (utcnow(), conversation_id))
            return dict(conn.execute("SELECT * FROM messages WHERE id=?", (id_,)).fetchone())

    def delete_conversation(self, id_):
        with self.connect() as conn:
            conn.execute("DELETE FROM conversations WHERE id=?", (id_,))
            conn.execute(
                "INSERT INTO audit_events(action,details_json) VALUES (?,?)",
                ("conversation.deleted", json.dumps({"conversation_id": id_})),
            )

    def managed_path(self, relative: str) -> Path:
        normalized = self._safe_archive_name(relative)
        if not normalized.startswith("managed/"):
            raise ValueError("File is outside managed storage")
        path = self.data_dir / normalized
        if not path.resolve().is_relative_to(self.managed_dir.resolve()):
            raise ValueError("Managed file escapes storage")
        cursor = path
        while cursor != self.data_dir:
            if cursor.is_symlink():
                raise ValueError("Managed file symlinks are not supported")
            cursor = cursor.parent
        return path

    @staticmethod
    def _safe_archive_name(name: str) -> str:
        path = PurePosixPath(name)
        if (
            not name
            or "\\" in name
            or "\x00" in name
            or path.is_absolute()
            or ".." in path.parts
            or "." in path.parts
            or str(path) != name
            or ":" in name
        ):
            raise ValueError("Unsafe archive member path")
        return name

    def backup(self, destination: Path) -> Path:
        destination = Path(destination).expanduser().resolve()
        if destination.exists() and destination.is_dir():
            destination = (
                destination / f'forge-backup-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")}.zip'
            )
        protected_paths = {self.db_path, Path(str(self.db_path) + "-wal"), Path(str(self.db_path) + "-shm")}
        if destination in protected_paths or destination.is_relative_to(self.managed_dir):
            raise ValueError("Backup destination must not overwrite the live database or managed files")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (
            self.managed_lock,
            tempfile.TemporaryDirectory(prefix="forge-backup-", dir=destination.parent) as temp,
        ):
            temp_dir = Path(temp)
            snapshot = temp_dir / "fih.sqlite3"
            with self.connect() as source:
                with sqlite3.connect(snapshot) as target:
                    source.backup(target)
            with sqlite3.connect(snapshot) as conn:
                conn.row_factory = sqlite3.Row
                files = [dict(row) for row in conn.execute("SELECT * FROM managed_files WHERE state='ready'")]
            members = {"fih.sqlite3": snapshot}
            manifest = {"format": "forge-backup", "version": 1, "created_at": utcnow(), "files": {}}
            for entry in files:
                source_path = self.managed_path(entry["path"])
                if (
                    not source_path.is_file()
                    or source_path.stat().st_size != entry["size_bytes"]
                    or file_hash(source_path) != entry["sha256"]
                ):
                    raise ValueError(f'Managed file integrity failure: {entry["path"]}')
                members[entry["path"]] = source_path
            for name, path in members.items():
                manifest["files"][name] = {"size_bytes": path.stat().st_size, "sha256": file_hash(path)}
            archive = temp_dir / "backup.zip"
            with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as output:
                for name, path in members.items():
                    output.write(path, name)
                output.writestr("manifest.json", json.dumps(manifest, indent=2))
            os.replace(archive, destination)
        self.audit("backup.created", {"filename": destination.name, "files": len(members)})
        return destination

    @classmethod
    def restore(cls, archive: Path, destination: Path) -> "Store":
        destination = Path(destination).expanduser().absolute()
        if destination.is_symlink() or (
            destination.exists() and (not destination.is_dir() or any(destination.iterdir()))
        ):
            raise ValueError("Restore requires a new or empty destination directory")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="forge-restore-", dir=destination.parent) as temp:
            staging = Path(temp) / "data"
            staging.mkdir()
            try:
                with zipfile.ZipFile(archive) as source:
                    infos = source.infolist()
                    names = [cls._safe_archive_name(info.filename) for info in infos]
                    if len(names) != len(set(names)) or len(names) > 100000:
                        raise ValueError("Duplicate or excessive archive members")
                    if sum(info.file_size for info in infos) > cls.MAX_BACKUP_BYTES:
                        raise ValueError("Backup exceeds restore size limit")
                    for info in infos:
                        mode = info.external_attr >> 16
                        if (
                            info.is_dir()
                            or stat.S_ISLNK(mode)
                            or (stat.S_IFMT(mode) not in (0, stat.S_IFREG))
                        ):
                            raise ValueError("Archive must contain ordinary files only")
                    if (
                        "manifest.json" not in names
                        or source.getinfo("manifest.json").file_size > 16 * 1024 * 1024
                    ):
                        raise ValueError("Missing or oversized backup manifest")
                    manifest = json.loads(source.read("manifest.json"))
                    if manifest.get("format") != "forge-backup" or manifest.get("version") != 1:
                        raise ValueError("Unsupported backup format")
                    entries = manifest["files"]
                    if (
                        not isinstance(entries, dict)
                        or set(names) != set(entries) | {"manifest.json"}
                        or "fih.sqlite3" not in entries
                    ):
                        raise ValueError("Backup manifest does not match archive members")
                    for name, expected in entries.items():
                        if name != "fih.sqlite3" and not name.startswith("managed/"):
                            raise ValueError("Unexpected backup member")
                        path = staging / name
                        path.parent.mkdir(parents=True, exist_ok=True)
                        digest = hashlib.sha256()
                        size = 0
                        with source.open(name) as input_, path.open("xb") as output:
                            for block in iter(lambda: input_.read(1024 * 1024), b""):
                                size += len(block)
                                if size > expected["size_bytes"]:
                                    raise ValueError("Backup file size mismatch")
                                digest.update(block)
                                output.write(block)
                        if size != expected["size_bytes"] or digest.hexdigest() != expected["sha256"]:
                            raise ValueError("Backup file checksum mismatch")
                with sqlite3.connect(f'file:{staging / "fih.sqlite3"}?mode=ro', uri=True) as conn:
                    conn.row_factory = sqlite3.Row
                    if (
                        conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
                        or conn.execute("PRAGMA foreign_key_check").fetchall()
                    ):
                        raise ValueError("Backup database integrity failure")
                    rows = conn.execute(
                        "SELECT path,size_bytes,sha256 FROM managed_files WHERE state='ready'"
                    ).fetchall()
                    if set(entries) != {"fih.sqlite3", *(row["path"] for row in rows)}:
                        raise ValueError("Backup database/file manifest mismatch")
                    for row in rows:
                        expected = entries.get(row["path"])
                        if expected != {"size_bytes": row["size_bytes"], "sha256": row["sha256"]}:
                            raise ValueError("Backup managed file metadata mismatch")
                # Verify migration compatibility before touching the destination.
                candidate = cls(staging)
                del candidate
                if destination.exists():
                    destination.rmdir()
                os.replace(staging, destination)
            except (
                zipfile.BadZipFile,
                sqlite3.DatabaseError,
                KeyError,
                TypeError,
                json.JSONDecodeError,
            ) as exc:
                raise ValueError(f"Invalid backup: {exc}") from exc
        restored = cls(destination)
        restored.audit("backup.restored", {"filename": Path(archive).name})
        return restored

    def diagnostics(self) -> dict:
        with self.connect() as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            fk = [dict(row) for row in conn.execute("PRAGMA foreign_key_check")]
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
            counts = {
                name: conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
                for name in (
                    "conversations",
                    "messages",
                    "projects",
                    "documents",
                    "chunks",
                    "embedding_records",
                    "jobs",
                    "audit_events",
                )
            }
            files = [
                dict(row)
                for row in conn.execute(
                    "SELECT path,size_bytes,sha256 FROM managed_files WHERE state='ready'"
                )
            ]
        missing = []
        corrupted = []
        for entry in files:
            try:
                path = self.managed_path(entry["path"])
                if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
                    missing.append(entry["path"])
                elif file_hash(path) != entry["sha256"]:
                    corrupted.append(entry["path"])
            except ValueError:
                missing.append(entry["path"])
        return {
            "integrity": integrity,
            "foreign_key_errors": fk,
            "schema_version": version,
            "journal_mode": journal,
            "database_bytes": self.db_path.stat().st_size,
            "managed_bytes": sum(f["size_bytes"] for f in files),
            "missing_files": missing,
            "corrupted_files": corrupted,
            "counts": counts,
            "data_dir": str(self.data_dir),
        }
