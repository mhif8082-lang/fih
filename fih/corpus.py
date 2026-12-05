"""Explicit, bounded source refresh. Downloaded repository content is never executed.

Only the versioned application source catalog is accepted, never model-proposed URLs.
Pinned revisions, archive hashes, per-file hashes and license text survive in backups.
"""

from __future__ import annotations
import fcntl, hashlib, json, re, tarfile, tempfile, time
from pathlib import Path, PurePosixPath
import httpx
from .storage import utcnow
from .knowledge import Knowledge
from .jobs import JobStore

CATALOG = Path(__file__).with_name("knowledge_sources.json")
MAX_ARCHIVE = 160 * 2**20
MAX_DOCUMENTS = 6000
TEXT_SUFFIXES = {".md", ".rst", ".txt", ".json", ".csv", ".toml"}


def selected_members(archive, spec):
    count = 0
    total = 0
    for member in archive:
        parts = PurePosixPath(member.name).parts
        if len(parts) < 2 or any(p in {".", ".."} for p in parts) or PurePosixPath(member.name).is_absolute():
            continue
        relative = "/".join(parts[1:])
        if not member.isfile():
            continue
        license_file = relative in spec["licenses"]
        if not license_file and not (
            any(relative.startswith(p) if p.endswith("/") else relative == p for p in spec["paths"])
            and Path(relative).suffix in TEXT_SUFFIXES
        ):
            continue
        if member.size > Knowledge.MAX_INPUT_BYTES:
            raise ValueError("Source document exceeds input limit: " + relative)
        count += 1
        total += member.size
        if count > MAX_DOCUMENTS or total > 200 * 2**20:
            raise ValueError("Source selection exceeds bounded extraction limit")
        yield relative, member, license_file


def status(store):
    return {
        "storage": Knowledge(store).usage(),
        "automatic_retrieval": store.setting("automatic_knowledge", True),
        "engine": "SQLite FTS5 (native C), bounded exact excerpts; no model load for automatic retrieval",
        "sources": {
            k: {f: v for f, v in source.items() if f != "files"}
            for k, source in store.setting("knowledge_sources", {}).items()
        },
        "refresh": "Explicit fih knowledge refresh; no hidden network requests during chat.",
    }


def refresh(store, selected=None, progress=None):
    with (store.data_dir / ".corpus.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another corpus refresh owns this library; inspect fih jobs list")
        try:
            return _refresh(store, selected, progress)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _refresh(store, selected=None, progress=None):
    specs = json.loads(CATALOG.read_text())["sources"]
    if selected:
        unknown = set(selected) - {s["id"] for s in specs}
        if unknown:
            raise ValueError("Unknown curated sources: " + ", ".join(sorted(unknown)))
        specs = [s for s in specs if s["id"] in selected]
    jobs = JobStore(store)
    job = jobs.create("corpus_refresh", {"sources": [s["id"] for s in specs]})
    token = jobs.claim(job["id"])
    if not token:
        raise ValueError("Corpus refresh job could not be claimed")
    knowledge = Knowledge(store)
    results = []
    manifest = store.setting("knowledge_sources", {})

    def check():
        if jobs.heartbeat(job["id"], token):
            raise InterruptedError(
                "Knowledge refresh cancelled; committed documents remain and retry deduplicates them"
            )
        while store.query(
            "SELECT id FROM jobs WHERE kind IN ('chat','agent') AND status='running' AND lease_until>? LIMIT 1",
            (time.time(),),
        ):
            if jobs.heartbeat(job["id"], token):
                raise InterruptedError("Knowledge refresh cancelled while paused for interactive work")
            time.sleep(0.25)

    try:
        with httpx.Client(
            timeout=httpx.Timeout(45, connect=10),
            follow_redirects=False,
            trust_env=False,
            headers={"User-Agent": "fih-local-knowledge/1"},
        ) as client:
            for source_number, spec in enumerate(specs):
                check()
                knowledge.check_capacity(MAX_ARCHIVE)
                response = client.get(f'https://api.github.com/repos/{spec["repo"]}/commits/{spec["ref"]}')
                response.raise_for_status()
                commit = response.json()
                revision = commit["sha"]
                if not re.fullmatch("[0-9a-f]{40}", revision):
                    raise ValueError("Invalid source revision")
                previous = manifest.get(spec["id"], {})
                if previous.get("revision") == revision and previous.get("status") == "completed":
                    previous["checked_at"] = utcnow()
                    results.append(dict(previous, unchanged=True))
                    store.set_setting("knowledge_sources", manifest)
                    continue
                source = {
                    **spec,
                    "revision": revision,
                    "source_modified_at": commit["commit"]["committer"]["date"],
                    "retrieved_at": utcnow(),
                    "status": "running",
                    "documents": 0,
                    "bytes": 0,
                    "archive_sha256": None,
                    "previous_files": previous.get("files", previous.get("previous_files", [])),
                }
                source["expected_archive_sha256"] = (
                    (previous.get("expected_archive_sha256") or previous.get("archive_sha256"))
                    if previous.get("revision") == revision
                    else None
                )
                manifest[spec["id"]] = source
                store.set_setting("knowledge_sources", manifest)
                # Temporary archive is removed on completion/cancel; individual imports
                # commit atomically and content-deduplicate when refresh is resumed.
                with tempfile.TemporaryFile(dir=store.data_dir) as archive:
                    total = 0
                    digest = hashlib.sha256()
                    with client.stream(
                        "GET", f'https://codeload.github.com/{spec["repo"]}/tar.gz/{revision}'
                    ) as response:
                        response.raise_for_status()
                        for block in response.iter_bytes(1024 * 1024):
                            check()
                            total += len(block)
                            if total > MAX_ARCHIVE:
                                raise ValueError("Source archive exceeds 160 MiB transfer limit")
                            digest.update(block)
                            archive.write(block)
                    source["archive_sha256"] = digest.hexdigest()
                    source["archive_bytes"] = total
                    archive.seek(0)
                    if (
                        source["expected_archive_sha256"]
                        and source["expected_archive_sha256"] != source["archive_sha256"]
                    ):
                        raise ValueError(
                            "Pinned source archive hash changed; existing documents preserved, inspect the source before retrying"
                        )
                    source["expected_archive_sha256"] = source["archive_sha256"]
                    manifest[spec["id"]] = source
                    store.set_setting("knowledge_sources", manifest)
                    files = []
                    licenses = set()
                    with tarfile.open(fileobj=archive, mode="r:gz") as tar:
                        selected_files = list(selected_members(tar, spec))
                        if {relative for relative, _, is_license in selected_files if is_license} != set(
                            spec["licenses"]
                        ):
                            raise ValueError("Source missing required license files; no document imported")
                        for relative, member, license_file in selected_files:
                            check()
                            raw = tar.extractfile(member).read(Knowledge.MAX_INPUT_BYTES + 1)
                            if not raw:
                                continue
                            raw.decode("utf-8-sig")  # fail rather than silently index binary data
                            provenance = {
                                "publisher": spec["repo"],
                                "url": f'https://github.com/{spec["repo"]}/blob/{revision}/{relative}',
                                "revision": revision,
                                "license": spec["license"],
                                "license_paths": spec["licenses"],
                                "retrieved_at": source["retrieved_at"],
                                "source_modified_at": source["source_modified_at"],
                                "edition": spec["edition"],
                                "archive_sha256": source["archive_sha256"],
                            }
                            name = spec["id"] + "--" + relative.replace("/", "--")
                            if license_file:
                                name += ".txt"
                                licenses.add(relative)
                            result = knowledge.ingest_bytes(
                                name, raw, source_key=f'corpus:{spec["id"]}:{relative}', provenance=provenance
                            )
                            files.append(
                                {
                                    "path": relative,
                                    "revision_id": result["revision_id"],
                                    "sha256": hashlib.sha256(raw).hexdigest(),
                                }
                            )
                            source["documents"] += 1
                            source["bytes"] += len(raw)
                            if source["documents"] % 25 == 0:
                                store.execute(
                                    "UPDATE jobs SET progress=?,updated_at=? WHERE id=? AND owner_token=?",
                                    (
                                        (source_number + source["documents"] / max(1, len(selected_files)))
                                        / len(specs),
                                        utcnow(),
                                        job["id"],
                                        token,
                                    ),
                                )
                            if progress and source["documents"] % 50 == 0:
                                progress(
                                    {
                                        "job_id": job["id"],
                                        "source": spec["id"],
                                        "documents": source["documents"],
                                    }
                                )
                    if licenses != set(spec["licenses"]):
                        raise ValueError("Source missing required license files; package not promoted")
                source.update(status="completed", checked_at=utcnow(), files=files)
                removed = {f["path"] for f in source.pop("previous_files", [])} - {f["path"] for f in files}
                for relative in removed:
                    # Keep old passages openable for historical citations, but do
                    # not retrieve removed upstream files as current evidence.
                    store.execute(
                        "UPDATE documents SET current_revision_id=NULL,status='source_removed',updated_at=? WHERE source_key=?",
                        (utcnow(), f'corpus:{spec["id"]}:{relative}'),
                    )
                source["removed_from_current_search"] = len(removed)
                manifest[spec["id"]] = source
                store.set_setting("knowledge_sources", manifest)
                results.append({k: v for k, v in source.items() if k != "files"})
                jobs.checkpoint(
                    job["id"],
                    token,
                    {
                        "completed_sources": [s["id"] for s in results],
                        "next_action": "Refresh next selected source",
                    },
                )
                if progress:
                    progress(
                        {
                            "source": spec["id"],
                            "status": "completed",
                            "documents": source["documents"],
                            "bytes": source["bytes"],
                        }
                    )
        result = {"job_id": job["id"], "sources": results, "storage": knowledge.usage()}
        jobs.finish(job["id"], token, "completed", result)
        return result
    except BaseException as exc:
        for source in manifest.values():
            if source.get("status") == "running":
                source.update(
                    status=(
                        "cancelled" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else "failed"
                    ),
                    error=str(exc),
                    job_id=job["id"],
                )
        store.set_setting("knowledge_sources", manifest)
        jobs.finish(
            job["id"],
            token,
            "cancelled" if isinstance(exc, (KeyboardInterrupt, InterruptedError)) else "failed",
            {"sources": results},
            str(exc),
        )
        raise
