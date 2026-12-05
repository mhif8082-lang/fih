import json
import subprocess
import sys
from pathlib import Path
from fastapi.testclient import TestClient


def test_web_startup_preserves_durable_queued_agent_job(tmp_path):
    from fih.storage import Store
    from fih.jobs import JobStore
    from fih.app import create_app

    store = Store(tmp_path)
    jobs = JobStore(store)
    queued = jobs.create("agent", {"objective": "Run only when the visible runner starts"})
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1"):
        assert jobs.get(queued["id"])["status"] == "queued"


from fih.storage import Store
from fih.knowledge import Knowledge


def test_other_process_cannot_recover_a_live_reindex(tmp_path):
    store = Store(tmp_path / "data")
    knowledge = Knowledge(store)
    knowledge.ingest_bytes("long.txt", ("Text about calibration and measurements. " * 1800).encode())
    count = 0

    def embed(texts):
        nonlocal count
        count += 1
        if count == 2:
            subprocess.run(
                [sys.executable, "-m", "fih", "--data-dir", str(store.data_dir), "repair"],
                check=True,
                capture_output=True,
            )
        return [[1.0, 0.0] for _ in texts]

    index = knowledge.reindex(embed, "fixture", "fixed-revision", 2)
    actual = store.query(
        "SELECT COUNT(*) n FROM embedding_records WHERE retrieval_index_id=?", (index["id"],)
    )[0]["n"]
    assert index["chunk_count"] > 32
    assert actual == index["chunk_count"]


def test_recursive_import_preserves_same_basename_files(tmp_path):
    root = tmp_path / "selected"
    for name, text in [("first", "UNIQUEALPHA"), ("second", "UNIQUEBETA")]:
        (root / name).mkdir(parents=True)
        (root / name / "README.md").write_text(text)
    data = tmp_path / "data"
    command = [sys.executable, "-m", "fih", "--data-dir", str(data), "import", str(root), "--recursive"]
    subprocess.run(command, check=True, capture_output=True)
    subprocess.run(command, check=True, capture_output=True)
    store = Store(data)
    k = Knowledge(store)
    assert len(store.query("SELECT * FROM documents")) == 2
    assert len(store.query("SELECT * FROM document_revisions")) == 2
    assert k.search("UNIQUEALPHA") and k.search("UNIQUEBETA")


def test_changed_embedding_revision_requires_reindex(tmp_path):
    from fih.app import create_app

    store = Store(tmp_path)
    k = Knowledge(store)
    k.ingest_bytes("alpha.txt", b"Alpha is stored in this source.")
    k.reindex(lambda ts: [[1.0, 0.0] for _ in ts], "forge-embed:latest", "OLD-REVISION", 2)

    class Provider:
        url = "http://127.0.0.1:12446"
        calls = 0

        async def health(self):
            return {"online": True, "version": "fixture"}

        async def models(self):
            return [
                {
                    "name": "forge-embed:latest",
                    "digest": "NEW-REVISION",
                    "size": 100,
                    "capabilities": ["embedding"],
                    "details": {"embedding_length": 2},
                }
            ]

        async def embed(self, *args, **kwargs):
            self.calls += 1
            return [[1.0, 0.0]]

        async def close(self):
            pass

    p = Provider()
    with TestClient(create_app(tmp_path, provider=p), base_url="http://127.0.0.1") as client:
        hit = client.get("/api/knowledge/search", params={"q": "alpha"}).json()["results"][0]
        assert hit["retrieval_mode"] == "lexical"
        assert "revision" in hit["retrieval_warning"].lower()
        assert p.calls == 0


def test_catalog_provenance_is_preserved_in_database(tmp_path):
    from fih.app import create_app

    catalog = json.loads((Path(__file__).parents[1] / "model_catalog.json").read_text())
    entry = next(m for m in catalog["models"] if m["id"] == "qwen35-4b")
    variant = next(v for v in entry["installed_variants"] if v.get("preferred"))

    class Provider:
        url = "http://127.0.0.1:12447"

        async def health(self):
            return {"online": True, "version": "fixture"}

        async def models(self):
            return [
                {
                    "name": "forge-qwen35-4b:latest",
                    "digest": variant["digest"],
                    "size": variant["size_bytes"],
                    "capabilities": ["completion"],
                    "details": {"family": "qwen35"},
                }
            ]

        async def close(self):
            pass

    with TestClient(create_app(tmp_path, Provider()), base_url="http://127.0.0.1"):
        row = Store(tmp_path).query(
            "SELECT r.*,l.identifier FROM model_revisions r JOIN licenses l ON l.id=r.license_id"
        )[0]
        assert row["identifier"] == "apache-2.0"
        assert row["source_url"] == entry["upstream"]["url"]
        metadata = json.loads(row["metadata_json"])
        assert metadata["catalog"]["upstream"]["revision"] == entry["upstream"]["revision"]
        assert row["revision"] == variant["digest"]


def test_second_app_does_not_interrupt_another_live_job(tmp_path):
    import os, psutil
    from fih.app import create_app

    store = Store(tmp_path)
    job = store.execute(
        "INSERT INTO jobs(kind,status,owner_pid,owner_started) VALUES ('benchmark','running',?,?)",
        (os.getpid(), psutil.Process().create_time()),
    )
    with TestClient(create_app(tmp_path), base_url="http://127.0.0.1"):
        assert store.query("SELECT status FROM jobs WHERE id=?", (job,))[0]["status"] == "running"
