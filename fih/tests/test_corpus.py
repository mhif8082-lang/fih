import io, tarfile
import pytest
from fih.corpus import selected_members


def test_source_archive_never_extracts_paths_links_or_repository_programs():
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name in [
            "root/docs/good.md",
            "root/../escape.md",
            "/root/docs/absolute.md",
            "root/setup.py",
            "root/LICENSE",
        ]:
            item = tarfile.TarInfo(name)
            item.size = 2
            archive.addfile(item, io.BytesIO(b"ok"))
        link = tarfile.TarInfo("root/docs/link.md")
        link.type = tarfile.SYMTYPE
        link.linkname = "/etc/passwd"
        archive.addfile(link)
    stream.seek(0)
    with tarfile.open(fileobj=stream) as archive:
        chosen = list(selected_members(archive, {"paths": ["docs/"], "licenses": ["LICENSE"]}))
    assert [x[0] for x in chosen] == ["docs/good.md", "LICENSE"]


def test_archive_limits_declared_expansion_before_reading():
    class Archive:
        def __iter__(self):
            item = tarfile.TarInfo("root/docs/too-big.md")
            item.size = 21 * 2**20
            yield item

    with pytest.raises(ValueError, match="input limit"):
        list(selected_members(Archive(), {"paths": ["docs/"], "licenses": []}))


def test_interrupted_corpus_refresh_retries_without_duplicate_documents(tmp_path, monkeypatch):
    import json
    import fih.corpus as corpus
    from fih.storage import Store
    from fih.knowledge import Knowledge

    catalog = tmp_path / "sources.json"
    catalog.write_text(
        json.dumps(
            {
                "sources": [
                    {
                        "id": "fixture",
                        "repo": "fixture/docs",
                        "ref": "main",
                        "paths": ["docs/"],
                        "licenses": ["LICENSE"],
                        "license": "fixture-only",
                        "edition": "synthetic test fixture",
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(corpus, "CATALOG", catalog)
    blob = io.BytesIO()
    with tarfile.open(fileobj=blob, mode="w:gz") as tar:
        for name, raw in [
            ("LICENSE", b"fixture license"),
            ("docs/one.md", b"Known test passage one."),
            ("docs/two.md", b"Known test passage two."),
        ]:
            member = tarfile.TarInfo("root/" + name)
            member.size = len(raw)
            tar.addfile(member, io.BytesIO(raw))

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def raise_for_status(self):
            pass

        def json(self):
            return {"sha": "a" * 40, "commit": {"committer": {"date": "2026-10-27T00:00:00Z"}}}

        def iter_bytes(self, *args):
            yield blob.getvalue()

    class Client(Response):
        def __init__(self, *args, **kwargs):
            pass

        def get(self, *args):
            return Response()

        def stream(self, *args):
            return Response()

    monkeypatch.setattr(corpus.httpx, "Client", Client)
    store = Store(tmp_path / "data")
    original = Knowledge.ingest_bytes
    calls = []

    def interrupted(self, *args, **kwargs):
        calls.append(args[0])
        if len(calls) == 3:
            raise InterruptedError("Synthetic interruption")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Knowledge, "ingest_bytes", interrupted)
    with pytest.raises(InterruptedError):
        corpus.refresh(store)
    assert len(store.query("SELECT * FROM documents")) == 2
    monkeypatch.setattr(Knowledge, "ingest_bytes", original)
    original_archive = blob.getvalue()
    blob = io.BytesIO(original_archive + b"corruption")
    with pytest.raises(ValueError, match="hash changed"):
        corpus.refresh(store)
    assert len(store.query("SELECT * FROM documents")) == 2
    blob = io.BytesIO(original_archive)
    result = corpus.refresh(store)
    assert result["sources"][0]["status"] == "completed"
    assert len(store.query("SELECT * FROM documents")) == 3
    assert len(store.query("SELECT * FROM document_revisions")) == 3
    assert store.query("SELECT status FROM jobs WHERE kind='corpus_refresh' ORDER BY id") == [
        {"status": "cancelled"},
        {"status": "failed"},
        {"status": "completed"},
    ]
