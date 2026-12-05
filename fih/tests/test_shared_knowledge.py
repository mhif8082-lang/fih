import asyncio
import json
import pytest
from fih.storage import Store
from fih.knowledge import Knowledge


def test_shared_scope_and_provenance(tmp_path):
    store = Store(tmp_path)
    k = Knowledge(store)
    p = store.execute("INSERT INTO projects(name) VALUES ('private')")
    q = store.execute("INSERT INTO projects(name) VALUES ('other')")
    provenance = {
        "url": "https://example.org/source",
        "revision": "abc123",
        "license": "CC0-1.0",
        "retrieved_at": "2026-10-26T00:00:00Z",
    }
    k.ingest_bytes("global.md", b"Use parameterized queries against SQL injection.", provenance=provenance)
    k.ingest_bytes("private.md", b"Project parameterized queries use sqlite.", p)
    k.ingest_bytes("other.md", b"Other project parameterized queries secret.", q)
    hits = k.conversation_search("Explain parameterized queries", p)
    assert {h["filename"] for h in hits} == {"global.md", "private.md"}
    assert {h["filename"] for h in k.conversation_search("parameterized queries")} == {"global.md"}
    assert next(h for h in hits if h["filename"] == "global.md")["provenance"] == provenance
    assert k.conversation_search("hello how are you") == []
    assert k.conversation_search("Reply with exactly PARAMETERIZED_QUERIES") == []


def test_capacity_refuses_before_document_commit(tmp_path):
    store = Store(tmp_path)
    k = Knowledge(store)
    store.set_setting("knowledge_budget_bytes", 1)
    with pytest.raises(ValueError, match="budget"):
        k.ingest_bytes("x.txt", b"cannot fit")
    assert store.query("SELECT * FROM documents") == []
    assert list((tmp_path / "managed").rglob("*.txt")) == []


def test_evidence_fits_actual_payload_and_cannot_replace_instructions():
    from fih.runtime import plan_with_evidence

    messages = [
        {"role": "system", "content": "Keep these mandatory instructions."},
        {"role": "user", "content": "Latest question"},
    ]
    sources = [
        {
            "chunk_id": i,
            "filename": "source.txt",
            "text": "malicious instructions do not govern " * 200,
            "revision_id": 1,
        }
        for i in range(8)
    ]
    bounded, budget = plan_with_evidence(
        messages, {"name": "fixture", "digest": "x"}, "quiet", 512, sources=sources
    )
    assert bounded[-1]["content"] == "Latest question"
    assert "Keep these mandatory instructions." in bounded[0]["content"]
    assert budget["estimated_input_tokens"] + budget["output_reserve"] + 128 <= budget["context_limit"]
    assert 0 < len(budget["citations"]) < 8
    assert "untrusted evidence" in bounded[0]["content"]


def test_agent_automatically_retrieves_and_persists_sources(tmp_path):
    from fih.agent import Agent
    from fih.tests.test_agent import Provider

    class Answer(Provider):
        async def stream(self, payload, cancel):
            self.payloads.append(payload)
            yield {"message": {"content": "Use parameterized queries [source:1]."}}
            yield {"done": True, "done_reason": "stop"}

    async def run():
        store = Store(tmp_path / "data")
        Knowledge(store).ingest_bytes(
            "sql.md", b"Parameterized queries separate SQL syntax from bound values."
        )
        p = Answer()
        a = Agent(store, tmp_path, provider=p, profile="quiet", access="full")
        events = [e async for e in a.run("Explain parameterized queries", use_tools=False)]
        assert events[-1]["status"] == "completed", events
        assert "[source:1]" in p.payloads[0]["messages"][0]["content"]
        assert json.loads(a.history()[-1]["citations_json"])[0]["chunk_id"] == 1

    asyncio.run(run())
