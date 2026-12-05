from pathlib import Path
import tempfile
import unittest

from fih.storage import Store
from fih.knowledge import Knowledge


class KnowledgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self.tmp.name) / "data")
        self.knowledge = Knowledge(self.store)

    def tearDown(self):
        self.tmp.cleanup()

    def test_search_returns_exact_passage_provenance_without_fake_embeddings(self):
        result = self.knowledge.ingest_bytes(
            "guide.md", b"# Guide\n\nSaturn has beautiful rings.\nThe spacecraft arrived yesterday."
        )
        hits = self.knowledge.search("Saturn rings")
        self.assertTrue(hits)
        hit = hits[0]
        self.assertIn("Saturn has beautiful rings.", hit["quote"])
        self.assertEqual(hit["revision_id"], result["revision_id"])
        self.assertEqual(hit["filename"], "guide.md")
        self.assertEqual(hit["retrieval_mode"], "lexical")
        self.assertEqual(self.knowledge.passage(hit["chunk_id"])["quote"], hit["quote"])
        self.assertEqual(self.store.query("SELECT * FROM embedding_records"), [])

    def test_identical_ingestion_deduplicates_and_latest_revision_is_searchable(self):
        first = self.knowledge.ingest_bytes("note.txt", b"Obsolete papaya instructions.")
        again = self.knowledge.ingest_bytes("note.txt", b"Obsolete papaya instructions.")
        self.assertTrue(again["deduplicated"])
        self.assertEqual(first["revision_id"], again["revision_id"])
        second = self.knowledge.ingest_bytes("note.txt", b"Current mango instructions.")
        self.assertEqual(first["document_id"], second["document_id"])
        self.assertNotEqual(first["revision_id"], second["revision_id"])
        self.assertEqual(self.knowledge.search("papaya"), [])
        self.assertEqual(self.knowledge.search("mango")[0]["revision_id"], second["revision_id"])
        original_chunk = self.store.query(
            "SELECT id FROM chunks WHERE document_revision_id=?", (first["revision_id"],)
        )[0]["id"]
        self.assertIn("papaya", self.knowledge.passage(original_chunk)["quote"])

    def test_project_isolation_and_safe_filenames(self):
        p1 = self.store.execute("INSERT INTO projects(name) VALUES (?)", ("one",))
        p2 = self.store.execute("INSERT INTO projects(name) VALUES (?)", ("two",))
        self.knowledge.ingest_bytes("../../outside.txt", b"Project classified apricot.", p1)
        self.knowledge.ingest_bytes("other.txt", b"Project public apricot.", p2)
        hits = self.knowledge.search("apricot", p1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["filename"], "outside.txt")
        self.assertTrue((self.store.data_dir / hits[0]["path"]).resolve().is_relative_to(self.store.data_dir))

    def test_reindex_switches_atomically_and_failed_reindex_keeps_active_index(self):
        self.knowledge.ingest_bytes("fruit.txt", b"A banana grows in warm regions.")

        # Deliberately tiny, explicit test embedder. Production never substitutes it.
        def embed(texts):
            return [[1.0, 0.0] if "banana" in t.lower() else [0.0, 1.0] for t in texts]

        indexed = self.knowledge.reindex(embed, "test-only-embedder", "fixture-v1", 2)
        hit = self.knowledge.search("banana")[0]
        self.assertEqual(hit["retrieval_mode"], "hybrid")
        self.assertEqual(hit["embedding_model"], "test-only-embedder")
        with self.assertRaises(ValueError):
            self.knowledge.reindex(lambda texts: [[1.0] for _ in texts], "bad-model", "v2", 2)
        active = self.store.query("SELECT * FROM retrieval_indexes WHERE status='active'")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0]["id"], indexed["id"])
        self.assertEqual(self.knowledge.search("banana")[0]["embedding_revision"], "fixture-v1")

    def test_invalid_binary_and_oversized_input_leave_no_partial_documents(self):
        with self.assertRaises(ValueError):
            self.knowledge.ingest_bytes("payload.exe", b"\x00\x01\x02")
        with self.assertRaises(ValueError):
            self.knowledge.ingest_bytes("big.txt", b"x" * (20 * 1024 * 1024 + 1))
        self.assertEqual(self.store.query("SELECT * FROM documents"), [])

    def test_interrupted_ingest_jobs_are_recovered_explicitly(self):
        self.store.execute("INSERT INTO jobs(kind,status,payload_json) VALUES ('ingest','running','{}')")
        Knowledge(self.store)
        job = self.store.query("SELECT * FROM jobs")[0]
        self.assertEqual(job["status"], "interrupted")
        self.assertIn("restart", job["error"].lower())

    def test_query_embedder_is_distinct_from_document_embedder(self):
        self.knowledge.ingest_bytes("note.txt", b"The kitchen contains an oven.")
        self.knowledge.reindex(lambda texts: [[1.0, 0.0] for _ in texts], "fixture", "v1", 2)
        queried = Knowledge(
            self.store,
            embed=lambda texts: [[0.0, 1.0] for _ in texts],
            embed_query=lambda texts: [[1.0, 0.0] for _ in texts],
        )
        hits = queried.search("baking appliance")
        self.assertEqual(hits[0]["vector_similarity"], 1.0)
        self.assertIn("oven", hits[0]["quote"])

    def test_delete_preserves_shared_file_until_last_document_is_removed(self):
        first = self.knowledge.ingest_bytes("one.txt", b"Shared papaya material.")
        second = self.knowledge.ingest_bytes("two.txt", b"Shared papaya material.")
        managed = self.store.query("SELECT * FROM managed_files")[0]
        path = self.store.data_dir / managed["path"]
        self.knowledge.delete_document(first["document_id"])
        self.assertTrue(path.is_file())
        self.assertEqual(len(self.knowledge.search("papaya")), 1)
        self.knowledge.delete_document(second["document_id"])
        self.assertFalse(path.exists())
        self.assertEqual(self.knowledge.search("papaya"), [])
        self.assertEqual(self.store.diagnostics()["foreign_key_errors"], [])
        restored = self.knowledge.ingest_bytes("two.txt", b"Shared papaya material.")
        self.assertTrue(path.is_file())
        self.assertEqual(self.store.query("SELECT state FROM managed_files")[0]["state"], "ready")

    def test_orphan_cleanup_does_not_delete_referenced_documents(self):
        self.knowledge.ingest_bytes("keep.txt", b"Keep this source.")
        orphan = self.store.managed_dir / "documents" / "orphan.txt"
        orphan.write_bytes(b"Uncommitted orphan")
        result = self.knowledge.purge_orphans()
        self.assertEqual(result["removed_files"], 1)
        self.assertFalse(orphan.exists())
        self.assertEqual(len(self.knowledge.search("source")), 1)

    def test_orphan_cleanup_never_follows_symlink_directory(self):
        unrelated = Path(self.tmp.name) / "unrelated"
        unrelated.mkdir()
        keep = unrelated / "keep.txt"
        keep.write_text("Unrelated original")
        (self.store.managed_dir / "documents").symlink_to(unrelated, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.knowledge.purge_orphans()
        self.assertEqual(keep.read_text(), "Unrelated original")

    def test_reindex_corpus_limit_preserves_old_index(self):
        self.knowledge.ingest_bytes("one.txt", b"First document.")
        active = self.knowledge.reindex(lambda texts: [[1.0, 0.0] for _ in texts], "fixture", "v1", 2)
        self.knowledge.ingest_bytes("two.txt", b"Second document.")
        self.knowledge.MAX_INDEX_CHUNKS = 1
        with self.assertRaises(ValueError):
            self.knowledge.reindex(lambda texts: [[0.0, 1.0] for _ in texts], "fixture", "v2", 2)
        self.assertEqual(
            self.store.query("SELECT id FROM retrieval_indexes WHERE status='active'")[0]["id"], active["id"]
        )

    def test_reindex_source_mutation_does_not_activate_inconsistent_snapshot(self):
        self.knowledge.ingest_bytes("one.txt", b"Initial source.")
        active = self.knowledge.reindex(lambda texts: [[1.0, 0.0] for _ in texts], "fixture", "v1", 2)

        def changed_during_embed(texts):
            self.knowledge.ingest_bytes("two.txt", b"Concurrent new source.")
            return [[0.0, 1.0] for _ in texts]

        with self.assertRaises(ValueError):
            self.knowledge.reindex(changed_during_embed, "fixture", "v2", 2)
        self.assertEqual(
            self.store.query("SELECT id FROM retrieval_indexes WHERE status='active'")[0]["id"], active["id"]
        )
        self.assertEqual(
            self.store.query(
                "SELECT e.id FROM embedding_records e JOIN retrieval_indexes r ON r.id=e.retrieval_index_id WHERE r.status='failed'"
            ),
            [],
        )

    def test_restart_reclaims_partial_index_vectors(self):
        self.knowledge.ingest_bytes("one.txt", b"Original source.")
        chunk_id = self.store.query("SELECT id FROM chunks")[0]["id"]
        index_id = self.store.execute(
            "INSERT INTO retrieval_indexes(model,revision,dimension,status) VALUES ('unfinished','v1',2,'building')"
        )
        self.store.execute(
            "INSERT INTO embedding_records(chunk_id,retrieval_index_id,vector_json,norm) VALUES (?,?,?,?)",
            (chunk_id, index_id, "[1,0]", 1),
        )
        Knowledge(self.store)
        self.assertEqual(
            self.store.query("SELECT status FROM retrieval_indexes WHERE id=?", (index_id,))[0]["status"],
            "interrupted",
        )
        self.assertEqual(self.store.query("SELECT * FROM embedding_records"), [])

    def test_two_concurrent_identical_imports_do_not_create_two_revisions(self):
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(
                pool.map(
                    lambda _: self.knowledge.ingest_bytes("shared.txt", b"Concurrent deduplicated source."),
                    range(2),
                )
            )
        self.assertEqual(results[0]["revision_id"], results[1]["revision_id"])
        self.assertEqual(len(self.store.query("SELECT * FROM document_revisions")), 1)


if __name__ == "__main__":
    unittest.main()


def test_grouped_source_citation_ids():
    from fih.knowledge import referenced_source_ids

    assert referenced_source_ids("Claim [source:12, source:37]; second [source:8].") == {12, 37, 8}
    assert referenced_source_ids("Claim [source:12, 37].") == {12, 37}
    assert referenced_source_ids("No citation: source:8; [unrelated 99]") == set()


def test_cancelled_reindex_preserves_previous_active_index(tmp_path):
    import threading
    from fih.knowledge import Knowledge
    from fih.storage import Store

    k = Knowledge(Store(tmp_path))
    k.ingest_bytes("test.txt", b"Known source passage about basalt and instruments.")
    original = k.reindex(lambda texts: [[1.0, 0.0] for _ in texts], "fixture", "rev1", 2)
    cancel = threading.Event()

    def embed(texts):
        cancel.set()
        return [[0.0, 1.0] for _ in texts]

    import pytest

    with pytest.raises(ValueError, match="cancel"):
        k.reindex(embed, "fixture", "rev2", 2, cancel=cancel)
    active = k.store.query("SELECT * FROM retrieval_indexes WHERE status='active'")
    assert len(active) == 1 and active[0]["id"] == original["id"]
