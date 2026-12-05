import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import zipfile

from fih.storage import Store


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = Store(self.root / "data")

    def tearDown(self):
        self.tmp.cleanup()

    def test_conversations_persist_and_delete_cascades(self):
        conversation = self.store.create_conversation("A conversation")
        self.store.add_message(conversation["id"], "user", "Remember this.")
        reopened = Store(self.root / "data")
        self.assertEqual(reopened.messages(conversation["id"])[0]["content"], "Remember this.")
        reopened.delete_conversation(conversation["id"])
        self.assertEqual(reopened.messages(conversation["id"]), [])
        with self.assertRaises(sqlite3.IntegrityError):
            reopened.add_message(999, "user", "orphan")

    def test_settings_are_json_and_diagnostics_verify_foreign_keys(self):
        self.store.set_setting("runtime", {"port": 1234, "enabled": False})
        self.assertEqual(self.store.setting("runtime")["enabled"], False)
        self.assertEqual(self.store.setting("missing", 3), 3)
        diagnostics = self.store.diagnostics()
        self.assertEqual(diagnostics["integrity"], "ok")
        self.assertEqual(diagnostics["foreign_key_errors"], [])
        self.assertEqual(diagnostics["journal_mode"], "wal")

    def test_backup_restores_database_and_managed_file_with_manifest(self):
        from fih.knowledge import Knowledge

        doc = Knowledge(self.store).ingest_bytes("note.txt", b"An exact preserved source.")
        self.store.set_setting("retained", {"value": 42})
        archive = self.store.backup(self.root / "backup.zip")
        with zipfile.ZipFile(archive) as zf:
            manifest = json.loads(zf.read("manifest.json"))
            self.assertIn("fih.sqlite3", manifest["files"])
            for name, info in manifest["files"].items():
                self.assertEqual(hashlib.sha256(zf.read(name)).hexdigest(), info["sha256"])
        restored = Store.restore(archive, self.root / "restored")
        self.assertEqual(restored.setting("retained"), {"value": 42})
        hit = Knowledge(restored).search("preserved")[0]
        self.assertEqual(hit["quote"], "An exact preserved source.")
        self.assertTrue((restored.data_dir / hit["path"]).is_file())
        self.assertEqual(restored.diagnostics()["foreign_key_errors"], [])

    def test_restore_rejects_corruption_without_creating_destination(self):
        archive = self.store.backup(self.root / "backup.zip")
        with zipfile.ZipFile(archive) as zf:
            members = {name: zf.read(name) for name in zf.namelist()}
        members["fih.sqlite3"] = b"corrupted"
        bad = self.root / "bad.zip"
        with zipfile.ZipFile(bad, "w") as zf:
            for name, content in members.items():
                zf.writestr(name, content)
        with self.assertRaises(ValueError):
            Store.restore(bad, self.root / "restored")
        self.assertFalse((self.root / "restored").exists())

    def test_restore_rejects_traversal_and_nonempty_destination(self):
        archive = self.store.backup(self.root / "backup.zip")
        with self.assertRaises(ValueError):
            Store.restore(archive, self.store.data_dir)
        with zipfile.ZipFile(archive, "a") as zf:
            zf.writestr("../escape.txt", "unsafe")
        with self.assertRaises(ValueError):
            Store.restore(archive, self.root / "restored")
        self.assertFalse((self.root / "escape.txt").exists())

    def test_backup_refuses_to_overwrite_its_live_database(self):
        with self.assertRaises(ValueError):
            self.store.backup(self.store.db_path)
        self.assertEqual(self.store.diagnostics()["integrity"], "ok")

    def test_diagnostics_detects_same_size_document_corruption(self):
        from fih.knowledge import Knowledge

        Knowledge(self.store).ingest_bytes("note.txt", b"original")
        relative = self.store.query("SELECT path FROM managed_files")[0]["path"]
        (self.store.data_dir / relative).write_bytes(b"tampered")
        self.assertEqual(self.store.diagnostics()["corrupted_files"], [relative])


if __name__ == "__main__":
    unittest.main()
