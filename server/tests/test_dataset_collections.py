from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tarfile
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from server.app.main import create_app
from server.app.models.training import TrainingRepository
from server.app.services.dataset_export import _manifest_revision
from server.tests.test_caption_soft_delete import _seed_caption_task
from server.tests.test_training_integration import _make_settings


class DatasetSourceMigrationTest(unittest.TestCase):
    def test_legacy_package_keeps_ordered_collection_ids_without_live_dependencies(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        repo = TrainingRepository(root / "training.sqlite3")
        repo.initialize()
        sources = ["old2", "missing", "old1", "old3", "old1"]
        record = {
            "id": "legacy", "source_task_ids": sources, "display_name": "旧训练集",
            "sample_count": 3, "shard_count": 1, "mount_dir": str(root / "existing-package"),
            "total_bytes": 99, "manifest_sha256": "unchanged",
        }
        repo.create_exported_dataset(record)
        with closing(sqlite3.connect(repo.db_path)) as db, db:
            db.execute("ALTER TABLE exported_datasets DROP COLUMN collection_ids_json")
            db.execute("CREATE TABLE tasks (id TEXT PRIMARY KEY, collection_id TEXT)")
            db.executemany("INSERT INTO tasks VALUES (?, ?)", [("old1", "a"), ("old2", "b"), ("old3", "b")])
        repo.initialize()
        with closing(sqlite3.connect(repo.db_path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("DELETE FROM tasks")
            self.assertEqual(db.execute("PRAGMA foreign_key_list(exported_datasets)").fetchall(), [])
        repo.initialize()
        saved = repo.get_exported_dataset("legacy")
        self.assertEqual(saved["collection_ids"], ["b", "a"])
        self.assertEqual({k: saved[k] for k in record}, record)
        self.assertEqual(repo.list_exported_datasets(), [saved])


class DatasetCollectionsTest(unittest.TestCase):
    url = "/api/training/datasets"

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.settings = _make_settings(self.root)
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        app = create_app(self.settings)
        self.client = self.enterContext(TestClient(app))
        self.client.headers.update({"Authorization": f"Bearer {self.settings.token}"})
        self.tasks = app.state.tasks.repository
        self.captions = app.state.captions
        self.db = self.enterContext(closing(sqlite3.connect(self.settings.db_path)))
        self.folder = self.root / "first"
        self.image = self.folder / "photo.png"
        self.text = "数据库中的一段完整标注"
        self.task, self.cid = self.seed(self.folder, self.text, "blue")

    def seed(self, folder, text, color):
        folder.mkdir(exist_ok=True)
        image = folder / "photo.png"
        if not image.exists():
            Image.new("RGB", (320, 256), color).save(image)
        task = _seed_caption_task(self.tasks, self.captions, folder, [
            (image.name, image, image.with_suffix(".json"), text),
        ])
        return task, self.tasks.get(task).collection_id

    def preview(self, **sources):
        response = self.client.post(self.url + "/preview", json=sources or {"collection_ids": [self.cid]})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def export(self, preview, **sources):
        return self.client.post(self.url + "/export", json={
            "display_name": "多集合", "preview_snapshot_id": preview["preview_snapshot_id"], **sources,
        })

    def test_multi_collection_uses_only_db_captions_and_metadata(self):
        _, other = self.seed(self.root / "second", "第二个集合的另一份标注", "red")
        self.image.with_suffix(".json").write_text("malformed JSON", encoding="utf-8")
        extra = self.folder / "unregistered.png"
        extra.write_bytes(self.image.read_bytes())
        extra.with_suffix(".json").write_text(json.dumps({"caption": "未入库的标注不可见"}))
        with self.db:
            self.db.execute("UPDATE caption_items SET tags_json=?, phash=? WHERE collection_id=?",
                            (json.dumps(["蓝色", "天空"]), "a" * 16, self.cid))
        selection = {"collection_ids": [self.cid, other, self.cid]}
        preview = self.preview(**selection)
        self.assertEqual(preview["collection_ids"], [self.cid, other])
        self.assertEqual(preview["valid_count"], 2)
        sample = preview["sample_preview"][0]
        self.assertEqual((sample["caption"], sample["tags"], sample["phash"]), (self.text, ["蓝色", "天空"], "a" * 16))
        self.assertEqual(sample["file_sha256"], hashlib.sha256(self.image.read_bytes()).hexdigest())
        response = self.export(preview, **selection)
        self.assertEqual(response.status_code, 201, response.text)
        result = response.json()
        self.assertEqual(result["collection_ids"], [self.cid, other])
        self.assertEqual(self.client.get(self.url).json()["items"], [result])
        mount_dir = Path(result["mount_dir"])
        self.assertEqual(json.loads((mount_dir / "manifest.json").read_bytes())["collection_ids"], [self.cid, other])
        with tarfile.open(mount_dir / "shards/shard_000.tar") as tar:
            self.assertEqual(tar.extractfile("000001.txt").read().decode(), self.text)
            meta = json.load(tar.extractfile("000001.json"))
            for key in ("caption", "tags", "phash", "collection_id", "revision", "item_id"):
                self.assertEqual(meta[key], sample[key])
            self.assertEqual(meta["sha256"], sample["file_sha256"])

    def test_legacy_task_and_directory_must_resolve_to_registered_collections(self):
        for selector in ({"source_task_ids": [self.task]}, {"source_dirs": [str(self.folder)]}):
            preview = self.preview(**selector)
            self.assertEqual(preview["collection_ids"], [self.cid])
            response = self.export(preview)
            self.assertEqual(response.status_code, 201, response.text)
            self.assertEqual(response.json()["source_task_ids"], selector.get("source_task_ids", []))
        for selector, status in (
            ({"collection_ids": []}, 400),
            ({"source_task_ids": ["not-a-task"]}, 404),
            ({"collection_ids": [self.cid, "unknown"]}, 404),
            ({"source_dirs": [str(self.root)]}, 409),
        ):
            with self.subTest(selector=selector):
                self.assertEqual(self.client.post(self.url + "/preview", json=selector).status_code, status)
        self.seed(self.folder, self.text, "blue")
        self.assertEqual(self.client.post(self.url + "/preview", json={"source_dirs": [str(self.folder)]}).status_code, 409)

    def test_conflicting_text_and_recycled_or_blank_samples(self):
        _, other = self.seed(self.folder, "同一张图片的冲突标注", "blue")
        selection = {"collection_ids": [self.cid, other]}
        self.assertEqual(self.client.post(self.url + "/preview", json=selection).status_code, 409)
        with self.db:
            self.db.execute("UPDATE caption_items SET caption=?", (self.text,))
        merged = self.preview(**selection)
        self.assertEqual((merged["valid_count"], merged["rejected_counts"]["duplicate_path"]), (1, 1))
        with self.db:
            self.db.execute("UPDATE caption_items SET status='deleted' WHERE collection_id=?", (other,))
        filtered = self.preview(**selection)
        self.assertEqual(filtered["rejected_counts"]["soft_deleted"], 1)
        self.assertEqual([item["collection_id"] for item in filtered["sample_preview"]], [self.cid])
        with self.db:
            self.db.execute("UPDATE caption_items SET caption='   ' WHERE collection_id=?", (self.cid,))
        empty = self.preview(**selection)
        self.assertEqual((empty["valid_count"], empty["rejected_counts"]["empty_or_short_caption"]), (0, 1))
        self.assertEqual(self.export(empty).status_code, 400)

    def test_busy_and_deleted_collections_are_rechecked_on_export(self):
        plan = self.preview()
        for status, paused in (("pending", 0), ("running", 0), ("running", 1)):
            with self.db:
                self.db.execute("UPDATE tasks SET status=?, pause_requested=? WHERE id=?", (status, paused, self.task))
            self.assertEqual(self.client.post(self.url + "/preview", json={"collection_ids": [self.cid]}).status_code, 409)
            self.assertEqual(self.export(plan).status_code, 409)
        with self.db:
            self.db.execute("UPDATE tasks SET status='pending', pause_requested=1 WHERE id=?", (self.task,))
        self.assertEqual(self.preview()["valid_count"], 1)
        with self.db:
            self.db.execute("UPDATE caption_collections SET status='deleted' WHERE id=?", (self.cid,))
        self.assertEqual(self.export(plan).status_code, 409)
        for selector in ({"collection_ids": [self.cid]}, {"source_task_ids": [self.task]}, {"source_dirs": [str(self.folder)]}):
            self.assertEqual(self.client.post(self.url + "/preview", json=selector).status_code, 409)

    def test_stale_revision_text_deletion_and_changed_image_abort_export(self):
        for change in ("revision=revision+1", "caption='更新后的完整标注文字'", "status='deleted'"):
            plan = self.preview()
            with self.db:
                self.db.execute("UPDATE caption_items SET " + change)
            self.assertEqual(self.export(plan).status_code, 409)
        with self.db:
            self.db.execute("UPDATE caption_items SET status='active'")
        plan = self.preview()
        Image.new("RGB", (320, 256), "red").save(self.image)
        self.assertEqual(self.export(plan).status_code, 409)
        self.assertEqual(self.client.get(self.url).json()["items"], [])
        self.assertFalse(list((self.settings.train_data_root / ".staging").iterdir()))

    def test_change_during_packing_never_publishes_stale_data(self):
        plan = self.preview()

        def modify_after_packing(entries):
            with closing(sqlite3.connect(self.settings.db_path)) as db, db:
                db.execute("UPDATE caption_items SET status='deleted'")
            return _manifest_revision(entries)

        with patch("server.app.services.dataset_export._manifest_revision", side_effect=modify_after_packing):
            self.assertEqual(self.export(plan).status_code, 409)
        self.assertEqual(self.client.get(self.url).json()["items"], [])
        self.assertFalse(list(self.settings.train_data_root.rglob("*.tar")))
