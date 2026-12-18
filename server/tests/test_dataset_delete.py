import json
import os
import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from server.app.main import create_app
from server.app.utils.errors import ServiceError
from server.tests.test_caption_soft_delete import _seed_caption_task
from server.tests.test_training_integration import _make_settings


class DatasetDeleteTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        settings = _make_settings(self.root)
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        app = create_app(settings)
        self.client = self.enterContext(TestClient(app))
        self.auth = {"Authorization": f"Bearer {settings.token}"}
        self.repo = app.state.training
        self.service = app.state.dataset_exporter
        self.agent = app.state.train_agent
        self.source = self.root / "source"
        self.source.mkdir()
        self.image = self.source / "scene.png"
        Image.new("RGB", (256, 256), "blue").save(self.image)
        self.sidecar = self.image.with_suffix(".json")
        self.sidecar.write_text(json.dumps({"unrelated": True}), encoding="utf-8")
        task_id = _seed_caption_task(app.state.tasks.data, app.state.captions, self.source, [
            (self.image.name, self.image, self.sidecar, "晴朗的天空和蓝色大海"),
        ])
        self.collection_id = app.state.tasks.data.get(task_id).collection_id
        self.dataset = self.export()
        self.dataset_id = self.dataset["id"]
        self.mount = Path(self.dataset["mount_dir"])
        self.assertEqual(self.mount, settings.train_data_root / self.dataset_id)
        self.url = f"/api/training/datasets/{self.dataset_id}"

    def export(self):
        response = self.client.post("/api/training/datasets/export", headers=self.auth, json={
            "display_name": "海边", "collection_ids": [self.collection_id],
        })
        self.assertEqual(response.status_code, 201, response.text)
        return response.json()

    def test_delete_only_own_export_including_agent_view(self):
        sibling = self.export()
        saved = (self.image.read_bytes(), self.sidecar.read_bytes())
        unpacked = self.mount / "unpacked"
        (unpacked / "images").mkdir(parents=True)
        (unpacked / "images/000001.png").write_bytes(saved[0])
        (unpacked / ".unpacked_rev").write_text(self.dataset["manifest_sha256"])
        (unpacked / "canonical_manifest.jsonl").write_text('{"image": "images/000001.png"}\n')
        view = unpacked / "views/diffsynth_studio"
        view.mkdir(parents=True)
        (view / "metadata_shard_0.csv").write_text("image,prompt,sample_id\n")

        self.assertEqual(self.client.delete(self.url).status_code, 401)
        self.assertTrue(self.mount.is_dir())
        response = self.client.delete(self.url, headers=self.auth)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {"deleted": True})
        self.assertFalse(self.mount.exists())
        self.assertEqual((self.image.read_bytes(), self.sidecar.read_bytes()), saved)
        self.assertTrue((Path(sibling["mount_dir"]) / "shards/shard_000.tar").is_file())
        self.assertEqual(self.client.get("/api/training/datasets", headers=self.auth).json()["items"], [sibling])
        self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 404)

    def test_missing_directory_only_removes_record(self):
        offline = self.root / "offline"
        self.mount.rename(offline)
        self.service.delete_dataset(self.dataset_id)
        self.assertIsNone(self.repo.exported_datasets.get(self.dataset_id))
        self.assertTrue((offline / "manifest.json").exists())

    def test_refuse_untrusted_paths_and_invalid_id(self):
        with closing(sqlite3.connect(self.repo.db_path)) as db:
            for unsafe in (self.source, self.mount.parent, self.mount.parent / ".." / self.mount.name):
                db.execute("UPDATE exported_datasets SET mount_dir = ?", (str(unsafe),))
                db.commit()
                self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 409)
            db.execute("UPDATE exported_datasets SET id = '..', mount_dir = ?", (str(self.mount.parent / ".."),))
            db.commit()
            with self.assertRaises(ServiceError) as error:
                self.service.delete_dataset("..")
            self.assertEqual(error.exception.status_code, 409)
        self.assertTrue(self.image.exists())
        self.assertTrue(self.mount.exists())

    def test_refuse_unknown_files_changed_markers_and_manifest(self):
        for name in ("id.txt", ".verified", "manifest.json", "shards/shard_000.tar"):
            with self.subTest(name=name):
                marker = self.mount / name
                original = marker.read_bytes()
                marker.write_bytes(b"corrupt")
                self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 409)
                self.assertEqual(marker.read_bytes(), b"corrupt")
                marker.write_bytes(original)
        extra = self.mount / "shards/other.png"
        extra.write_bytes(b"keep")
        self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 409)
        self.assertEqual(extra.read_bytes(), b"keep")
        self.assertEqual(self.repo.exported_datasets.get(self.dataset_id), self.dataset)

    def test_refuse_linked_directories_and_markers(self):
        # Each replacement has valid contents; the link itself makes the operation unsafe.
        for path in (self.mount.parent, self.mount, self.mount / "shards"):
            target = self.root / path.name
            path.rename(target)
            if os.name == "nt":
                import _winapi
                _winapi.CreateJunction(str(target), str(path))
            else:
                path.symlink_to(target, target_is_directory=True)
            self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 409)
            self.assertTrue(target.exists())
            if os.name == "nt":
                path.rmdir()
            else:
                path.unlink()
            target.rename(path)
        (self.root / "marker").hardlink_to(self.mount / "id.txt")
        self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 409)
        self.assertTrue(self.mount.is_dir())

    def test_block_cache_and_training_history_until_explicit_cleanup(self):
        self.repo.local_models.create({
            "id": "mdl", "display_name": "Model", "model_profile_id": "profile", "bind_mode": "bundle_dir",
            "source_paths": {}, "mount_dir": "models", "revision_sha256": "rev", "total_bytes": 1,
        })
        self.repo.trainer_images.create({"id": "img", "backend_id": "trainer", "image_ref": "trainer:v1", "image_digest": "d"})
        cache = {
            "id": "fc_history", "cache_type": "train_feature", "cache_key": "c", "dataset_id": self.dataset_id,
            "model_id": "mdl", "backend_id": "trainer", "resolution_profile": "720p_ar", "mount_dir": "caches",
        }
        self.repo.feature_caches.create(cache)
        response = self.client.delete(self.url, headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertIn("fc_history", response.json()["detail"])
        self.repo.train_jobs.create({
            "id": "job_history", "display_name": "Test", "model_id": "mdl", "model_profile_id": "profile",
            "backend_id": "trainer", "trainer_image_id": "img", "image_digest": "d", "dataset_id": self.dataset_id,
            "train_cache_id": "fc_history", "target_nodes": [], "output_dir": "output", "spec": {}, "status": "succeeded",
        })
        response = self.client.delete(self.url, headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertIn("job_history", response.json()["detail"])
        self.assertEqual(self.repo.feature_caches.delete("fc_history"), "evicted")
        self.repo.train_jobs.delete("job_history")
        response = self.client.delete(self.url, headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertIn("DELETE /api/training/caches/fc_history", response.json()["detail"])
        self.assertTrue(self.mount.exists())
        self.agent.delete_cache.return_value = {}
        self.client.delete("/api/training/caches/fc_history", headers=self.auth).raise_for_status()
        self.repo.lora_assets.create({
            "id": "asset_history", "name": "model", "base_model_id": "mdl", "model_profile_id": "profile",
            "dataset_id": self.dataset_id, "rank": 16, "alpha": 16, "file_path": "asset.safetensors",
            "file_size_bytes": 10, "sha256": "hash",
        })
        response = self.client.delete(self.url, headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertIn("asset_history", response.json()["detail"])
        self.assertEqual(self.repo.lora_assets.get("asset_history")["dataset_id"], self.dataset_id)
        self.repo.lora_assets.delete("asset_history")
        self.client.delete(self.url, headers=self.auth).raise_for_status()
        with self.assertRaisesRegex(ServiceError, "数据集已删除"):
            self.repo.feature_caches.create(cache)

    def test_filesystem_failures_before_and_after_commit(self):
        with patch.object(Path, "rename", side_effect=PermissionError), self.assertLogs("uvicorn.error", level="ERROR"):
            self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 409)
        self.assertTrue(self.mount.is_dir())
        self.assertEqual(self.repo.exported_datasets.get(self.dataset_id), self.dataset)

        with patch("server.app.services.dataset_export.shutil.rmtree", side_effect=PermissionError), \
                self.assertLogs("uvicorn.error", level="ERROR") as logs:
            self.assertEqual(self.client.delete(self.url, headers=self.auth).status_code, 200)
        self.assertFalse(self.mount.exists())
        self.assertIsNone(self.repo.exported_datasets.get(self.dataset_id))
        stage, = self.mount.parent.glob(".image-auto-labeling-delete-*")
        self.assertIn(str(stage), logs.output[0])
        self.assertTrue((stage / self.dataset_id / "manifest.json").is_file())

    def test_database_failure_restores_directory_and_record(self):
        with closing(sqlite3.connect(self.repo.db_path)) as db:
            db.execute("""CREATE TRIGGER reject_delete BEFORE DELETE ON exported_datasets
                          BEGIN SELECT RAISE(ABORT, 'simulated failure'); END""")
        with self.assertLogs("uvicorn.error", level="ERROR"):
            response = self.client.delete(self.url, headers=self.auth)
        self.assertEqual(response.status_code, 409)
        self.assertTrue((self.mount / "shards/shard_000.tar").is_file())
        self.assertEqual(self.repo.exported_datasets.get(self.dataset_id), self.dataset)
        self.assertFalse(list(self.mount.parent.glob(".image-auto-labeling-delete-*")))

    def test_concurrent_deletes_are_serialized(self):
        def remove():
            try:
                self.service.delete_dataset(self.dataset_id)
                return 200
            except ServiceError as error:
                return error.status_code

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(remove) for _ in range(2)]
            self.assertCountEqual([result.result() for result in results], [200, 404])
        self.assertFalse(self.mount.exists())
        self.assertIsNone(self.repo.exported_datasets.get(self.dataset_id))
