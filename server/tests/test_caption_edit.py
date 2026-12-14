from __future__ import annotations

import json
import sqlite3
import tarfile
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from server.app.main import create_app
from server.tests.test_caption_soft_delete import _create_sample_caption_dir, _make_settings, _seed_caption_task


class TestCaptionEdit(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.settings = _make_settings(root)
        self.folder = root / "input" / "collection"
        self.files = _create_sample_caption_dir(self.folder)
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        app = create_app(self.settings)
        self.client = self.enterContext(TestClient(app))
        self.client.headers.update({"Authorization": f"Bearer {self.settings.token}"})
        self.tasks = app.state.tasks.repository
        self.captions = app.state.captions
        self.task_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        self.item = self.client.get(f"/api/tasks/{self.task_id}/caption-items").json()["items"][0]
        self.url = f"/api/tasks/{self.task_id}/caption-items/{self.item['id']}"
        self.sidecar = Path(self.item["sidecar_path"])
        self.body = {"expected_caption": self.item["caption"], "caption": "新版标注：远山、湖泊与清晨的薄雾"}

    def test_edit_shared_sidecar_updates_search_and_export_but_preserves_history(self) -> None:
        other = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        before = self.tasks.get(self.task_id).summary
        # An external editor changed both whitespace and metadata after the task finished.
        old = {"caption": "  现有标注\n", "tags": ["scene"], "quality": {"rank": 2}}
        self.sidecar.write_text(json.dumps(old), encoding="utf-8")
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.execute(
                """INSERT INTO llm_calls
                   (task_id, item_id, model_key, attempt, status, prefix_hash, caption, started_at, finished_at)
                   VALUES (?, ?, 'model', 1, 'succeeded', 'abc', ?, ?, ?)""",
                (self.task_id, self.item["id"], self.item["caption"], self.item["updated_at"], self.item["updated_at"]),
            )

        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        original = self.client.get(self.url).json()["sidecar_json"]["caption"]
        self.assertEqual(original, old["caption"])
        text = self.body["caption"]
        saved = self.client.patch(self.url, json={"expected_caption": original, "caption": text})
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json(), self.client.get(self.url).json())
        self.assertEqual(saved.json()["sidecar_json"], {**old, "caption": text})
        self.assertEqual(json.loads(self.sidecar.read_bytes()), saved.json()["sidecar_json"])
        for task_id in (self.task_id, other):
            path = f"/api/tasks/{task_id}/caption-items"
            items = self.client.get(path, params={"q": "新版标注"}).json()["items"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["caption"], text)
            self.assertEqual(self.client.get(path, params={"q": self.item["caption"]}).json()["total"], 0)
        self.assertEqual(self.tasks.get(self.task_id).summary, before)
        calls = self.client.get(f"/api/tasks/{self.task_id}/llm-calls").json()["items"]
        self.assertEqual(calls[0]["caption"], self.item["caption"])

        source = {"source_task_ids": [self.task_id, other]}
        preview = self.client.post("/api/training/datasets/preview", json=source).json()
        self.assertEqual(preview["valid_count"], len(self.files))
        self.assertEqual(preview["sample_preview"][0]["caption"], text)
        result = self.client.post("/api/training/datasets/export", json={
            **source, "display_name": "edited", "preview_snapshot_id": preview["preview_snapshot_id"],
        })
        self.assertEqual(result.status_code, 201, result.text)
        with tarfile.open(Path(result.json()["mount_dir"]) / "shards" / "shard_000.tar") as archive:
            self.assertEqual(archive.extractfile("000001.txt").read().decode(), text)
            self.assertEqual(json.load(archive.extractfile("000001.json"))["caption"], text)

    def test_fill_missing_caption_on_failed_task_without_changing_statistics(self) -> None:
        self.sidecar.unlink()
        failed = _seed_caption_task(self.tasks, self.captions, self.folder, self.files[:1], status="failed")
        item = self.client.get(f"/api/tasks/{failed}/caption-items").json()["items"][0]
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.execute("UPDATE caption_items SET status='failed', caption=NULL WHERE id=?", (item["id"],))
        before = self.captions.summarize_task(failed)
        self.tasks.refresh_summary(failed, before)
        url = f"/api/tasks/{failed}/caption-items/{item['id']}"
        self.assertEqual(self.client.patch(url, json=self.body).status_code, 409)
        response = self.client.patch(url, json={**self.body, "expected_caption": None})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "failed")
        self.assertEqual(json.loads(self.sidecar.read_bytes()), {"caption": self.body["caption"]})
        self.assertEqual(self.tasks.get(failed).summary, {**before, "has_manual_caption": True})
        self.client.delete(url).raise_for_status()
        self.assertNotIn("has_manual_caption", self.tasks.get(failed).summary)
        self.client.post(url + "/restore").raise_for_status()
        self.assertTrue(self.tasks.get(failed).summary["has_manual_caption"])

    def test_reject_invalid_requests_and_unavailable_tasks(self) -> None:
        raw = self.sidecar.read_bytes()
        for invalid in ({"caption": "x"}, {**self.body, "caption": " \t\n "}, {**self.body, "status": "failed"}):
            self.assertEqual(self.client.patch(self.url, json=invalid).status_code, 422)
        self.assertEqual(self.client.patch(self.url + "000", json=self.body).status_code, 404)
        self.client.delete(self.url).raise_for_status()
        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        self.client.post(self.url + "/restore").raise_for_status()
        with closing(sqlite3.connect(self.settings.db_path)) as db:
            for status, deleting in (("pending", 0), ("running", 0), ("succeeded", 1)):
                db.execute("UPDATE tasks SET status=?, deletion_pending=?", (status, deleting))
                db.commit()
                self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
            db.execute("UPDATE tasks SET deletion_pending=0")
            db.commit()
        _seed_caption_task(self.tasks, self.captions, self.folder, self.files, status="running")
        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        self.assertEqual(self.sidecar.read_bytes(), raw)

    def test_refuse_invalid_json_links_and_paths_outside_collection(self) -> None:
        raw = self.sidecar.read_bytes()
        for invalid in (b"{", b"[]", b'{"caption":42}', b"\xff"):
            self.sidecar.write_bytes(invalid)
            self.assertEqual(self.client.patch(self.url, json={**self.body, "expected_caption": None}).status_code, 409)
            self.assertEqual(self.sidecar.read_bytes(), invalid)
        external = self.folder.parent / "other.json"
        external.write_bytes(raw)
        self.sidecar.unlink()
        self.sidecar.hardlink_to(external)
        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        self.sidecar.unlink()
        self.sidecar.write_bytes(raw)
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.execute("UPDATE caption_items SET sidecar_path=? WHERE id=?", (str(external), self.item["id"]))
        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        self.assertEqual(external.read_bytes(), raw)
        self.assertEqual(self.client.get(self.url).json()["caption"], self.item["caption"])

    def test_two_editors_cannot_overwrite_one_another(self) -> None:
        def edit(text: str):
            return self.client.patch(self.url, json={**self.body, "caption": text})

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(edit, ["第一次提交的标注", "第二次提交的标注"]))
        self.assertCountEqual([result.status_code for result in responses], [200, 409])
        saved = next(result.json() for result in responses if result.status_code == 200)
        self.assertEqual(self.client.get(self.url).json(), saved)
        self.assertEqual(json.loads(self.sidecar.read_bytes())["caption"], saved["caption"])

    def test_filesystem_and_commit_failures_roll_back_both_copies(self) -> None:
        raw = self.sidecar.read_bytes()
        with patch("server.app.services.captioning.os.replace", side_effect=PermissionError):
            self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        self.assertEqual(self.sidecar.read_bytes(), raw)
        self.assertEqual(self.client.get(self.url).json()["caption"], self.item["caption"])
        # Defer failure until SQLite tries to commit, after the atomic file replacement.
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.executescript("""
                CREATE TABLE commit_failure (tid TEXT REFERENCES tasks(id) DEFERRABLE INITIALLY DEFERRED);
                CREATE TRIGGER fake_commit_error AFTER UPDATE OF caption ON caption_items BEGIN
                    INSERT INTO commit_failure VALUES ('unknown');
                END;
            """)
        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 500)
        self.assertEqual(self.sidecar.read_bytes(), raw)
        self.sidecar.unlink()
        self.assertEqual(self.client.patch(self.url, json={**self.body, "expected_caption": None}).status_code, 500)
        self.assertFalse(self.sidecar.exists())
        self.assertFalse(list(self.folder.glob(".caption-*.tmp")))
        self.assertEqual(self.client.get(self.url).json()["caption"], self.item["caption"])
