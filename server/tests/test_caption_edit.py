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
from server.tests.test_caption_soft_delete import (
    _create_sample_caption_dir,
    _make_settings,
    _seed_caption_task,
)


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
        self.tasks = app.state.tasks.data
        self.captions = app.state.captions
        self.task_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        self.item = self.client.get(f"/api/tasks/{self.task_id}/caption-items").json()["items"][0]
        self.url = f"/api/tasks/{self.task_id}/caption-items/{self.item['id']}"
        self.sidecar = self.files[0][2]
        self.assertNotIn("sidecar_path", self.item)
        self.body = {"expected_caption": self.item["caption"], "caption": "新版标注：远山、湖泊与清晨的薄雾"}

    def test_length_filter_counts_full_text_before_pagination_and_tracks_edits(self) -> None:
        url = f"/api/tasks/{self.task_id}/caption-items"
        rows = self.client.get(url).json()["items"]
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.executemany(
                "UPDATE caption_items SET caption=? WHERE id=?",
                [(text, row["id"]) for text, row in zip([None, "　海🌊\n", "海 风", "海" * 300], rows)],
            )
        filters = {"min_caption_chars": 2, "max_caption_chars": 3, "q": "海", "status": "succeeded"}
        result = self.client.get(url, params={**filters, "limit": 1, "offset": 1}).json()
        self.assertEqual(result["total"], 2)
        self.assertEqual(result["counts"]["active_total"], 4)
        self.assertEqual([item["id"] for item in result["items"]], [rows[2]["id"]])
        self.assertEqual(self.client.get(url, params={"max_caption_chars": 0}).json()["total"], 1)
        self.assertEqual(self.client.get(url, params={"min_caption_chars": 300}).json()["total"], 1)
        self.client.patch(self.url, json={"expected_caption": None, "caption": "海边"}).raise_for_status()
        self.assertEqual(self.client.get(url, params=filters).json()["total"], 3)
        self.client.delete(self.url).raise_for_status()
        self.assertEqual(self.client.get(url, params=filters).json()["total"], 2)
        deleted = self.client.get(url, params={**filters, "deleted": "deleted"}).json()
        self.assertEqual([item["id"] for item in deleted["items"]], [self.item["id"]])
        for invalid in ({"min_caption_chars": -1}, {"max_caption_chars": 1.5},
                        {"min_caption_chars": 3, "max_caption_chars": 2}):
            self.assertEqual(self.client.get(url, params=invalid).status_code, 422)

    def test_score_filter_applies_before_pagination_in_tasks_and_collections(self) -> None:
        task_url = f"/api/tasks/{self.task_id}/caption-items"
        collection_url = f"/api/caption-collections/{self.item['collection_id']}/caption-items"
        rows = self.client.get(task_url).json()["items"]
        score = {"total_score": 100, "grade": "S", "reason": "画面清晰"}
        for row, attribute in zip(rows[1:], [{"total_score": 0}, {"total_score": 80}, score], strict=True):
            self.client.patch(f"{task_url}/{row['id']}", json={
                "caption": row["caption"], "expected_caption": row["caption"], "attribute": attribute,
            }).raise_for_status()
        for url in (task_url, collection_url):
            with self.subTest(url=url):
                page = self.client.get(url, params={
                    "min_total_score": 80, "max_total_score": 100, "limit": 1, "offset": 1,
                }).json()
                self.assertEqual(page["total"], 2)
                self.assertEqual(page["counts"]["active_total"], 4)
                self.assertEqual([item["attribute"] for item in page["items"]], [score])
                zero = self.client.get(url, params={"max_total_score": 0}).json()
                self.assertEqual([item["id"] for item in zero["items"]], [rows[1]["id"]])
                filters = {
                    "q": "温暖", "min_total_score": 80, "min_caption_chars": 1, "processing_status": "succeeded",
                }
                combined = self.client.get(url, params=filters).json()
                self.assertEqual([item["id"] for item in combined["items"]], [rows[2]["id"]])
                self.assertEqual(self.client.get(url).json()["total"], 4)
        self.client.delete(f"{task_url}/{rows[2]['id']}").raise_for_status()
        exact = {"min_total_score": 80, "max_total_score": 80}
        self.assertEqual(self.client.get(collection_url, params=exact).json()["total"], 0)
        deleted = self.client.get(collection_url, params={**exact, "deleted": "deleted"}).json()
        self.assertEqual([item["id"] for item in deleted["items"]], [rows[2]["id"]])

    def test_score_filter_rejects_invalid_bounds_and_skips_invalid_attributes(self) -> None:
        url = f"/api/tasks/{self.task_id}/caption-items"
        for invalid in ({"min_total_score": -1}, {"max_total_score": 101}, {"min_total_score": 1.5},
                        {"min_total_score": 80, "max_total_score": 79}):
            self.assertEqual(self.client.get(url, params=invalid).status_code, 422)
        # Other clients may serialize an integer-valued JSON number with a decimal point.
        unchanged = {"caption": self.item["caption"], "expected_caption": self.item["caption"]}
        self.client.patch(self.url, json={**unchanged, "attribute": {"total_score": 80.0}}).raise_for_status()
        exact = self.client.get(url, params={"min_total_score": 80, "max_total_score": 80}).json()
        self.assertEqual([item["id"] for item in exact["items"]], [self.item["id"]])
        for value in (None, False, True, "80", 80.5, -1, 101):
            with self.subTest(score=value):
                self.client.patch(self.url, json={**unchanged, "attribute": {"total_score": value}}).raise_for_status()
                self.assertEqual(self.client.get(url, params={"min_total_score": 0}).json()["total"], 0)
                self.assertEqual(self.client.get(url, params={"max_total_score": 100}).json()["total"], 0)

    def test_collection_edit_updates_search_and_export_but_preserves_history(self) -> None:
        cid = self.item["collection_id"]
        shared = _seed_caption_task(self.tasks, self.captions, self.folder, self.files, collection_id=cid)
        other = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        before = self.tasks.get(self.task_id).summary
        # Old image files can still have unrelated annotations on disk.
        old = {"caption": "  旧文件标注\n", "tags": ["legacy"], "quality": {"rank": 2}}
        self.sidecar.write_text(json.dumps(old), encoding="utf-8")
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.execute(
                """INSERT INTO llm_calls
                   (task_id, item_id, model_key, attempt, status, prefix_hash, caption, started_at, finished_at)
                   VALUES (?, ?, 'model', 1, 'succeeded', 'abc', ?, ?, ?)""",
                (self.task_id, self.item["id"], self.item["caption"], self.item["updated_at"], self.item["updated_at"]),
            )

        refreshed = self.client.get(self.url).json()
        self.assertEqual(refreshed["caption"], self.item["caption"])
        self.assertNotIn("sidecar_json", refreshed)
        stale = {**self.body, "expected_revision": self.item["revision"]}
        self.assertEqual(self.client.patch(self.url, json=stale).status_code, 409)
        text = self.body["caption"]
        collection_url = f"/api/caption-collections/{cid}/caption-items/{self.item['id']}"
        saved = self.client.patch(collection_url, json={
            **self.body, "expected_revision": refreshed["revision"], "tags": [" scene ", "scene"],
            "attribute": {"quality": {"rank": 5}},
        })
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(saved.json(), self.client.get(collection_url).json())
        self.assertEqual(saved.json()["tags"], ["scene"])
        self.assertEqual(saved.json()["attribute"], {"quality": {"rank": 5}})
        self.assertEqual(saved.json()["revision"], refreshed["revision"] + 1)
        self.assertEqual(json.loads(self.sidecar.read_bytes()), old)
        for task_id in (self.task_id, shared):
            path = f"/api/tasks/{task_id}/caption-items"
            items = self.client.get(path, params={"q": "新版标注"}).json()["items"]
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]["caption"], text)
            self.assertEqual(self.client.get(path, params={"q": self.item["caption"]}).json()["total"], 0)
        independent = self.client.get(f"/api/tasks/{other}/caption-items").json()["items"][0]
        self.assertEqual(independent["caption"], self.item["caption"])
        self.assertEqual(independent["tags"], ["anime"])
        self.assertEqual(self.tasks.get(self.task_id).summary, before)
        calls = self.client.get(f"/api/tasks/{self.task_id}/llm-calls").json()["items"]
        self.assertEqual(calls[0]["caption"], self.item["caption"])

        source = {"collection_ids": [cid]}
        preview = self.client.post("/api/training/datasets/preview", json=source).json()
        self.assertEqual(preview["valid_count"], len(self.files))
        self.assertEqual(preview["sample_preview"][0]["caption"], text)
        result = self.client.post("/api/training/datasets/export", json={
            **source, "display_name": "edited", "preview_snapshot_id": preview["preview_snapshot_id"],
        })
        self.assertEqual(result.status_code, 201, result.text)
        with tarfile.open(Path(result.json()["mount_dir"]) / "shards" / "shard_000.tar") as archive:
            self.assertEqual(archive.extractfile("000001.txt").read().decode(), text)
            metadata = json.load(archive.extractfile("000001.json"))
            self.assertEqual(metadata["caption"], text)
            self.assertEqual(metadata["tags"], ["scene"])
            self.assertEqual(metadata["collection_id"], cid)

    def test_relabel_call_lists_match_each_request_to_its_template(self) -> None:
        prompts = "/api/prompt-templates"
        old, current = [
            self.client.post(prompts, json={"name": name, "content": name}).json()["id"]
            for name in ("原模板", "新模板")
        ]
        task = f"/api/tasks/{self.task_id}"
        self.client.post(f"{task}/relabel", json={"template_id": current}).raise_for_status()
        self.client.put(f"{prompts}/{current}", json={"name": "之后改名", "content": "改版"}).raise_for_status()
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.executemany(
                """INSERT INTO llm_calls
                   (task_id, item_id, template_id, model_key, attempt, status, prefix_hash, started_at, finished_at)
                   VALUES (?, ?, ?, 'model', 1, 'succeeded', 'abc', ?, ?)""",
                [(self.task_id, self.item["id"], tid, self.item["updated_at"], self.item["updated_at"])
                 for tid in (None, old, current)],
            )
        for path in (f"{task}/llm-calls", "/api/llm-calls"):
            calls = self.client.get(path).json()["items"]
            self.assertEqual(
                [(call["template_id"], call["template_name"]) for call in calls],
                [(current, "新模板"), (old, "原模板"), (None, None)],
            )
        self.assertEqual(self.client.delete(f"{prompts}/{old}").status_code, 409)

    def test_fill_missing_caption_on_failed_task_without_changing_statistics(self) -> None:
        self.sidecar.unlink(missing_ok=True)
        failed = _seed_caption_task(self.tasks, self.captions, self.folder, [(*self.files[0][:3], None)], status="failed")
        item = self.client.get(f"/api/tasks/{failed}/caption-items").json()["items"][0]
        self.captions.finish_item(item["id"], "failed", task_id=failed)
        before = self.captions.summarize_task(failed)
        self.tasks.refresh_summary(failed, before)
        url = f"/api/tasks/{failed}/caption-items/{item['id']}"
        self.assertEqual(self.client.patch(url, json=self.body).status_code, 409)
        response = self.client.patch(url, json={**self.body, "expected_caption": None})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["status"], "active")
        self.assertEqual(response.json()["processing_status"], "failed")
        self.assertEqual(response.json()["caption"], self.body["caption"])
        self.assertFalse(self.sidecar.exists())
        self.assertEqual(self.tasks.get(failed).summary, {**before, "has_manual_caption": True})
        self.client.delete(url).raise_for_status()
        self.assertNotIn("has_manual_caption", self.tasks.get(failed).summary)
        self.client.post(url + "/restore").raise_for_status()
        self.assertTrue(self.tasks.get(failed).summary["has_manual_caption"])

    def test_reject_invalid_requests_and_unavailable_tasks(self) -> None:
        raw = self.sidecar.read_bytes()
        for invalid in ({"caption": "x"}, {**self.body, "tags": [" "]}, {**self.body, "caption": " \t\n "},
                        {**self.body, "status": "failed"}, {**self.body, "attribute": []}):
            self.assertEqual(self.client.patch(self.url, json=invalid).status_code, 422)
        self.assertEqual(self.client.patch(self.url + "000", json=self.body).status_code, 404)
        self.client.delete(self.url).raise_for_status()
        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        self.client.post(self.url + "/restore").raise_for_status()
        with closing(sqlite3.connect(self.settings.db_path)) as db:
            for status, deleting in (("pending", 0), ("running", 0), ("succeeded", 1)):
                db.execute("UPDATE tasks SET status=?, deletion_pending=?", (status, deleting))
                db.commit()
                self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 404 if deleting else 409)
            db.execute("UPDATE tasks SET deletion_pending=0")
            db.commit()
        _seed_caption_task(self.tasks, self.captions, self.folder, self.files, status="running",
                           collection_id=self.item["collection_id"])
        self.assertEqual(self.client.patch(self.url, json=self.body).status_code, 409)
        self.assertEqual(self.sidecar.read_bytes(), raw)

    def test_invalid_json_and_hardlinks_are_ignored_and_another_collection_cannot_interfere(self) -> None:
        self.sidecar.write_bytes(b"{")
        _seed_caption_task(self.tasks, self.captions, self.folder, self.files, status="running")
        saved = self.client.patch(self.url, json=self.body)
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertEqual(self.sidecar.read_bytes(), b"{")
        external = self.folder.parent / "other.json"
        external.write_bytes(b"private")
        self.sidecar.unlink()
        self.sidecar.hardlink_to(external)
        cleared = self.client.patch(self.url, json={"caption": "", "expected_caption": saved.json()["caption"]})
        self.assertEqual(cleared.status_code, 200, cleared.text)
        self.assertEqual(self.client.get(self.url).json()["caption"], "")
        self.assertEqual(external.read_bytes(), b"private")

    def test_replaced_image_cannot_be_served_as_the_original(self) -> None:
        self.client.get(self.item["image_url"]).raise_for_status()
        self.files[0][1].write_bytes(self.files[1][1].read_bytes())
        self.assertEqual(self.client.get(self.item["image_url"]).status_code, 404)
        self.assertEqual(self.client.get(self.url).json()["caption"], self.item["caption"])

    def test_two_editors_cannot_overwrite_one_another(self) -> None:
        def edit(text: str):
            return self.client.patch(self.url, json={**self.body, "caption": text})

        with ThreadPoolExecutor(max_workers=2) as pool:
            responses = list(pool.map(edit, ["第一次提交的标注", "第二次提交的标注"]))
        self.assertCountEqual([result.status_code for result in responses], [200, 409])
        saved = next(result.json() for result in responses if result.status_code == 200)
        self.assertEqual(self.client.get(self.url).json(), saved)
        self.assertEqual(saved["revision"], self.item["revision"] + 1)

    def test_commit_failure_rolls_back_text_tags_attributes_and_revision(self) -> None:
        raw = self.sidecar.read_bytes()
        before = self.client.get(self.url).json()
        with closing(sqlite3.connect(self.settings.db_path)) as db, db:
            db.executescript("""
                CREATE TABLE commit_failure (tid TEXT REFERENCES tasks(id) DEFERRABLE INITIALLY DEFERRED);
                CREATE TRIGGER fake_commit_error AFTER UPDATE OF caption ON caption_items BEGIN
                    INSERT INTO commit_failure VALUES ('unknown');
                END;
            """)
        body = {**self.body, "tags": ["新标签"], "attribute": {"quality": 5}}
        self.assertEqual(self.client.patch(self.url, json=body).status_code, 500)
        self.assertEqual(self.sidecar.read_bytes(), raw)
        self.assertEqual(self.client.get(self.url).json(), before)
