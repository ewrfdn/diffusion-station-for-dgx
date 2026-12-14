from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

from server.app.main import create_app
from server.app.models.tasks import ExtractionParams
from server.app.services.media import collect_published_images
from server.app.services.result_files import FRAME_PATTERN, GALLERY_FILENAME, SUMMARY_MARKER
from server.tests.test_caption_soft_delete import _make_settings, _seed_caption_task


class TestGalleryDelete(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        settings = _make_settings(root)
        self.enterContext(patch("server.app.main.TaskWorker", autospec=True))
        self.enterContext(patch("server.app.main.TrainAgentClient", autospec=True))
        app = create_app(settings)
        self.client = self.enterContext(TestClient(app))
        self.client.headers.update({"Authorization": f"Bearer {settings.token}"})
        self.tasks = app.state.tasks.repository
        self.captions = app.state.captions
        self.db = self.enterContext(closing(sqlite3.connect(settings.db_path)))

        source, output = root / "input", root / "output"
        source.mkdir()
        self.source = source / "a.mp4"
        self.source.write_bytes(b"video")
        self.task = self.tasks.create(source, output, ExtractionParams(frame_interval=30))
        self.tasks.claim()
        self.folder = output / self.task.id
        self.url = f"/api/tasks/{self.task.id}/images"
        self.duplicates_url = f"/api/tasks/{self.task.id}/duplicates"
        # The second video uses the old dense index and reuses the first video's filenames.
        videos = [
            {"video": "a.mp4", "directory": "0001-a", "frames": 4, "ranges": [[0, 1], [2, 5]]},
            {"video": "b.mp4", "directory": "0002-b", "frames": 3},
        ]
        # At distance 1, frames 0 and 2 each represent two duplicates across videos; 6 is unique.
        hashes = iter((0, 1, 0xff00, 0xff01, 2, 0xff02, 0xf0f0))
        self.files = []
        for video, indices in zip(videos, ((0, 2, 3, 4), (0, 1, 2))):
            directory = self.folder / video["directory"]
            directory.mkdir(parents=True)
            for index in indices:
                image = directory / (FRAME_PATTERN % index)
                Image.new("RGB", (320, 320), "blue").save(image)
                sidecar = image.with_suffix(".json")
                metadata = {"phash": f"{next(hashes):016x}", "tags": [], "caption": "cloudless blue sky"}
                sidecar.write_text(json.dumps(metadata), encoding="utf-8")
                self.files.append((image.relative_to(self.folder).as_posix(), image, sidecar, "cloudless blue sky"))
        self.index = self.folder / GALLERY_FILENAME
        self.index.write_text(json.dumps({"videos": videos}), encoding="utf-8")
        self.paths = [file[0] for file in self.files]
        summary = {"images_total": 7, "images_extracted": 8, "duplicates_removed": 1}
        self.marker = self.folder / SUMMARY_MARKER
        self.marker.write_text(json.dumps(summary), encoding="utf-8")
        self.tasks.finish(self.task.id, summary, self.folder, images=collect_published_images(self.folder))

    def preview(self, paths):
        response = self.client.post(self.url + "/delete-preview", json={"paths": paths})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def delete(self, paths, preview):
        return self.client.post(self.url + "/batch-delete", json={"paths": paths, "token": preview["token"]})

    def duplicates(self, threshold=1):
        response = self.client.post(self.duplicates_url, json={"threshold": threshold})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        return report, {"threshold": threshold, "report_token": report["report_token"]}

    def check_remaining(self, paths):
        listing = self.client.get(self.url).json()
        self.assertEqual(listing["total"], len(paths))
        self.assertEqual([item["path"] for item in listing["items"]], paths)
        self.assertEqual([i.rel_path for i in collect_published_images(self.folder)], paths)
        rows = self.db.execute("SELECT rel_path FROM extracted_images ORDER BY id")
        self.assertEqual([row[0] for row in rows], paths)
        for path, jpg, sidecar, _ in self.files:
            self.assertEqual(jpg.exists(), path in paths)
            self.assertEqual(sidecar.exists(), path in paths)
        self.assertEqual(self.source.read_bytes(), b"video")
        summary = self.tasks.get(self.task.id).summary
        self.assertEqual(json.loads(self.marker.read_bytes()), summary)
        self.assertEqual(summary["images_total"], len(paths))
        self.assertEqual(summary.get("images_deleted", 0), 7 - len(paths))
        self.assertEqual((summary["images_extracted"], summary["duplicates_removed"]), (8, 1))

    def test_batch_cascades_across_collections_and_keeps_other_video(self) -> None:
        first = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        other = _seed_caption_task(self.tasks, self.captions, self.folder, self.files[:1])
        with self.db:
            # A historical, soft-deleted caption has no image_id and a noncanonical path.
            alias = self.folder / "0002-b" / ".." / self.paths[0]
            self.db.execute("UPDATE caption_items SET image_id=NULL, path=?, deleted_at=updated_at WHERE task_id=?",
                            (str(alias), other))
            self.db.execute("""
                INSERT INTO llm_calls (task_id, item_id, model_key, attempt, status, prefix_hash,
                                       input_tokens, started_at, finished_at)
                SELECT task_id, id, 'model', 1, 'succeeded', 'abc', 10, updated_at, updated_at FROM caption_items
            """)
        for task_id in (first, other):
            self.tasks.refresh_summary(task_id, self.captions.summarize_task(task_id))

        paths = [self.paths[0], self.paths[2]]
        preview = self.preview(paths)
        expected = {"images": 2, "captions": 3, "calls": 3, "remaining": 5}
        self.assertEqual({key: preview[key] for key in expected}, expected)
        self.check_remaining(self.paths)
        result = self.delete(paths, preview)
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual({key: result.json()[key] for key in expected}, expected)
        kept = [path for path in self.paths if path not in paths]
        self.check_remaining(kept)
        self.assertEqual(self.client.get(self.url + "/" + paths[0]).status_code, 404)
        self.assertEqual(self.client.get(self.url + "/" + self.paths[4]).status_code, 200)
        for table in ("caption_items", "llm_calls"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 5)
        for task_id in (first, other):
            self.assertEqual(self.tasks.get(task_id).summary, self.captions.summarize_task(task_id))
        self.assertEqual(self.tasks.get(first).summary["input_tokens"], 50)
        self.assertEqual(self.tasks.get(other).summary["images_total"], 0)

    def test_delete_all_duplicate_groups_keeps_representatives_and_unique_frame(self) -> None:
        caption_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        report, selection = self.duplicates()
        self.assertEqual((report["duplicate_count"], len(report["groups"])), (4, 2))
        expected = {"images": 4, "captions": 4, "calls": 0, "remaining": 3}
        preview = self.client.post(self.duplicates_url + "/delete-preview", json=selection)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual({k: preview.json()[k] for k in expected}, expected)
        self.check_remaining(self.paths)
        result = self.client.post(self.duplicates_url + "/delete", json={**selection, "token": preview.json()["token"]})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual({k: result.json()[k] for k in expected}, expected)
        kept = [self.paths[i] for i in (0, 2, 6)]
        self.check_remaining(kept)
        self.assertEqual(self.tasks.get(caption_id).summary["images_total"], 3)
        self.assertEqual(self.captions.count_items(caption_id).active_total, 3)
        self.assertEqual(self.duplicates()[0]["duplicate_count"], 0)
        self.delete(kept[:1], self.preview(kept[:1])).raise_for_status()
        self.check_remaining(kept[1:])

    def test_reject_empty_report_or_changed_threshold_even_with_same_groups(self) -> None:
        empty, selection = self.duplicates(threshold=0)
        self.assertEqual(empty["duplicate_count"], 0)
        url = self.duplicates_url + "/delete-preview"
        self.assertEqual(self.client.post(url, json=selection).status_code, 409)
        report, selection = self.duplicates()
        self.assertEqual(report["groups"], self.duplicates(threshold=2)[0]["groups"])
        self.assertEqual(self.client.post(url, json={**selection, "threshold": 2}).status_code, 409)
        self.check_remaining(self.paths)

    def test_recheck_representative_file_and_hash_before_deleting_duplicates(self) -> None:
        _, selection = self.duplicates()
        plan = self.client.post(self.duplicates_url + "/delete-preview", json=selection).json()
        body = {**selection, "token": plan["token"]}
        _, representative, sidecar, _ = self.files[0]
        hidden = representative.rename(representative.with_suffix(".bak"))
        self.assertEqual(self.client.post(self.duplicates_url + "/delete", json=body).status_code, 409)
        hidden.rename(representative)
        # The selected files did not change, but the representative no longer matches.
        changed = {**json.loads(sidecar.read_bytes()), "phash": "f" * 16}
        sidecar.write_text(json.dumps(changed), encoding="utf-8")
        self.assertEqual(self.client.post(self.duplicates_url + "/delete", json=body).status_code, 409)
        self.assertEqual(self.client.post(self.duplicates_url + "/delete-preview", json=selection).status_code, 409)
        self.check_remaining(self.paths)

    def test_recheck_new_captions_before_deleting_duplicates(self) -> None:
        _, selection = self.duplicates()
        plan = self.client.post(self.duplicates_url + "/delete-preview", json=selection).json()
        caption_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        body = {**selection, "token": plan["token"]}
        self.assertEqual(self.client.post(self.duplicates_url + "/delete", json=body).status_code, 409)
        self.check_remaining(self.paths)
        self.assertEqual(self.captions.count_items(caption_id).active_total, 7)

    def test_single_dense_frame_then_empty_gallery(self) -> None:
        stale = collect_published_images(self.folder)
        paths = self.paths[5:6]
        preview = self.preview(paths)
        self.assertEqual((preview["captions"], preview["calls"]), (0, 0))
        self.delete(paths, preview).raise_for_status()
        kept = self.paths[:5] + self.paths[6:]
        self.check_remaining(kept)
        self.delete(kept, self.preview(kept)).raise_for_status()
        self.assertEqual(self.tasks.save_extracted_images(self.task.id, stale), 0)
        self.check_remaining([])

    def test_legacy_gallery_before_image_backfill(self) -> None:
        stale = collect_published_images(self.folder)
        with self.db:
            self.db.execute("DELETE FROM extracted_images")
        caption = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        paths = self.paths[:3]
        plan = self.preview(paths)
        self.assertEqual(plan["captions"], 3)
        self.delete(paths, plan).raise_for_status()
        self.assertEqual(self.tasks.save_extracted_images(self.task.id, stale), 0)
        self.assertEqual(self.captions.count_items(caption).active_total, 4)
        self.tasks.save_extracted_images(self.task.id, collect_published_images(self.folder))
        self.check_remaining(self.paths[3:])

    def test_active_caption_scan_before_any_items_exist(self) -> None:
        paths = self.paths[:1]
        plan = self.preview(paths)
        caption = _seed_caption_task(self.tasks, self.captions, self.folder.parent, [])
        with self.db:
            self.db.execute("UPDATE tasks SET status='pending' WHERE id=?", (caption,))
        self.assertEqual(self.delete(paths, plan).status_code, 409)
        self.check_remaining(self.paths)

    def test_export_requires_new_preview_after_deletion(self) -> None:
        caption_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        params = {"source_task_ids": [caption_id], "source_dirs": []}
        preview = self.client.post("/api/training/datasets/preview", json=params).json()
        self.assertEqual(preview["valid_count"], 7)
        paths = self.paths[2:4]
        self.delete(paths, self.preview(paths)).raise_for_status()
        export = self.client.post("/api/training/datasets/export", json={
            **params, "display_name": "before_delete", "preview_snapshot_id": preview["preview_snapshot_id"],
        })
        self.assertEqual(export.status_code, 409)
        updated = self.client.post("/api/training/datasets/preview", json=params).json()
        self.assertEqual(updated["valid_count"], 5)

    def test_file_error_restores_earlier_moves(self) -> None:
        replace = os.replace
        paths = self.paths[:2]
        preview = self.preview(paths)
        before = self.index.read_bytes()

        def fail_second_move(source, target):
            if source == self.files[1][1]:
                raise PermissionError("busy")
            replace(source, target)

        with self.assertLogs("uvicorn.error"), patch("server.app.services.image_deletion.os.replace", side_effect=fail_second_move):
            self.assertIn(self.delete(paths, preview).status_code, (409, 500))
        self.assertEqual(self.index.read_bytes(), before)
        self.check_remaining(self.paths)

    def test_reject_unindexed_paths_and_changed_selection(self) -> None:
        paths = self.paths[:1]
        preview = self.preview(paths)
        for bad in ("../a.mp4", "0001-a/../" + paths[0], "0001-a/frame_000000001.jpg", str(self.source)):
            response = self.client.post(self.url + "/delete-preview", json={"paths": [*paths, bad]})
            self.assertIn(response.status_code, (400, 404, 409, 422))
        self.assertEqual(self.delete(self.paths[1:2], preview).status_code, 409)
        self.check_remaining(self.paths)

    def test_recheck_edited_or_shared_sidecar(self) -> None:
        paths = self.paths[:2]
        preview = self.preview(paths)
        _, image, sidecar, _ = self.files[1]
        edited = {**json.loads(sidecar.read_bytes()), "caption": "new caption"}
        sidecar.write_text(json.dumps(edited), encoding="utf-8")
        self.assertEqual(self.delete(paths, preview).status_code, 409)
        fresh = self.preview(paths)
        image.with_suffix(".png").touch()
        self.assertEqual(self.delete(paths, fresh).status_code, 409)
        self.assertEqual(json.loads(sidecar.read_bytes()), edited)
        self.check_remaining(self.paths)

    def test_recheck_new_captions_and_active_task_before_commit(self) -> None:
        paths = self.paths[:1]
        preview = self.preview(paths)
        caption_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        self.assertEqual(self.delete(paths, preview).status_code, 409)
        updated = self.preview(paths)
        with self.db:
            self.db.execute("UPDATE tasks SET status='running' WHERE id=?", (caption_id,))
        self.assertEqual(self.delete(paths, updated).status_code, 409)
        self.check_remaining(self.paths)
        self.assertEqual(self.captions.count_items(caption_id).active_total, 7)

    def test_deferred_database_failure_restores_files_index_and_captions(self) -> None:
        caption_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        paths = self.paths[:2]
        preview = self.preview(paths)
        self.db.executescript("""
            CREATE TABLE commit_failure (tid TEXT REFERENCES tasks(id) DEFERRABLE INITIALLY DEFERRED);
            CREATE TRIGGER fake_commit_error AFTER DELETE ON extracted_images BEGIN
                INSERT INTO commit_failure VALUES ('unknown');
            END;
        """)
        before = self.index.read_bytes()
        with self.assertLogs("uvicorn.error", level="ERROR"):
            self.assertIn(self.delete(paths, preview).status_code, (409, 500))
        self.assertEqual(self.index.read_bytes(), before)
        self.check_remaining(self.paths)
        self.assertEqual(self.captions.count_items(caption_id).active_total, 7)
