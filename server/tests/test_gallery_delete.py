from __future__ import annotations

import hashlib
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

from server.app.llm.scanning import scan_caption_images
from server.app.main import create_app
from server.app.migrations.extraction_migration import backfill_extracted_images
from server.app.schemas.tasks import ExtractionParams
from server.app.services.media import collect_published_images
from server.app.services.result_files import (
    FRAME_PATTERN,
    GALLERY_FILENAME,
    SUMMARY_MARKER,
)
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
        self.tasks = app.state.tasks.data
        self.captions = app.state.captions
        self.db = self.enterContext(closing(sqlite3.connect(settings.db_path)))

        source, output = root / "input", root / "output"
        source.mkdir()
        self.source = source / "a.mp4"
        self.source.write_bytes(b"video")
        self.task = self.tasks.create(source, output, ExtractionParams(frame_interval=30, tags=["蓝天"]))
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
        hashes = (0, 1, 0xff00, 0xff01, 2, 0xff02, 0xf0f0)
        self.files = []
        for video, indices in zip(videos, ((0, 2, 3, 4), (0, 1, 2))):
            directory = self.folder / video["directory"]
            directory.mkdir(parents=True)
            for index in indices:
                image = directory / (FRAME_PATTERN % index)
                Image.new("RGB", (320, 320), "blue").save(image)
                sidecar = image.with_suffix(".json")
                self.files.append((image.relative_to(self.folder).as_posix(), image, sidecar, "cloudless blue sky"))
        self.index = self.folder / GALLERY_FILENAME
        self.index.write_text(json.dumps({"videos": videos}), encoding="utf-8")
        self.paths = [file[0] for file in self.files]
        summary = {"images_total": 7, "images_extracted": 8, "duplicates_removed": 1}
        self.marker = self.folder / SUMMARY_MARKER
        self.marker.write_text(json.dumps(summary), encoding="utf-8")
        records = collect_published_images(self.folder, self.task.params.tags)
        self.tasks.finish(self.task.id, summary, self.folder, images=records)
        with self.db:
            self.db.executemany(
                "UPDATE extracted_images SET phash=? WHERE rel_path=?",
                [(f"{value:016x}", path) for value, path in zip(hashes, self.paths)],
            )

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
        for path, jpg, _, _ in self.files:
            self.assertEqual(jpg.exists(), path in paths)
        self.assertEqual(self.source.read_bytes(), b"video")
        summary = self.tasks.get(self.task.id).summary
        self.assertEqual(json.loads(self.marker.read_bytes()), summary)
        self.assertEqual(summary["images_total"], len(paths))
        self.assertEqual(summary.get("images_deleted", 0), 7 - len(paths))
        self.assertEqual((summary["images_extracted"], summary["duplicates_removed"]), (8, 1))

    def test_invalid_gallery_index_returns_the_same_public_error_on_all_read_routes(self) -> None:
        self.index.write_text("{", encoding="utf-8")
        responses = (
            self.client.get(self.url),
            self.client.get(f"{self.url}/{self.paths[0]}"),
            self.client.post(self.duplicates_url, json={"threshold": 1}),
        )
        for response in responses:
            with self.subTest(route=response.request.url.path):
                self.assertEqual(response.status_code, 409)
                self.assertEqual(response.json(), {"detail": "任务图片索引不完整或无法读取"})

    def test_gallery_reads_db_tags_sha_and_phash_in_sparse_index_order(self) -> None:
        _, image, legacy, _ = self.files[1]
        self.assertFalse(legacy.exists())
        legacy.write_text("not json", encoding="utf-8")
        response = self.client.get(self.url, params={"offset": 1, "limit": 1})
        response.raise_for_status()
        record = response.json()["items"][0]
        self.assertEqual(record["path"], self.paths[1])
        self.assertEqual(record["phash"], "0000000000000001")
        self.assertEqual(record["tags"], ["蓝天"])
        self.assertEqual(record["file_sha256"], hashlib.sha256(image.read_bytes()).hexdigest())
        self.assertEqual(self.duplicates()[0]["duplicate_count"], 4)
        self.assertEqual(legacy.read_text(encoding="utf-8"), "not json")

    def test_caption_scan_matches_identical_bytes_by_actual_frame_and_inherits_tags(self) -> None:
        self.files[0][2].write_text('{"tags":["ignored"]}', encoding="utf-8")
        images, errors = scan_caption_images(self.folder, caption_items=self.captions, source_task_id=self.task.id)
        self.assertEqual(errors, [])
        self.assertEqual([image.rel_path for image in images], self.paths)
        self.assertEqual(
            [(image.image_id, image.file_sha256, image.phash) for image in images],
            self.db.execute("SELECT id, file_sha256, phash FROM extracted_images ORDER BY id").fetchall(),
        )
        self.assertTrue(all(image.tags == ("蓝天",) for image in images))
        _, original, _, _ = self.files[0]
        original.write_bytes(original.read_bytes() + b"changed")
        matches, errors = scan_caption_images(self.folder, caption_items=self.captions, source_task_id=self.task.id)
        self.assertEqual([image.rel_path for image in matches], self.paths[1:])
        self.assertEqual([error["image"] for error in errors], self.paths[:1])

    def test_recycled_caption_blocks_selected_images_and_whole_task_and_preserves_calls(self) -> None:
        _seed_caption_task(self.tasks, self.captions, self.folder, self.files[:1])
        with self.db:
            alias = self.folder / "0002-b" / ".." / self.paths[0]
            self.db.execute("UPDATE caption_items SET image_id=NULL, path=?, status='deleted'", (str(alias),))
            self.db.execute("UPDATE caption_collections SET status='deleted'")
            self.db.execute("""
                INSERT INTO llm_calls (task_id, item_id, model_key, attempt, status, prefix_hash,
                                       input_tokens, started_at, finished_at)
                SELECT last_task_id, id, 'model', 1, 'succeeded', 'abc', 10, updated_at, updated_at FROM caption_items
            """)
        result = self.client.post(self.url + "/delete-preview", json={"paths": self.paths[:2]})
        self.assertEqual(result.status_code, 409)
        self.assertIn("回收站", result.json()["detail"])
        self.assertEqual(self.client.delete(f"/api/tasks/{self.task.id}").status_code, 409)
        self.assertFalse(self.tasks.get(self.task.id).deletion_pending)
        self.check_remaining(self.paths)
        for table in ("caption_items", "llm_calls"):
            self.assertEqual(self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 1)
        free = self.paths[1:2]
        self.delete(free, self.preview(free)).raise_for_status()
        self.check_remaining(self.paths[:1] + self.paths[2:])

    def test_matching_hash_at_another_path_survives_source_deletion(self) -> None:
        copy = self.source.parent / "manual.jpg"
        copy.write_bytes(self.files[0][1].read_bytes())
        manual = [(copy.name, copy, copy.with_suffix(".json"), "manual caption")]
        _seed_caption_task(self.tasks, self.captions, copy.parent, manual)
        with self.db:
            self.db.execute("UPDATE caption_items SET image_id=(SELECT min(id) FROM extracted_images)")
        paths = self.paths[:1]
        self.delete(paths, self.preview(paths)).raise_for_status()
        self.assertEqual(
            self.db.execute("SELECT image_id, caption FROM caption_items").fetchone(),
            (None, "manual caption"),
        )
        self.client.delete(f"/api/tasks/{self.task.id}").raise_for_status()
        self.assertTrue(copy.is_file())
        self.assertFalse(self.folder.exists())

    def test_delete_all_duplicate_groups_keeps_representatives_and_unique_frame(self) -> None:
        report, selection = self.duplicates()
        self.assertEqual((report["duplicate_count"], len(report["groups"])), (4, 2))
        expected = {"images": 4, "captions": 0, "calls": 0, "remaining": 3}
        preview = self.client.post(self.duplicates_url + "/delete-preview", json=selection)
        self.assertEqual(preview.status_code, 200, preview.text)
        self.assertEqual({k: preview.json()[k] for k in expected}, expected)
        self.check_remaining(self.paths)
        result = self.client.post(self.duplicates_url + "/delete", json={**selection, "token": preview.json()["token"]})
        self.assertEqual(result.status_code, 200, result.text)
        self.assertEqual({k: result.json()[k] for k in expected}, expected)
        kept = [self.paths[i] for i in (0, 2, 6)]
        self.check_remaining(kept)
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
        _, representative, _, _ = self.files[0]
        hidden = representative.rename(representative.with_suffix(".bak"))
        self.assertEqual(self.client.post(self.duplicates_url + "/delete", json=body).status_code, 409)
        hidden.rename(representative)
        # The selected files did not change, but the representative no longer matches.
        with self.db:
            self.db.execute("UPDATE extracted_images SET phash=? WHERE rel_path=?", ("f" * 16, self.paths[0]))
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
        _seed_caption_task(self.tasks, self.captions, self.folder, self.files[:1])
        paths = self.paths[:3]
        self.assertEqual(self.client.post(self.url + "/delete-preview", json={"paths": paths}).status_code, 409)
        paths = paths[1:]
        plan = self.preview(paths)
        self.delete(paths, plan).raise_for_status()
        self.assertEqual(self.tasks.save_extracted_images(self.task.id, stale), 0)
        self.assertEqual(backfill_extracted_images(self.tasks.db_path, [self.folder.parent])["updated"], 5)
        self.check_remaining([self.paths[0], *self.paths[3:]])

    def test_active_caption_scan_before_any_items_exist(self) -> None:
        paths = self.paths[:1]
        plan = self.preview(paths)
        caption = _seed_caption_task(self.tasks, self.captions, self.folder.parent, [])
        with self.db:
            self.db.execute("UPDATE tasks SET status='pending' WHERE id=?", (caption,))
        self.assertEqual(self.delete(paths, plan).status_code, 409)
        self.check_remaining(self.paths)

    def test_legacy_hash_and_tags_migrate_in_place_and_retry_missing_file(self) -> None:
        _, image, legacy, _ = self.files[0]
        legacy.write_text(json.dumps({"tags": ["历史"], "phash": "f" * 16}), encoding="utf-8")
        hidden = self.files[1][1].rename(self.files[1][1].with_suffix(".bak"))
        previous = self.db.execute("SELECT id, rel_path FROM extracted_images ORDER BY id").fetchall()
        self.db.executescript("""
            UPDATE tasks SET params_json=json_remove(params_json, '$.tags');
            DROP INDEX extracted_images_sha256_idx;
            ALTER TABLE extracted_images DROP COLUMN file_sha256;
            ALTER TABLE extracted_images DROP COLUMN tags_json;
        """)
        self.tasks.initialize()
        with self.assertLogs("uvicorn.error", level="WARNING") as log:
            result = backfill_extracted_images(self.tasks.db_path, [self.folder.parent])
        self.assertEqual((result["updated"], result["missing"]), (6, 1))
        self.assertIn(self.files[1][1].name, str(log.output))
        legacy.write_text("not json", encoding="utf-8")
        hidden.rename(self.files[1][1])
        self.tasks.initialize()
        self.assertEqual(backfill_extracted_images(self.tasks.db_path, [self.folder.parent])["updated"], 1)
        self.assertEqual(backfill_extracted_images(self.tasks.db_path, [self.folder.parent])["updated"], 0)
        self.assertEqual(self.db.execute("SELECT id, rel_path FROM extracted_images ORDER BY id").fetchall(), previous)
        record = self.client.get(self.url).json()["items"][0]
        self.assertEqual(record["tags"], ["历史"])
        self.assertEqual(record["phash"], "0" * 16)
        self.assertEqual(record["file_sha256"], hashlib.sha256(image.read_bytes()).hexdigest())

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

    def test_legacy_json_and_other_formats_are_untouched(self) -> None:
        paths = self.paths[:2]
        preview = self.preview(paths)
        _, image, sidecar, _ = self.files[1]
        edited = {"caption": "new caption"}
        sidecar.write_text(json.dumps(edited), encoding="utf-8")
        image.with_suffix(".png").touch()
        self.delete(paths, preview).raise_for_status()
        self.assertTrue(image.with_suffix(".png").exists())
        self.assertEqual(json.loads(sidecar.read_bytes()), edited)
        self.check_remaining(self.paths[2:])

    def test_recheck_new_captions_and_active_task_before_commit(self) -> None:
        paths = self.paths[:1]
        preview = self.preview(paths)
        caption_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files)
        self.assertEqual(self.delete(paths, preview).status_code, 409)
        self.assertEqual(self.client.post(self.url + "/delete-preview", json={"paths": paths}).status_code, 409)
        self.assertEqual(self.client.delete(f"/api/tasks/{self.task.id}").status_code, 409)
        self.check_remaining(self.paths)
        self.assertEqual(self.captions.count_items(caption_id).active_total, 7)

    def test_deferred_database_failure_restores_files_index_and_captions(self) -> None:
        caption_id = _seed_caption_task(self.tasks, self.captions, self.folder, self.files[2:])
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
        self.assertEqual(self.captions.count_items(caption_id).active_total, 5)
