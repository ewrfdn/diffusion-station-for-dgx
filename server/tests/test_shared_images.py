"""Use real SQLite transactions and private media directories. No remote service or GPU."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from PIL import Image

from server.app.llm.references import snapshot_references
from server.app.migrations import run_migrations
from server.app.migrations.image_backfill import backfill_images
from server.app.schemas.tasks import (
    CaptionParams,
    CaptionReferenceInput,
    CaptionSnapshot,
    ExtractionParams,
)
from server.app.services.caption_items import CaptionItemService
from server.app.services.generation import protect_caption_sources
from server.app.services.image_gc_queue import collect_images, release_candidates
from server.app.services.images import ImageConflict, managed_path, managed_root
from server.app.services.media import collect_published_images
from server.app.services.prompt_templates import PromptTemplateService
from server.app.services.result_files import FRAME_PATTERN, GALLERY_FILENAME
from server.app.services.tasks import TaskDataService
from server.app.services.training import TrainingService
from server.app.services.val_prompt_cache_images import snapshot_inputs as freeze_cache
from server.app.services.val_prompt_sets import val_prompt_revision
from server.app.utils.errors import ServiceError, ValPromptSetConflict
from server.tests.test_caption_soft_delete import _make_settings, _seed_caption_task
from server.tests.test_evaluations import EvaluationFixture, item
from server.tests.test_preferences import PreferenceFixture


def png(color):
    output = BytesIO()
    Image.new("RGB", (64, 32), color).save(output, "PNG")
    return output.getvalue()


class CatalogTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.settings = _make_settings(self.root)
        self.path = self.settings.db_path
        run_migrations(self.path)
        self.tasks = TaskDataService(self.path)
        self.captions = CaptionItemService(self.path)
        self.training = TrainingService(self.path)
        self.sets = self.training.val_prompt_sets
        for service in self.tasks, PromptTemplateService(self.path), self.captions, self.training:
            service.initialize()
        self.db = self.enterContext(closing(sqlite3.connect(self.path)))
        self.db.execute("PRAGMA foreign_keys=ON")
        self.input = self.settings.input_roots[0]
        self.input.mkdir()

    def frame(self):
        destination = self.settings.output_roots[0]
        task = self.tasks.create(self.input, destination, ExtractionParams(frame_interval=1))
        self.tasks.claim()
        folder = destination / task.id
        image = folder / "0001-blue" / (FRAME_PATTERN % 0)
        image.parent.mkdir(parents=True)
        Image.new("RGB", (128, 128), "blue").save(image)
        index = {"videos": [{"directory": image.parent.name, "video": "blue.mp4", "frames": 1}]}
        (folder / GALLERY_FILENAME).write_text(json.dumps(index))
        self.tasks.finish(task.id, {"images_total": 1}, folder, images=collect_published_images(folder))
        return task.id, image

    def scalar(self, sql):
        return self.db.execute(sql).fetchone()[0]

    def attach(self, group, files, pos=0):
        return self.sets.set_item_images(
            group["id"], group["items"][pos]["id"], files, revision=val_prompt_revision(group)
        )

    def test_eight_indexed_restrict_references_and_legacy_id(self):
        refs = self.db.execute("""
            SELECT s.name,f."from",f.on_delete FROM sqlite_schema s
            JOIN pragma_foreign_key_list(s.name) f WHERE s.type='table' AND f."table"='images'
        """).fetchall()
        self.assertEqual(len(refs), 8)
        for table, column, action in refs:
            self.assertEqual(action, "RESTRICT")
            query = f"EXPLAIN QUERY PLAN SELECT 1 FROM {table} WHERE {column}=?"
            self.assertIn("INDEX", self.db.execute(query, (1,)).fetchone()[3])
        self.assertIn(("image_id", "extracted_images", "SET NULL"), [
            (fk[3], fk[2], fk[6]) for fk in self.db.execute("PRAGMA foreign_key_list(caption_items)")
        ])
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())

    def test_identical_frame_caption_and_validation_keep_distinct_owners(self):
        task_id, frame = self.frame()
        copy = self.input / "other.jpg"
        copy.write_bytes(frame.read_bytes())
        _seed_caption_task(self.tasks, self.captions, self.input, [
            (copy.name, copy, copy.with_suffix(".json"), "blue")
        ])
        group = self.attach(self.sets.create("test", "", [item()]), [(copy.name, copy.read_bytes())])
        key = group["items"][0]["images"][0]["image_id"]
        self.assertEqual(self.scalar("SELECT content_image_id FROM extracted_images"), key)
        self.assertEqual(self.db.execute("SELECT image_id,content_image_id FROM caption_items").fetchone(), (None, key))
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 1)
        self.assertEqual(self.scalar("SELECT count(*) FROM image_locations"), 3)
        self.assertTrue(self.sets.delete(group["id"]))
        with self.db:
            self.db.execute("UPDATE caption_items SET status='deleted'")
        self.tasks.begin_delete(task_id)
        self.tasks.finish_delete(task_id)
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 1)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "FOREIGN KEY"), self.db:
            self.db.execute("DELETE FROM images")
        with self.db:
            self.db.execute("DELETE FROM caption_items")
        collect_images(self.path)
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 0)
        self.assertFalse(list(managed_root(self.path).rglob("*.jpg")))
        self.assertEqual(frame.read_bytes(), copy.read_bytes())

    def test_order_reuse_last_reference_and_rollback(self):
        a, b = ("a.png", png("red")), ("b.png", png("green"))
        first = self.attach(self.sets.create("A", "", [item()]), [a, b])
        second = self.attach(self.sets.create("B", "", [item()]), [("alias.png", a[1])])
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 2)
        self.assertEqual(len(list(managed_root(self.path).rglob("*.png"))), 2)
        old = [x["image_id"] for x in first["items"][0]["images"]]
        self.assertEqual(old[0], second["items"][0]["images"][0]["image_id"])
        changed = self.attach(first, [b, a])
        self.assertEqual([x["image_id"] for x in changed["items"][0]["images"]], old[::-1])
        self.assertEqual(self.sets.get(first["id"]), changed)
        self.assertIn(changed, self.sets.list())
        with self.assertRaises(ValPromptSetConflict):
            self.attach(first, [a])
        with self.assertRaises(ServiceError):
            self.sets.update(first["id"], "A", "", [item("overwrite")])
        with self.assertRaises(ServiceError):
            self.attach(changed, [("../bad.png", png("purple"))])
        self.assertEqual(self.sets.get(first["id"]), changed)
        self.assertEqual(len(list(managed_root(self.path).rglob("*.png"))), 2)
        with self.assertRaises(RuntimeError), self.db:
            self.db.execute("DELETE FROM val_prompt_item_images")
            release_candidates(self.db)
            raise RuntimeError("abort")
        self.assertEqual(self.scalar("SELECT count(*) FROM val_prompt_item_images"), 3)
        self.assertTrue(self.sets.delete(first["id"]))
        collect_images(self.path)
        self.assertEqual(self.scalar("SELECT id FROM images"), old[0])
        self.assertTrue(self.sets.delete(second["id"]))
        collect_images(self.path)
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 0)
        self.assertFalse(list(managed_root(self.path).rglob("*.png")))
        self.assertEqual(self.scalar("SELECT count(*) FROM image_gc_queue"), 0)

    def test_gc_never_accepts_source_paths(self):
        group = self.attach(self.sets.create("A", "", [item()]), [("file.png", png("pink"))])
        path = self.input / "private.png"
        path.write_bytes(png("black"))
        with self.db:
            self.db.execute("INSERT INTO image_gc_queue VALUES(999,?)", (str(path),))
        with self.assertLogs("uvicorn.error", level="WARNING"):
            collect_images(self.path)
        self.assertEqual(path.read_bytes(), png("black"))
        with self.assertRaises(ImageConflict):
            managed_path(managed_root(self.path), "../bad.png")
        self.assertEqual(self.sets.get(group["id"]), group)

    def test_reference_snapshot_recovery_and_deletion(self):
        task_id = str(uuid4())
        image = self.input / "source.png"
        image.write_bytes(png("blue"))
        reference = CaptionReferenceInput(source=str(image))
        snapshots = snapshot_references(self.settings.references_dir, task_id, [reference, reference])
        params = CaptionParams(
            template_id=1, model_id=1, references=[reference, reference],
            snapshot=CaptionSnapshot(template_name="t", system_prompt="p", references=snapshots),
        )
        cid = self.captions.save_collection(name="refs")["id"]
        self.tasks.create(self.input, self.input, params, task_type="image_caption", task_id=task_id, collection_id=cid)
        self.assertEqual(self.scalar("SELECT count(*) FROM caption_reference_images"), 2)
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 1)
        image.unlink()
        with self.db:
            self.db.execute("DELETE FROM caption_reference_images WHERE position=1")
        self.assertEqual(backfill_images(self.settings)["caption_reference_images"], 1)
        self.assertEqual(sum(backfill_images(self.settings).values()), 0)
        self.tasks.begin_delete(task_id)
        self.tasks.finish_delete(task_id)
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 0)

    def test_resume_after_interruption_skip_changed_or_missing_files(self):
        files = []
        for j, color in enumerate(("green", "red", "pink")):
            photo = self.input / f"{j}.png"
            photo.write_bytes(png(color))
            files.append((photo.name, photo, photo.with_suffix(".json"), color))
        _seed_caption_task(self.tasks, self.captions, self.input, files)
        with self.db:
            self.db.execute("UPDATE caption_items SET content_image_id=NULL")
            release_candidates(self.db)
        files[1][1].unlink()
        files[2][1].write_bytes(png("orange"))
        with self.assertLogs("uvicorn.error", level="WARNING"):
            counts = backfill_images(self.settings, batch_size=1)
        self.assertEqual((counts["caption_items"], counts["missing"], counts["errors"]), (1, 1, 1))
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 1)
        files[1][1].write_bytes(png("red"))
        files[2][1].write_bytes(png("pink"))
        with (
            patch("server.app.migrations.image_backfill.register_image", side_effect=RuntimeError("interrupt")),
            self.assertRaises(RuntimeError),
        ):
            backfill_images(self.settings, batch_size=1)
        self.assertEqual(backfill_images(self.settings, batch_size=1)["caption_items"], 2)
        self.assertEqual(sum(backfill_images(self.settings).values()), 0)
        self.assertEqual(self.scalar("SELECT count(*) FROM images"), 3)
        self.assertFalse(self.db.execute("PRAGMA foreign_key_check").fetchall())


class GeneratedCatalogTest(EvaluationFixture):
    def test_legacy_callback_is_verified_missing_then_materialized(self):
        path = self.root / "jobs" / "train_old" / "samples" / "step_000001" / "prompt_00.png"
        payload = {"image_path": str(path), "prompt_index": 0}
        example = self.repo.lora_samples.upsert("train_old", 1, [payload])[0]
        self.assertIsNone(self.db.execute("SELECT content_image_id FROM generated_images").fetchone()[0])
        path.parent.mkdir(parents=True)
        path.write_bytes(png("blue"))
        url = f"/api/images/{example['id']}?type=train_sample"
        self.assertEqual(self.client.get(url).content, png("blue"))
        self.assertIsNotNone(self.db.execute("SELECT content_image_id FROM generated_images").fetchone()[0])
        self.assertEqual(self.db.execute("SELECT width,height FROM images").fetchone()[:], (64, 32))
        path.write_bytes(png("pink"))
        self.assertEqual(self.client.get(url).status_code, 404)
        collect_images(self.settings.db_path)
        self.assertFalse(self.db.execute("SELECT 1 FROM images").fetchone())

    def test_cache_and_history_have_independent_pins(self):
        self.cache(self.sid)
        cache_id = self.complete_cache()["feature_cache_id"]
        group = self.repo.val_prompt_sets.get(self.sid)
        entry = group["items"][0]["id"]
        revised = self.repo.val_prompt_sets.set_item_images(
            self.sid, entry, [("a.png", png("blue"))], revision=val_prompt_revision(group)
        )
        self.assertEqual(self.client.post("/api/training/caches/val", json={
            "model_id": "m", "val_prompt_set_id": self.sid,
        }).status_code, 409)
        with self.db:
            freeze_cache(self.db, cache_id, 0, entry)
        run = self.post_runs(val_cache_id=cache_id, weights=[0])[0]
        gid = self.db.execute(
            "SELECT generated_image_id FROM lora_eval_samples WHERE run_id=? AND prompt_index=0", (run["id"],)
        ).fetchone()[0]
        self.assertEqual(self.db.execute("SELECT generated_image_id FROM generated_image_inputs").fetchone()[0], gid)
        self.repo.val_prompt_sets.set_item_images(self.sid, entry, [], revision=val_prompt_revision(revised))
        with self.db:
            self.db.execute("DELETE FROM val_prompt_cache_images")
            release_candidates(self.db)
        self.assertEqual(self.db.execute("SELECT count(*) FROM images").fetchone()[0], 1)
        with self.db:
            self.db.execute("DELETE FROM generated_image_inputs")
            release_candidates(self.db)
        self.assertEqual(self.db.execute("SELECT count(*) FROM images").fetchone()[0], 0)


class DpoCatalogTest(PreferenceFixture):
    def test_verified_results_reuse_content_keep_business_ids_and_caption_guard(self):
        self.batch(images_per_prompt=2)
        result = self.publish(0, color="orange")
        self.publish(1, color="orange")
        self.assertEqual(self.post_result(result).status_code, 200)
        self.assertEqual(self.db.execute(
            "SELECT count(*),count(distinct content_image_id) FROM generated_images WHERE status='succeeded'"
        ).fetchone()[:], (2, 1))
        gid = result["generated_image_id"]
        original = self.root / "generated" / gid / "image.png"
        _seed_caption_task(self.client.app.state.tasks.data, self.client.app.state.captions, original.parent,
                           [(original.name, original, original.with_suffix(".json"), "orange")])
        with self.assertRaises(ServiceError):
            protect_caption_sources(self.repo, self.root, self.root / "jobs" / "x", [gid])
        self.assertEqual(self.db.execute("SELECT count(*) FROM images").fetchone()[0], 1)
        self.assertTrue(original.exists())
