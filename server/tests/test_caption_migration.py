"""Migration of sidecar-era per-task copies into one collection item."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from server.app.migrations import initialize_schema
from server.app.models import LlmCall
from server.app.services.caption_items import CaptionItemService
from server.app.services.prompt_templates import PromptTemplateService
from server.app.services.tasks import TaskDataService
from server.tests.test_caption_soft_delete import _create_sample_caption_dir


class CaptionMigrationTest(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(tempfile.TemporaryDirectory()))
        root = base / "legacy"
        self.db = base / "legacy.sqlite3"
        TaskDataService(self.db).initialize()
        PromptTemplateService(self.db).initialize()
        initialize_schema(self.db, (LlmCall,))
        self.repo = CaptionItemService(self.db)
        rel, self.img, self.meta, _ = _create_sample_caption_dir(root)[0]
        self.meta.write_text(json.dumps({"caption": "", "tags": ["风景"], "rating": 5}), encoding="utf-8")
        with closing(sqlite3.connect(self.db)) as db, db:
            db.execute("""CREATE TABLE caption_items(
                id INTEGER PRIMARY KEY AUTOINCREMENT, task_id TEXT REFERENCES tasks(id) ON DELETE CASCADE,
                rel_path TEXT,path TEXT,sidecar_path TEXT,image_id INTEGER,status TEXT,caption TEXT,
                attempts INTEGER,last_error TEXT,last_call_id INTEGER,updated_at TEXT,deleted_at TEXT,
                UNIQUE(task_id,rel_path))""")
            now = "2026-12-15T11:00:00+00:00"
            for index, state in enumerate(("succeeded", "skipped"), 1):
                tid = f"task-{index}"
                db.execute(
                    """INSERT INTO tasks(id,task_type,status,input_dir,output_dir,params_json,created_at,
                    created_by,summary_json) VALUES (?,'image_caption','succeeded',?,?,'{}',?,'admin','{}')""",
                    (tid, str(root), str(root), now),
                )
                db.execute(
                    """INSERT INTO caption_items VALUES(?,?,?,?,?,NULL,?,'cached',1,NULL,?,?,?)""",
                    (
                        index,
                        tid,
                        rel,
                        str(self.img),
                        str(self.meta),
                        state,
                        index,
                        now,
                        now if index == 2 else None,
                    ),
                )
                db.execute(
                    """INSERT INTO llm_calls(task_id,item_id,model_key,attempt,status,prefix_hash,
                    caption,started_at,finished_at) VALUES (?,?,'model',1,'succeeded','code','original',?,?)""",
                    (tid, index, now, now),
                )

    def test_preserve_history_empty_text_recycle_and_idempotency(self):
        self.repo.initialize()
        first = self.repo.collections()
        self.assertEqual(len(first), 1)
        cid = first[0]["id"]
        self.assertEqual((first[0]["active_total"], first[0]["deleted_total"]), (0, 1))
        item = self.repo.get_item(cid, 1)
        self.assertEqual(
            (item.caption, item.tags, item.attribute, item.status), ("", ["风景"], {"rating": 5}, "deleted")
        )
        self.meta.write_text('{"caption": "must not replace"}', encoding="utf-8")
        self.repo.initialize()
        self.assertEqual(self.repo.collections(), first)
        self.assertEqual(self.repo.get_item(cid, 1), item)
        self.repo.restore_item(cid, 1)
        self.assertEqual(self.repo.summarize_task("task-2")["reused"], 1)
        for tid in ("task-1", "task-2"):
            self.assertEqual(self.repo.list_calls(tid)[0][0].item_id, 1)
            self.assertEqual(self.repo.get_item(tid, 1).caption, "")
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
            self.assertEqual(db.execute("SELECT count(*) FROM caption_items").fetchone()[0], 1)
            self.assertNotIn("deleted_at", {r[1] for r in db.execute("PRAGMA table_info(caption_items)")})
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='caption_task_items'").fetchone())

    def test_unsafe_input_migration_fails_without_losing_original_rows(self):
        self.img.unlink()
        with self.assertRaises(ValueError):
            self.repo.initialize()
        with closing(sqlite3.connect(self.db)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM caption_items").fetchone()[0], 2)
            self.assertEqual(db.execute("SELECT item_id FROM llm_calls ORDER BY id").fetchall(), [(1,), (2,)])
            self.assertFalse(db.execute("SELECT 1 FROM sqlite_master WHERE name='caption_items_new'").fetchone())
