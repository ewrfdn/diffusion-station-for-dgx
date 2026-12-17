"""SQLite contracts shared by the repositories and existing database files."""

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

from server.app.models.base import BaseModel
from server.app.models.captions import CaptionRepository
from server.app.models.llm import LlmRepository
from server.app.models.mcp_keys import McpKeyRepository
from server.app.models.migrations import run_migrations
from server.app.models.prompts import PromptTemplateRepository
from server.app.models.tasks import ExtractionParams, TaskRepository
from server.app.models.tasks_db import Task
from server.app.models.training import TrainingRepository


class DatabaseSchemaTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tasks.sqlite3"

    def initialize(self):
        for repository in (
            TaskRepository,
            LlmRepository,
            McpKeyRepository,
            PromptTemplateRepository,
            CaptionRepository,
            TrainingRepository,
        ):
            repository(self.path).initialize()

    def test_connections_are_scoped_to_the_database_path(self):
        barrier = Barrier(2, timeout=10)

        def write_and_read(path):
            repo = TaskRepository(path)
            repo.initialize()
            repo.create(path.parent, path.parent, ExtractionParams(frame_interval=1), task_id=path.stem)
            with BaseModel.connection(path) as db:
                barrier.wait()
                self.assertEqual(db.pragma("foreign_keys"), 1)
                self.assertEqual(db.pragma("journal_mode"), "wal")
                ids = list(Task.select(Task.id).scalars(db))
            self.assertTrue(db.is_closed())
            return ids

        with ThreadPoolExecutor(max_workers=2) as pool:
            paths = [self.path, self.path.with_name("other.sqlite3")]
            self.assertEqual(list(pool.map(write_and_read, paths)), [["tasks"], ["other"]])

    def test_numbered_migrations_run_once_and_roll_back_on_failure(self):
        TaskRepository(self.path).initialize()
        directory = self.path.parent / "migrations"
        directory.mkdir()
        (directory / "0001_note.py").write_text(
            "from peewee import TextField\n"
            "def up(migrator, db):\n"
            "    migrator.migrate(migrator.add_column('tasks', 'note', TextField(null=True)))\n",
            encoding="utf-8",
        )
        run_migrations(self.path, directory)
        run_migrations(self.path, directory)
        (directory / "0002_error.py").write_text(
            "def up(migrator, db):\n"
            "    db.execute_sql('ALTER TABLE tasks ADD COLUMN bad TEXT')\n"
            "    raise ValueError('failed upgrade')\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "failed upgrade"):
            run_migrations(self.path, directory)
        with closing(sqlite3.connect(self.path)) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(tasks)")}
            self.assertIn("note", columns)
            self.assertNotIn("bad", columns)
            self.assertEqual(db.execute("SELECT name FROM schema_migration").fetchall(), [("0001_note",)])

    def test_fresh_database_uses_current_models_and_skips_old_migrations(self):
        directory = self.path.parent / "migrations"
        directory.mkdir()
        (directory / "0001_pause.py").write_text(
            "def up(migrator, db):\n"
            "    db.execute_sql('ALTER TABLE tasks ADD COLUMN pause_requested INTEGER NOT NULL DEFAULT 0')\n",
            encoding="utf-8",
        )
        for _ in range(2):
            run_migrations(self.path, directory)
            TaskRepository(self.path).initialize()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertIn("pause_requested", {row[1] for row in db.execute("PRAGMA table_info(tasks)")})
            self.assertEqual(db.execute("SELECT name FROM schema_migration").fetchall(), [("0001_pause",)])

    def test_shared_database_preserves_references_and_sql_defaults(self):
        self.initialize()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                PRAGMA foreign_keys=ON;
                INSERT INTO tasks(id,task_type,status,input_dir,output_dir,params_json,created_at,created_by)
                    VALUES ('t','video_extract','succeeded','in','out','{}','now','admin');
                INSERT INTO extracted_images(id,task_id,video,video_dir,frame_index,rel_path,path,phash,
                                             file_sha256,width,height,file_size,created_at)
                    VALUES (10,'t','video','dir',0,'a','a',hex(zeroblob(8)),hex(zeroblob(32)),1,1,1,'now');
                INSERT INTO caption_collections(id,name,created_at,updated_at) VALUES ('c','C','now','now');
                INSERT INTO caption_items(collection_id,rel_path,path,image_id,file_sha256,phash,
                                          last_task_id,created_at,updated_at)
                    SELECT 'c',rel_path,path,id,file_sha256,phash,'caption','now','now' FROM extracted_images;
                DELETE FROM tasks WHERE id='t';
            """)
            self.assertEqual(db.execute("SELECT count(*) FROM extracted_images").fetchone(), (0,))
            item = db.execute("SELECT image_id,tags_json,attribute,status,revision,progress_json FROM caption_items")
            self.assertEqual(item.fetchone(), (None, "[]", "{}", "active", 1, "{}"))
            # This reference is one side of a cycle between jobs and checkpoints.
            refs = {(row[3], row[2], row[6]) for row in db.execute("PRAGMA foreign_key_list(train_jobs)")}
            self.assertIn(("init_checkpoint_id", "lora_checkpoints", "SET NULL"), refs)
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_partial_unique_indexes(self):
        self.initialize()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""INSERT INTO llm_providers(name,base_url,endpoint,protocol,status,api_key_ciphertext)
                          VALUES ('p','url','endpoint','openai','enabled',X'00')""")
            add_model = "INSERT INTO llm_models(provider_id,name,model_key,status) VALUES (1,'m',?,?)"
            db.executemany(add_model, [("a", "enabled"), ("b", "enabled"), ("c", "default")])
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(add_model, ("d", "default"))

            add_key = """INSERT INTO mcp_keys(name,masked_key,token_hash,source,created_at)
                         VALUES (?,'',?,'managed','now')"""
            db.execute(add_key, ("Work", b"a"))
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(add_key, ("work", b"b"))
            db.execute("UPDATE mcp_keys SET visible=0")
            db.execute(add_key, ("work", b"b"))

    def test_legacy_columns_added_before_indexes_and_only_once(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE tasks(id TEXT PRIMARY KEY, task_type TEXT, status TEXT, input_dir TEXT,
                    output_dir TEXT, params_json TEXT, created_at TEXT, started_at TEXT, finished_at TEXT,
                    summary_json TEXT, created_by TEXT, result_dir TEXT);
                INSERT INTO tasks(id,task_type,status) VALUES ('existing','video_extract','pending');
                CREATE TABLE llm_providers(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, base_url TEXT,
                    endpoint TEXT, protocol TEXT, status TEXT, api_key_ciphertext BLOB);
                INSERT INTO llm_providers(name) VALUES ('provider');
                CREATE TABLE prompt_templates(id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT,
                    description TEXT, content TEXT, created_at TEXT, updated_at TEXT);
                INSERT INTO prompt_templates(name) VALUES ('template');
            """)
        self.initialize()
        with closing(sqlite3.connect(self.path)) as db, db:
            self.assertEqual(
                db.execute("""SELECT id,collection_id,source_task_id,caption_scan_json,
                                     deletion_pending,pause_requested FROM tasks""").fetchone(),
                ("existing", None, None, None, 0, 0),
            )
            self.assertEqual(db.execute("SELECT auth_type FROM llm_providers").fetchone(), ("default",))
            self.assertEqual(db.execute("SELECT role FROM prompt_templates").fetchone(), ("system",))
            self.assertIn("tasks_collection_idx", {row[1] for row in db.execute("PRAGMA index_list(tasks)")})
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE llm_providers SET auth_type='invalid'")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE prompt_templates SET role='invalid'")
            db.execute("UPDATE llm_providers SET auth_type='bearer'")
            db.execute("UPDATE prompt_templates SET role='user'")
        self.initialize()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT auth_type FROM llm_providers").fetchone(), ("bearer",))
            self.assertEqual(db.execute("SELECT role FROM prompt_templates").fetchone(), ("user",))
