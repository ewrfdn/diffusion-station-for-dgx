"""SQLite contracts shared by the services and existing database files."""

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from importlib import import_module
from pathlib import Path
from threading import Barrier

from server.app import models, services
from server.app.migrations import run_migrations
from server.app.models import Task
from server.app.models.base_model import BaseModel
from server.app.schemas.tasks import ExtractionParams
from server.app.services.caption_items import CaptionItemService
from server.app.services.llm_providers import LlmProviderService
from server.app.services.login_limits import LoginLimitService
from server.app.services.mcp_keys import McpKeyService
from server.app.services.prompt_templates import PromptTemplateService
from server.app.services.tasks import TaskDataService
from server.app.services.training import TrainingService


class DatabaseSchemaTest(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tasks.sqlite3"

    def initialize(self):
        for service in (
            TaskDataService,
            LoginLimitService,
            LlmProviderService,
            McpKeyService,
            PromptTemplateService,
            CaptionItemService,
            TrainingService,
        ):
            service(self.path).initialize()

    def test_each_table_has_one_model_in_a_matching_file(self):
        self.initialize()
        with BaseModel.connection(self.path) as db:
            tables = {name for name in db.get_tables() if not name.startswith("sqlite_")}
        directory = Path(models.__file__).parent
        files = {path.stem for path in directory.glob("*.py") if path.name not in {"__init__.py", "base_model.py"}}
        self.assertEqual(files, tables)

        service_dir = Path(services.__file__).parent
        for table in sorted(tables):
            with self.subTest(table=table):
                self.assertTrue((service_dir / f"{table}.py").is_file(), f"Missing service for {table}")
                module = import_module(f".{table}", models.__name__)
                table_classes = [
                    cls
                    for cls in vars(module).values()
                    if isinstance(cls, type) and issubclass(cls, BaseModel) and cls.__module__ == module.__name__
                ]
                self.assertEqual([model._meta.table_name for model in table_classes], [table])
                self.assertIs(getattr(models, table_classes[0].__name__), table_classes[0])

    def test_connections_are_scoped_to_the_database_path(self):
        barrier = Barrier(2, timeout=10)

        def write_and_read(path):
            repo = TaskDataService(path)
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
        TaskDataService(self.path).initialize()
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
            TaskDataService(self.path).initialize()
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

    def test_batch_schema_installs_after_partial_service_startup(self):
        # The numbered upgrade may have run before any training tables existed.
        TaskDataService(self.path).initialize()
        for _ in range(2):
            run_migrations(self.path)
            TrainingService(self.path).initialize()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            for model in (
                models.PreferenceGroup, models.PreferenceCandidate, models.PreferenceAnnotation, models.PreferenceRepair,
            ):
                table = model._meta.table_name
                columns = [row[1] for row in db.execute(f"PRAGMA table_info({table})")]
                self.assertEqual(columns, [f.column_name for f in model._meta.sorted_fields])
            refs = {(row[3], row[2], row[6]) for row in db.execute("PRAGMA foreign_key_list(preference_candidates)")}
            self.assertEqual(
                refs,
                {
                    ("group_id", "preference_groups", "CASCADE"),
                    ("generated_image_id", "generated_images", "RESTRICT"),
                },
            )
            self.assertEqual(
                {
                    r[0]
                    for r in db.execute("SELECT name FROM sqlite_master WHERE type='view' AND name LIKE 'preference_%'")
                },
                {"preference_group_prompts", "preference_group_progress", "preference_current_decisions",
                 "preference_review_candidates"},
            )
            db.execute("""INSERT INTO lora_eval_runs (
                id,asset_snapshot_json,lora_sha256,set_name,prompts_sha256,lora_weight,
                width,height,inference_steps,cfg_scale,runtime_json,status,created_at
            ) VALUES ('e','{"id":"a","name":"a","version":"v1"}',printf('%064d',1),'set',printf('%064d',2),
                      0,256,256,6,1,'{}','succeeded','now')""")
            self.assertEqual(db.execute("SELECT type FROM lora_eval_runs WHERE id='e'").fetchone(), ("evaluation",))
            with self.assertRaisesRegex(sqlite3.IntegrityError, "existing run"):
                db.execute("INSERT OR REPLACE INTO lora_eval_runs SELECT * FROM lora_eval_runs")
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
            self.assertEqual(
                db.execute("SELECT role, template_type FROM prompt_templates").fetchone(), ("system", "caption")
            )
            self.assertIn("tasks_collection_idx", {row[1] for row in db.execute("PRAGMA index_list(tasks)")})
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE llm_providers SET auth_type='invalid'")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE prompt_templates SET role='invalid'")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE prompt_templates SET template_type='invalid'")
            db.execute("UPDATE llm_providers SET auth_type='bearer'")
            db.execute("UPDATE prompt_templates SET role='user'")
        self.initialize()
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT auth_type FROM llm_providers").fetchone(), ("bearer",))
            self.assertEqual(db.execute("SELECT role FROM prompt_templates").fetchone(), ("user",))

    def test_numbered_prompt_type_migration_preserves_existing_templates(self):
        run_migrations(self.path)
        self.initialize()
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                ALTER TABLE prompt_templates DROP COLUMN template_type;
                DELETE FROM schema_migration WHERE name='0012_prompt_template_type';
                INSERT INTO prompt_templates (id,name,role,content,created_at,updated_at)
                    VALUES (10,'Legacy','user','Content','2026-01-01','2026-01-01');
            """)
        for _ in range(2):
            run_migrations(self.path)
            with closing(sqlite3.connect(self.path)) as db, db:
                self.assertEqual(
                    db.execute("SELECT id,role,content,template_type FROM prompt_templates").fetchall(),
                    [(10, "user", "Content", "caption")],
                )
                with self.assertRaises(sqlite3.IntegrityError):
                    db.execute("UPDATE prompt_templates SET template_type='other'")
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
