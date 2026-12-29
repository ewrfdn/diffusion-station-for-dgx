"""Verify generated-image upgrades against a populated pre-0001 workbench database."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from server.app.migrations import eval_batch_v1, run_migrations
from server.app.migrations.generated_v1 import upgrade
from server.app.services.training import TrainingService
from server.tests import test_sample_images
from server.tests.test_evaluations import LARGE_SEED

MIGRATIONS = [
    ("0001_generated_images",),
    ("0002_generation_rounds",),
    ("0003_eval_batch",),
    ("0004_checkpoint_evaluations",),
    ("0005_eval_quality_score",),
    ("0006_eval_pause",),
    ("0007_llm_provider_stream",),
    ("0008_preference_calls",),
    ("0009_preference_versions",),
    ("0010_login_limit_accounts",),
    ("0011_base_evaluations",),
    ("0012_prompt_template_type",),
    ("0013_batch_review_calls",),
    ("0014_score_patches",),
    ("0015_preference_repairs",),
    ("0016_dpo_metrics",),
    ("0017_shared_images",),
    ("0018_single_image_dpo",),
    ("0019_preference_version_groups",),
    ("0020_image_validation_sets",),
    ("0021_validation_triggers",),
    ("0022_fixed_dpo_seed",),
    ("0023_mask_dpo_collections",),
    ("0024_rl_collections",),
    ("0025_validation_aspect_ratio",),
]


def migrate(db):
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys=ON")
    with db:
        db.execute("BEGIN IMMEDIATE")
        return upgrade(db)


def restore_asset_only_schema(db):
    """Restore 0003's parent CHECK and batch guard on a private fixture."""
    db.executescript("""
        ALTER TABLE lora_eval_runs DROP COLUMN resume_count;
        ALTER TABLE lora_eval_runs DROP COLUMN prior_runtime_ms;
        ALTER TABLE lora_eval_runs DROP COLUMN prior_generated;
        DROP TRIGGER eval_require_checkpoint;
        DROP TRIGGER eval_recheck_checkpoint;
        DROP TRIGGER eval_keep_checkpoint;
        DROP TRIGGER eval_keep_checkpoint_content;
        DROP TRIGGER eval_keep_checkpoint_slot;
    """)
    sql = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='lora_eval_runs'").fetchone()[0]
    head, marker, _ = sql.partition("CHECK (status NOT IN ('queued','running') OR val_cache_id IS NOT NULL)")
    assert marker
    objects = db.execute("""
        SELECT sql FROM sqlite_master WHERE tbl_name='lora_eval_runs'
        AND type IN ('index','trigger') AND sql IS NOT NULL
    """).fetchall()
    db.execute("PRAGMA foreign_keys=OFF")
    db.execute("PRAGMA legacy_alter_table=ON")
    with db:
        db.execute("BEGIN")
        db.execute("ALTER TABLE lora_eval_runs RENAME TO fixture_runs")
        db.execute(head + "CHECK (status NOT IN ('queued','running') OR "
                   "(lora_asset_id IS NOT NULL AND val_cache_id IS NOT NULL)))")
        db.execute("INSERT INTO lora_eval_runs SELECT * FROM fixture_runs")
        db.execute("DROP TABLE fixture_runs")
        for (statement,) in objects:
            db.execute(statement)
        db.execute("DROP TRIGGER pg_snapshot")
        eval_batch_v1.install_guards(db)
        db.execute("DELETE FROM schema_migration WHERE name >= '0004_checkpoint_evaluations'")
    db.execute("PRAGMA legacy_alter_table=OFF")
    db.execute("PRAGMA foreign_keys=ON")


def restore_pre_batch_schema(db):
    """Remove the new structures from a private fixture to simulate migration 0002."""
    db.execute("DROP VIEW IF EXISTS image_locations")
    restore_asset_only_schema(db)
    db.executescript("""
        DROP TRIGGER eval_type_check;
        DROP TRIGGER eval_keep_type;
        DROP TRIGGER eval_no_replace_run;
        DROP TRIGGER eval_samples_only;
        DROP TRIGGER eval_no_candidate_link;
        DROP TRIGGER train_no_candidate_link;
        DROP TRIGGER train_no_candidate_update;
        DROP TRIGGER pc_bind_new_image;
        DROP TRIGGER pc_require_owner;
        DROP TRIGGER pc_keep_file;
        DROP TRIGGER eval_no_active_delete;
        DROP TRIGGER eval_plan_ready;
        DROP TRIGGER pc_dispatch_owner;
        DROP VIEW preference_review_candidates;
        DROP TABLE preference_repairs;
        DROP VIEW preference_current_decisions;
        DROP VIEW preference_group_progress;
        DROP VIEW preference_group_prompts;
        DROP TABLE preference_annotations;
        DROP TABLE preference_candidates;
        DROP TABLE preference_groups;
        DROP INDEX lora_eval_runs_type_created;
        ALTER TABLE lora_eval_runs DROP COLUMN type;
        DELETE FROM schema_migration WHERE name='0003_eval_batch';
    """)


def restore_legacy_schema(db):
    """Rebuild only the changed tables in a private copy of the fixture, never the live app."""
    # Peewee emits a table-level FK, so ALTER TABLE DROP COLUMN alone cannot remove
    # generated_image_id. Preserve the old uniqueness constraints and input guards.
    restore_pre_batch_schema(db)
    db.executescript("""
        PRAGMA foreign_keys=OFF;
        DROP TABLE generation_round_items;
        DROP TABLE train_validation_items;
        DROP TABLE generation_rounds;
        DROP TABLE schema_migration;
        DROP TRIGGER lock_checkpoint_on_publish;
        DROP TRIGGER keep_publication_source;
        DROP TRIGGER keep_published_checkpoint;
        DROP TRIGGER prevent_published_checkpoint_replacement;
        DROP TRIGGER prevent_published_checkpoint_changes;
        DROP INDEX lora_asset_source_once;
        ALTER TABLE lora_checkpoints DROP COLUMN published_once;
        ALTER TABLE lora_eval_runs DROP COLUMN retry_count;
    """)
    with db:
        for table in ("lora_samples", "lora_eval_samples"):
            sql = db.execute(
                "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (table,)
            ).fetchone()[0]
            sql = sql.replace(f'CREATE TABLE "{table}"', f'CREATE TABLE "{table}_legacy"')
            sql = sql.replace('"generated_image_id" TEXT, ', "")
            sql = sql.replace(
                'FOREIGN KEY ("generated_image_id") REFERENCES "generated_images" ("id") ON DELETE RESTRICT, ',
                "",
            )
            legacy_indexes = db.execute(
                """
                SELECT sql FROM sqlite_master WHERE tbl_name=? AND type IN ('index','trigger')
                AND sql IS NOT NULL AND sql NOT LIKE '%generated_image%'
            """,
                (table,),
            ).fetchall()
            db.execute(sql)
            fields = ",".join(row[1] for row in db.execute(f"PRAGMA table_info({table}_legacy)"))
            db.execute(f"INSERT INTO {table}_legacy SELECT {fields} FROM {table}")
            db.execute(f"DROP TABLE {table}")
            db.execute(f"ALTER TABLE {table}_legacy RENAME TO {table}")
            for (statement,) in legacy_indexes:
                db.execute(statement)
        db.execute("DROP TABLE generated_images")
    db.execute("PRAGMA foreign_keys=ON")


class FreshDatabaseTest(unittest.TestCase):
    def test_eval_batch_upgrade_keeps_existing_images_reviews_and_dispatch(self):
        fixture = test_sample_images.SampleImagesTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        sample_id, _ = fixture.evaluation()
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pre_batch.sqlite3"
        with closing(sqlite3.connect(path)) as db:
            fixture.db.backup(db)
            restore_pre_batch_schema(db)
            with db:
                db.execute("UPDATE lora_eval_samples SET verdict='pass' WHERE id=?", (sample_id,))
            tables = ("lora_eval_runs", "lora_eval_samples", "generated_images", "generation_rounds", "generation_round_items")
            before = {t: db.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall() for t in tables}
            self.assertTrue(all(before.values()))
            # Force an error after the ALTER TABLE, before the last migration is recorded.
            db.execute("CREATE TABLE lora_eval_runs_type_created (id INTEGER)")
        with self.assertRaisesRegex(sqlite3.OperationalError, "lora_eval_runs_type_created"):
            run_migrations(path)
        with closing(sqlite3.connect(path)) as db:
            self.assertNotIn("type", {c[1] for c in db.execute("PRAGMA table_info(lora_eval_runs)")})
            self.assertFalse(db.execute("PRAGMA table_info(preference_groups)").fetchall())
            self.assertEqual(db.execute("SELECT name FROM schema_migration ORDER BY name").fetchall(), MIGRATIONS[:2])
            db.execute("DROP TABLE lora_eval_runs_type_created")

        for _ in range(2):
            run_migrations(path)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT name FROM schema_migration ORDER BY name").fetchall(), MIGRATIONS)
                for table, old in before.items():
                    expected = [(*row, "evaluation", 0, None, 0) for row in old] if table == "lora_eval_runs" else old
                    self.assertEqual(db.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall(), expected)
                self.assertEqual(db.execute("SELECT * FROM preference_group_progress").fetchall(), [])
                self.assertEqual(db.execute("SELECT * FROM preference_current_decisions").fetchall(), [])
                with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable eval identity"), db:
                    db.execute("UPDATE lora_eval_runs SET type='batch'")
                self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))
            TrainingService(path).initialize()

    def test_numbered_migration_on_empty_database(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "tasks.sqlite3"
        run_migrations(path)
        with closing(sqlite3.connect(path)) as db:
            self.assertIsNone(
                db.execute("SELECT 1 FROM sqlite_master WHERE name='generated_images'").fetchone()
            )
            self.assertEqual(
                db.execute("SELECT name FROM schema_migration ORDER BY name").fetchall(),
                MIGRATIONS,
            )
        TrainingService(path).initialize()
        run_migrations(path)
        TrainingService(path).initialize()
        with closing(sqlite3.connect(path)) as db:
            for table in ("lora_samples", "lora_eval_samples"):
                refs = {(r[3], r[2], r[6]) for r in db.execute(f"PRAGMA foreign_key_list({table})")}
                self.assertIn(("generated_image_id", "generated_images", "RESTRICT"), refs)
            self.assertIn(
                "published_once", {row[1] for row in db.execute("PRAGMA table_info(lora_checkpoints)")}
            )
            self.assertIn(
                "lora_asset_source_once", {row[1] for row in db.execute("PRAGMA index_list(lora_assets)")}
            )
            self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])


class GeneratedMigrationTest(unittest.TestCase):
    def setUp(self):
        # Reuse only the temporary app and mock Agent, never the user's database.
        fixture = test_sample_images.SampleImagesTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.eval_id, self.eval_path = fixture.evaluation()
        self.train_id = fixture.sid_train
        self.train_rel = fixture.path.relative_to(fixture.root).as_posix()
        self.eval_rel = self.eval_path.relative_to(fixture.root).as_posix()
        self.digest = test_sample_images.metadata(fixture.data)["file_sha256"]
        self.size = len(fixture.data)
        db = self.db = self.enterContext(closing(sqlite3.connect(":memory:")))
        fixture.db.backup(db)
        restore_legacy_schema(db)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute("UPDATE lora_assets SET cover_sample_id=?", (self.train_id,))
            spec = {"runtime": {"callback_token": "test-secret"}, "validation": {"width": 768, "height": 512}}
            db.execute("UPDATE train_jobs SET spec_json=?", (json.dumps(spec),))
            db.execute("UPDATE lora_samples SET width=960, height=540, steps=9, cfg_scale=1.25")
            db.execute(
                "UPDATE lora_eval_samples SET verdict='pass', review_note='OK' WHERE id=?", (self.eval_id,)
            )
            for table, sid in (("lora_samples", self.train_id), ("lora_eval_samples", self.eval_id)):
                db.execute(
                    f"UPDATE {table} SET file_sha256=?, file_size_bytes=? WHERE id=?",
                    (self.digest, self.size, sid),
                )

    def test_migrate_twice(self):
        db = self.db
        expected = db.execute(
            """SELECT r.val_cache_id, s.encoding_key FROM lora_eval_samples s
               JOIN lora_eval_runs r ON r.id=s.run_id WHERE s.id=?""",
            (self.eval_id,),
        ).fetchone()
        migrate(db)
        tables = ("generated_images", "lora_samples", "lora_eval_samples")
        before = [db.execute(f"SELECT * FROM {table} ORDER BY id").fetchall() for table in tables]
        migrate(db)
        for table, rows in zip(tables, before):
            self.assertEqual(db.execute(f"SELECT * FROM {table} ORDER BY id").fetchall(), rows)
        self.assertEqual(len(before[0]), 3)
        self.assertTrue(all(row["retry_count"] == 0 for row in before[0]))
        self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])
        self.assertEqual(db.execute("PRAGMA integrity_check").fetchone()[0], "ok")
        self.assertEqual(db.execute("SELECT cover_sample_id FROM lora_assets").fetchone()[0], self.train_id)
        train = db.execute(
            "SELECT g.* FROM lora_samples s JOIN generated_images g ON g.id=s.generated_image_id WHERE s.id=?",
            (self.train_id,),
        ).fetchone()
        done, failed = db.execute(
            """SELECT g.*, s.id AS sample_id, s.verdict, s.review_note FROM lora_eval_samples s
               JOIN generated_images g ON g.id=s.generated_image_id ORDER BY s.prompt_index"""
        )
        self.assertNotEqual(train["id"], done["id"])
        for row, origin, path in (
            (train, "train_sample", self.train_rel),
            (done, "eval_sample", self.eval_rel),
        ):
            self.assertEqual((row["origin"], row["model_id"], row["file_relpath"]), (origin, "m", path))
            self.assertEqual((row["status"], row["file_state"]), ("succeeded", "unverified"))
            self.assertEqual((row["file_sha256"], row["file_size_bytes"]), (self.digest, self.size))
            self.assertNotIn("test-secret", row["params_json"])
            params = json.loads(row["params_json"])
            self.assertEqual(params["version"], 1)
            self.assertEqual(params["runtime"]["backend_id"], "diffsynth_studio")
            self.assertIsNone(params["negative_prompt"])
        train_params = json.loads(train["params_json"])
        self.assertEqual((train_params["width"], train_params["height"]), (768, 512))
        self.assertEqual((train["file_width"], train["file_height"]), (960, 540))
        self.assertEqual((train_params["steps"], train_params["cfg_scale"]), (9, 1.25))
        self.assertEqual((train_params["source"]["job_id"], train_params["source"]["step"]), ("train_old", 0))
        self.assertIsNone(train["prompt_cache_id"])
        self.assertEqual(
            (done["sample_id"], done["verdict"], done["review_note"]), (self.eval_id, "pass", "OK")
        )
        eval_params = json.loads(done["params_json"])
        self.assertEqual((eval_params["positive_prompt"], eval_params["seed"]), ("教室近景", str(LARGE_SEED)))
        self.assertEqual((eval_params["source"]["lora_asset_id"], eval_params["lora_weight"]), ("lora_test", 0))
        self.assertIsNone(done["checkpoint_id"])
        self.assertEqual(eval_params["source"]["sample_id"], self.eval_id)
        self.assertEqual(
            eval_params["runtime"]["lora_sha256"], db.execute("SELECT sha256 FROM lora_assets").fetchone()[0]
        )
        self.assertEqual((done["prompt_cache_id"], done["encoding_key"]), tuple(expected))
        self.assertEqual(
            (failed["status"], failed["file_state"], failed["file_relpath"]), ("failed", "none", None)
        )
        self.assertIsNone(failed["file_sha256"])
        with self.assertRaises(sqlite3.IntegrityError), db:
            db.execute("DELETE FROM generated_images WHERE id=?", (train["id"],))
        with self.assertRaises(sqlite3.IntegrityError), db:
            db.execute(
                "UPDATE generated_images SET params_json=json_set(params_json,'$.seed','5') WHERE id=?",
                (done["id"],),
            )
        with self.assertRaises(sqlite3.IntegrityError), db:
            db.execute("UPDATE generated_images SET file_sha256=NULL WHERE id=?", (train["id"],))

    def test_interrupted_backfill_rolls_back_schema_and_rows(self):
        self.db.execute("""CREATE TRIGGER stop_copy BEFORE UPDATE ON lora_eval_samples
                           BEGIN SELECT RAISE(ABORT, 'simulated failure'); END""")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "simulated failure"):
            migrate(self.db)
        self.assertFalse(self.db.in_transaction)
        self.assertIsNone(
            self.db.execute("SELECT 1 FROM sqlite_master WHERE name='generated_images'").fetchone()
        )
        self.assertNotIn(
            "published_once", {r[1] for r in self.db.execute("PRAGMA table_info(lora_checkpoints)")}
        )
        for table in ("lora_samples", "lora_eval_samples"):
            self.assertNotIn(
                "generated_image_id", {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}
            )
        self.db.execute("DROP TRIGGER stop_copy")
        migrate(self.db)
        self.assertEqual(self.db.execute("SELECT count(*) FROM generated_images").fetchone()[0], 3)

    def add_checkpoint(self):
        with self.db as db:
            db.execute(
                """INSERT INTO lora_checkpoints
                (id,job_id,step,epoch,file_path,file_size_bytes,sha256,created_at)
                VALUES ('ck0','train_old',0,0,'native.safetensors',100,?,'now')""",
                ("f" * 64,),
            )
            db.execute("UPDATE lora_samples SET checkpoint_id='ck0'")

    def test_numbered_upgrade_keeps_duplicate_assets_but_never_publishes_again(self):
        self.add_checkpoint()
        db = self.db
        with db:
            db.execute("UPDATE lora_assets SET source_checkpoint_id='ck0'")
            asset = dict(db.execute("SELECT * FROM lora_assets").fetchone())
            insert_asset = (
                f"INSERT INTO lora_assets ({','.join(asset)}) VALUES ({','.join(':' + k for k in asset)})"
            )
            db.execute(insert_asset, dict(asset, id="old_copy", version="v2", file_path="old_copy.safetensors"))
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "pre_0001.sqlite3"
        with closing(sqlite3.connect(path)) as disk:
            db.backup(disk)
        run_migrations(path)
        with closing(sqlite3.connect(path)) as disk:
            self.assertEqual(disk.execute("SELECT count(*) FROM generated_images").fetchone()[0], 3)
            self.assertEqual(
                disk.execute("SELECT name FROM schema_migration ORDER BY name").fetchall(),
                MIGRATIONS,
            )
            self.assertEqual(disk.execute("SELECT published_once FROM lora_checkpoints").fetchone()[0], 1)
        TrainingService(path).initialize()
        run_migrations(path)
        retry = dict(asset, id="new", file_path="new.safetensors")
        with closing(sqlite3.connect(path)) as disk:
            disk.execute("PRAGMA foreign_keys=ON")
            self.assertEqual(
                disk.execute("SELECT id FROM lora_assets ORDER BY id").fetchall(),
                [("lora_test",), ("old_copy",)],
            )
            for remaining in (2, 0):
                with self.subTest(remaining=remaining):
                    if not remaining:
                        with disk:
                            disk.execute("DELETE FROM lora_assets")
                    with self.assertRaisesRegex(sqlite3.IntegrityError, "already published"), disk:
                        disk.execute(insert_asset, retry)
                    self.assertEqual(disk.execute("SELECT count(*) FROM lora_assets").fetchone()[0], remaining)
            self.assertEqual(disk.execute("SELECT count(*) FROM generated_images").fetchone()[0], 3)
            self.assertEqual(disk.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_archived_checkpoint_cannot_be_pruned_or_deleted(self):
        self.add_checkpoint()
        db = self.db
        with db:
            db.execute("UPDATE lora_assets SET source_checkpoint_id='ck0',status='archived'")
        migrate(db)
        migrate(db)
        self.assertEqual(db.execute("SELECT published_once FROM lora_checkpoints").fetchone()[0], 1)
        self.assertEqual(
            db.execute("SELECT checkpoint_id FROM generated_images WHERE origin='train_sample'").fetchone()[0],
            "ck0",
        )
        # The existing evaluation selected an asset but ran the base model at weight zero.
        self.assertEqual(
            db.execute(
                "SELECT count(*) FROM generated_images WHERE origin='eval_sample' AND checkpoint_id IS NOT NULL"
            ).fetchone()[0],
            0,
        )
        for sql in (
            "DELETE FROM lora_checkpoints",
            "DELETE FROM train_jobs",
            "UPDATE lora_assets SET source_checkpoint_id=NULL",
            "UPDATE lora_checkpoints SET published_once=0",
            "UPDATE lora_checkpoints SET is_pruned=1",
            "UPDATE lora_checkpoints SET sha256='different'",
            "UPDATE lora_checkpoints SET file_path='replacement'",
            "INSERT OR REPLACE INTO lora_checkpoints SELECT * FROM lora_checkpoints",
        ):
            with self.subTest(sql=sql), self.assertRaises(sqlite3.IntegrityError), db:
                db.execute(sql)
        self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])

    def test_new_publication_protection_survives_asset_removal(self):
        self.add_checkpoint()
        db = self.db
        migrate(db)
        asset = dict(db.execute("SELECT * FROM lora_assets").fetchone())
        asset.update(id="second", source_checkpoint_id="ck0", file_path="second.safetensors")
        with db:
            db.execute(
                f"INSERT INTO lora_assets ({','.join(asset)}) VALUES ({','.join(':' + k for k in asset)})",
                asset,
            )
            db.execute("DELETE FROM lora_assets")
        with self.assertRaises(sqlite3.IntegrityError), db:
            db.execute("DELETE FROM lora_checkpoints")

    def test_nonzero_eval_uses_snapshot_after_asset_removal(self):
        self.add_checkpoint()
        db = self.db
        with db:
            db.execute("""INSERT INTO lora_eval_runs
                (id,asset_snapshot_json,lora_sha256,set_name,prompts_sha256,lora_weight,width,height,
                 inference_steps,cfg_scale,runtime_json,status,created_at)
                SELECT 'eval_20261218_1234abcd',json_set(asset_snapshot_json,'$.source_checkpoint_id','ck0'),
                       lora_sha256,set_name,prompts_sha256,0.75,width,height,inference_steps,cfg_scale,
                       runtime_json,'succeeded',created_at FROM lora_eval_runs""")
            db.execute("""INSERT INTO lora_eval_samples
                (id,run_id,encoding_key,prompt_index,prompt_text,seed,status,image_relpath)
                SELECT 'weighted','eval_20261218_1234abcd',encoding_key,prompt_index,prompt_text,seed,status,image_relpath
                FROM lora_eval_samples WHERE status='succeeded'""")
            db.execute("DELETE FROM lora_assets")
        migrate(db)
        row = db.execute("""SELECT g.*, c.published_once FROM lora_eval_samples s
                            JOIN generated_images g ON g.id=s.generated_image_id
                            JOIN lora_checkpoints c ON c.id=g.checkpoint_id WHERE s.id='weighted'""").fetchone()
        self.assertEqual((row["checkpoint_id"], row["published_once"]), ("ck0", 1))
        self.assertEqual(json.loads(row["params_json"])["source"]["lora_asset_id"], "lora_test")

    def test_unpublished_checkpoint_cleanup_preserves_history(self):
        self.add_checkpoint()
        db = self.db
        migrate(db)
        with db:
            db.execute("DELETE FROM lora_checkpoints")
        row = db.execute("SELECT * FROM generated_images WHERE origin='train_sample'").fetchone()
        self.assertIsNone(row["checkpoint_id"])
        self.assertEqual(json.loads(row["params_json"])["runtime"]["checkpoint_id"], "ck0")

    def test_training_path_points_to_another_owner(self):
        with self.db:
            self.db.execute("UPDATE lora_samples SET image_path=?", (str(self.eval_path),))
        migrate(self.db)
        row = self.db.execute(
            "SELECT file_state, file_relpath FROM generated_images WHERE origin='train_sample'"
        )
        self.assertEqual(tuple(row.fetchone()), ("invalid", None))

    def test_unfinished_and_cancelled_images_have_no_files(self):
        db = self.db
        with db:
            db.execute("""UPDATE lora_eval_samples SET status=CASE prompt_index
                       WHEN 0 THEN 'pending' ELSE 'cancelled' END, image_relpath=NULL, verdict=NULL,
                       file_sha256=NULL, file_size_bytes=NULL, finished_at=NULL""")
        migrate(db)
        rows = db.execute(
            "SELECT status,file_state,file_relpath FROM generated_images WHERE origin='eval_sample'"
        )
        self.assertEqual({tuple(row) for row in rows}, {("pending", "none", None), ("cancelled", "none", None)})

    def test_deleted_inputs_and_verified_training_cache(self):
        db = self.db
        (cache,) = db.execute("SELECT val_cache_id FROM lora_eval_runs").fetchone()
        (key,) = db.execute("SELECT encoding_key FROM lora_eval_samples WHERE prompt_index=0").fetchone()
        with db:
            db.execute("UPDATE train_jobs SET val_cache_id=?", (cache,))
            db.execute("UPDATE lora_samples SET prompt_text='教室近景', seed=?", (LARGE_SEED,))
            db.execute("UPDATE lora_eval_runs SET val_cache_id=NULL, lora_asset_id=NULL")
            db.execute("DELETE FROM lora_assets")
        migrate(db)
        for row in db.execute("SELECT * FROM generated_images WHERE status='succeeded'"):
            self.assertEqual((row["prompt_cache_id"], row["encoding_key"]), (cache, key))
            if row["origin"] == "eval_sample":
                self.assertEqual(json.loads(row["params_json"])["source"]["lora_asset_id"], "lora_test")
                self.assertIsNone(row["checkpoint_id"])

    def test_legacy_database_without_evaluations_or_hash_columns(self):
        with self.db:
            self.db.execute("DROP TABLE lora_eval_samples")
            self.db.execute("DROP TABLE lora_eval_runs")
            self.db.execute("ALTER TABLE lora_samples DROP COLUMN file_sha256")
            self.db.execute("ALTER TABLE lora_samples DROP COLUMN file_size_bytes")
        migrate(self.db)
        (image,) = self.db.execute("SELECT * FROM generated_images")
        self.assertEqual((image["file_state"], image["file_relpath"]), ("unverified", self.train_rel))
        self.assertIsNone(image["file_sha256"])
        self.assertIsNone(image["file_size_bytes"])
        self.assertEqual(self.db.execute("PRAGMA foreign_key_check").fetchall(), [])


def params_for(seed):
    return {
        "version": 1,
        "positive_prompt": "scene",
        "negative_prompt": None,
        "seed": str(seed),
        "width": 1920,
        "height": 1088,
        "steps": 6,
        "cfg_scale": 1.0,
        "lora_weight": None,
        "sampler": None,
        "scheduler": None,
        "runtime": {},
        "source": {},
    }


class ParamsCheck(unittest.TestCase):
    def test_required_keys_and_canonical_seed(self):
        db = self.enterContext(closing(sqlite3.connect(":memory:")))
        db.execute("CREATE TABLE lora_checkpoints(id TEXT PRIMARY KEY)")
        migrate(db)
        columns = {r[1] for r in db.execute("PRAGMA table_info(generated_images)")}
        self.assertTrue({"checkpoint_id", "retry_count"} <= columns)
        self.assertFalse({"recipe_sha256", "retry_of_id", "lora_asset_id"} & columns)

        def insert(gid, params):
            db.execute(
                """INSERT INTO generated_images (id, origin, created_at, model_id, params_json)
                   VALUES (?, 'manual', 'now', 'm', ?)""",
                (gid, json.dumps(params)),
            )

        for seed in (0, LARGE_SEED):
            insert(str(seed), params_for(seed))
        for key in params_for(7):
            params = params_for(7)
            del params[key]
            with self.subTest(missing=key), self.assertRaises(sqlite3.IntegrityError):
                insert(f"no-{key}", params)
        for seed in (None, 7, "", "00", "+7", "-1", "1e2", str(LARGE_SEED + 1)):
            with self.subTest(seed=seed), self.assertRaises(sqlite3.IntegrityError):
                insert(f"bad-{seed}", {**params_for(7), "seed": seed})
        for key, value in (("version", 2), ("width", None), ("steps", 0), ("runtime", [])):
            with self.subTest(key=key, value=value), self.assertRaises(sqlite3.IntegrityError):
                insert(f"invalid-{key}", {**params_for(7), key: value})
