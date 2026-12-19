"""Exercise 0004 against actual asset evaluations, rounds, samples and preference groups."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from server.app.migrations import checkpoint_eval_v1, run_migrations
from server.app.services.training import TrainingService
from server.tests import test_preferences
from server.tests.test_generated_migration import MIGRATIONS, restore_asset_only_schema


def _rows(db):
    tables = (
        "lora_eval_runs",
        "lora_eval_samples",
        "preference_groups",
        "preference_candidates",
        "generation_rounds",
        "generation_round_items",
        "generated_images",
    )
    return {name: db.execute(f"SELECT rowid,* FROM {name} ORDER BY rowid").fetchall() for name in tables}


def _insert(db, table, row):
    fields = ",".join(row)
    values = ",".join("?" for _ in row)
    db.execute(f"INSERT INTO {table} ({fields}) VALUES ({values})", tuple(row.values()))


def _native_run(asset_run, run_id="test_ckpt"):
    snapshot = dict(
        json.loads(asset_run["asset_snapshot_json"]),
        source_type="checkpoint",
        id="ck0",
        source_checkpoint_id="ck0",
        source_job_id="train_old",
        step=0,
        rank=32,
        alpha=16.0,
        source_sha256="a" * 64,
    )
    return dict(
        asset_run,
        id=run_id,
        lora_asset_id=None,
        asset_snapshot_json=json.dumps(snapshot),
        lora_sha256=snapshot["source_sha256"],
    )


class CheckpointEvaluationMigrationTest(unittest.TestCase):
    def setUp(self):
        fixture = test_preferences.PreferenceTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.batch()
        fixture.post_runs(type="evaluation", group_type=None, images_per_prompt=1)
        self.path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "copy.sqlite3"
        db = self.db = self.enterContext(closing(sqlite3.connect(self.path)))
        fixture.db.backup(db)
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute(
                """INSERT INTO lora_checkpoints
                (id,job_id,step,epoch,file_path,file_size_bytes,sha256,created_at)
                VALUES ('ck0','train_old',0,0,'step_000000.safetensors',100,?,'now')""",
                ("a" * 64,),
            )

    def test_replace_preserves_dependents_and_rolls_back_after_late_failure(self):
        db = self.db
        objects = db.execute("""
            SELECT name,sql FROM sqlite_master WHERE tbl_name='lora_eval_runs'
            AND type IN ('trigger','index') ORDER BY name
        """).fetchall()
        restore_asset_only_schema(db)
        self.assertTrue(checkpoint_eval_v1.needs_rebuild(db))
        before = _rows(db)
        self.assertTrue(all(before.values()))
        # Fail the post-copy FK check, after the original table was dropped.
        db.execute("PRAGMA foreign_keys=OFF")
        with db:
            db.execute("CREATE TABLE orphan(run_id TEXT REFERENCES lora_eval_runs(id))")
            db.execute("INSERT INTO orphan VALUES ('missing')")
        db.execute("PRAGMA foreign_keys=ON")
        with self.assertRaisesRegex(ValueError, "Foreign key failure"):
            run_migrations(self.path)
        self.assertTrue(checkpoint_eval_v1.needs_rebuild(db))
        self.assertEqual(_rows(db), before)
        self.assertFalse(db.execute("PRAGMA table_info(lora_eval_runs_new)").fetchall())
        self.assertEqual(db.execute("SELECT name FROM schema_migration ORDER BY name").fetchall(), MIGRATIONS[:3])
        db.execute("DROP TABLE orphan")
        before["lora_eval_runs"] = [(*row, 0, None, 0) for row in before["lora_eval_runs"]]

        for _ in range(2):
            run_migrations(self.path)
            TrainingService(self.path).initialize()
            self.assertFalse(checkpoint_eval_v1.needs_rebuild(db))
            self.assertEqual(db.execute("SELECT name FROM schema_migration ORDER BY name").fetchall(), MIGRATIONS)
            self.assertEqual(_rows(db), before)
            self.assertEqual(
                db.execute("""
                    SELECT name,sql FROM sqlite_master WHERE tbl_name='lora_eval_runs'
                    AND type IN ('trigger','index') ORDER BY name
                """).fetchall(),
                objects,
            )
            self.assertTrue(db.execute("SELECT * FROM preference_group_progress").fetchall())
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
            self.assertEqual(db.execute("PRAGMA integrity_check").fetchone(), ("ok",))

    def test_checkpoint_source_constraints_and_restart(self):
        db = self.db
        restore_asset_only_schema(db)
        # Direct initialization without the migration runner is supported too.
        TrainingService(self.path).initialize()
        db.row_factory = sqlite3.Row
        old = dict(db.execute("SELECT * FROM lora_eval_runs WHERE type='evaluation'").fetchone())
        row = _native_run(old)
        snapshot = json.loads(row["asset_snapshot_json"])
        for patch in (
            {"val_cache_id": None},
            {"lora_sha256": "b" * 64},
            {"asset_snapshot_json": old["asset_snapshot_json"]},
            {"asset_snapshot_json": json.dumps(dict(snapshot, source_checkpoint_id="other"))},
            {"asset_snapshot_json": json.dumps(dict(snapshot, source_job_id=None))},
            {"asset_snapshot_json": json.dumps(dict(snapshot, source_job_id="other"))},
            {"asset_snapshot_json": json.dumps(dict(snapshot, source_sha256="x" * 64))},
            {"asset_snapshot_json": json.dumps(dict(snapshot, step=1))},
            {"asset_snapshot_json": json.dumps(dict(snapshot, rank=0))},
            {"asset_snapshot_json": json.dumps(dict(snapshot, alpha=None))},
            {"asset_snapshot_json": json.dumps(dict(snapshot, alpha=-1))},
        ):
            with self.subTest(fields=list(patch)), self.assertRaises(sqlite3.IntegrityError), db:
                _insert(db, "lora_eval_runs", row | patch)
        with db:
            _insert(db, "lora_eval_runs", row)
        with self.assertRaises(sqlite3.IntegrityError), db:
            db.execute("UPDATE lora_eval_runs SET lora_asset_id=NULL WHERE id=?", (old["id"],))
        with self.assertRaises(sqlite3.IntegrityError), db:
            db.execute("UPDATE lora_eval_runs SET val_cache_id=NULL WHERE id='test_ckpt'")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable evaluation settings"), db:
            db.execute("UPDATE lora_eval_runs SET runtime_json='{}' WHERE id='test_ckpt'")
        for _ in range(2):
            run_migrations(self.path)
            TrainingService(self.path).initialize()
            self.assertEqual(db.execute("SELECT published_once FROM lora_checkpoints WHERE id='ck0'").fetchone()[0], 0)
            self.assertEqual(db.execute("SELECT COUNT(*) FROM lora_assets").fetchone()[0], 1)
            self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())

    def test_active_sources_survive_overwrites_until_last_run_finishes(self):
        db = self.db
        db.row_factory = sqlite3.Row
        old = dict(db.execute("SELECT * FROM lora_eval_runs WHERE type='evaluation'").fetchone())
        with db:
            _insert(db, "lora_eval_runs", _native_run(old))
            _insert(db, "lora_eval_runs", _native_run(old, "other_run") | {"status": "running"})
            db.execute("UPDATE lora_eval_runs SET status='failed' WHERE id='test_ckpt'")
            db.execute("INSERT OR REPLACE INTO lora_checkpoints SELECT * FROM lora_checkpoints")
            db.execute(
                """INSERT INTO lora_checkpoints
                (id,job_id,step,epoch,file_path,file_size_bytes,sha256,created_at)
                VALUES ('ck1','train_old',1,0,'step_000001.safetensors',100,?,'now')""",
                ("b" * 64,),
            )
        for sql in (
            "UPDATE lora_checkpoints SET is_pruned=1 WHERE id='ck0'",
            "UPDATE lora_checkpoints SET file_path='new' WHERE id='ck0'",
            "UPDATE lora_checkpoints SET sha256='changed' WHERE id='ck0'",
            "DELETE FROM lora_checkpoints WHERE id='ck0'",
            "UPDATE OR REPLACE lora_checkpoints SET step=0 WHERE id='ck1'",
            """INSERT OR REPLACE INTO lora_checkpoints
               (id,job_id,step,epoch,file_path,file_size_bytes,sha256,created_at)
               VALUES ('other','train_old',0,0,'other',10,'new','now')""",
        ):
            with self.subTest(sql=sql), self.assertRaisesRegex(sqlite3.IntegrityError, "active evaluation"), db:
                db.execute(sql)
        with db:
            db.execute("UPDATE lora_eval_runs SET status='cancelled' WHERE id='other_run'")
            db.execute("UPDATE lora_eval_runs SET status='queued' WHERE id='test_ckpt'")
            db.execute("UPDATE lora_eval_runs SET status='failed' WHERE id='test_ckpt'")
            db.execute("UPDATE lora_checkpoints SET is_pruned=1 WHERE id='ck0'")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "no longer available"), db:
            db.execute("UPDATE lora_eval_runs SET status='queued' WHERE id='test_ckpt'")
        with db:
            db.execute("UPDATE lora_checkpoints SET is_pruned=0,sha256=? WHERE id='ck0'", ("b" * 64,))
        with self.assertRaisesRegex(sqlite3.IntegrityError, "no longer available"), db:
            db.execute("UPDATE lora_eval_runs SET status='queued' WHERE id='test_ckpt'")
        with db:
            db.execute("DELETE FROM lora_checkpoints WHERE id='ck0'")
        self.assertIsNotNone(db.execute("SELECT id FROM lora_eval_runs WHERE id='test_ckpt'").fetchone())

    def test_publication_can_still_protect_an_active_source(self):
        db = self.db
        db.row_factory = sqlite3.Row
        old = dict(db.execute("SELECT * FROM lora_eval_runs WHERE type='evaluation'").fetchone())
        asset = dict(db.execute("SELECT * FROM lora_assets").fetchone())
        with db:
            _insert(db, "lora_eval_runs", _native_run(old))
            _insert(db, "lora_assets", dict(asset, id="published", file_path="published", source_checkpoint_id="ck0"))
            db.execute("UPDATE lora_eval_runs SET status='succeeded' WHERE id='test_ckpt'")
        self.assertEqual(db.execute("SELECT published_once FROM lora_checkpoints WHERE id='ck0'").fetchone()[0], 1)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "published checkpoint"), db:
            db.execute("DELETE FROM lora_checkpoints WHERE id='ck0'")

    def test_batch_guard_checks_identity_and_frozen_inputs(self):
        db = self.db
        db.row_factory = sqlite3.Row
        row = dict(db.execute("SELECT * FROM lora_eval_runs WHERE type='batch'").fetchone())
        group = dict(db.execute("SELECT * FROM preference_groups").fetchone())
        params = json.loads(group["params_json"])
        row = _native_run(row, "batch_ckpt")
        snapshot = json.loads(row["asset_snapshot_json"])
        runtime = json.loads(row["runtime_json"])
        group.update(id="group_ckpt", run_id=row["id"])
        params["request"].update(checkpoint_id=snapshot["id"], lora_asset_id=None)
        params["run"].update(id=row["id"], lora_asset_id=None, asset_snapshot=snapshot, lora_sha256=row["lora_sha256"])
        with db:
            _insert(db, "lora_eval_runs", row)
        for key, field, value in (
            ("request", "checkpoint_id", "other"),
            ("request", "lora_asset_id", "lora_test"),
            ("run", "lora_asset_id", "lora_test"),
            ("run", "asset_snapshot", dict(snapshot, source_sha256="b" * 64)),
            ("run", "runtime", dict(runtime, model_id="other")),
        ):
            bad = deepcopy(params)
            bad[key][field] = value
            with (
                self.subTest(key=key, field=field),
                self.assertRaisesRegex(sqlite3.IntegrityError, "invalid group"),
                db,
            ):
                _insert(db, "preference_groups", dict(group, params_json=json.dumps(bad)))
        with db:
            _insert(db, "preference_groups", dict(group, params_json=json.dumps(params)))
        self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
