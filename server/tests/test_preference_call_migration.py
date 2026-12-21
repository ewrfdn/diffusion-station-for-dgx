"""Exercise real preference guards and populated 0007 databases on disposable copies."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from server.app.migrations import eval_batch_v1, run_migrations
from server.app.services.training import TrainingService
from server.tests import test_preferences


def _restore_0007(db):
    db.executescript("""
        DROP VIEW preference_current_decisions;
        DROP TABLE preference_annotations;
        DELETE FROM schema_migration WHERE name='0008_preference_calls';
    """)
    eval_batch_v1.create_tables(db)
    eval_batch_v1.install_guards(db)


def _objects(db):
    return db.execute("""
        SELECT name,sql FROM sqlite_master
        WHERE (tbl_name='preference_annotations' AND type IN ('index','trigger') AND name<>'pa_link_model_call')
           OR name='preference_current_decisions'
        ORDER BY name
    """).fetchall()


class PreferenceCallMigrationTest(unittest.TestCase):
    def setUp(self):
        fixture = test_preferences.PreferenceTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.batch()
        fixture.publish(0)
        fixture.publish(1)
        fixture.event(
            fixture.rid, 2, "job_finished", status="failed"
        ).raise_for_status()
        self.fixture = fixture
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def _copy(self, mode):
        path = self.directory / f"{mode}.sqlite3"
        db = self.enterContext(closing(sqlite3.connect(path)))
        self.fixture.db.backup(db)
        db.execute("PRAGMA foreign_keys=ON")
        if mode != "fresh":
            _restore_0007(db)
        with db:
            self._insert(db, 1, "old-human", actor="human", role="decision")
            self._insert(db, 2, "old-model")
        return db, path

    def _call(self, db, call_id, revision, status="succeeded"):
        task_id = f"judge-{call_id}"
        params = {
            "group_id": self.fixture.group["id"], "prompt_item_id": self.fixture.p,
            "expected_revision": revision - 1,
        }
        with db:
            db.execute(
                """INSERT INTO tasks (id,task_type,status,input_dir,output_dir,params_json,created_by,created_at)
                   VALUES (?,'model_review',?,'input','output',?,'admin','now')""",
                (task_id, status, json.dumps(params)),
            )
            db.execute(
                """INSERT INTO llm_calls
                   (id,task_id,model_id,model_key,attempt,status,prefix_hash,latency_ms,started_at,finished_at)
                   VALUES (?,?,7,'judge',1,?,'hash',20,'now','now')""",
                (call_id, task_id, status),
            )
        return {"task_id": task_id, "llm_call_id": call_id, "model_id": 7}

    def _insert(
        self, db, revision, request=None, *, actor="model", role="vote", context=None
    ):
        payload = {"version": 1, "decision": "tie"}
        if context is not None:
            payload["judge_context"] = context
        db.execute(
            """INSERT INTO preference_annotations
               (id,group_id,prompt_item_id,request_id,revision,kind,role,actor_type,actor_ref,
                rubric_version,validate_json,created_at) VALUES (?,?,?,?,?,'pairwise',?,?,'operator','v1',?,'now')""",
            (
                f"vote-{revision}",
                self.fixture.group["id"],
                self.fixture.p,
                request,
                revision,
                role,
                actor,
                json.dumps(payload),
            ),
        )

    def test_new_numbered_and_direct_preserve_votes_checks_and_ownership(self):
        rows = "SELECT rowid,* FROM preference_annotations ORDER BY revision"
        current = "SELECT id FROM preference_current_decisions"
        for mode in ("fresh", "numbered", "direct"):
            with self.subTest(mode=mode):
                db, path = self._copy(mode)
                before, objects = db.execute(rows).fetchall(), _objects(db)
                if mode == "numbered":
                    run_migrations(path)
                elif mode == "direct":
                    TrainingService(path).initialize()
                self.assertEqual(before, db.execute(rows).fetchall())
                self.assertEqual(objects, _objects(db))
                self.assertEqual(db.execute(current).fetchall(), [("vote-1",)])
                context = self._call(db, 42, 3)
                other = self._call(db, 43, 4)
                failed = self._call(db, 44, 3, "failed")
                for value in (None, False, True, 0, -1, 1.0, "3", 2**63):
                    with (
                        self.subTest(value=value),
                        self.assertRaisesRegex(
                            sqlite3.IntegrityError, "pa_request_or_call"
                        ),
                        db,
                    ):
                        self._insert(db, 3, context={"llm_call_id": value})
                for kwargs in (
                    {},
                    {"context": {}},
                    {"context": context, "actor": "human"},
                    {"context": context, "actor": "rule"},
                    {"context": context, "role": "decision"},
                ):
                    with (
                        self.subTest(kwargs=kwargs),
                        self.assertRaisesRegex(
                            sqlite3.IntegrityError, "pa_request_or_call"
                        ),
                        db,
                    ):
                        self._insert(db, 3, **kwargs)
                with (
                    self.assertRaisesRegex(
                        sqlite3.IntegrityError, "cannot replace annotation"
                    ),
                    db,
                ):
                    self._insert(db, 3, "old-human", actor="human")
                for invalid in (
                    {**context, "llm_call_id": 404},
                    {**context, "model_id": 8},
                    {**context, "task_id": other["task_id"]},
                    failed,
                    other,
                ):
                    with (
                        self.subTest(invalid=invalid),
                        self.assertRaisesRegex(sqlite3.IntegrityError, "successful LLM call"),
                        db,
                    ):
                        self._insert(db, 3, context=invalid)
                with db:
                    self._insert(db, 3, context=context)
                    self._insert(db, 4, context=other)
                updated = db.execute(rows).fetchall()
                for _ in range(2):
                    run_migrations(path)
                    TrainingService(path).initialize()
                self.assertEqual(db.execute(rows).fetchall(), updated)
                self.assertEqual(db.execute(current).fetchall(), [("vote-1",)])
                with (
                    self.assertRaisesRegex(
                        sqlite3.IntegrityError, "immutable preference row"
                    ),
                    db,
                ):
                    db.execute(
                        "UPDATE preference_annotations SET request_id='modified'"
                    )
                with (
                    self.assertRaisesRegex(
                        sqlite3.IntegrityError, "delete owning run only"
                    ),
                    db,
                ):
                    db.execute("DELETE FROM preference_annotations")
                with db:
                    db.execute(
                        "DELETE FROM lora_eval_runs WHERE id=?", (self.fixture.rid,)
                    )
                self.assertFalse(db.execute(rows).fetchall())
                self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())

    def test_invalid_legacy_parent_rolls_back_numbered_upgrade(self):
        db, path = self._copy("orphan")
        db.executescript("""
            PRAGMA foreign_keys=OFF;
            DROP TRIGGER preference_annotations_no_update;
            UPDATE preference_annotations SET group_id='missing' WHERE revision=2;
            PRAGMA foreign_keys=ON;
        """)
        before = _objects(db)
        with self.assertRaisesRegex(ValueError, "Foreign key failure"):
            run_migrations(path)
        self.assertEqual(_objects(db), before)
        self.assertFalse(
            db.execute("PRAGMA table_info(preference_annotations_new)").fetchall()
        )
        self.assertEqual(
            db.execute("SELECT count(*) FROM preference_annotations").fetchone(), (2,)
        )
        self.assertFalse(
            db.execute(
                "SELECT 1 FROM schema_migration WHERE name='0008_preference_calls'"
            ).fetchone()
        )
        columns = {
            r[1]: r[3] for r in db.execute("PRAGMA table_info(preference_annotations)")
        }
        self.assertEqual(columns["request_id"], 1)
