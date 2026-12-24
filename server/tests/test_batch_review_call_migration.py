"""Exercise 0013 on real group snapshots without starting a batch worker."""

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

from server.app.migrations import preference_calls_v1, run_migrations
from server.app.services import lora_eval_runs
from server.app.services.llm_calls import LlmCallService
from server.app.services.training import TrainingService
from server.app.utils.errors import ServiceError
from server.tests.test_preferences import PreferenceFixture


class BatchReviewCallMigrationTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch()
        for index in range(4):
            self.publish(index)
        self.event(self.rid, 1, "job_finished", status="succeeded").raise_for_status()
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.group_id = self.group["id"]
        self.order = {p: [c["id"] for c in self.candidates(p)["items"]] for p in (self.p, self.q)}

    def copy(self, mode):
        path = self.directory / f"{mode}.sqlite3"
        db = self.enterContext(closing(sqlite3.connect(path)))
        self.db.backup(db)
        db.execute("PRAGMA foreign_keys=ON")
        if mode != "fresh":
            db.executescript("""
                DROP TRIGGER pa_link_model_call;
                DROP TRIGGER pg_keep_active_reviews;
                DROP TRIGGER pg_delete_review_tasks;
                DELETE FROM schema_migration WHERE name='0013_batch_review_calls';
            """)
            preference_calls_v1.upgrade(db)
            for _ in range(2):
                if mode == "numbered":
                    run_migrations(path)
                else:
                    TrainingService(path).initialize()
        params = {
            "batch": True, "group_id": self.group_id, "model_id": 7, "model_key": "judge",
            "model_name": "Provider · Display name", "template_id": None,
            "kind": "pairwise", "rubric_version": "v1",
            "snapshot": {
                "template_sha256": "hash", "template_name": "DPO", "template_id": None, "template_version": "hands-v1",
            },
            "items": [
                {"prompt_item_id": p, "prompt_index": i, "display_order": self.order[p], "expected_revision": 0}
                for i, p in enumerate((self.p, self.q))
            ],
        }
        summary = {"items": [
            {"attempts": 2, "call_ids": [1, 3]},
            {"attempts": 1, "call_ids": [2]},
        ]}
        with db:
            db.execute(
                """INSERT INTO tasks (id,task_type,status,input_dir,output_dir,params_json,summary_json,created_by,created_at)
                   VALUES ('batch','model_review','running','input','output',?,?,'admin','2026-12-24T00:00:00Z')""",
                (json.dumps(params), json.dumps(summary)),
            )
            db.executemany(
                """INSERT INTO llm_calls (id,task_id,model_id,model_key,attempt,status,prefix_hash,started_at,finished_at)
                   VALUES (?,'batch',7,'judge',?,?,'hash','2026-12-24T00:00:00Z','2026-12-24T00:00:00Z')""",
                [(1, 1, "failed"), (2, 1, "succeeded"), (3, 2, "succeeded")],
            )
        return db, path

    def vote(self, db, *, prompt=None, revision=1, **changes):
        p = prompt or self.p
        payload = {
            "version": 1, "decision": "tie", "display_order": self.order[p],
            "judge_context": {
                "llm_call_id": 3, "task_id": "batch", "model_id": 7, "model_key": "judge",
                "template_id": None, "template_sha256": "hash", "template_version": "hands-v1", **changes,
            },
        }
        db.execute(
            """INSERT INTO preference_annotations
               (id,group_id,prompt_item_id,revision,kind,role,actor_type,actor_ref,rubric_version,validate_json,created_at)
               VALUES (?,?,?,?,'pairwise','vote','model','judge','v1',?,'now')""",
            (p + str(revision), self.group_id, p, revision, json.dumps(payload)),
        )

    def test_numbered_and_direct_installation_link_each_attempt_to_its_prompt(self):
        for mode in ("fresh", "numbered", "direct"):
            with self.subTest(mode=mode):
                db, path = self.copy(mode)
                for invalid in (
                    {"llm_call_id": 1}, {"llm_call_id": 2}, {"template_id": 12}, {"template_sha256": "stale"},
                    {"model_id": 8}, {"model_key": "other"},
                ):
                    with self.subTest(invalid=invalid), self.assertRaisesRegex(sqlite3.IntegrityError, "successful"), db:
                        self.vote(db, **invalid)
                with db:
                    self.vote(db)
                    self.vote(db, prompt=self.q, llm_call_id=2)
                log = LlmCallService(path)
                for receipts in (log.list_calls("batch")[0], log.explore_calls().items):
                    self.assertEqual(
                        [(r.id, r.item_rel_path, r.attempt) for r in receipts],
                        [(3, self.p, 2), (2, self.q, 1), (1, self.p, 1)],
                    )
                self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())

    def test_prevent_misaligned_items_stale_attempts_and_reused_receipts(self):
        db, _ = self.copy("fresh")
        for column, path, value in (
            ("params_json", "$.items[0].prompt_index", 1),
            ("params_json", "$.items[0].expected_revision", 1),
            ("params_json", "$.items[0].display_order", self.order[self.p][::-1]),
            ("params_json", "$.items[1].prompt_item_id", self.p),
            ("params_json", "$.kind", "rewards"),
            ("params_json", "$.rubric_version", "v2"),
            ("params_json", "$.model_id", 8),
            ("params_json", "$.model_key", "another"),
            ("params_json", "$.template_id", 17),
            ("params_json", "$.snapshot.template_id", 17),
            ("params_json", "$.snapshot.template_version", "other"),
            ("params_json", "$.snapshot.template_sha256", "other"),
            ("summary_json", "$.items[0].attempts", 1),
            ("summary_json", "$.items[0].call_ids", [3, 1]),
            ("summary_json", "$.items[1].call_ids", [2, 3]),
        ):
            with self.subTest(path=path), self.assertRaisesRegex(sqlite3.IntegrityError, "successful"), db:
                db.execute(f"UPDATE tasks SET {column}=json_set({column},?,json(?)) WHERE id='batch'",
                           (path, json.dumps(value)))
                self.vote(db)
        with db:
            self.vote(db)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "successful"), db:
            db.execute("UPDATE tasks SET params_json=json_set(params_json,'$.items[0].expected_revision',1)")
            self.vote(db, revision=2)

    def test_direct_deletion_protects_queued_running_and_paused_then_cascades(self):
        db, path = self.copy("numbered")
        repo = TrainingService(path)
        for status in ("pending", "running"):
            for paused in (0, 1):
                with db:
                    db.execute("UPDATE tasks SET status=?,pause_requested=?", (status, paused))
                with self.assertRaises(ServiceError) as caught:
                    lora_eval_runs.delete_run(repo, self.rid, group_id=self.group_id)
                self.assertEqual(caught.exception.status_code, 409)
                with self.assertRaisesRegex(sqlite3.IntegrityError, "active model review"), db:
                    db.execute("DELETE FROM lora_eval_runs WHERE id=?", (self.rid,))
        with db:
            self.vote(db)
            db.execute("UPDATE tasks SET status='failed',pause_requested=0")
            db.execute("DELETE FROM lora_eval_runs WHERE id=?", (self.rid,))
        for table in ("tasks", "llm_calls", "preference_annotations", "preference_groups"):
            self.assertFalse(db.execute(f"SELECT 1 FROM {table}").fetchone())
        self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
