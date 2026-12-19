"""Verify ordinary evaluation scores on fresh and upgraded SQLite databases."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from server.app.migrations import run_migrations
from server.app.services.training import TrainingService
from server.tests import test_sample_images


class EvalQualityMigrationTest(unittest.TestCase):
    def test_review_survives_upgrade_and_score_checks_match_new_databases(self):
        fixture = test_sample_images.SampleImagesTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        sample_id, _ = fixture.evaluation()
        with fixture.db:
            fixture.db.execute(
                "UPDATE lora_eval_samples SET verdict='pass', review_note='OK' WHERE id=?", (sample_id,)
            )

        directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for mode in ("new", "numbered", "direct"):
            path = directory / f"{mode}.sqlite3"
            with self.subTest(mode=mode), closing(sqlite3.connect(path)) as db:
                fixture.db.backup(db)
                if mode != "new":
                    db.executescript("""
                        ALTER TABLE lora_eval_samples DROP COLUMN validate_json;
                        DELETE FROM schema_migration WHERE name='0005_eval_quality_score';
                    """)
                    if mode == "direct":
                        TrainingService(path).initialize()
                    else:
                        run_migrations(path)
                review = "SELECT verdict,review_note,validate_json FROM lora_eval_samples WHERE id=?"
                self.assertEqual(db.execute(review, (sample_id,)).fetchone(), ("pass", "OK", None))
                self.assertNotIn("validate_json", {r[1] for r in db.execute("PRAGMA table_info(lora_samples)")})

                update = "UPDATE lora_eval_samples SET validate_json=? WHERE id=?"
                for invalid in (
                    "invalid", "[]", "{}", '{"version":true}', '{"version":2}',
                    *(json.dumps({"version": 1, "quality_score": score}) for score in (-1, 101, 0.5, True, "90")),
                ):
                    with self.subTest(invalid=invalid), self.assertRaises(sqlite3.IntegrityError), db:
                        db.execute(update, (invalid, sample_id))
                with self.assertRaises(sqlite3.IntegrityError), db:
                    db.execute(
                        """UPDATE lora_eval_samples SET validate_json='{"version":1,"quality_score":1}'
                           WHERE status <> 'succeeded'"""
                    )
                with db:
                    for value in ({"version": 1}, {"version": 1, "quality_score": None}):
                        db.execute(update, (json.dumps(value), sample_id))
                    for score in (0, 100):
                        saved = json.dumps({"version": 1, "quality_score": score, "extra": "retained"})
                        db.execute(update, (saved, sample_id))
                run_migrations(path)
                TrainingService(path).initialize()
                self.assertEqual(db.execute(review, (sample_id,)).fetchone(), ("pass", "OK", saved))
                self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
