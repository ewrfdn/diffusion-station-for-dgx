"""Run with python -m docs.pending_task.generated_images.check_preview from the repo root."""

import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path

from docs.pending_task.generated_images import preview
from server.tests import test_generated_migration
from server.tests.test_evaluations import LARGE_SEED
from server.tests.test_generated_migration import params_for


def load_tests(loader, tests, pattern):
    tests.addTests(loader.loadTestsFromModule(test_generated_migration))
    return tests


class DpoLinkCheck(unittest.TestCase):
    def test_archive_and_retry(self):
        db = self.enterContext(closing(sqlite3.connect(":memory:")))
        db.execute("CREATE TABLE lora_checkpoints(id TEXT PRIMARY KEY)")
        preview.migrate(db)
        db.executescript("""
            CREATE TABLE preference_groups(id TEXT PRIMARY KEY, final_prompt TEXT);
            INSERT INTO preference_groups VALUES ('g','scene'), ('other','different scene');
        """)
        db.executescript(Path(__file__).with_name("dpo.sql").read_text(encoding="utf-8"))

        def request(gid, seed, origin="preference_candidate"):
            db.execute(
                """INSERT INTO generated_images (id,origin,created_at,params_json,model_id)
                   VALUES (?,?,'now',?,'m')""",
                (gid, origin, json.dumps(params_for(seed))),
            )

        request("img", 7, "train_sample")
        db.execute(
            """UPDATE generated_images SET status='succeeded',file_state='available',
                   file_relpath='jobs/j/samples/one.png',file_sha256=?,file_size_bytes=10""",
            ("b" * 64,),
        )
        attach = "INSERT INTO preference_candidates VALUES ('a','g',0,7,'img')"
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute(attach)
        db.execute("UPDATE generated_images SET file_relpath='generated/img/image.png'")
        db.execute(attach)
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("UPDATE generated_images SET file_relpath='generated/other/image.png' WHERE id='img'")
        reused = db.execute("SELECT origin,retry_count FROM generated_images WHERE id='img'").fetchone()
        self.assertEqual(tuple(reused), ("train_sample", 0))
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("UPDATE generated_images SET file_state='purged', file_relpath=NULL")
        request("first", 8)
        request("independent", 8)
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("INSERT INTO preference_candidates VALUES ('b','other',1,8,'first')")
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("INSERT INTO preference_candidates VALUES ('b','g',1,9,'first')")
        db.execute("INSERT INTO preference_candidates VALUES ('b','g',1,8,'first')")
        links = db.execute("""SELECT g.id, g.retry_count, c.group_id FROM generated_images g
                              LEFT JOIN preference_candidates c ON c.generated_image_id=g.id
                              WHERE g.id IN ('first','independent') ORDER BY g.id""")
        self.assertEqual([tuple(r) for r in links], [("first", 0, "g"), ("independent", 0, None)])

        retry = """UPDATE generated_images SET status='pending', retry_count=retry_count+1,
                       started_at=NULL, finished_at=NULL, elapsed_ms=NULL, error_detail=NULL
                   WHERE id='first' AND retry_count=?"""
        for count, terminal in enumerate(("failed", "cancelled")):
            db.execute("""UPDATE generated_images SET status='running', started_at='start' WHERE id='first'""")
            db.execute(
                """UPDATE generated_images SET status=?, finished_at='end', elapsed_ms=12, error_detail='stopped'
                   WHERE id='first'""",
                (terminal,),
            )
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE preference_candidates SET generated_image_id='independent' WHERE id='b'")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute("UPDATE generated_images SET status='pending' WHERE id='first'")
            with self.assertRaises(sqlite3.IntegrityError):
                db.execute(
                    "UPDATE generated_images SET status='pending', retry_count=retry_count+1 WHERE id='first'"
                )
            self.assertEqual(db.execute(retry, (count,)).rowcount, 1)
            self.assertEqual(db.execute(retry, (count,)).rowcount, 0)
            stale = db.execute(
                """UPDATE generated_images SET status='failed' WHERE id='first' AND retry_count=?
                   AND status IN ('pending','running')""",
                (count,),
            )
            self.assertEqual(stale.rowcount, 0)
            row = db.execute("""SELECT g.* FROM preference_candidates c
                                JOIN generated_images g ON g.id=c.generated_image_id WHERE c.id='b'""").fetchone()
            self.assertEqual((row["id"], row["retry_count"], row["status"]), ("first", count + 1, "pending"))
            self.assertEqual(json.loads(row["params_json"]), params_for(8))
            for key in ("error_detail", "started_at", "finished_at", "elapsed_ms"):
                self.assertIsNone(row[key])
            self.assertEqual(db.execute("SELECT count(*) FROM generated_images").fetchone()[0], 3)
        db.execute(
            """UPDATE generated_images SET status='succeeded',file_state='available',
                   file_relpath='generated/first/image.png',file_sha256=?,file_size_bytes=10
               WHERE id='first' AND retry_count=2""",
            ("c" * 64,),
        )
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute(retry, (2,))
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("UPDATE preference_candidates SET generated_image_id='independent' WHERE id='a'")
        request("large", LARGE_SEED)
        db.execute("INSERT INTO preference_candidates VALUES ('c','g',2,?,'large')", (LARGE_SEED,))
        self.assertEqual(db.execute("PRAGMA foreign_key_check").fetchall(), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
