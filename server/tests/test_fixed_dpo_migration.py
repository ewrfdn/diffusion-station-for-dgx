"""Exercise the SQLite seed guards independently of HTTP request validation."""

import json
import sqlite3
from contextlib import closing
from copy import deepcopy
from pathlib import Path

from server.app import migrations
from server.app.services.training import TrainingService
from server.tests.test_preferences import PreferenceFixture

MIGRATION = "0022_fixed_dpo_seed"
MAX_SEED = str(2**63 - 1)


def _insert(db, table, row):
    fields = ",".join(row)
    placeholders = ",".join("?" for _ in row)
    db.execute(f"INSERT INTO {table} ({fields}) VALUES ({placeholders})", tuple(row.values()))


def _restore_random_only(db):
    root = Path(migrations.__file__).parent
    with db:
        db.execute("BEGIN")
        db.execute("DROP TRIGGER eval_type_check")
        db.execute("DROP TRIGGER pg_snapshot")
        for sql in ("eval_batch_v1/type_check.sql", "checkpoint_eval_v1/pg_snapshot.sql"):
            db.execute((root / sql).read_text(encoding="utf-8"))
        db.execute("DELETE FROM schema_migration WHERE name=?", (MIGRATION,))


def _snapshot(db):
    return {name: db.execute(f"SELECT rowid,* FROM {name} ORDER BY rowid").fetchall() for name in (
        "lora_eval_runs", "preference_groups", "preference_candidates", "generated_images", "generation_round_items",
    )}


class FixedDpoMigrationTest(PreferenceFixture):
    def setUp(self):
        super().setUp()
        self.batch()
        self.original = dict(self.db.execute("SELECT * FROM lora_eval_runs WHERE id=?", (self.rid,)).fetchone())
        self.frozen = dict(self.db.execute("SELECT * FROM preference_groups WHERE run_id=?", (self.rid,)).fetchone())

    def fixed_rows(self, seed=MAX_SEED):
        runtime = dict(json.loads(self.original["runtime_json"]), images_per_prompt=1, seed_mode="fixed", seed=seed)
        run = dict(self.original, id="eval_fixed", status="queued", runtime_json=json.dumps(runtime))
        params = json.loads(self.frozen["params_json"])
        params["request"].update(images_per_prompt=1, seed_mode="fixed", seed=seed)
        params["run"].update(id=run["id"], runtime=runtime)
        for prompt in params["prompts"]:
            prompt["seeds"] = [seed]
        group = dict(self.frozen, id="pg_fixed", run_id=run["id"], item_count=len(params["prompts"]),
                     params_json=json.dumps(params))
        return run, group

    def test_numbered_upgrade_and_direct_initialization_keep_existing_random_snapshots(self):
        run, group = self.fixed_rows()
        for mode in ("numbered", "direct"):
            path = self.root / f"{mode}.sqlite3"
            with self.subTest(mode=mode), closing(sqlite3.connect(path)) as db:
                self.db.backup(db)
                db.execute("PRAGMA foreign_keys=ON")
                _restore_random_only(db)
                before = _snapshot(db)
                self.assertTrue(all(before.values()))
                with self.assertRaisesRegex(sqlite3.IntegrityError, "invalid images_per_prompt"), db:
                    _insert(db, "lora_eval_runs", run)
                for _ in range(2):
                    if mode == "numbered":
                        migrations.run_migrations(path)
                        self.assertTrue(db.execute("SELECT 1 FROM schema_migration WHERE name=?", (MIGRATION,)).fetchone())
                    else:
                        TrainingService(path).initialize()
                    self.assertEqual(_snapshot(db), before)
                    _insert(db, "lora_eval_runs", run)
                    _insert(db, "preference_groups", group)
                    self.assertFalse(db.execute("PRAGMA foreign_key_check").fetchall())
                    db.rollback()

    def test_new_database_checks_mode_count_and_canonical_63_bit_seed(self):
        run, _ = self.fixed_rows()
        runtime = json.loads(run["runtime_json"])
        for changes in (
            {"images_per_prompt": 2}, {"images_per_prompt": True}, {"seed_mode": "cached"},
            {"seed_mode": "random"}, {"seed_mode": None},
            *({"seed": seed} for seed in (None, 1, True, "", "-1", "+1", "01", "1.0", "1e2", " 2", str(2**63))),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(sqlite3.IntegrityError, "batch seed"), self.db:
                _insert(self.db, "lora_eval_runs", dict(run, runtime_json=json.dumps(runtime | changes)))
        for seed in ("0", MAX_SEED):
            with self.subTest(seed=seed):
                run, group = self.fixed_rows(seed)
                _insert(self.db, "lora_eval_runs", run)
                _insert(self.db, "preference_groups", group)
                self.db.rollback()

    def test_fixed_group_checks_both_prompts_and_retains_immutable_source_and_cache_seeds(self):
        run, group = self.fixed_rows("7")
        params = json.loads(group["params_json"])
        with self.db:
            _insert(self.db, "lora_eval_runs", run)
        for path, value in (
            (("request", "seed_mode"), "random"), (("request", "seed"), "8"), (("request", "seed"), 7),
            (("request", "images_per_prompt"), 2), (("request", "checkpoint_id"), "unexpected"),
            (("run", "runtime", "seed_mode"), "random"), (("run", "runtime", "seed"), "8"),
            (("run", "asset_snapshot", "id"), "unexpected"),
            (("prompts", 0, "seeds"), ["8"]), (("prompts", 1, "seeds"), ["7", "8"]),
            (("prompts", 1, "seeds"), ["8"]), (("prompts", 1, "seeds"), [7]),
            (("prompts", 1, "cache_seed"), "8"),
        ):
            changed = deepcopy(params)
            target = changed
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path, value=value), self.assertRaises(sqlite3.IntegrityError), self.db:
                _insert(self.db, "preference_groups", dict(group, params_json=json.dumps(changed)))
        with self.db:
            _insert(self.db, "preference_groups", group)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable evaluation settings"), self.db:
            self.db.execute("UPDATE lora_eval_runs SET runtime_json='{}' WHERE id='eval_fixed'")
        with self.assertRaisesRegex(sqlite3.IntegrityError, "immutable preference row"), self.db:
            self.db.execute("UPDATE preference_groups SET params_json='{}' WHERE id='pg_fixed'")
