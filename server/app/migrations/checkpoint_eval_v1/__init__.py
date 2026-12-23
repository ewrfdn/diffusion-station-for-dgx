"""Allow evaluation snapshots to use an unpublished checkpoint without publishing it."""

import sqlite3
from pathlib import Path

from .guards import CHECKPOINT_GUARDS


def needs_rebuild(db: sqlite3.Connection) -> bool:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='lora_eval_runs'").fetchone()
    return row is not None and "lora_eval_runs_checkpoint_source" not in row[0]


def rebuild_runs(db: sqlite3.Connection, schema: Path) -> None:
    if not db.in_transaction or db.execute("PRAGMA foreign_keys").fetchone()[0]:
        raise RuntimeError("Evaluation table replacement requires a transaction with foreign keys disabled")
    objects = db.execute("""
        SELECT sql FROM sqlite_master WHERE tbl_name='lora_eval_runs'
        AND type IN ('index','trigger') AND sql IS NOT NULL ORDER BY rowid
    """).fetchall()
    db.execute(schema.read_text(encoding="utf-8"))
    # Older installations appended retry_count and type via ALTER TABLE.
    columns = [r[1] for r in db.execute("PRAGMA table_info(lora_eval_runs)")]
    target = {r[1] for r in db.execute("PRAGMA table_info(lora_eval_runs_new)")}
    if not (target - {"type", "retry_count"} <= set(columns) <= target):
        raise ValueError("Unexpected evaluation columns, refusing to discard data")
    fields = "rowid," + ",".join(f'"{column}"' for column in columns)
    db.execute(f"INSERT INTO lora_eval_runs_new ({fields}) SELECT {fields} FROM lora_eval_runs")
    if db.execute(f"""
        SELECT {fields} FROM lora_eval_runs EXCEPT SELECT {fields} FROM lora_eval_runs_new LIMIT 1
    """).fetchone():
        raise ValueError("Evaluation snapshots changed while copying rows")

    # Views and triggers on other tables must keep pointing at lora_eval_runs,
    # even in the interval between DROP and RENAME.
    legacy = db.execute("PRAGMA legacy_alter_table").fetchone()[0]
    try:
        db.execute("PRAGMA legacy_alter_table=ON")
        db.execute("DROP TABLE lora_eval_runs")
        db.execute("ALTER TABLE lora_eval_runs_new RENAME TO lora_eval_runs")
    finally:
        db.execute(f"PRAGMA legacy_alter_table={legacy}")
    for (statement,) in objects:
        db.execute(statement)
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Foreign key failure after upgrading evaluation snapshots")


def upgrade(db: sqlite3.Connection) -> None:
    if needs_rebuild(db):
        rebuild_runs(db, Path(__file__).with_name("new_runs.sql"))
    # 0003 creates this guard on preference_groups, outside the rebuilt table.
    # Partial databases install it later, when the training service initializes.
    guard = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='pg_snapshot'").fetchone()
    if guard and "$.request.checkpoint_id" not in guard[0]:
        db.execute("DROP TRIGGER pg_snapshot")
        db.execute(Path(__file__).with_name("pg_snapshot.sql").read_text(encoding="utf-8"))
    if (
        db.execute("""
        SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('lora_eval_runs','lora_checkpoints')
    """).fetchone()[0]
        == 2
    ):
        for statement in CHECKPOINT_GUARDS:
            db.execute(statement)
