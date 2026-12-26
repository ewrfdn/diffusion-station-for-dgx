"""Allow a single DPO original while retaining all existing group snapshots and dependents."""

import re
import sqlite3
from pathlib import Path

_OLD_MINIMUM = re.compile(r"\bitem_count\s*>=\s*2\b", re.IGNORECASE)


def _group_sql(db: sqlite3.Connection) -> str:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='preference_groups'").fetchone()
    return row[0] if row else ""


def needs_rebuild(db: sqlite3.Connection) -> bool:
    return bool(_OLD_MINIMUM.search(_group_sql(db)))


def _rebuild_groups(db: sqlite3.Connection) -> None:
    if not db.in_transaction or db.execute("PRAGMA foreign_keys").fetchone()[0]:
        raise RuntimeError("Preference group replacement requires a transaction with foreign keys disabled")
    # Change only the lower bound, preserving the JSON checks and UNIQUE run ownership.
    definition, count = _OLD_MINIMUM.subn("item_count>=1", _group_sql(db).partition("(")[2])
    if count != 1:
        raise ValueError("Unexpected preference group schema")
    objects = db.execute("""
        SELECT sql FROM sqlite_master WHERE tbl_name='preference_groups'
        AND type IN ('index','trigger') AND sql IS NOT NULL ORDER BY rowid
    """).fetchall()
    db.execute(f"CREATE TABLE preference_groups_new ({definition}")
    fields = "rowid," + ",".join(f'"{row[1]}"' for row in db.execute("PRAGMA table_info(preference_groups)"))
    db.execute(f"INSERT INTO preference_groups_new ({fields}) SELECT {fields} FROM preference_groups")
    if db.execute("""
        SELECT rowid,* FROM preference_groups EXCEPT SELECT rowid,* FROM preference_groups_new LIMIT 1
    """).fetchone():
        raise ValueError("Preference snapshots changed while copying groups")

    # Keep views and triggers on other tables pointed at the final table name.
    legacy = db.execute("PRAGMA legacy_alter_table").fetchone()[0]
    try:
        db.execute("PRAGMA legacy_alter_table=ON")
        db.execute("DROP TABLE preference_groups")
        db.execute("ALTER TABLE preference_groups_new RENAME TO preference_groups")
    finally:
        db.execute(f"PRAGMA legacy_alter_table={legacy}")
    for (statement,) in objects:
        db.execute(statement)
    if db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Foreign key failure after upgrading preference groups")


def upgrade(db: sqlite3.Connection) -> None:
    if needs_rebuild(db):
        _rebuild_groups(db)
    if "type" not in {row[1] for row in db.execute("PRAGMA table_info(lora_eval_runs)")}:
        return
    guard = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='eval_type_check'").fetchone()
    if guard and "NOT BETWEEN 1 AND 32" not in guard[0]:
        db.execute("DROP TRIGGER eval_type_check")
    db.execute(Path(__file__).with_name("type_check.sql").read_text(encoding="utf-8"))
