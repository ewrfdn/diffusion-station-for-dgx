"""Upgrade only the insert guards, preserving existing random runs and frozen plans."""

import sqlite3
from pathlib import Path


def upgrade(db: sqlite3.Connection) -> None:
    if "type" not in {row[1] for row in db.execute("PRAGMA table_info(lora_eval_runs)")}:
        return
    for name in ("eval_type_check", "pg_snapshot"):
        if name == "pg_snapshot" and not db.execute("PRAGMA table_info(preference_groups)").fetchone():
            continue
        current = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name=?", (name,)).fetchone()
        if current and "'fixed'" in current[0]:
            continue
        # Both bootstrap and numbered upgrades own a transaction. Keep DDL in it.
        statement = Path(__file__).with_name(name + ".sql").read_text(encoding="utf-8")
        db.execute(f"DROP TRIGGER IF EXISTS {name}")
        db.execute(statement)
