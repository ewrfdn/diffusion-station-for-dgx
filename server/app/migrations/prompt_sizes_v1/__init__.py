"""Bind candidate dimensions to the immutable size of their owning prompt."""

import sqlite3
from pathlib import Path


def upgrade_items(db: sqlite3.Connection) -> None:
    # The presence of the column fences the one-time backfill, including on
    # direct service bootstrap. Never convert new auto rows on a later restart.
    columns = {row[1] for row in db.execute("PRAGMA table_info(val_prompt_items)")}
    if columns and "aspect_ratio" not in columns:
        db.execute("ALTER TABLE val_prompt_items ADD COLUMN aspect_ratio TEXT NOT NULL DEFAULT 'auto'")
        db.execute("UPDATE val_prompt_items SET aspect_ratio='16:9' WHERE mode='t2i'")


def upgrade(db: sqlite3.Connection) -> None:
    guard = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='pc_input'").fetchone()
    if guard and "$.prompt_sizes" not in guard[0]:
        db.execute("DROP TRIGGER pc_input")
        db.execute(Path(__file__).with_name("pc_input.sql").read_text(encoding="utf-8"))
