"""Preserve all published and checkpoint evaluation snapshots while allowing a bare model."""

import sqlite3
from pathlib import Path

from .checkpoint_eval_v1 import rebuild_runs


def needs_rebuild(db: sqlite3.Connection) -> bool:
    row = db.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='lora_eval_runs'").fetchone()
    return row is not None and "lora_eval_runs_base_source" not in row[0]


def upgrade(db: sqlite3.Connection) -> None:
    if needs_rebuild(db):
        rebuild_runs(db, Path(__file__).with_suffix(".sql"))
