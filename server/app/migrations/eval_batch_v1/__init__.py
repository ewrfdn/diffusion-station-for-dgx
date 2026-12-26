"""Frozen batch schema shared by migration 0003 and fresh training databases."""

import sqlite3
from pathlib import Path

from . import single_image


def _apply(db: sqlite3.Connection, filename: str) -> None:
    # executescript would commit the caller's transaction before executing the DDL.
    statement = ""
    for line in Path(__file__).with_name(filename).read_text(encoding="utf-8").splitlines(True):
        statement += line
        if sqlite3.complete_statement(statement):
            db.execute(statement)
            statement = ""
    if statement.strip():
        raise ValueError(f"Incomplete SQL statement in {filename}")


def create_tables(db: sqlite3.Connection) -> None:
    """Install the JSON checks before Peewee's CREATE TABLE IF NOT EXISTS."""
    _apply(db, "tables.sql")


def install_guards(db: sqlite3.Connection) -> None:
    if "type" not in {row[1] for row in db.execute("PRAGMA table_info(lora_eval_runs)")}:
        db.execute("""
            ALTER TABLE lora_eval_runs ADD COLUMN type TEXT NOT NULL DEFAULT 'evaluation'
                CHECK(type IN ('evaluation','batch'))
        """)
    single_image.upgrade(db)
    _apply(db, "guards.sql")
    install_annotation_guard(db)


def install_annotation_guard(db: sqlite3.Connection) -> None:
    _apply(db, "repairs.sql")
    existing = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='pa_check'").fetchone()
    if existing and "preference_review_candidates" not in existing[0]:
        db.execute("DROP TRIGGER pa_check")
    _apply(db, "annotation_guard.sql")
