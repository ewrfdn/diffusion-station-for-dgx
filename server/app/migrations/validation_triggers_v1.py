"""Install validation trigger metadata without rewriting existing prompt snapshots."""

import sqlite3

_FIELDS = (
    ("val_prompt_items", "use_trigger", "INTEGER NOT NULL DEFAULT 0 CHECK(use_trigger IN (0,1))"),
    ("feature_caches", "trigger_word", "TEXT"),
    ("lora_eval_samples", "prompt_source_json", "TEXT"),
)


def upgrade(db: sqlite3.Connection) -> None:
    """Use the same defaults and source guard for numbered upgrades and service bootstrap."""
    for table, column, definition in _FIELDS:
        fields = {row[1] for row in db.execute(f'PRAGMA table_info("{table}")')}
        if not fields:
            continue
        if column not in fields:
            # A legacy cache has unknown provenance (NULL). An explicitly unprefixed
            # new cache uses an empty string. Never infer a trigger from prompt text.
            db.execute(f'ALTER TABLE "{table}" ADD COLUMN "{column}" {definition}')
        if table == "lora_eval_samples":
            db.execute("""
                CREATE TRIGGER IF NOT EXISTS lora_eval_samples_keep_source
                BEFORE UPDATE OF prompt_source_json ON lora_eval_samples
                BEGIN
                    SELECT RAISE(ABORT, 'immutable evaluation source');
                END;
            """)
