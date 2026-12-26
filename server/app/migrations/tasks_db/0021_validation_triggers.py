"""Legacy prompts are literal and old cache snapshots have no trigger metadata."""


def up(migrator, db):
    for table, column, definition in (
        ("val_prompt_items", "use_trigger", "INTEGER NOT NULL DEFAULT 0 CHECK(use_trigger IN (0,1))"),
        ("feature_caches", "trigger_word", "TEXT"),
        ("lora_eval_samples", "prompt_source_json", "TEXT"),
    ):
        if db.table_exists(table) and column not in {c.name for c in db.get_columns(table)}:
            db.execute_sql(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")
