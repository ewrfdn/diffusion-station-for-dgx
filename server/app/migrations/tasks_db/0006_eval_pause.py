"""Carry execution time and throughput across paused evaluation dispatches."""


def up(migrator, db):
    if not db.table_exists("lora_eval_runs"):
        return
    existing = {column.name for column in db.get_columns("lora_eval_runs")}
    for name, definition in (
        ("resume_count", "INTEGER NOT NULL DEFAULT 0"),
        ("prior_runtime_ms", "INTEGER"),
        ("prior_generated", "INTEGER NOT NULL DEFAULT 0"),
    ):
        if name not in existing:
            db.execute_sql(f"ALTER TABLE lora_eval_runs ADD COLUMN {name} {definition}")
