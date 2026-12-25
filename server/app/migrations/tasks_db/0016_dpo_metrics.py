"""Optional Flow-DPO diagnostics, keyed by the existing job/step metric row."""


def up(migrator, db):
    if "train_metrics" in db.get_tables() and "dpo_json" not in {c.name for c in db.get_columns("train_metrics")}:
        db.execute_sql("ALTER TABLE train_metrics ADD COLUMN dpo_json TEXT")
