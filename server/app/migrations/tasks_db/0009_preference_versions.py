"""Separate exported preference pools from the existing SFT datasets."""


def up(migrator, db):
    if not db.table_exists("exported_datasets"):
        return
    if not any(col.name == "purpose" for col in db.get_columns("exported_datasets")):
        db.execute_sql(
            "ALTER TABLE exported_datasets ADD COLUMN purpose TEXT NOT NULL DEFAULT 'sft' "
            "CHECK (purpose IN ('sft','preference'))"
        )
    if db.table_exists("preference_groups"):
        db.execute_sql("""
            CREATE TABLE IF NOT EXISTS preference_versions (
                id TEXT NOT NULL PRIMARY KEY,
                dataset_id TEXT NOT NULL REFERENCES exported_datasets(id) ON DELETE CASCADE,
                group_id TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE RESTRICT,
                display_name TEXT NOT NULL, pair_count INTEGER NOT NULL CHECK (pair_count>0),
                selection_sha256 TEXT NOT NULL UNIQUE, pool_sha256 TEXT NOT NULL,
                pairs_sha256 TEXT NOT NULL, archive_sha256 TEXT NOT NULL, created_at TEXT NOT NULL
            )
        """)
        db.execute_sql("CREATE INDEX IF NOT EXISTS pv_pool ON preference_versions(group_id,pool_sha256)")
        db.execute_sql("CREATE INDEX IF NOT EXISTS pv_dataset ON preference_versions(dataset_id,created_at DESC)")
