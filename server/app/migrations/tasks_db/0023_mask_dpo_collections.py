"""Imported Mask DPO data has no evaluation run or generated candidates."""


def up(migrator, db):
    if db.table_exists("exported_datasets"):
        db.execute_sql("""
            CREATE TABLE IF NOT EXISTS mask_dpo_collections (
                id TEXT NOT NULL PRIMARY KEY,
                dataset_id TEXT NOT NULL UNIQUE REFERENCES exported_datasets(id) ON DELETE CASCADE,
                group_id TEXT NOT NULL UNIQUE,
                model_id TEXT NOT NULL REFERENCES local_models(id) ON DELETE RESTRICT,
                model_revision_sha256 TEXT NOT NULL,
                pair_count INTEGER NOT NULL CHECK (pair_count>0),
                mask_count INTEGER NOT NULL CHECK (mask_count>0 AND mask_count<=pair_count),
                pairs_sha256 TEXT NOT NULL, archive_sha256 TEXT NOT NULL, masks_sha256 TEXT NOT NULL
            )
        """)
