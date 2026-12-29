"""Keep existing training snapshots intact. Source items are created only by an explicit import."""


def up(migrator, db):
    db.execute_sql("""
        CREATE TABLE IF NOT EXISTS rl_collections (
            id TEXT NOT NULL PRIMARY KEY, name TEXT NOT NULL CHECK(length(trim(name)) BETWEEN 1 AND 120),
            description TEXT NOT NULL DEFAULT '', data_format TEXT NOT NULL DEFAULT 'pair',
            config_json TEXT NOT NULL DEFAULT '{}' CHECK(json_type(config_json)='object'),
            revision INTEGER NOT NULL DEFAULT 1, export_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, deleted_at TEXT
        )
    """)
    db.execute_sql("""
        CREATE TABLE IF NOT EXISTS rl_items (
            id TEXT NOT NULL PRIMARY KEY,
            collection_id TEXT NOT NULL REFERENCES rl_collections(id) ON DELETE CASCADE,
            ordinal INTEGER NOT NULL CHECK(ordinal>0), prompt TEXT NOT NULL,
            payload_json TEXT NOT NULL CHECK(json_type(payload_json)='object'),
            metadata_json TEXT NOT NULL DEFAULT '{}' CHECK(json_type(metadata_json)='object'),
            revision INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            deleted_at TEXT, UNIQUE(collection_id,ordinal)
        )
    """)
    db.execute_sql("CREATE INDEX IF NOT EXISTS rl_item_batch ON rl_items(json_extract(metadata_json,'$.batch_id'))")
    if not db.table_exists("exported_datasets"):
        return
    db.execute_sql("""
        CREATE TABLE IF NOT EXISTS rl_export_versions (
            id TEXT NOT NULL PRIMARY KEY,
            dataset_id TEXT NOT NULL UNIQUE REFERENCES exported_datasets(id) ON DELETE CASCADE,
            source_collection_id TEXT REFERENCES rl_collections(id) ON DELETE RESTRICT,
            source_revision INTEGER, export_type TEXT NOT NULL,
            model_id TEXT NOT NULL REFERENCES local_models(id) ON DELETE RESTRICT,
            model_revision_sha256 TEXT NOT NULL, item_count INTEGER NOT NULL CHECK(item_count>0),
            metadata_json TEXT NOT NULL CHECK(json_type(metadata_json)='object'), created_at TEXT NOT NULL
        )
    """)
    db.execute_sql("""CREATE UNIQUE INDEX IF NOT EXISTS rl_export_group
                      ON rl_export_versions(json_extract(metadata_json,'$.group_id'))""")
    if db.table_exists("mask_dpo_collections"):
        expected = db.execute_sql("SELECT count(*) FROM mask_dpo_collections").fetchone()[0]
        inserted = db.execute_sql("""
            INSERT INTO rl_export_versions(id,dataset_id,export_type,model_id,model_revision_sha256,
                                           item_count,metadata_json,created_at)
            SELECT m.id,m.dataset_id,'mask_dpo',m.model_id,m.model_revision_sha256,m.pair_count,
                   json_object('group_id',m.group_id,'mask_count',m.mask_count,
                               'pairs_sha256',m.pairs_sha256,'archive_sha256',m.archive_sha256,
                               'masks_sha256',m.masks_sha256),d.created_at
            FROM mask_dpo_collections m JOIN exported_datasets d ON d.id=m.dataset_id
        """).rowcount
        if inserted != expected or db.execute_sql("PRAGMA foreign_key_check(rl_export_versions)").fetchone():
            raise RuntimeError("Could not migrate offline RL exports")
        db.execute_sql("DROP TABLE mask_dpo_collections")
