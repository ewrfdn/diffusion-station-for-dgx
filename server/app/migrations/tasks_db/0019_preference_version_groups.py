"""Protect every source of merged DPO versions without changing existing single-group archives."""


def up(migrator, db):
    if db.table_exists("preference_versions"):
        db.execute_sql("""
            CREATE TABLE IF NOT EXISTS preference_version_groups (
                version_id TEXT NOT NULL REFERENCES preference_versions(id) ON DELETE CASCADE,
                group_id TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE RESTRICT,
                PRIMARY KEY (version_id, group_id)
            )
        """)
        db.execute_sql("CREATE INDEX IF NOT EXISTS pvg_group ON preference_version_groups(group_id)")
