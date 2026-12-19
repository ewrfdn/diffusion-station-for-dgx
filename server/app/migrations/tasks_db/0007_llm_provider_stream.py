"""Keep existing model providers on non-streaming requests until explicitly enabled."""


def up(migrator, db):
    if not db.table_exists("llm_providers"):
        return
    if any(column.name == "stream" for column in db.get_columns("llm_providers")):
        return
    db.execute_sql("ALTER TABLE llm_providers ADD COLUMN stream INTEGER NOT NULL DEFAULT 0 CHECK (stream IN (0,1))")
