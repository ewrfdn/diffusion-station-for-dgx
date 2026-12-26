"""Keep existing text-only collections and their validation snapshots unchanged."""


def up(migrator, db):
    for table, column, default, values in (
        ("val_prompt_sets", "kind", "text", "'text','image'"),
        ("val_prompt_items", "mode", "t2i", "'t2i','edit','reference'"),
    ):
        if db.table_exists(table) and column not in {c.name for c in db.get_columns(table)}:
            db.execute_sql(
                f"ALTER TABLE {table} ADD COLUMN {column} TEXT NOT NULL DEFAULT '{default}' "
                f"CHECK({column} IN ({values}))"
            )
