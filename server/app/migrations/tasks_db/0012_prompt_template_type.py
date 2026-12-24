"""Keep all existing prompts assigned to single-image captioning."""


def up(migrator, db):
    if not db.table_exists("prompt_templates"):
        return
    if any(column.name == "template_type" for column in db.get_columns("prompt_templates")):
        return
    db.execute_sql(
        "ALTER TABLE prompt_templates ADD COLUMN template_type TEXT NOT NULL DEFAULT 'caption' "
        "CHECK (template_type IN ('caption', 'dpo'))"
    )
