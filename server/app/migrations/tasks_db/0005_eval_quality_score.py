"""Store optional quality scores on ordinary LoRA evaluation images."""


def up(migrator, db):
    if not db.table_exists("lora_eval_samples"):
        return
    if any(column.name == "validate_json" for column in db.get_columns("lora_eval_samples")):
        return
    db.execute_sql("""
        ALTER TABLE lora_eval_samples ADD COLUMN validate_json TEXT CHECK (
            CASE WHEN json_valid(validate_json) THEN
                json_type(validate_json) IS 'object'
                AND json_type(validate_json, '$.version') IS 'integer'
                AND json_extract(validate_json, '$.version') IS 1
                AND (
                    coalesce(json_type(validate_json, '$.quality_score'), 'null') = 'null'
                    OR (status = 'succeeded'
                        AND json_type(validate_json, '$.quality_score') = 'integer'
                        AND json_extract(validate_json, '$.quality_score') BETWEEN 0 AND 100)
                )
            ELSE validate_json IS NULL END
        )
    """)
