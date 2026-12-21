"""Keep human request IDs and old model votes while accepting call-backed model votes."""

import re
import sqlite3

# A missing JSON key must fail the CHECK. JSON booleans extract as integers and
# integers outside SQLite's signed range extract as reals, so check both types.
_CALL_CHECK = """
    CONSTRAINT pa_request_or_call CHECK(CASE
        WHEN request_id IS NOT NULL THEN 1
        WHEN actor_type='model' AND role='vote' AND json_valid(validate_json) THEN
            json_type(validate_json,'$.judge_context.llm_call_id') IS 'integer'
            AND typeof(json_extract(validate_json,'$.judge_context.llm_call_id'))='integer'
            AND json_extract(validate_json,'$.judge_context.llm_call_id')>0
        ELSE 0 END)
"""


def _guard_call_link(db: sqlite3.Connection) -> None:
    # The training repository can be initialized on its own. Install the
    # cross-table check when the full application has opened the call log.
    if db.execute(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name IN ('tasks','llm_calls')"
    ).fetchone()[0] != 2:
        return
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS pa_link_model_call AFTER INSERT ON preference_annotations
        WHEN NEW.request_id IS NULL AND NOT EXISTS (
            SELECT 1 FROM llm_calls c JOIN tasks t ON t.id=c.task_id
            WHERE c.id=json_extract(NEW.validate_json,'$.judge_context.llm_call_id')
              AND c.task_id=json_extract(NEW.validate_json,'$.judge_context.task_id')
              AND c.model_id=json_extract(NEW.validate_json,'$.judge_context.model_id')
              AND c.status='succeeded' AND t.task_type='model_review'
              AND json_extract(t.params_json,'$.group_id')=NEW.group_id
              AND json_extract(t.params_json,'$.prompt_item_id')=NEW.prompt_item_id
              AND json_extract(t.params_json,'$.expected_revision')=NEW.revision-1
        )
        BEGIN SELECT RAISE(ABORT,'model vote must reference its successful LLM call'); END
    """)


def upgrade(db: sqlite3.Connection) -> None:
    row = db.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='preference_annotations'"
    ).fetchone()
    if not row:
        return
    if "pa_request_or_call" in row[0]:
        _guard_call_link(db)
        return
    if not db.in_transaction:
        raise RuntimeError("Preference annotation upgrade requires a transaction")

    # Preserve the frozen v1 JSON checks and both uniqueness constraints.
    definition = row[0].partition("(")[2]
    columns, _, suffix = definition.rpartition(")")
    columns, count = re.subn(
        r'(?i)(?<!\w)("?request_id"?\s+TEXT)\s+NOT\s+NULL\b', r"\1", columns
    )
    if count != 1:
        raise ValueError("Unexpected preference annotation schema")
    objects = db.execute("""
        SELECT sql FROM sqlite_master WHERE tbl_name='preference_annotations'
        AND type IN ('index','trigger') AND sql IS NOT NULL ORDER BY rowid
    """).fetchall()
    db.execute(
        f"CREATE TABLE preference_annotations_new ({columns}, {_CALL_CHECK}){suffix}"
    )
    fields = "rowid," + ",".join(
        f'"{r[1]}"' for r in db.execute("PRAGMA table_info(preference_annotations)")
    )
    db.execute(
        f"INSERT INTO preference_annotations_new ({fields}) SELECT {fields} FROM preference_annotations"
    )
    if db.execute("""
        SELECT rowid,* FROM preference_annotations EXCEPT SELECT rowid,* FROM preference_annotations_new LIMIT 1
    """).fetchone():
        raise ValueError("Preference annotation data changed during migration")

    # The current-decisions view still refers to the original name during the swap.
    legacy = db.execute("PRAGMA legacy_alter_table").fetchone()[0]
    try:
        db.execute("PRAGMA legacy_alter_table=ON")
        db.execute("DROP TABLE preference_annotations")
        db.execute(
            "ALTER TABLE preference_annotations_new RENAME TO preference_annotations"
        )
    finally:
        db.execute(f"PRAGMA legacy_alter_table={legacy}")
    for (statement,) in objects:
        db.execute(statement)
    _guard_call_link(db)
    if db.execute("PRAGMA foreign_key_check(preference_annotations)").fetchone():
        raise ValueError("Foreign key failure after upgrading preference annotations")
