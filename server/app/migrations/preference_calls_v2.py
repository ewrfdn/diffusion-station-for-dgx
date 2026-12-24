"""Link a batch vote to its own prompt and attempt, and protect its source group."""

import sqlite3

_CALL_LINK = """
CREATE TRIGGER pa_link_model_call AFTER INSERT ON preference_annotations
WHEN NEW.request_id IS NULL AND NOT EXISTS (
    SELECT 1 FROM llm_calls c JOIN tasks t ON t.id=c.task_id
    WHERE c.id=json_extract(NEW.validate_json,'$.judge_context.llm_call_id')
      AND c.task_id=json_extract(NEW.validate_json,'$.judge_context.task_id')
      AND c.model_id=json_extract(NEW.validate_json,'$.judge_context.model_id')
      AND c.status='succeeded' AND t.task_type='model_review'
      AND json_extract(t.params_json,'$.group_id')=NEW.group_id
      AND CASE WHEN json_type(t.params_json,'$.batch')='true' THEN
        t.status='running' AND t.deletion_pending=0 AND c.item_id IS NULL
        AND c.model_key=NEW.actor_ref AND c.model_key=json_extract(NEW.validate_json,'$.judge_context.model_key')
        AND c.model_key=json_extract(t.params_json,'$.model_key')
        AND json_type(t.params_json,'$.model_id')='integer'
        AND json_type(NEW.validate_json,'$.judge_context.model_id')='integer'
        AND c.model_id=json_extract(t.params_json,'$.model_id')
        AND json_type(t.params_json,'$.template_id') IN ('integer','null')
        AND json_type(t.params_json,'$.snapshot.template_id') IN ('integer','null')
        AND json_type(NEW.validate_json,'$.judge_context.template_id') IN ('integer','null')
        AND c.template_id IS json_extract(t.params_json,'$.template_id')
        AND c.template_id IS json_extract(t.params_json,'$.snapshot.template_id')
        AND c.template_id IS json_extract(NEW.validate_json,'$.judge_context.template_id')
        AND json_extract(NEW.validate_json,'$.judge_context.template_version')=
            json_extract(t.params_json,'$.snapshot.template_version')
        AND c.prefix_hash=json_extract(t.params_json,'$.snapshot.template_sha256')
        AND c.prefix_hash=json_extract(NEW.validate_json,'$.judge_context.template_sha256')
        AND NEW.kind=json_extract(t.params_json,'$.kind')
        AND NEW.rubric_version=json_extract(t.params_json,'$.rubric_version')
        AND json_type(t.params_json,'$.items')='array' AND json_type(t.summary_json,'$.items')='array'
        AND json_array_length(t.params_json,'$.items')=json_array_length(t.summary_json,'$.items')
        AND 1=(SELECT count(*) FROM json_each(t.params_json,'$.items') p
               WHERE json_extract(p.value,'$.prompt_item_id')=NEW.prompt_item_id)
        AND EXISTS (
            SELECT 1 FROM json_each(t.params_json,'$.items') p
            JOIN json_each(t.summary_json,'$.items') s ON s.key=p.key
            WHERE json_extract(p.value,'$.prompt_item_id')=NEW.prompt_item_id
              AND json_type(p.value,'$.expected_revision')='integer'
              AND json_extract(p.value,'$.expected_revision')=NEW.revision-1
              AND json_type(s.value,'$.attempts')='integer'
              AND c.attempt>0 AND c.attempt=json_extract(s.value,'$.attempts')
              AND json_type(s.value,'$.call_ids')='array'
              AND json_type(s.value,'$.call_ids[#-1]')='integer'
              AND c.id=json_extract(s.value,'$.call_ids[#-1]')
              AND json_type(p.value,'$.display_order')='array'
              AND json_type(NEW.validate_json,'$.display_order')='array'
              AND json_extract(p.value,'$.display_order')=json_extract(NEW.validate_json,'$.display_order')
              AND EXISTS (
                  SELECT 1 FROM preference_group_prompts g
                  WHERE g.group_id=NEW.group_id AND g.prompt_item_id=NEW.prompt_item_id
                    AND json_type(p.value,'$.prompt_index')='integer'
                    AND g.prompt_index=json_extract(p.value,'$.prompt_index')
                    AND g.images_per_prompt=json_array_length(p.value,'$.display_order')
              )
              AND json_array_length(p.value,'$.display_order')=(
                  SELECT count(DISTINCT pc.id) FROM json_each(p.value,'$.display_order') d
                  JOIN preference_candidates pc ON pc.id=d.value
                  WHERE pc.group_id=NEW.group_id AND pc.prompt_item_id=NEW.prompt_item_id
              )
        )
        AND 1=(SELECT count(*) FROM json_each(t.summary_json,'$.items') s, json_each(s.value,'$.call_ids') r
               WHERE r.type='integer' AND r.value=c.id)
        AND NOT EXISTS (
            SELECT 1 FROM preference_annotations a
            WHERE a.group_id=NEW.group_id AND a.request_id IS NULL AND a.id<>NEW.id
              AND json_extract(a.validate_json,'$.judge_context.llm_call_id')=c.id
        )
      ELSE
        (json_type(t.params_json,'$.batch') IS NULL OR json_type(t.params_json,'$.batch')='false')
        AND json_extract(t.params_json,'$.prompt_item_id')=NEW.prompt_item_id
        AND json_extract(t.params_json,'$.expected_revision')=NEW.revision-1
      END
)
BEGIN SELECT RAISE(ABORT,'model vote must reference its successful LLM call'); END
""".strip()


def upgrade(db: sqlite3.Connection) -> None:
    # Standalone training databases may not have tasks or a model call log.
    tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"tasks", "preference_groups"} <= tables:
        return
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS pg_keep_active_reviews BEFORE DELETE ON preference_groups
        WHEN EXISTS (
            SELECT 1 FROM tasks WHERE task_type='model_review' AND status IN ('pending','running')
              AND json_extract(params_json,'$.group_id')=OLD.id
        )
        BEGIN SELECT RAISE(ABORT,'active model review'); END
    """)
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS pg_delete_review_tasks AFTER DELETE ON preference_groups
        BEGIN
            DELETE FROM tasks WHERE task_type='model_review' AND json_extract(params_json,'$.group_id')=OLD.id;
        END
    """)
    if not {"preference_annotations", "llm_calls"} <= tables:
        return
    existing = db.execute("SELECT sql FROM sqlite_master WHERE type='trigger' AND name='pa_link_model_call'").fetchone()
    if not existing or existing[0] != _CALL_LINK:
        db.execute("DROP TRIGGER IF EXISTS pa_link_model_call")
        db.execute(_CALL_LINK)
