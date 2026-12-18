"""A direct evaluation pins the native weights only while the run is active."""

_MISSING_SOURCE = """
    json_extract(NEW.asset_snapshot_json,'$.source_type') = 'checkpoint'
    AND NOT EXISTS (
        SELECT 1 FROM lora_checkpoints c
        WHERE c.id=json_extract(NEW.asset_snapshot_json,'$.source_checkpoint_id')
          AND c.job_id=json_extract(NEW.asset_snapshot_json,'$.source_job_id')
          AND c.step=json_extract(NEW.asset_snapshot_json,'$.step')
          AND c.sha256=NEW.lora_sha256 AND c.is_pruned=0 AND c.file_size_bytes>0
    )
"""

_ACTIVE = """
    SELECT 1 FROM lora_eval_runs r
    WHERE r.status IN ('queued','running')
      AND json_extract(r.asset_snapshot_json,'$.source_type') = 'checkpoint'
"""

# REPLACE can evict another row via either the primary key or (job_id,step)
# without firing a DELETE trigger when recursive_triggers is off.
_TARGET_IN_USE = f"""
    EXISTS ({_ACTIVE} AND (
        json_extract(r.asset_snapshot_json,'$.id')=NEW.id OR (
            json_extract(r.asset_snapshot_json,'$.source_job_id')=NEW.job_id
            AND json_extract(r.asset_snapshot_json,'$.step')=NEW.step
        )
    ))
"""

CHECKPOINT_GUARDS = (
    f"""
    CREATE TRIGGER IF NOT EXISTS eval_require_checkpoint BEFORE INSERT ON lora_eval_runs
    WHEN {_MISSING_SOURCE}
    BEGIN SELECT RAISE(ABORT,'invalid evaluation checkpoint'); END
    """,
    f"""
    CREATE TRIGGER IF NOT EXISTS eval_recheck_checkpoint BEFORE UPDATE OF status ON lora_eval_runs
    WHEN NEW.status IN ('queued','running') AND {_MISSING_SOURCE}
    BEGIN SELECT RAISE(ABORT,'evaluation checkpoint is no longer available'); END
    """,
    f"""
    CREATE TRIGGER IF NOT EXISTS eval_keep_checkpoint BEFORE DELETE ON lora_checkpoints
    WHEN EXISTS ({_ACTIVE} AND json_extract(r.asset_snapshot_json,'$.id')=OLD.id)
    BEGIN SELECT RAISE(ABORT,'cannot delete checkpoint in active evaluation'); END
    """,
    f"""
    CREATE TRIGGER IF NOT EXISTS eval_keep_checkpoint_content BEFORE UPDATE ON lora_checkpoints
    WHEN (NEW.id IS NOT OLD.id OR NEW.job_id IS NOT OLD.job_id OR NEW.step IS NOT OLD.step
          OR NEW.file_path IS NOT OLD.file_path OR NEW.file_size_bytes IS NOT OLD.file_size_bytes
          OR NEW.sha256 IS NOT OLD.sha256 OR NEW.is_pruned IS NOT OLD.is_pruned)
      AND (EXISTS ({_ACTIVE} AND json_extract(r.asset_snapshot_json,'$.id')=OLD.id) OR {_TARGET_IN_USE})
    BEGIN SELECT RAISE(ABORT,'cannot change checkpoint in active evaluation'); END
    """,
    f"""
    CREATE TRIGGER IF NOT EXISTS eval_keep_checkpoint_slot BEFORE INSERT ON lora_checkpoints
    WHEN {_TARGET_IN_USE}
    BEGIN
        -- An identical checkpoint report replayed by the Agent needs no write.
        SELECT RAISE(IGNORE) WHERE EXISTS (
            SELECT 1 FROM lora_checkpoints c
            WHERE c.id=NEW.id AND c.job_id=NEW.job_id AND c.step=NEW.step
              AND c.file_path=NEW.file_path AND c.file_size_bytes=NEW.file_size_bytes
              AND c.sha256=NEW.sha256 AND c.is_pruned=NEW.is_pruned AND c.published_once=0 AND NEW.published_once=0
        );
        SELECT RAISE(ABORT,'cannot replace checkpoint in active evaluation');
    END
    """,
)
