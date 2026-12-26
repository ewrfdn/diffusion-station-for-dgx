"""SQLite guards for immutable prompt and evaluation snapshots."""

EVALUATION_TRIGGERS = (
    """
CREATE TRIGGER IF NOT EXISTS val_prompt_cache_items_check_parent
BEFORE INSERT ON val_prompt_cache_items
WHEN NOT EXISTS (
    SELECT 1 FROM feature_caches AS c
    JOIN json_each(c.prompts_snapshot_json) AS p
    JOIN val_prompt_embeddings AS e ON e.encoding_key = NEW.encoding_key
    WHERE c.id = NEW.feature_cache_id AND c.cache_type = 'val_prompt'
      AND json_extract(p.value, '$.index') = NEW.prompt_index
      AND json_extract(p.value, '$.text') = e.prompt_text
      AND json_extract(p.value, '$.label') = NEW.label
      AND json_extract(p.value, '$.seed') = NEW.seed
)
BEGIN
    SELECT RAISE(ABORT, 'prompt does not match manifest');
END;
""",
    """
CREATE TRIGGER IF NOT EXISTS val_prompt_embedding_keep_input
BEFORE UPDATE OF encoding_key, prompt_text, encoder_config_json, first_prompt_json
ON val_prompt_embeddings
BEGIN
    SELECT RAISE(ABORT, 'immutable prompt encoding input');
END;
""",
    """
CREATE TRIGGER IF NOT EXISTS val_prompt_cache_items_keep_snapshot
BEFORE UPDATE ON val_prompt_cache_items
BEGIN
    SELECT RAISE(ABORT, 'immutable prompt manifest item');
END;
""",
    """
CREATE TRIGGER IF NOT EXISTS lora_eval_runs_keep_snapshot
BEFORE UPDATE OF asset_snapshot_json, lora_sha256, set_name, prompts_sha256,
                 lora_weight, width, height, inference_steps, cfg_scale, runtime_json
ON lora_eval_runs
BEGIN
    SELECT RAISE(ABORT, 'immutable evaluation settings');
END;
""",
    """
CREATE TRIGGER IF NOT EXISTS lora_eval_samples_keep_input
BEFORE UPDATE OF run_id, encoding_key, prompt_index, label, prompt_text, seed
ON lora_eval_samples
BEGIN
    SELECT RAISE(ABORT, 'immutable evaluation input');
END;
""",
    """
CREATE TRIGGER IF NOT EXISTS lora_eval_samples_keep_source
BEFORE UPDATE OF prompt_source_json ON lora_eval_samples
BEGIN
    SELECT RAISE(ABORT, 'immutable evaluation source');
END;
""",
)
