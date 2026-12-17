"""Additive schema. Existing validation caches and training jobs retain their v1 format."""

EVALUATION_SCHEMA = """
CREATE TABLE IF NOT EXISTS val_prompt_embeddings (
    encoding_key        TEXT PRIMARY KEY NOT NULL
                        CHECK (length(encoding_key) = 64 AND encoding_key NOT GLOB '*[^0-9a-f]*'),
    prompt_text         TEXT NOT NULL CHECK (length(prompt_text) > 0),
    encoder_config_json TEXT NOT NULL CHECK (json_type(encoder_config_json) = 'object'),
    first_prompt_json   TEXT NOT NULL CHECK (json_type(first_prompt_json) = 'object'),
    status              TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending','building','ready','failed','evicted')),
    build_token         TEXT,
    lease_until         TEXT,
    file_sha256         TEXT,
    file_bytes          INTEGER,
    error_detail        TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    last_used_at        TEXT,
    CHECK (json_type(first_prompt_json, '$.seed') IS 'integer'
       AND json_type(first_prompt_json, '$.index') IS 'integer'
       AND json_type(first_prompt_json, '$.label') IS 'text'
       AND json_type(first_prompt_json, '$.set_id') IS 'text'),
    CHECK ((status = 'building' AND build_token IS NOT NULL AND lease_until IS NOT NULL)
        OR (status <> 'building' AND build_token IS NULL AND lease_until IS NULL)),
    CHECK (status <> 'ready' OR
           (file_sha256 IS NOT NULL AND length(file_sha256) = 64
            AND file_sha256 NOT GLOB '*[^0-9a-f]*' AND file_bytes IS NOT NULL AND file_bytes > 0))
);

CREATE INDEX IF NOT EXISTS val_prompt_embeddings_gc_idx ON val_prompt_embeddings(status, last_used_at);

CREATE TABLE IF NOT EXISTS val_prompt_cache_items (
    feature_cache_id TEXT NOT NULL REFERENCES feature_caches(id) ON DELETE CASCADE,
    prompt_index     INTEGER NOT NULL CHECK (prompt_index >= 0),
    encoding_key     TEXT NOT NULL REFERENCES val_prompt_embeddings(encoding_key) ON DELETE RESTRICT,
    label            TEXT NOT NULL DEFAULT '',
    seed             INTEGER NOT NULL CHECK (typeof(seed) = 'integer' AND seed >= 0),
    PRIMARY KEY (feature_cache_id, prompt_index)
);

CREATE INDEX IF NOT EXISTS val_prompt_cache_items_key_idx ON val_prompt_cache_items(encoding_key, feature_cache_id);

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

CREATE TRIGGER IF NOT EXISTS val_prompt_embedding_keep_input
BEFORE UPDATE OF encoding_key, prompt_text, encoder_config_json, first_prompt_json
ON val_prompt_embeddings
BEGIN
    SELECT RAISE(ABORT, 'immutable prompt encoding input');
END;

CREATE TRIGGER IF NOT EXISTS val_prompt_cache_items_keep_snapshot
BEFORE UPDATE ON val_prompt_cache_items
BEGIN
    SELECT RAISE(ABORT, 'immutable prompt manifest item');
END;

CREATE TABLE IF NOT EXISTS lora_eval_runs (
    id                  TEXT PRIMARY KEY NOT NULL,
    lora_asset_id       TEXT REFERENCES lora_assets(id) ON DELETE SET NULL,
    asset_snapshot_json TEXT NOT NULL CHECK (json_type(asset_snapshot_json) = 'object'),
    lora_sha256         TEXT NOT NULL CHECK (length(lora_sha256) = 64),
    val_prompt_set_id   TEXT REFERENCES val_prompt_sets(id) ON DELETE SET NULL,
    set_name            TEXT NOT NULL,
    prompts_sha256      TEXT NOT NULL CHECK (length(prompts_sha256) = 64),
    val_cache_id        TEXT REFERENCES feature_caches(id) ON DELETE SET NULL,
    lora_weight         REAL NOT NULL CHECK (lora_weight BETWEEN 0 AND 1),
    width               INTEGER NOT NULL CHECK (width > 0),
    height              INTEGER NOT NULL CHECK (height > 0),
    inference_steps     INTEGER NOT NULL CHECK (inference_steps > 0),
    cfg_scale           REAL NOT NULL,
    runtime_json        TEXT NOT NULL CHECK (json_type(runtime_json) = 'object'),
    status              TEXT NOT NULL DEFAULT 'queued'
                        CHECK (status IN ('queued','running','succeeded','partial','failed','cancelled')),
    stage               TEXT NOT NULL DEFAULT 'waiting_cache',
    last_seq            INTEGER NOT NULL DEFAULT -1,
    error_detail        TEXT,
    created_at          TEXT NOT NULL,
    started_at          TEXT,
    finished_at         TEXT,
    CHECK (json_type(asset_snapshot_json, '$.id') IS 'text'
       AND json_type(asset_snapshot_json, '$.name') IS 'text'
       AND json_type(asset_snapshot_json, '$.version') IS 'text'),
    CHECK (lora_asset_id IS NULL OR lora_asset_id = json_extract(asset_snapshot_json, '$.id')),
    CHECK (status NOT IN ('queued','running') OR (lora_asset_id IS NOT NULL AND val_cache_id IS NOT NULL))
);

CREATE INDEX IF NOT EXISTS lora_eval_runs_asset_idx ON lora_eval_runs(lora_asset_id, status);
CREATE INDEX IF NOT EXISTS lora_eval_runs_cache_idx ON lora_eval_runs(val_cache_id, status);
CREATE INDEX IF NOT EXISTS lora_eval_runs_history_idx
    ON lora_eval_runs(json_extract(asset_snapshot_json, '$.id'), created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS lora_eval_runs_prompts_idx ON lora_eval_runs(prompts_sha256, created_at DESC);

CREATE TABLE IF NOT EXISTS lora_eval_samples (
    id              TEXT PRIMARY KEY NOT NULL,
    run_id          TEXT NOT NULL REFERENCES lora_eval_runs(id) ON DELETE CASCADE,
    encoding_key    TEXT NOT NULL CHECK (length(encoding_key) = 64 AND encoding_key NOT GLOB '*[^0-9a-f]*'),
    prompt_index    INTEGER NOT NULL CHECK (prompt_index >= 0),
    label           TEXT NOT NULL DEFAULT '',
    prompt_text     TEXT NOT NULL CHECK (length(trim(prompt_text)) > 0),
    seed            INTEGER NOT NULL CHECK (seed >= 0),
    status          TEXT NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending','running','succeeded','failed','cancelled')),
    image_relpath   TEXT,
    file_sha256     TEXT,
    file_size_bytes INTEGER,
    error_detail    TEXT,
    verdict         TEXT CHECK (verdict IN ('pass','fail','unsure')),
    review_note     TEXT NOT NULL DEFAULT '',
    finished_at     TEXT,
    UNIQUE (run_id, prompt_index),
    CHECK ((status = 'succeeded' AND image_relpath IS NOT NULL AND length(trim(image_relpath)) > 0)
        OR (status <> 'succeeded' AND image_relpath IS NULL)),
    CHECK (verdict IS NULL OR status = 'succeeded')
);

CREATE INDEX IF NOT EXISTS lora_eval_samples_encoding_idx ON lora_eval_samples(encoding_key, run_id);

CREATE TRIGGER IF NOT EXISTS lora_eval_runs_keep_snapshot
BEFORE UPDATE OF asset_snapshot_json, lora_sha256, set_name, prompts_sha256,
                 lora_weight, width, height, inference_steps, cfg_scale, runtime_json
ON lora_eval_runs
BEGIN
    SELECT RAISE(ABORT, 'immutable evaluation settings');
END;

CREATE TRIGGER IF NOT EXISTS lora_eval_samples_keep_input
BEFORE UPDATE OF run_id, encoding_key, prompt_index, label, prompt_text, seed
ON lora_eval_samples
BEGIN
    SELECT RAISE(ABORT, 'immutable evaluation input');
END;

CREATE INDEX IF NOT EXISTS lora_eval_runs_status_idx ON lora_eval_runs(status, created_at);
"""
