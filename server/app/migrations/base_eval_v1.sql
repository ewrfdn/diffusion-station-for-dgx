CREATE TABLE lora_eval_runs_new (
    "id" TEXT NOT NULL PRIMARY KEY,
    "retry_count" INTEGER NOT NULL DEFAULT 0,
    "lora_asset_id" TEXT,
    "asset_snapshot_json" TEXT NOT NULL CHECK (json_type(asset_snapshot_json) = 'object'),
    "lora_sha256" TEXT CHECK (length(lora_sha256) = 64),
    "val_prompt_set_id" TEXT,
    "set_name" TEXT NOT NULL,
    "prompts_sha256" TEXT NOT NULL CHECK (length(prompts_sha256) = 64),
    "val_cache_id" TEXT,
    "lora_weight" REAL NOT NULL CHECK (lora_weight BETWEEN 0 AND 1),
    "width" INTEGER NOT NULL CHECK (width > 0),
    "height" INTEGER NOT NULL CHECK (height > 0),
    "inference_steps" INTEGER NOT NULL CHECK (inference_steps > 0),
    "cfg_scale" REAL NOT NULL,
    "runtime_json" TEXT NOT NULL CHECK (json_type(runtime_json) = 'object'),
    "status" TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued','running','succeeded','partial','failed','cancelled')),
    "stage" TEXT NOT NULL DEFAULT 'waiting_cache',
    "last_seq" INTEGER NOT NULL DEFAULT -1,
    "error_detail" TEXT,
    "created_at" TEXT NOT NULL,
    "started_at" TEXT,
    "finished_at" TEXT,
    "type" TEXT NOT NULL DEFAULT 'evaluation' CHECK (type IN ('evaluation','batch')),
    "resume_count" INTEGER NOT NULL DEFAULT 0,
    "prior_runtime_ms" INTEGER,
    "prior_generated" INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY ("lora_asset_id") REFERENCES "lora_assets" ("id") ON DELETE SET NULL,
    FOREIGN KEY ("val_prompt_set_id") REFERENCES "val_prompt_sets" ("id") ON DELETE SET NULL,
    FOREIGN KEY ("val_cache_id") REFERENCES "feature_caches" ("id") ON DELETE SET NULL,
    CHECK (json_type(asset_snapshot_json, '$.id') IS 'text'
           AND json_type(asset_snapshot_json, '$.name') IS 'text'
           AND json_type(asset_snapshot_json, '$.version') IS 'text'),
    CHECK (lora_asset_id IS NULL OR lora_asset_id = json_extract(asset_snapshot_json, '$.id')),
    CHECK (status NOT IN ('queued','running') OR val_cache_id IS NOT NULL),
    CONSTRAINT "lora_eval_runs_base_source" CHECK (
        CASE WHEN json_extract(asset_snapshot_json,'$.source_type') IS 'base' THEN
            type = 'evaluation' AND lora_asset_id IS NULL AND lora_sha256 IS NULL AND lora_weight = 0
            AND length(json_extract(asset_snapshot_json,'$.id')) > 0
            AND json_extract(asset_snapshot_json,'$.base_model_id') IS json_extract(asset_snapshot_json,'$.id')
            AND json_extract(runtime_json,'$.model_id') IS json_extract(asset_snapshot_json,'$.id')
            AND json_type(asset_snapshot_json,'$.model_profile_id') IS 'text'
            AND json_extract(runtime_json,'$.model_profile_id') IS json_extract(asset_snapshot_json,'$.model_profile_id')
            AND json_extract(asset_snapshot_json,'$.source_job_id') IS NULL
            AND json_extract(asset_snapshot_json,'$.source_checkpoint_id') IS NULL
            AND json_extract(runtime_json,'$.lora_filename') IS NULL
        ELSE lora_sha256 IS NOT NULL END
    ),
    CONSTRAINT "lora_eval_runs_checkpoint_source" CHECK (
        CASE WHEN json_extract(asset_snapshot_json,'$.source_type') IS 'checkpoint' THEN
            lora_asset_id IS NULL
            AND json_extract(asset_snapshot_json,'$.source_checkpoint_id') IS json_extract(asset_snapshot_json,'$.id')
            AND length(json_extract(asset_snapshot_json,'$.id')) > 0
            AND json_type(asset_snapshot_json,'$.source_job_id') IS 'text'
            AND length(json_extract(asset_snapshot_json,'$.source_job_id')) > 0
            AND json_type(asset_snapshot_json,'$.source_sha256') IS 'text'
            AND length(json_extract(asset_snapshot_json,'$.source_sha256')) = 64
            AND json_extract(asset_snapshot_json,'$.source_sha256') NOT GLOB '*[^0-9a-f]*'
            AND json_extract(asset_snapshot_json,'$.source_sha256') IS lora_sha256
            AND json_type(asset_snapshot_json,'$.step') IS 'integer'
            AND json_extract(asset_snapshot_json,'$.step') >= 0
            AND json_type(asset_snapshot_json,'$.rank') IS 'integer'
            AND json_extract(asset_snapshot_json,'$.rank') > 0
            AND (json_type(asset_snapshot_json,'$.alpha') IS 'integer'
                 OR json_type(asset_snapshot_json,'$.alpha') IS 'real')
            AND json_extract(asset_snapshot_json,'$.alpha') > 0
            AND json_extract(asset_snapshot_json,'$.alpha') <= 1.7976931348623157e308
        ELSE json_extract(asset_snapshot_json,'$.source_type') IS 'base'
            OR status NOT IN ('queued','running') OR lora_asset_id IS NOT NULL END
    )
);
