-- Generated image schema v1. Also used when bootstrapping an empty training DB.
CREATE TABLE IF NOT EXISTS generated_images (
    id TEXT PRIMARY KEY NOT NULL,
    -- 首次发起生成的功能。被其他业务引用时保持不变。
    origin TEXT NOT NULL CHECK (origin IN ('train_sample','eval_sample','preference_candidate','manual')),
    -- 重试在原行进行。提交任务及接收回调时同时匹配 id 和 retry_count。
    retry_count INTEGER NOT NULL DEFAULT 0 CHECK (typeof(retry_count)='integer' AND retry_count>=0),
    status TEXT NOT NULL DEFAULT 'pending'
        CHECK (status IN ('pending','running','succeeded','failed','cancelled')),
    error_detail TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    elapsed_ms INTEGER CHECK (elapsed_ms >= 0),

    -- 常用检索键单列。完整输入及来源按同一个版本化格式存入 params_json。
    model_id TEXT NOT NULL CHECK (length(model_id) > 0),
    prompt_cache_id TEXT,
    encoding_key TEXT,
    -- 已发布检查点由 checkpoint_protection.sql 保护，未发布的允许清理。
    checkpoint_id TEXT REFERENCES lora_checkpoints(id) ON DELETE SET NULL,
    params_json TEXT NOT NULL CHECK (
        CASE WHEN typeof(params_json) = 'text' AND json_valid(params_json) THEN coalesce(
            json_type(params_json) = 'object'
            AND json_type(params_json, '$.version') = 'integer' AND json_extract(params_json, '$.version') = 1
            AND json_type(params_json, '$.positive_prompt') = 'text'
            AND json_type(params_json, '$.negative_prompt') IN ('text','null')
            -- 规范十进制字符串，往返转换拒绝超界值、前导零和科学计数法。
            AND json_type(params_json, '$.seed') = 'text'
            AND CAST(json_extract(params_json, '$.seed') AS INTEGER) >= 0
            AND json_extract(params_json, '$.seed') =
                CAST(CAST(json_extract(params_json, '$.seed') AS INTEGER) AS TEXT)
            AND ((json_type(params_json, '$.width') = 'null' AND json_type(params_json, '$.height') = 'null')
              OR (json_type(params_json, '$.width') = 'integer' AND json_extract(params_json, '$.width') > 0
              AND json_type(params_json, '$.height') = 'integer' AND json_extract(params_json, '$.height') > 0))
            AND json_type(params_json, '$.steps') = 'integer' AND json_extract(params_json, '$.steps') > 0
            AND json_type(params_json, '$.cfg_scale') IN ('integer','real')
            AND json_type(params_json, '$.lora_weight') IN ('integer','real','null')
            AND json_type(params_json, '$.sampler') IN ('text','null')
            AND json_type(params_json, '$.scheduler') IN ('text','null')
            AND json_type(params_json, '$.runtime') = 'object'
            AND json_type(params_json, '$.source') = 'object', 0)
        ELSE 0 END
    ),

    -- 以下为文件实测值，出图后才能确定。请求尺寸在 params_json 中。
    file_width INTEGER CHECK (file_width > 0),
    file_height INTEGER CHECK (file_height > 0),
    file_state TEXT NOT NULL DEFAULT 'none'
        CHECK (file_state IN ('none','unverified','available','missing','invalid','purged')),
    file_relpath TEXT,
    file_sha256 TEXT CHECK (length(file_sha256) = 64 AND file_sha256 NOT GLOB '*[^0-9a-f]*'),
    file_size_bytes INTEGER CHECK (typeof(file_size_bytes) = 'integer' AND file_size_bytes > 0
                                   OR file_size_bytes IS NULL),
    CHECK ((file_width IS NULL) = (file_height IS NULL)),
    CHECK ((status = 'succeeded') = (file_state <> 'none')),
    CHECK (file_state <> 'none' OR (file_sha256 IS NULL AND file_size_bytes IS NULL)),
    CHECK (file_state <> 'available' OR (file_sha256 IS NOT NULL AND file_size_bytes IS NOT NULL)),
    CHECK ((file_state IN ('unverified','available','missing')) = (file_relpath IS NOT NULL)),
    CHECK (file_relpath IS NULL OR (
        length(file_relpath) > 0 AND file_relpath NOT LIKE '/%' AND instr(file_relpath, ':') = 0
        AND instr(file_relpath, char(92)) = 0 AND instr(file_relpath, char(0)) = 0
        AND instr('/' || file_relpath || '/', '/../') = 0
        AND instr('/' || file_relpath || '/', '/./') = 0
        AND instr('/' || file_relpath || '/', '//') = 0
    ))
);

CREATE INDEX IF NOT EXISTS gi_history ON generated_images(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS gi_origin ON generated_images(origin, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS gi_model ON generated_images(model_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS gi_checkpoint ON generated_images(checkpoint_id, created_at DESC, id DESC)
    WHERE checkpoint_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS gi_cache ON generated_images(prompt_cache_id) WHERE prompt_cache_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS gi_sha ON generated_images(file_sha256) WHERE file_sha256 IS NOT NULL;
CREATE INDEX IF NOT EXISTS gi_active ON generated_images(status, created_at)
    WHERE status IN ('pending','running');

-- 同一个 ID 的生成输入固定。实际尺寸和文件校验信息允许稍后补齐。
CREATE TRIGGER IF NOT EXISTS gi_keep_input
BEFORE UPDATE OF id,origin,created_at,params_json,model_id,prompt_cache_id,encoding_key
ON generated_images
BEGIN
    SELECT RAISE(ABORT, 'immutable generation input');
END;

-- 仅在父记录已被删除时允许外键自动置空，不允许把已生成的图改挂到别的权重。
CREATE TRIGGER IF NOT EXISTS gi_keep_checkpoint
BEFORE UPDATE OF checkpoint_id ON generated_images
WHEN NEW.checkpoint_id IS NOT OLD.checkpoint_id
 AND (NEW.checkpoint_id IS NOT NULL OR EXISTS (SELECT 1 FROM lora_checkpoints WHERE id=OLD.checkpoint_id))
BEGIN
    SELECT RAISE(ABORT, 'immutable generation checkpoint');
END;

CREATE TRIGGER IF NOT EXISTS gi_retry_in_place
BEFORE UPDATE ON generated_images
WHEN (NEW.retry_count <> OLD.retry_count
      OR (OLD.status IN ('failed','cancelled') AND NEW.status <> OLD.status))
 AND NOT (OLD.status IN ('failed','cancelled') AND NEW.status='pending'
          AND NEW.retry_count=OLD.retry_count+1 AND NEW.error_detail IS NULL
          AND NEW.started_at IS NULL AND NEW.finished_at IS NULL AND NEW.elapsed_ms IS NULL
          AND NEW.file_width IS NULL AND NEW.file_height IS NULL)
BEGIN
    SELECT RAISE(ABORT, 'invalid generation retry');
END;

CREATE TRIGGER IF NOT EXISTS gi_keep_result
BEFORE UPDATE ON generated_images
WHEN (OLD.status='succeeded' AND NEW.status <> OLD.status)
  OR (OLD.status = 'running' AND NEW.status = 'pending')
  OR (OLD.file_sha256 IS NOT NULL AND NEW.file_sha256 IS NOT OLD.file_sha256)
  OR (OLD.file_size_bytes IS NOT NULL AND NEW.file_size_bytes IS NOT OLD.file_size_bytes)
BEGIN
    SELECT RAISE(ABORT, 'generation result conflict');
END;
