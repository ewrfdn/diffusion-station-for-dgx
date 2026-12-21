-- 备选方案。首版复用普通任务和偏好票，无需执行本文件。
-- SQLite 设计验证稿。仅供已初始化的空白测试库使用。
-- 一项任务固定一个素材组，每条提示词的所有候选共同形成一条执行明细。
PRAGMA foreign_keys = ON;
BEGIN IMMEDIATE;

CREATE TABLE model_review_items (
    task_id            TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    prompt_item_id     TEXT NOT NULL,
    group_id           TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE RESTRICT,
    expected_revision  INTEGER NOT NULL CHECK (
        typeof(expected_revision) = 'integer' AND expected_revision BETWEEN 0 AND 9223372036854775806
    ),
    display_order_json TEXT NOT NULL CHECK (
        CASE WHEN json_valid(display_order_json) THEN
            json_type(display_order_json) = 'array' AND json_array_length(display_order_json) BETWEEN 2 AND 32
        ELSE 0 END
    ),

    status             TEXT NOT NULL DEFAULT 'pending' CHECK (
        status IN ('pending', 'running', 'succeeded', 'failed', 'skipped', 'conflict', 'unknown')
    ),
    attempts           INTEGER NOT NULL DEFAULT 0 CHECK (typeof(attempts) = 'integer' AND attempts >= 0),
    annotation_id      TEXT UNIQUE REFERENCES preference_annotations(id) ON DELETE RESTRICT,
    error_code         TEXT,
    last_error         TEXT,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL,
    started_at         TEXT,
    finished_at        TEXT,

    PRIMARY KEY (task_id, prompt_item_id),
    CHECK ((status = 'succeeded') = (annotation_id IS NOT NULL)),
    CHECK ((attempts > 0) = (started_at IS NOT NULL)),
    CHECK (status NOT IN ('running', 'succeeded', 'unknown') OR attempts > 0),
    CHECK ((status IN ('succeeded', 'failed', 'skipped', 'conflict')) = (finished_at IS NOT NULL))
);

CREATE INDEX mri_task_status ON model_review_items(task_id, status, prompt_item_id);
-- 同词共用修订号。对未结束或结果未知的项，阻止另一个批任务并发派发。
CREATE UNIQUE INDEX mri_active_prompt ON model_review_items(group_id, prompt_item_id)
    WHERE status IN ('pending', 'running', 'unknown');

-- 插入时锁定任务与素材组归属。候选列表必须是该词全部候选的一次排列。
CREATE TRIGGER mri_check_input BEFORE INSERT ON model_review_items
BEGIN
    SELECT CASE WHEN NEW.status <> 'pending' OR NEW.attempts <> 0 OR NOT EXISTS (
        SELECT 1 FROM tasks t
        JOIN preference_group_prompts p ON p.group_id = NEW.group_id AND p.prompt_item_id = NEW.prompt_item_id
        WHERE t.id = NEW.task_id AND t.task_type = 'model_review' AND t.deletion_pending = 0
          AND json_extract(t.params_json, '$.group_id') = NEW.group_id
          AND p.images_per_prompt = json_array_length(NEW.display_order_json)
          AND p.images_per_prompt = (
              SELECT count(DISTINCT c.id)
              FROM json_each(NEW.display_order_json) j JOIN preference_candidates c ON c.id = j.value
              WHERE j.type = 'text' AND c.group_id = NEW.group_id AND c.prompt_item_id = NEW.prompt_item_id
          )
    ) THEN RAISE(ABORT, 'invalid review task, group or candidate order') END;
END;

CREATE TRIGGER mri_keep_input BEFORE UPDATE OF
    task_id, prompt_item_id, group_id, expected_revision, display_order_json, created_at
ON model_review_items
WHEN NEW.task_id IS NOT OLD.task_id OR NEW.prompt_item_id IS NOT OLD.prompt_item_id
  OR NEW.group_id IS NOT OLD.group_id
  OR NEW.expected_revision IS NOT OLD.expected_revision OR NEW.display_order_json IS NOT OLD.display_order_json
  OR NEW.created_at IS NOT OLD.created_at
BEGIN SELECT RAISE(ABORT, 'immutable review input'); END;

-- 只允许回填本次请求的模型票。人员采纳或改判产生的行另行保留。
CREATE TRIGGER mri_check_vote BEFORE UPDATE OF status, annotation_id ON model_review_items
WHEN NEW.status = 'succeeded' AND NOT EXISTS (
    SELECT 1 FROM preference_annotations a JOIN tasks t ON t.id = NEW.task_id
    JOIN llm_calls c ON c.id = json_extract(a.validate_json, '$.judge_context.llm_call_id')
                    AND c.task_id = t.id AND c.status = 'succeeded'
    WHERE a.id = NEW.annotation_id AND a.group_id = NEW.group_id AND a.prompt_item_id = NEW.prompt_item_id
      AND a.revision = NEW.expected_revision + 1
      AND json_extract(a.validate_json, '$.judge_context.task_id') = t.id
      AND a.actor_type = 'model' AND a.role = 'vote'
      AND a.kind = json_extract(t.params_json, '$.kind')
      AND a.rubric_version = json_extract(t.params_json, '$.rubric_version')
      AND json_extract(a.validate_json, '$.judge_context.model_id') = json_extract(t.params_json, '$.model_id')
      AND json_extract(a.validate_json, '$.judge_context.template_sha256') = c.prefix_hash
      AND c.prefix_hash = json_extract(t.params_json, '$.snapshot.template_sha256')
      AND json_type(a.validate_json, '$.display_order') = 'array'
      AND json_extract(a.validate_json, '$.display_order') = json(NEW.display_order_json)
)
BEGIN SELECT RAISE(ABORT, 'review vote does not match this request'); END;

-- 通过原票内的 llm_call_id 关联调用，无需修改 llm_calls。

COMMIT;
