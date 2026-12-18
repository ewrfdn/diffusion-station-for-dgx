-- 设计预演。只在已初始化且启用外键的临时训练库执行一次。
-- 一个批量 run 对应一个素材 Group。普通验证保持原有单图流程。
ALTER TABLE lora_eval_runs ADD COLUMN type TEXT NOT NULL DEFAULT 'evaluation'
    CHECK(type IN ('evaluation','batch'));
CREATE INDEX lora_eval_runs_type_created ON lora_eval_runs(type,created_at DESC,id DESC);

CREATE TRIGGER eval_type_check BEFORE INSERT ON lora_eval_runs
WHEN CASE NEW.type
    WHEN 'batch' THEN json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT 'integer'
                      OR json_extract(NEW.runtime_json,'$.images_per_prompt')<2
                      OR json_extract(NEW.runtime_json,'$.seed_mode') IS NOT 'random'
    ELSE json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT NULL
         AND (json_type(NEW.runtime_json,'$.images_per_prompt') IS NOT 'integer'
              OR json_extract(NEW.runtime_json,'$.images_per_prompt')<>1)
END
BEGIN SELECT RAISE(ABORT,'invalid images_per_prompt'); END;
CREATE TRIGGER eval_keep_type BEFORE UPDATE OF id,type ON lora_eval_runs
BEGIN SELECT RAISE(ABORT,'immutable eval identity'); END;
CREATE TRIGGER eval_no_replace_run BEFORE INSERT ON lora_eval_runs
WHEN EXISTS (SELECT 1 FROM lora_eval_runs WHERE id=NEW.id)
BEGIN SELECT RAISE(ABORT,'existing run'); END;

-- 两条明细路径互斥。旧验证仍按原写法先插样本再回填生成图 ID。
CREATE TRIGGER eval_samples_only BEFORE INSERT ON lora_eval_samples
WHEN EXISTS (SELECT 1 FROM lora_eval_runs WHERE id=NEW.run_id AND type='batch')
  OR EXISTS (SELECT 1 FROM generated_images WHERE id=NEW.generated_image_id AND origin='preference_candidate')
BEGIN SELECT RAISE(ABORT,'batch candidates do not belong to eval samples'); END;
CREATE TRIGGER eval_no_candidate_link BEFORE UPDATE OF generated_image_id ON lora_eval_samples
WHEN EXISTS (SELECT 1 FROM generated_images WHERE id=NEW.generated_image_id AND origin='preference_candidate')
BEGIN SELECT RAISE(ABORT,'batch candidate cannot become eval sample'); END;
CREATE TRIGGER train_no_candidate_link BEFORE INSERT ON lora_samples
WHEN EXISTS (SELECT 1 FROM generated_images WHERE id=NEW.generated_image_id AND origin='preference_candidate')
BEGIN SELECT RAISE(ABORT,'batch candidate cannot become train sample'); END;
CREATE TRIGGER train_no_candidate_update BEFORE UPDATE OF generated_image_id ON lora_samples
WHEN EXISTS (SELECT 1 FROM generated_images WHERE id=NEW.generated_image_id AND origin='preference_candidate')
BEGIN SELECT RAISE(ABORT,'batch candidate cannot become train sample'); END;

-- 一个素材生成 run 对应一个 Group。普通验证没有 Group。
CREATE TABLE preference_groups (
    id TEXT PRIMARY KEY NOT NULL,
    run_id TEXT NOT NULL UNIQUE REFERENCES lora_eval_runs(id) ON DELETE CASCADE,
    group_type TEXT NOT NULL CHECK(group_type='DPO'),
    item_count INTEGER NOT NULL CHECK(typeof(item_count)='integer' AND item_count>=2),
    val_prompt_set_id TEXT NOT NULL,
    params_json TEXT NOT NULL CHECK(CASE WHEN json_valid(params_json) THEN coalesce(
        json_type(params_json,'$.version')='integer' AND json_extract(params_json,'$.version')=1
        AND json_type(params_json,'$.request')='object'
        AND json_type(params_json,'$.run')='object'
        AND json_type(params_json,'$.run.runtime')='object'
        AND json_type(params_json,'$.run.asset_snapshot')='object'
        AND json_type(params_json,'$.prompts')='array' AND json_array_length(params_json,'$.prompts')>0,0)
        ELSE 0 END),
    created_at TEXT NOT NULL
);
CREATE INDEX pg_set ON preference_groups(val_prompt_set_id,created_at DESC);

-- 完整请求、实际生效值、提示词及各图 Seed 一次冻结。只读展开，不建逐词分组表。
CREATE VIEW preference_group_prompts AS
SELECT p.id AS group_id,p.run_id,
       json_extract(j.value,'$.prompt_item_id') AS prompt_item_id,
       json_extract(j.value,'$.index') AS prompt_index,
       json_extract(j.value,'$.label') AS label,
       json_extract(j.value,'$.text') AS prompt_text,
       json_extract(j.value,'$.encoding_key') AS encoding_key,
       json_extract(j.value,'$.cache_seed') AS cache_seed,
       json_extract(j.value,'$.seeds') AS seeds,
       json_extract(p.params_json,'$.run.runtime.images_per_prompt') AS images_per_prompt
FROM preference_groups p JOIN json_each(p.params_json,'$.prompts') j;

CREATE TRIGGER pg_snapshot BEFORE INSERT ON preference_groups
WHEN NOT EXISTS (
    SELECT 1 FROM lora_eval_runs r JOIN feature_caches f ON f.id=r.val_cache_id
    WHERE r.id=NEW.run_id AND r.type='batch' AND r.status='queued' AND r.retry_count=0
      AND NOT EXISTS (SELECT 1 FROM generation_rounds WHERE eval_run_id=r.id)
      AND r.val_prompt_set_id=NEW.val_prompt_set_id
      AND f.val_prompt_set_id=NEW.val_prompt_set_id AND f.cache_type='val_prompt' AND f.status='ready'
      AND f.model_id=json_extract(r.runtime_json,'$.model_id')
      AND json_extract(r.runtime_json,'$.seed_mode')='random'
      AND json_extract(NEW.params_json,'$.request.type')='batch'
      AND json_extract(NEW.params_json,'$.request.group_type')=NEW.group_type
      AND json_extract(NEW.params_json,'$.request.seed_mode')='random'
      AND json_extract(NEW.params_json,'$.request.val_prompt_set_id')=r.val_prompt_set_id
      AND json_extract(NEW.params_json,'$.request.lora_asset_id')=r.lora_asset_id
      AND json_extract(NEW.params_json,'$.request.images_per_prompt')=json_extract(r.runtime_json,'$.images_per_prompt')
      AND json_extract(NEW.params_json,'$.run.id')=r.id
      AND json_extract(NEW.params_json,'$.run.type')=r.type
      AND json_extract(NEW.params_json,'$.run.val_prompt_set_id')=r.val_prompt_set_id
      AND json_extract(NEW.params_json,'$.run.val_cache_id')=r.val_cache_id
      AND json_extract(NEW.params_json,'$.run.set_name')=r.set_name
      AND json_extract(NEW.params_json,'$.run.prompts_sha256')=r.prompts_sha256
      AND json_extract(NEW.params_json,'$.run.lora_asset_id')=r.lora_asset_id
      AND json_extract(NEW.params_json,'$.run.lora_sha256')=r.lora_sha256
      AND json_extract(NEW.params_json,'$.run.lora_weight')=r.lora_weight
      AND json_extract(NEW.params_json,'$.run.width')=r.width
      AND json_extract(NEW.params_json,'$.run.height')=r.height
      AND json_extract(NEW.params_json,'$.run.inference_steps')=r.inference_steps
      AND json_extract(NEW.params_json,'$.run.cfg_scale')=r.cfg_scale
      AND json_extract(NEW.params_json,'$.run.runtime.images_per_prompt')=json_extract(r.runtime_json,'$.images_per_prompt')
      AND json_extract(NEW.params_json,'$.run.runtime.seed_mode')='random'
      AND json_extract(NEW.params_json,'$.run.asset_snapshot.id')=r.lora_asset_id
      -- 检查原任务的全部配置路径和值，JSON 对象的键顺序不影响判断。
      AND NOT EXISTS (
          SELECT fullkey,type,atom FROM json_tree(r.runtime_json)
          EXCEPT SELECT fullkey,type,atom FROM json_tree(json_extract(NEW.params_json,'$.run.runtime'))
      )
      AND NOT EXISTS (
          SELECT fullkey,type,atom FROM json_tree(r.asset_snapshot_json)
          EXCEPT SELECT fullkey,type,atom FROM json_tree(json_extract(NEW.params_json,'$.run.asset_snapshot'))
      )
      AND f.item_count=json_array_length(NEW.params_json,'$.prompts')
      AND NEW.item_count=f.item_count*json_extract(r.runtime_json,'$.images_per_prompt')
      AND f.item_count=(SELECT count(*) FROM val_prompt_cache_items WHERE feature_cache_id=f.id)
)
BEGIN SELECT RAISE(ABORT,'invalid group snapshot or run'); END;

CREATE TRIGGER pg_check_prompts AFTER INSERT ON preference_groups
BEGIN
    SELECT CASE WHEN EXISTS (
        SELECT 1 FROM preference_group_prompts s JOIN lora_eval_runs r ON r.id=s.run_id
        LEFT JOIN val_prompt_cache_items i ON i.feature_cache_id=r.val_cache_id AND i.prompt_index=s.prompt_index
        LEFT JOIN val_prompt_embeddings e ON e.encoding_key=i.encoding_key
        WHERE s.group_id=NEW.id AND (
            typeof(s.prompt_item_id)<>'text' OR length(trim(s.prompt_item_id))=0
            OR typeof(s.prompt_index)<>'integer' OR e.status IS NOT 'ready'
            OR s.encoding_key IS NOT i.encoding_key OR s.label IS NOT i.label
            OR s.prompt_text IS NOT e.prompt_text OR typeof(s.cache_seed)<>'text'
            OR s.cache_seed IS NOT CAST(i.seed AS TEXT)
            OR json_type(s.seeds) IS NOT 'array' OR json_array_length(s.seeds)<>s.images_per_prompt
            OR s.images_per_prompt<>(SELECT count(DISTINCT value) FROM json_each(s.seeds)
                WHERE type='text' AND value=CAST(CAST(value AS INTEGER) AS TEXT) AND CAST(value AS INTEGER)>=0)
        )
    ) OR EXISTS (SELECT 1 FROM preference_group_prompts WHERE group_id=NEW.id
        GROUP BY group_id HAVING count(*)<>count(DISTINCT prompt_item_id) OR count(*)<>count(DISTINCT prompt_index))
    THEN RAISE(ABORT,'invalid prompt snapshot or seed plan') END;
END;

-- 每张图是 Group 的一个成员，同词序号从 0 开始。
CREATE TABLE preference_candidates (
    id TEXT PRIMARY KEY NOT NULL,
    group_id TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE CASCADE,
    prompt_item_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(typeof(ordinal)='integer' AND ordinal>=0),
    generated_image_id TEXT NOT NULL UNIQUE REFERENCES generated_images(id) ON DELETE RESTRICT,
    UNIQUE(group_id,prompt_item_id,ordinal)
);

-- 只在首次预建单图时自动生成成员。来源由服务端签发，统一表 gi_keep_input 禁止事后变更。
CREATE TRIGGER pc_bind_new_image AFTER INSERT ON generated_images
WHEN NEW.origin='preference_candidate'
BEGIN
    SELECT CASE WHEN NEW.status<>'pending' OR NEW.retry_count<>0
        OR json_type(NEW.params_json,'$.source.run_id') IS NOT 'text'
        OR json_type(NEW.params_json,'$.source.prompt_item_id') IS NOT 'text'
        OR json_type(NEW.params_json,'$.source.group_id') IS NOT 'text'
        OR json_type(NEW.params_json,'$.source.candidate_id') IS NOT 'text'
        OR length(trim(json_extract(NEW.params_json,'$.source.candidate_id')))=0
        OR json_type(NEW.params_json,'$.source.ordinal') IS NOT 'integer'
        OR json_type(NEW.params_json,'$.source.prompt_index') IS NOT 'integer'
        THEN RAISE(ABORT,'invalid candidate input or owner') END;
    INSERT INTO preference_candidates(id,group_id,prompt_item_id,ordinal,generated_image_id)
        VALUES(json_extract(NEW.params_json,'$.source.candidate_id'),
               json_extract(NEW.params_json,'$.source.group_id'),
               json_extract(NEW.params_json,'$.source.prompt_item_id'),
               json_extract(NEW.params_json,'$.source.ordinal'),NEW.id);
END;

CREATE TRIGGER pc_input BEFORE INSERT ON preference_candidates
WHEN NOT EXISTS (
    SELECT 1 FROM preference_groups p JOIN lora_eval_runs r ON r.id=p.run_id
    JOIN preference_group_prompts t ON t.group_id=p.id AND t.prompt_item_id=NEW.prompt_item_id
    JOIN generated_images g ON g.id=NEW.generated_image_id
    WHERE p.id=NEW.group_id AND r.type='batch' AND r.status='queued' AND r.retry_count=0
      AND NOT EXISTS (SELECT 1 FROM generation_rounds WHERE eval_run_id=r.id)
      AND g.origin='preference_candidate' AND g.status='pending' AND g.retry_count=0
      AND NEW.ordinal<json_extract(r.runtime_json,'$.images_per_prompt')
      AND json_extract(g.params_json,'$.source.run_id')=r.id
      AND json_extract(g.params_json,'$.source.group_id')=p.id
      AND json_extract(g.params_json,'$.source.candidate_id')=NEW.id
      AND json_extract(g.params_json,'$.source.ordinal')=NEW.ordinal
      AND g.model_id=json_extract(r.runtime_json,'$.model_id') AND g.prompt_cache_id=r.val_cache_id AND g.encoding_key=t.encoding_key
      AND json_extract(g.params_json,'$.positive_prompt')=t.prompt_text
      AND json_extract(g.params_json,'$.source.prompt_index')=t.prompt_index
      AND json_extract(g.params_json,'$.source.prompt_item_id')=t.prompt_item_id
      AND json_extract(g.params_json,'$.seed')=json_extract(t.seeds,'$['||NEW.ordinal||']')
      AND coalesce(json_extract(g.params_json,'$.cache_seed'),json_extract(g.params_json,'$.seed'))=t.cache_seed
      AND json_extract(g.params_json,'$.runtime.lora_sha256')=r.lora_sha256
      AND json_extract(g.params_json,'$.width')=r.width
      AND json_extract(g.params_json,'$.height')=r.height
      AND json_extract(g.params_json,'$.steps')=r.inference_steps
      AND json_extract(g.params_json,'$.cfg_scale')=r.cfg_scale
      AND json_extract(g.params_json,'$.lora_weight')=r.lora_weight
      AND json_extract(g.params_json,'$.negative_prompt') IS json_extract(r.runtime_json,'$.negative_prompt')
      AND json_extract(g.params_json,'$.sampler') IS json_extract(r.runtime_json,'$.sampler')
      AND json_extract(g.params_json,'$.scheduler') IS json_extract(r.runtime_json,'$.scheduler')
      AND NOT EXISTS (
          SELECT 1 FROM preference_candidates c JOIN generated_images other ON other.id=c.generated_image_id
          WHERE c.group_id=p.id AND c.prompt_item_id=t.prompt_item_id AND json_extract(other.params_json,'$.seed')=json_extract(g.params_json,'$.seed')
      )
)
BEGIN SELECT RAISE(ABORT,'candidate input, owner, ordinal or seed mismatch'); END;

-- 已整组删除的任务不能重试或接收迟到的成功结果。统一生成历史保留，不转给其他组。
CREATE TRIGGER pc_require_owner BEFORE UPDATE OF status,retry_count ON generated_images
WHEN OLD.origin='preference_candidate' AND NOT EXISTS (
    SELECT 1 FROM preference_candidates WHERE generated_image_id=OLD.id
)
BEGIN SELECT RAISE(ABORT,'candidate job removed'); END;

CREATE TRIGGER eval_no_active_delete BEFORE DELETE ON lora_eval_runs
WHEN OLD.type='batch' AND (OLD.status IN ('queued','running') OR EXISTS (
    SELECT 1 FROM preference_groups p
    JOIN preference_candidates c ON c.group_id=p.id JOIN generated_images g ON g.id=c.generated_image_id
    WHERE p.run_id=OLD.id AND g.status IN ('pending','running')
))
BEGIN SELECT RAISE(ABORT,'cancel active generation before deleting batch'); END;

CREATE TRIGGER pc_keep_file BEFORE UPDATE OF file_state,file_relpath ON generated_images
WHEN EXISTS (SELECT 1 FROM preference_candidates WHERE generated_image_id=OLD.id)
 AND (NEW.file_state='purged' OR (NEW.file_state IN ('available','unverified','missing')
      AND NEW.file_relpath IS NOT 'generated/'||NEW.id||'/image.png'))
BEGIN
    SELECT RAISE(ABORT,'candidate needs independent archive');
END;

-- 进度按提示词分别聚合。一个 Group 有多行进度，但只存一条 Group 记录。
CREATE VIEW preference_group_progress AS
SELECT t.group_id,t.run_id,t.prompt_item_id,t.prompt_index,t.images_per_prompt,
       count(c.id) AS linked_count,
       count(CASE WHEN g.status='succeeded' AND g.file_state='available' THEN 1 END) AS available_count,
       count(DISTINCT CASE WHEN g.status='succeeded' AND g.file_state='available' THEN g.file_sha256 END) AS distinct_count
FROM preference_group_prompts t
LEFT JOIN preference_candidates c ON c.group_id=t.group_id AND c.prompt_item_id=t.prompt_item_id
LEFT JOIN generated_images g ON g.id=c.generated_image_id
GROUP BY t.group_id,t.run_id,t.prompt_item_id,t.prompt_index,t.images_per_prompt;

CREATE TRIGGER eval_plan_ready BEFORE INSERT ON generation_rounds
WHEN EXISTS (SELECT 1 FROM lora_eval_runs WHERE id=NEW.eval_run_id AND type='batch' AND retry_count=0)
 AND NOT EXISTS (
    SELECT 1 FROM preference_groups p
    WHERE p.run_id=NEW.eval_run_id
      AND p.item_count=(SELECT count(*) FROM preference_candidates WHERE group_id=p.id)
      AND NOT EXISTS (SELECT 1 FROM preference_group_progress
          WHERE group_id=p.id AND linked_count<>images_per_prompt)
 )
BEGIN SELECT RAISE(ABORT,'incomplete batch plan'); END;

-- 轮次沿用 eval_run_id。只有派发明细的 prompt_index 用扁平图位，原始提示词索引保持不变。
CREATE TRIGGER pc_dispatch_owner BEFORE INSERT ON generation_round_items
WHEN EXISTS (SELECT 1 FROM generation_rounds d JOIN lora_eval_runs r ON r.id=d.eval_run_id
             WHERE d.id=NEW.round_id AND r.type='batch')
 OR EXISTS (SELECT 1 FROM generated_images WHERE id=NEW.generated_image_id AND origin='preference_candidate')
BEGIN
    SELECT CASE WHEN NOT EXISTS (
        SELECT 1 FROM generation_rounds d
        JOIN lora_eval_runs r ON r.id=d.eval_run_id AND r.type='batch'
        JOIN preference_groups p ON p.run_id=r.id
        JOIN preference_candidates c ON c.group_id=p.id
        JOIN generated_images g ON g.id=c.generated_image_id
        WHERE d.id=NEW.round_id AND d.action='generate' AND g.id=NEW.generated_image_id
          AND g.status='pending' AND g.retry_count=NEW.retry_count
          AND NEW.prompt_index=json_extract(g.params_json,'$.source.prompt_index')*json_extract(r.runtime_json,'$.images_per_prompt')+c.ordinal
    ) THEN RAISE(ABORT,'dispatch owner or position mismatch') END;
END;

-- 一次提交一行。kind 与 rubric_version 标识独立评审任务，revision 按同一 Group 内的提示词独立递增。
CREATE TABLE preference_annotations (
    id TEXT PRIMARY KEY NOT NULL,
    group_id TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE CASCADE,
    prompt_item_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    revision INTEGER NOT NULL CHECK(typeof(revision)='integer' AND revision>0),
    kind TEXT NOT NULL CHECK(kind IN ('pairwise','rewards')),
    role TEXT NOT NULL CHECK(role IN ('vote','decision')),
    actor_type TEXT NOT NULL CHECK(actor_type IN ('human','model','rule')),
    actor_ref TEXT NOT NULL CHECK(length(trim(actor_ref))>0),
    rubric_version TEXT NOT NULL CHECK(length(trim(rubric_version))>0),
    validate_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(group_id,prompt_item_id,request_id),
    UNIQUE(group_id,prompt_item_id,revision),
    CHECK(CASE WHEN json_valid(validate_json) THEN coalesce(
      json_type(validate_json)='object' AND json_type(validate_json,'$.version')='integer'
      AND json_extract(validate_json,'$.version')=1
      AND json_type(validate_json,'$.decision')='text'
      AND CASE kind
        WHEN 'pairwise' THEN json_type(validate_json,'$.scores') IS NULL AND (
           (json_extract(validate_json,'$.decision')='pair'
            AND json_type(validate_json,'$.chosen_id')='text'
            AND json_type(validate_json,'$.rejected_id')='text'
            AND json_extract(validate_json,'$.chosen_id')<>json_extract(validate_json,'$.rejected_id'))
           OR (json_extract(validate_json,'$.decision') IN ('tie','skip','both_bad','unsure','withdrawn')
            AND json_type(validate_json,'$.chosen_id') IS NULL AND json_type(validate_json,'$.rejected_id') IS NULL))
        WHEN 'rewards' THEN json_type(validate_json,'$.chosen_id') IS NULL AND json_type(validate_json,'$.rejected_id') IS NULL AND (
           (json_extract(validate_json,'$.decision')='scored' AND json_type(validate_json,'$.scores')='array')
           OR (json_extract(validate_json,'$.decision') IN ('skip','withdrawn') AND json_type(validate_json,'$.scores') IS NULL))
      END,0) ELSE 0 END)
);
CREATE INDEX pa_stream ON preference_annotations(group_id,prompt_item_id,kind,rubric_version,role,revision DESC);

CREATE TRIGGER pa_check BEFORE INSERT ON preference_annotations
BEGIN
    SELECT CASE WHEN NOT EXISTS (SELECT 1 FROM preference_candidates WHERE group_id=NEW.group_id
        AND prompt_item_id=NEW.prompt_item_id) THEN RAISE(ABORT,'unknown group prompt') END;
    SELECT CASE WHEN NEW.revision<>(SELECT coalesce(max(revision),0)+1 FROM preference_annotations WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id)
        THEN RAISE(ABORT,'stale annotation revision') END;
    SELECT CASE WHEN json_extract(NEW.validate_json,'$.decision')<>'withdrawn' AND NOT EXISTS (
        SELECT 1 FROM preference_group_progress WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id AND available_count=images_per_prompt
          AND (NEW.kind<>'pairwise' OR distinct_count=images_per_prompt)
    ) THEN RAISE(ABORT,'group not ready') END;
    SELECT CASE WHEN NEW.kind='pairwise' AND json_extract(NEW.validate_json,'$.decision')='pair'
      AND 2<>(SELECT count(*) FROM preference_candidates
        WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id AND id IN (json_extract(NEW.validate_json,'$.chosen_id'),
                                               json_extract(NEW.validate_json,'$.rejected_id')))
      THEN RAISE(ABORT,'pair must name two candidates in this group') END;
    SELECT CASE WHEN NEW.kind='rewards' AND json_extract(NEW.validate_json,'$.decision')='scored' AND (
      (SELECT count(*) FROM preference_candidates WHERE group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id)
        <> json_array_length(NEW.validate_json,'$.scores')
      OR json_array_length(NEW.validate_json,'$.scores')<>(
        SELECT count(DISTINCT c.id) FROM json_each(NEW.validate_json,'$.scores') s
        JOIN preference_candidates c ON c.group_id=NEW.group_id AND c.prompt_item_id=NEW.prompt_item_id AND c.id=json_extract(s.value,'$.candidate_id')
        WHERE s.type='object' AND json_type(s.value,'$.candidate_id')='text'
          AND json_type(s.value,'$.reward') IN ('integer','real')
          AND abs(CAST(json_extract(s.value,'$.reward') AS REAL))<=1.7976931348623157e308
      )
    ) THEN RAISE(ABORT,'expected one finite reward per candidate') END;
END;

-- 先找最新裁决，再判断当前结果。撤回、平局与无效票均不会让旧裁决重新生效。
CREATE VIEW preference_current_decisions AS
SELECT a.* FROM preference_annotations a
WHERE a.role='decision' AND NOT EXISTS (
    SELECT 1 FROM preference_annotations n
    WHERE n.group_id=a.group_id AND n.prompt_item_id=a.prompt_item_id AND n.kind=a.kind AND n.rubric_version=a.rubric_version
      AND n.role='decision' AND n.revision>a.revision
);

-- 禁止用 REPLACE 绕过不可变约束。SQLite 的替换删除不一定触发 DELETE 触发器。
CREATE TRIGGER pg_insert_only BEFORE INSERT ON preference_groups
WHEN EXISTS (SELECT 1 FROM preference_groups WHERE id=NEW.id OR
             run_id=NEW.run_id)
BEGIN SELECT RAISE(ABORT,'cannot replace prompt group'); END;
CREATE TRIGGER pc_insert_only BEFORE INSERT ON preference_candidates
WHEN EXISTS (SELECT 1 FROM preference_candidates WHERE id=NEW.id OR generated_image_id=NEW.generated_image_id
             OR (group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id AND ordinal=NEW.ordinal))
BEGIN SELECT RAISE(ABORT,'cannot replace candidate'); END;
CREATE TRIGGER pa_insert_only BEFORE INSERT ON preference_annotations
WHEN EXISTS (SELECT 1 FROM preference_annotations WHERE id=NEW.id OR
             (group_id=NEW.group_id AND prompt_item_id=NEW.prompt_item_id AND (request_id=NEW.request_id OR revision=NEW.revision)))
BEGIN SELECT RAISE(ABORT,'cannot replace annotation'); END;

-- 父行存在说明这是直接删除。SQLite 级联至子表时父行已经移除。
CREATE TRIGGER preference_groups_no_update BEFORE UPDATE ON preference_groups
BEGIN SELECT RAISE(ABORT,'immutable preference row'); END;
CREATE TRIGGER preference_groups_no_delete BEFORE DELETE ON preference_groups
WHEN EXISTS(SELECT 1 FROM lora_eval_runs WHERE id=OLD.run_id)
BEGIN SELECT RAISE(ABORT,'delete owning run only'); END;
CREATE TRIGGER preference_candidates_no_update BEFORE UPDATE ON preference_candidates
BEGIN SELECT RAISE(ABORT,'immutable preference row'); END;
CREATE TRIGGER preference_candidates_no_delete BEFORE DELETE ON preference_candidates
WHEN EXISTS(SELECT 1 FROM preference_groups WHERE id=OLD.group_id)
BEGIN SELECT RAISE(ABORT,'delete owning run only'); END;
CREATE TRIGGER preference_annotations_no_update BEFORE UPDATE ON preference_annotations
BEGIN SELECT RAISE(ABORT,'immutable preference row'); END;
CREATE TRIGGER preference_annotations_no_delete BEFORE DELETE ON preference_annotations
WHEN EXISTS(SELECT 1 FROM preference_groups WHERE id=OLD.group_id)
BEGIN SELECT RAISE(ABORT,'delete owning run only'); END;
