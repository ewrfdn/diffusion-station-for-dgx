-- 一个素材生成 run 对应一个 Group。普通验证没有 Group。
CREATE TABLE IF NOT EXISTS preference_groups (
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
CREATE INDEX IF NOT EXISTS pg_set ON preference_groups(val_prompt_set_id,created_at DESC);

-- 每张图是 Group 的一个成员，同词序号从 0 开始。
CREATE TABLE IF NOT EXISTS preference_candidates (
    id TEXT PRIMARY KEY NOT NULL,
    group_id TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE CASCADE,
    prompt_item_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL CHECK(typeof(ordinal)='integer' AND ordinal>=0),
    generated_image_id TEXT NOT NULL UNIQUE REFERENCES generated_images(id) ON DELETE RESTRICT,
    UNIQUE(group_id,prompt_item_id,ordinal)
);

-- 一次提交一行。kind 与 rubric_version 标识独立评审任务，revision 按同一 Group 内的提示词独立递增。
CREATE TABLE IF NOT EXISTS preference_annotations (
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
CREATE INDEX IF NOT EXISTS pa_stream ON preference_annotations(group_id,prompt_item_id,kind,rubric_version,role,revision DESC);
