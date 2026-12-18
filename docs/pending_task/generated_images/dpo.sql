-- DPO 服务用候选记录显式分组。同组条件由服务按批次配置校验。
CREATE TABLE preference_candidates (
    id TEXT PRIMARY KEY NOT NULL,
    group_id TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE RESTRICT,
    ordinal INTEGER NOT NULL CHECK (ordinal >= 0),
    planned_seed INTEGER NOT NULL CHECK (typeof(planned_seed) = 'integer' AND planned_seed >= 0),
    generated_image_id TEXT NOT NULL REFERENCES generated_images(id) ON DELETE RESTRICT,
    UNIQUE (group_id, ordinal),
    UNIQUE (group_id, planned_seed),
    UNIQUE (group_id, generated_image_id),
    UNIQUE (group_id, id)
);
CREATE INDEX preference_candidates_image ON preference_candidates(generated_image_id);

-- 生成前预建候选，或引用已核验并独立归档的图。
CREATE TRIGGER candidate_check_input BEFORE INSERT ON preference_candidates
WHEN NOT EXISTS (
    SELECT 1 FROM preference_groups p
    JOIN generated_images g ON g.id=NEW.generated_image_id
    WHERE p.id=NEW.group_id AND json_extract(g.params_json,'$.positive_prompt')=p.final_prompt
      AND json_extract(g.params_json,'$.seed')=CAST(NEW.planned_seed AS TEXT)
      AND ((g.origin='preference_candidate' AND g.status='pending')
        OR (g.status='succeeded' AND g.file_state='available'
            AND g.file_relpath='generated/' || g.id || '/image.png'))
)
BEGIN
    SELECT RAISE(ABORT, 'candidate input or archive mismatch');
END;

-- 失败重试只更新 generated_images 的原行，组内候选永远指向同一个出图 ID。
CREATE TRIGGER candidate_keep_slot
BEFORE UPDATE OF id,group_id,ordinal,planned_seed,generated_image_id ON preference_candidates
BEGIN
    SELECT RAISE(ABORT, 'immutable candidate slot');
END;

CREATE TRIGGER candidate_keep_file BEFORE UPDATE OF file_state,file_relpath ON generated_images
WHEN EXISTS (SELECT 1 FROM preference_candidates WHERE generated_image_id=OLD.id)
 AND (NEW.file_state='purged' OR (NEW.file_state IN ('available','unverified','missing')
      AND NEW.file_relpath<>'generated/' || NEW.id || '/image.png'))
BEGIN
    SELECT RAISE(ABORT, 'candidate requires an independent archive');
END;
