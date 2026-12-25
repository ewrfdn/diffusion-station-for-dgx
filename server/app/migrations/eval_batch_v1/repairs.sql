-- Manual images have no generation round or seed. Keep the original dispatch plan immutable.
CREATE TABLE IF NOT EXISTS preference_repairs (
    id TEXT PRIMARY KEY NOT NULL CHECK(id GLOB 'pr_*'),
    group_id TEXT NOT NULL REFERENCES preference_groups(id) ON DELETE CASCADE,
    prompt_item_id TEXT NOT NULL,
    source_candidate_id TEXT NOT NULL REFERENCES preference_candidates(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL CHECK(typeof(ordinal)='integer' AND ordinal>=0),
    generated_image_id TEXT NOT NULL UNIQUE CHECK(length(generated_image_id)=67 AND generated_image_id GLOB 'gi_*'),
    file_sha256 TEXT NOT NULL CHECK(length(file_sha256)=64),
    file_size_bytes INTEGER NOT NULL CHECK(file_size_bytes>0),
    file_state TEXT NOT NULL DEFAULT 'available' CHECK(file_state IN ('available','missing','invalid')),
    request_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    UNIQUE(group_id,prompt_item_id,ordinal),
    UNIQUE(group_id,prompt_item_id,request_id),
    UNIQUE(group_id,file_sha256)
);

CREATE TRIGGER IF NOT EXISTS repair_source BEFORE INSERT ON preference_repairs
WHEN NOT EXISTS (
    SELECT 1 FROM preference_candidates c JOIN generated_images g ON g.id=c.generated_image_id
    JOIN preference_group_progress p ON p.group_id=c.group_id AND p.prompt_item_id=c.prompt_item_id
    WHERE c.id=NEW.source_candidate_id AND c.group_id=NEW.group_id AND c.prompt_item_id=NEW.prompt_item_id
      AND p.available_count=p.images_per_prompt AND g.file_state='available'
      AND NEW.ordinal=p.images_per_prompt+(SELECT count(*) FROM preference_repairs r
          WHERE r.group_id=c.group_id AND r.prompt_item_id=c.prompt_item_id)
) OR EXISTS (SELECT 1 FROM generated_images WHERE id=NEW.generated_image_id)
   OR EXISTS (SELECT 1 FROM preference_candidates WHERE id=NEW.id)
BEGIN SELECT RAISE(ABORT,'invalid manual repair source or ordinal'); END;

CREATE TRIGGER IF NOT EXISTS repair_immutable BEFORE UPDATE OF
    id,group_id,prompt_item_id,source_candidate_id,ordinal,generated_image_id,file_sha256,file_size_bytes,request_id,created_at
ON preference_repairs
BEGIN SELECT RAISE(ABORT,'immutable manual repair'); END;

CREATE TRIGGER IF NOT EXISTS repair_insert_only BEFORE INSERT ON preference_repairs
WHEN EXISTS (SELECT 1 FROM preference_repairs WHERE id=NEW.id OR generated_image_id=NEW.generated_image_id
             OR (group_id=NEW.group_id AND (file_sha256=NEW.file_sha256 OR
                 (prompt_item_id=NEW.prompt_item_id AND (request_id=NEW.request_id OR ordinal=NEW.ordinal)))))
BEGIN SELECT RAISE(ABORT,'cannot replace manual repair'); END;

CREATE TRIGGER IF NOT EXISTS repair_delete_with_owner BEFORE DELETE ON preference_repairs
WHEN EXISTS (SELECT 1 FROM preference_groups WHERE id=OLD.group_id)
BEGIN SELECT RAISE(ABORT,'delete owning run only'); END;

-- Only human review, links and export include repairs. Model requests use preference_candidates.
CREATE VIEW IF NOT EXISTS preference_review_candidates AS
SELECT c.id,c.group_id,c.prompt_item_id,c.ordinal,c.generated_image_id,g.status,g.file_state,
       g.file_sha256,g.file_relpath,g.file_size_bytes,g.file_width AS width,g.file_height AS height,
       json_extract(g.params_json,'$.seed') AS seed_text,NULL AS source_candidate_id,
       json_extract(g.params_json,'$.positive_prompt') AS prompt,g.error_detail,
       json_extract(g.params_json,'$.source.prompt_index') AS prompt_index
FROM preference_candidates c JOIN generated_images g ON g.id=c.generated_image_id
WHERE g.origin='preference_candidate'
UNION ALL
SELECT r.id,r.group_id,r.prompt_item_id,r.ordinal,r.generated_image_id,'succeeded',r.file_state,
       r.file_sha256,'generated/'||r.generated_image_id||'/image.png',r.file_size_bytes,g.file_width,g.file_height,
       NULL,r.source_candidate_id,json_extract(g.params_json,'$.positive_prompt'),NULL,
       json_extract(g.params_json,'$.source.prompt_index')
FROM preference_repairs r JOIN preference_candidates c ON c.id=r.source_candidate_id
JOIN generated_images g ON g.id=c.generated_image_id;
