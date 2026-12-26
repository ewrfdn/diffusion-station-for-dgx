-- SQLite 设计验证用例，假设已有当前版本的完整业务表。仅适用于隔离副本。
-- 正式实现需在 Peewee 初始化和编号迁移中分别处理空库、缺表、旧列及重复启动。
-- images 记录确定的内容。可选托管副本的路径相对专用存储根，不能填外部原图路径。
CREATE TABLE images (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_sha256 TEXT NOT NULL UNIQUE
        CHECK (length(file_sha256) = 64 AND file_sha256 NOT GLOB '*[^0-9a-f]*'),
    file_size_bytes INTEGER NOT NULL CHECK (file_size_bytes > 0),
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    media_type TEXT NOT NULL CHECK (media_type IN ('image/png','image/jpeg','image/webp','image/gif')),
    phash TEXT CHECK (phash IS NULL OR (length(phash)=16 AND phash NOT GLOB '*[^0-9a-f]*')),
    managed_relpath TEXT UNIQUE CHECK (managed_relpath IS NULL OR (
        length(managed_relpath)>0 AND substr(managed_relpath,1,1)<>'/'
        AND instr(managed_relpath, char(92))=0 AND instr(managed_relpath, ':')=0
        AND instr('/'||managed_relpath||'/', '/../')=0 AND instr('/'||managed_relpath||'/', '/./')=0
        AND instr(managed_relpath, '//')=0 AND instr(managed_relpath, char(0))=0)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX images_phash_idx ON images(phash) WHERE phash IS NOT NULL;
CREATE TRIGGER images_keep_content
BEFORE UPDATE OF id, file_sha256, file_size_bytes, width, height, media_type ON images
BEGIN
    SELECT RAISE(ABORT, 'immutable image content');
END;

-- 旧 caption_items.image_id 仍指 extracted_images.id，和内容 ID 分开。
ALTER TABLE extracted_images ADD COLUMN content_image_id INTEGER REFERENCES images(id) ON DELETE RESTRICT;
ALTER TABLE caption_items ADD COLUMN content_image_id INTEGER REFERENCES images(id) ON DELETE RESTRICT;
ALTER TABLE generated_images ADD COLUMN content_image_id INTEGER REFERENCES images(id) ON DELETE RESTRICT;
ALTER TABLE preference_repairs ADD COLUMN content_image_id INTEGER REFERENCES images(id) ON DELETE RESTRICT;
CREATE INDEX extracted_content_idx ON extracted_images(content_image_id);
CREATE INDEX caption_content_idx ON caption_items(content_image_id);
CREATE INDEX generated_output_idx ON generated_images(content_image_id);
CREATE INDEX repair_content_idx ON preference_repairs(content_image_id);

-- 标注任务的参考图快照有别于被标注的目标图片，保留任务原有图号。
CREATE TABLE caption_reference_images (
    task_id TEXT NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (typeof(position)='integer' AND position >= 0),
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE RESTRICT,
    PRIMARY KEY (task_id, position)
);
CREATE INDEX caption_reference_image_idx ON caption_reference_images(image_id);

-- 用于核对旧路径的只读视图。同一物理路径可能有多条来源记录。
-- 资格和路径由各来源的服务校验，视图不能作为下载接口或自动清理文件的依据。
CREATE VIEW image_locations AS
SELECT content_image_id AS image_id, 'frame' AS source, CAST(id AS TEXT) AS owner_id,
       'absolute' AS root_kind, path AS locator FROM extracted_images WHERE content_image_id IS NOT NULL
UNION ALL
SELECT content_image_id, 'caption', CAST(id AS TEXT), 'absolute', path
  FROM caption_items WHERE content_image_id IS NOT NULL
UNION ALL
SELECT content_image_id, 'generation', id, 'train_work', file_relpath FROM generated_images
 WHERE content_image_id IS NOT NULL AND file_relpath IS NOT NULL
UNION ALL
SELECT content_image_id, 'repair', id, 'train_work', 'generated/'||generated_image_id||'/image.png'
  FROM preference_repairs WHERE content_image_id IS NOT NULL
UNION ALL
SELECT id, 'managed', CAST(id AS TEXT), 'managed', managed_relpath FROM images WHERE managed_relpath IS NOT NULL;
