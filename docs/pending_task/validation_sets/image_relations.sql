-- SQLite 设计样例。仅在临时库验证，不是应用迁移。
-- 先在具有完整业务表的隔离副本加载 ../unified_images.sql，共用其中的 images。
-- 父表沿用 val_prompt_items、val_prompt_cache_items 和 generated_images。
-- 每个连接都启用 PRAGMA foreign_keys = ON。

-- 所属集合由 val_prompt_items.set_id 推导。position 从 0 开始。
CREATE TABLE val_prompt_item_images (
    item_id TEXT NOT NULL REFERENCES val_prompt_items(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (typeof(position) = 'integer' AND position >= 0),
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE RESTRICT,
    original_name TEXT NOT NULL,
    PRIMARY KEY (item_id, position)
);
CREATE INDEX val_prompt_item_images_image_idx ON val_prompt_item_images(image_id);

-- 缓存与历史保留自己的输入关联，保证即使编辑原集合也可回看当时的图。
CREATE TABLE val_prompt_cache_images (
    feature_cache_id TEXT NOT NULL,
    prompt_index INTEGER NOT NULL,
    position INTEGER NOT NULL CHECK (typeof(position) = 'integer' AND position >= 0),
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE RESTRICT,
    PRIMARY KEY (feature_cache_id, prompt_index, position),
    FOREIGN KEY (feature_cache_id, prompt_index)
        REFERENCES val_prompt_cache_items(feature_cache_id, prompt_index) ON DELETE CASCADE
);
CREATE INDEX val_prompt_cache_images_image_idx ON val_prompt_cache_images(image_id);

CREATE TABLE generated_image_inputs (
    generated_image_id TEXT NOT NULL REFERENCES generated_images(id) ON DELETE CASCADE,
    position INTEGER NOT NULL CHECK (typeof(position) = 'integer' AND position >= 0),
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE RESTRICT,
    PRIMARY KEY (generated_image_id, position)
);
CREATE INDEX generated_image_inputs_image_idx ON generated_image_inputs(image_id);

-- 在同一事务完成全部关联变更后，对每个候选 ID 分别执行以下参数化语句。
-- DELETE FROM images WHERE id = ? RETURNING managed_relpath;
-- 仍有引用时 RESTRICT 拒绝该条删除。只有删除成功并提交后才清理受管文件。
