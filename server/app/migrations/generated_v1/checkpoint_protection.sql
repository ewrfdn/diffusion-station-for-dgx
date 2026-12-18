-- Existing legacy publications stay intact. Any future publication consumes the checkpoint once.
-- 已归档资产也保护。资产后来被删除，检查点仍保留发布标记。
UPDATE lora_checkpoints SET published_once=1
WHERE published_once=0 AND id IN (
    SELECT source_checkpoint_id FROM lora_assets WHERE source_checkpoint_id IS NOT NULL
);

CREATE TRIGGER IF NOT EXISTS lock_checkpoint_on_publish
AFTER INSERT ON lora_assets WHEN NEW.source_checkpoint_id IS NOT NULL
BEGIN
    SELECT RAISE(ABORT, 'checkpoint already published')
    WHERE EXISTS (SELECT 1 FROM lora_checkpoints WHERE id=NEW.source_checkpoint_id AND published_once=1);
    SELECT RAISE(ABORT, 'publication requires an intact source checkpoint')
    WHERE NOT EXISTS (
        SELECT 1 FROM lora_checkpoints c
        WHERE c.id=NEW.source_checkpoint_id AND c.job_id=NEW.source_job_id AND c.is_pruned=0
    );
    UPDATE lora_checkpoints SET published_once=1 WHERE id=NEW.source_checkpoint_id;
END;

CREATE TRIGGER IF NOT EXISTS keep_publication_source
BEFORE UPDATE OF source_checkpoint_id ON lora_assets
WHEN NEW.source_checkpoint_id IS NOT OLD.source_checkpoint_id
BEGIN
    SELECT RAISE(ABORT, 'immutable publication source');
END;

CREATE TRIGGER IF NOT EXISTS keep_published_checkpoint
BEFORE DELETE ON lora_checkpoints WHEN OLD.published_once=1
BEGIN
    SELECT RAISE(ABORT, 'cannot delete published checkpoint');
END;

-- 同 Step 新权重必须写入新任务。相同清单重投在应用层去重，再决定是否写入。
CREATE TRIGGER IF NOT EXISTS prevent_published_checkpoint_replacement
BEFORE INSERT ON lora_checkpoints
WHEN EXISTS (
    SELECT 1 FROM lora_checkpoints WHERE published_once=1
      AND (id=NEW.id OR (job_id=NEW.job_id AND step=NEW.step))
)
BEGIN
    SELECT RAISE(ABORT, 'cannot replace published checkpoint');
END;

CREATE TRIGGER IF NOT EXISTS prevent_published_checkpoint_changes
BEFORE UPDATE ON lora_checkpoints
WHEN OLD.published_once=1 AND (
       NEW.published_once IS NOT 1 OR NEW.is_pruned IS NOT OLD.is_pruned
    OR NEW.id IS NOT OLD.id OR NEW.job_id IS NOT OLD.job_id OR NEW.step IS NOT OLD.step
    OR NEW.file_path IS NOT OLD.file_path OR NEW.sha256 IS NOT OLD.sha256
    OR NEW.file_size_bytes IS NOT OLD.file_size_bytes
)
BEGIN
    SELECT RAISE(ABORT, 'cannot prune or overwrite published checkpoint');
END;
