"""Freeze a validation item's ordered inputs in the same transaction as its prompt cache row."""


def snapshot_inputs(db, cache_id: str, prompt_index: int, item_id: str) -> None:
    db.execute(
        """INSERT INTO val_prompt_cache_images(feature_cache_id,prompt_index,position,image_id)
           SELECT ?,?,position,image_id FROM val_prompt_item_images WHERE item_id=? ORDER BY position""",
        (cache_id, prompt_index, item_id),
    )
