"""Independent image pins for historical results and retries."""


def snapshot_inputs(db, generation_id: str, cache_id: str, prompt_index: int) -> None:
    db.execute(
        """INSERT INTO generated_image_inputs(generated_image_id,position,image_id)
           SELECT ?,position,image_id FROM val_prompt_cache_images
           WHERE feature_cache_id=? AND prompt_index=? ORDER BY position""",
        (generation_id, cache_id, prompt_index),
    )
