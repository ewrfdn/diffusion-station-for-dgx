"""Enable batch evaluations without rebuilding runs, samples or existing rounds."""

from server.app.migrations import eval_batch_v1


def up(migrator, db):
    # Partially initialized databases get the full schema when training first initializes.
    required = {
        "lora_eval_runs", "lora_eval_samples", "lora_samples", "generated_images",
        "generation_rounds", "generation_round_items", "feature_caches",
        "val_prompt_cache_items", "val_prompt_embeddings",
    }
    if required.issubset(db.get_tables()):
        eval_batch_v1.create_tables(db.connection())
        eval_batch_v1.install_guards(db.connection())
