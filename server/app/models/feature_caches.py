from peewee import SQL, Check, Default, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .exported_datasets import ExportedDataset
from .local_models import LocalModel
from .val_prompt_sets import ValPromptSet


class FeatureCache(BaseModel):
    id = TextField(primary_key=True, null=True)
    cache_type = TextField(constraints=[Check("cache_type IN ('train_feature', 'val_prompt')")])
    cache_key = TextField(constraints=[SQL("UNIQUE")])
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    val_prompt_set_id = ForeignKeyField(ValPromptSet, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    prompts_snapshot_json = TextField(null=True)
    trigger_word = TextField(null=True)
    model_id = ForeignKeyField(LocalModel, index=False, lazy_load=False)
    backend_id = TextField()
    cache_schema_version = TextField(constraints=[Default("'v1'")])
    resolution_profile = TextField(null=True)
    text_encoder_precision = TextField()
    item_count = IntegerField(constraints=[Default(0)])
    total_bytes = IntegerField(constraints=[Default(0)])
    mount_dir = TextField(constraints=[SQL("UNIQUE")])
    synced_nodes_json = TextField(constraints=[Default("'[]'")])
    status = TextField(constraints=[Check("status IN ('building', 'ready', 'failed', 'evicted')")])
    last_used_at = TextField(null=True)
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "feature_caches"
        constraints = (
            Check(
                "(cache_type = 'train_feature' AND dataset_id IS NOT NULL "
                "AND resolution_profile IS NOT NULL AND val_prompt_set_id IS NULL) OR "
                "(cache_type = 'val_prompt' AND val_prompt_set_id IS NOT NULL "
                "AND prompts_snapshot_json IS NOT NULL AND dataset_id IS NULL)"
            ),
        )


FeatureCache.add_index(
    FeatureCache.cache_type,
    FeatureCache.model_id,
    FeatureCache.backend_id,
    FeatureCache.status,
    name="feature_caches_lookup_idx",
)
