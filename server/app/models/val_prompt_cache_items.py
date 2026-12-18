from peewee import (
    Check,
    CompositeKey,
    Default,
    ForeignKeyField,
    IntegerField,
    TextField,
)

from .base_model import BaseModel
from .feature_caches import FeatureCache
from .val_prompt_embeddings import ValPromptEmbedding


class ValPromptCacheItem(BaseModel):
    feature_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False, on_delete="CASCADE")
    prompt_index = IntegerField(constraints=[Check("prompt_index >= 0")])
    encoding_key = ForeignKeyField(
        ValPromptEmbedding, column_name="encoding_key", index=False, lazy_load=False, on_delete="RESTRICT"
    )
    label = TextField(constraints=[Default("''")])
    seed = IntegerField(constraints=[Check("typeof(seed) = 'integer' AND seed >= 0")])

    class Meta:
        table_name = "val_prompt_cache_items"
        primary_key = CompositeKey("feature_cache_id", "prompt_index")


ValPromptCacheItem.add_index(
    ValPromptCacheItem.encoding_key, ValPromptCacheItem.feature_cache_id, name="val_prompt_cache_items_key_idx"
)
