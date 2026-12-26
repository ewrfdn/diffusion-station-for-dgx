from peewee import CompositeKey, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .images import StoredImage


class ValPromptCacheImage(BaseModel):
    # shared_images_v1 declares a composite FK to the exact cache item.
    feature_cache_id = TextField()
    prompt_index = IntegerField()
    position = IntegerField()
    image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, on_delete="RESTRICT")

    class Meta:
        table_name = "val_prompt_cache_images"
        primary_key = CompositeKey("feature_cache_id", "prompt_index", "position")
