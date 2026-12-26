from peewee import CompositeKey, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .images import StoredImage
from .val_prompt_items import ValPromptItem


class ValPromptItemImage(BaseModel):
    item_id = ForeignKeyField(ValPromptItem, index=False, lazy_load=False, on_delete="CASCADE")
    position = IntegerField()
    image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, on_delete="RESTRICT")
    original_name = TextField()

    class Meta:
        table_name = "val_prompt_item_images"
        primary_key = CompositeKey("item_id", "position")
