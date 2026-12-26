from peewee import CompositeKey, ForeignKeyField, IntegerField

from .base_model import BaseModel
from .generated_images import GeneratedImage
from .images import StoredImage


class GeneratedImageInput(BaseModel):
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, on_delete="CASCADE")
    position = IntegerField()
    image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, on_delete="RESTRICT")

    class Meta:
        table_name = "generated_image_inputs"
        primary_key = CompositeKey("generated_image_id", "position")
