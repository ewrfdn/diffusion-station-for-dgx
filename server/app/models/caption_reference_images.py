from peewee import CompositeKey, ForeignKeyField, IntegerField

from .base_model import BaseModel
from .images import StoredImage
from .tasks import Task


class CaptionReferenceImage(BaseModel):
    task_id = ForeignKeyField(Task, index=False, lazy_load=False, on_delete="CASCADE")
    position = IntegerField()
    image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, on_delete="RESTRICT")

    class Meta:
        table_name = "caption_reference_images"
        primary_key = CompositeKey("task_id", "position")
