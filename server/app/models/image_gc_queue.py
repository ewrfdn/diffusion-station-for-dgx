from peewee import IntegerField, TextField

from .base_model import BaseModel


class ImageGcQueue(BaseModel):
    # A durable deletion candidate, not an owner. It may outlive the image row.
    image_id = IntegerField(primary_key=True)
    managed_relpath = TextField(null=True)

    class Meta:
        table_name = "image_gc_queue"
