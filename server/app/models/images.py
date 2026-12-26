"""A content identity is independent of a business ID and its original path."""

from peewee import IntegerField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel


class StoredImage(BaseModel):
    """The immutable content checks and optional managed path are installed by shared_images_v1."""

    id = AutoIncrementField()
    file_sha256 = TextField()
    file_size_bytes = IntegerField()
    width = IntegerField()
    height = IntegerField()
    media_type = TextField()
    phash = TextField(null=True)
    managed_relpath = TextField(null=True)
    created_at = TextField()

    class Meta:
        table_name = "images"
