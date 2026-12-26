from peewee import Default, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .images import StoredImage
from .lora_checkpoints import LoraCheckpoint


class GeneratedImage(BaseModel):
    """The v1 SQL installs the JSON checks, lifecycle guards and partial indexes."""

    id = TextField(primary_key=True)
    origin = TextField()
    retry_count = IntegerField(constraints=[Default(0)])
    status = TextField(constraints=[Default("'pending'")])
    error_detail = TextField(null=True)
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)
    elapsed_ms = IntegerField(null=True)
    model_id = TextField()
    prompt_cache_id = TextField(null=True)
    encoding_key = TextField(null=True)
    checkpoint_id = ForeignKeyField(LoraCheckpoint, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    params_json = TextField()
    file_width = IntegerField(null=True)
    file_height = IntegerField(null=True)
    file_state = TextField(constraints=[Default("'none'")])
    file_relpath = TextField(null=True)
    file_sha256 = TextField(null=True)
    file_size_bytes = IntegerField(null=True)
    content_image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")

    class Meta:
        table_name = "generated_images"
