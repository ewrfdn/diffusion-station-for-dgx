from peewee import SQL, Check, Default, ForeignKeyField, IntegerField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel
from .caption_collections import CaptionCollection
from .extracted_images import ExtractedImage
from .images import StoredImage


class CaptionItem(BaseModel):
    id = AutoIncrementField(null=True)
    collection_id = ForeignKeyField(CaptionCollection, index=False, lazy_load=False)
    rel_path = TextField()
    path = TextField()
    image_id = ForeignKeyField(ExtractedImage, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    file_sha256 = TextField(constraints=[Check("length(file_sha256)=64")])
    phash = TextField(constraints=[Check("length(phash)=16")])
    tags_json = TextField(constraints=[Default("'[]'"), Check("json_type(tags_json)='array'")])
    attribute = TextField(constraints=[Default("'{}'"), Check("json_type(attribute)='object'")])
    caption = TextField(null=True)
    status = TextField(constraints=[Default("'active'"), Check("status IN ('active','deleted')")])
    revision = IntegerField(constraints=[Default(1)])
    last_task_id = TextField()
    progress_json = TextField(constraints=[Default("'{}'"), Check("json_type(progress_json)='object'")])
    created_at = TextField()
    updated_at = TextField()
    content_image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")

    class Meta:
        table_name = "caption_items"
        constraints = (SQL("UNIQUE (collection_id, rel_path)"),)


CaptionItem.add_index(CaptionItem.image_id, name="caption_items_image_idx")
CaptionItem.add_index(CaptionItem.path, name="caption_items_path_idx")
CaptionItem.add_index(CaptionItem.file_sha256, name="caption_items_sha256_idx")
CaptionItem.add_index(
    CaptionItem.collection_id, CaptionItem.status, CaptionItem.id, name="caption_items_collection_status_idx"
)
