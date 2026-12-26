from peewee import SQL, Check, Default, ForeignKeyField, IntegerField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel
from .images import StoredImage
from .tasks import Task


class ExtractedImage(BaseModel):
    id = AutoIncrementField(null=True)
    task_id = ForeignKeyField(Task, index=False, lazy_load=False, on_delete="CASCADE")
    video = TextField()
    video_dir = TextField()
    frame_index = IntegerField()
    rel_path = TextField()
    path = TextField()
    phash = TextField(constraints=[Check("length(phash) = 16")])
    file_sha256 = TextField(constraints=[Check("length(file_sha256) = 64")])
    tags_json = TextField(constraints=[Default("'[]'")])
    width = IntegerField()
    height = IntegerField()
    file_size = IntegerField()
    created_at = TextField()
    content_image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")

    class Meta:
        table_name = "extracted_images"
        constraints = (SQL("UNIQUE (task_id, rel_path)"),)


ExtractedImage.add_index(
    ExtractedImage.task_id, ExtractedImage.video_dir, ExtractedImage.frame_index, name="extracted_images_task_idx"
)
ExtractedImage.add_index(ExtractedImage.phash, name="extracted_images_phash_idx")
ExtractedImage.add_index(ExtractedImage.path, name="extracted_images_path_idx")
ExtractedImage.add_index(ExtractedImage.file_sha256, name="extracted_images_sha256_idx")
