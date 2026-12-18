from peewee import SQL, CompositeKey, ForeignKeyField, IntegerField

from .base_model import BaseModel
from .generated_images import GeneratedImage
from .train_jobs import TrainJob


class TrainValidationItem(BaseModel):
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    step = IntegerField()
    validation_version = IntegerField()
    prompt_index = IntegerField()
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, on_delete="RESTRICT")

    class Meta:
        table_name = "train_validation_items"
        primary_key = CompositeKey("job_id", "step", "validation_version", "prompt_index")
        constraints = (SQL("UNIQUE (generated_image_id)"),)
