from peewee import SQL, FloatField, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .generated_images import GeneratedImage
from .lora_checkpoints import LoraCheckpoint
from .train_jobs import TrainJob


class LoraSample(BaseModel):
    id = TextField(primary_key=True, null=True)
    generated_image_id = ForeignKeyField(GeneratedImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    checkpoint_id = ForeignKeyField(LoraCheckpoint, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    step = IntegerField()
    prompt_index = IntegerField()
    prompt_text = TextField()
    seed = IntegerField()
    steps = IntegerField()
    cfg_scale = FloatField()
    width = IntegerField()
    height = IntegerField()
    image_path = TextField()
    thumb_path = TextField(null=True)
    file_sha256 = TextField(null=True)
    file_size_bytes = IntegerField(null=True)
    created_at = TextField()

    class Meta:
        table_name = "lora_samples"
        constraints = (SQL("UNIQUE (job_id, step, prompt_index)"),)
