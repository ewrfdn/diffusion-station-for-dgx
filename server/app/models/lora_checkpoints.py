from peewee import (
    SQL,
    Check,
    Default,
    FloatField,
    ForeignKeyField,
    IntegerField,
    TextField,
)

from .base_model import BaseModel
from .train_jobs import TrainJob


class LoraCheckpoint(BaseModel):
    id = TextField(primary_key=True, null=True)
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    step = IntegerField()
    epoch = FloatField()
    loss = FloatField(null=True)
    file_path = TextField()
    file_size_bytes = IntegerField()
    sha256 = TextField()
    is_final = IntegerField(constraints=[Default(0)])
    is_pruned = IntegerField(constraints=[Default(0)])
    published_once = IntegerField(constraints=[Default(0), Check("published_once IN (0,1)")])
    created_at = TextField()

    class Meta:
        table_name = "lora_checkpoints"
        constraints = (SQL("UNIQUE (job_id, step)"),)
