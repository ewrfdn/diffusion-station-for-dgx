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
from .exported_datasets import ExportedDataset
from .local_models import LocalModel
from .lora_checkpoints import LoraCheckpoint
from .lora_samples import LoraSample
from .train_jobs import TrainJob


class LoraAsset(BaseModel):
    id = TextField(primary_key=True, null=True)
    name = TextField()
    version = TextField(constraints=[Default("'v1'")])
    trigger_word = TextField(constraints=[Default("''")])
    base_model_id = ForeignKeyField(LocalModel, index=False, lazy_load=False)
    model_profile_id = TextField()
    source_job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    source_checkpoint_id = ForeignKeyField(
        LoraCheckpoint, index=False, lazy_load=False, null=True, on_delete="SET NULL"
    )
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    rank = IntegerField()
    alpha = FloatField()
    recommended_weight = FloatField(constraints=[Default(0.85)])
    file_path = TextField(constraints=[SQL("UNIQUE")])
    comfyui_link_path = TextField(null=True)
    file_size_bytes = IntegerField()
    sha256 = TextField()
    cover_sample_id = ForeignKeyField(LoraSample, index=False, lazy_load=False, null=True, on_delete="SET NULL")
    tags_json = TextField(constraints=[Default("'[]'")])
    notes = TextField(constraints=[Default("''")])
    status = TextField(constraints=[Check("status IN ('active', 'archived')")])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "lora_assets"
