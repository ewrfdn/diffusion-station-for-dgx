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
from .feature_caches import FeatureCache
from .local_models import LocalModel
from .trainer_images import TrainerImage


class TrainJob(BaseModel):
    id = TextField(primary_key=True, null=True)
    display_name = TextField()
    model_id = ForeignKeyField(LocalModel, index=False, lazy_load=False)
    model_profile_id = TextField()
    backend_id = TextField()
    trainer_image_id = ForeignKeyField(TrainerImage, index=False, lazy_load=False)
    image_digest = TextField()
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False)
    train_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False, backref="+")
    val_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False, backref="+", null=True)
    parent_job_id = ForeignKeyField("self", index=False, lazy_load=False, null=True, on_delete="SET NULL")
    # SQLite needs both sides of this cycle declared at table creation time.
    init_checkpoint_id = TextField(null=True, constraints=[SQL("REFERENCES lora_checkpoints(id) ON DELETE SET NULL")])
    retry_count = IntegerField(constraints=[Default(0)])
    target_nodes_json = TextField()
    spec_json = TextField()
    status = TextField(constraints=[Check("status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')")])
    current_stage = TextField()
    current_step = IntegerField(constraints=[Default(0)])
    total_steps = IntegerField(constraints=[Default(0)])
    latest_loss = FloatField(null=True)
    latest_resume_state_dir = TextField(null=True)
    latest_resume_step = IntegerField(null=True)
    output_dir = TextField()
    error_code = TextField(null=True)
    error_detail = TextField(null=True)
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)

    class Meta:
        table_name = "train_jobs"


TrainJob.add_index(TrainJob.status, TrainJob.created_at, name="train_jobs_status_idx")
