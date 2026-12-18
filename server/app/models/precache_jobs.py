from peewee import Check, Default, FloatField, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .feature_caches import FeatureCache
from .trainer_images import TrainerImage


class PrecacheJob(BaseModel):
    id = TextField(primary_key=True, null=True)
    feature_cache_id = ForeignKeyField(FeatureCache, index=False, lazy_load=False)
    trainer_image_id = ForeignKeyField(TrainerImage, index=False, lazy_load=False)
    image_digest = TextField()
    target_nodes_json = TextField()
    status = TextField(
        constraints=[Check("status IN ('queued', 'running', 'pausing', 'paused', 'succeeded', 'failed', 'cancelled')")]
    )
    current_stage = TextField()
    progress_pct = FloatField(constraints=[Default(0.0)])
    processed_count = IntegerField(constraints=[Default(0)])
    total_count = IntegerField(constraints=[Default(0)])
    samples_per_sec = FloatField(null=True)
    eta_seconds = FloatField(null=True)
    run_token = TextField(null=True)
    last_seq = IntegerField(constraints=[Default(-1)])
    error_code = TextField(null=True)
    error_detail = TextField(null=True)
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)

    class Meta:
        table_name = "precache_jobs"


PrecacheJob.add_index(
    PrecacheJob.feature_cache_id,
    name="precache_jobs_active_cache_uidx",
    unique=True,
    where=PrecacheJob.status.in_(("queued", "running", "pausing", "paused")),
)
