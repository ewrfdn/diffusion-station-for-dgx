from peewee import SQL, FloatField, ForeignKeyField, IntegerField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel
from .train_jobs import TrainJob


class TrainMetric(BaseModel):
    id = AutoIncrementField(null=True)
    job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, on_delete="CASCADE")
    step = IntegerField()
    epoch = FloatField()
    loss = FloatField()
    ema_loss = FloatField(null=True)
    dpo_json = TextField(null=True)
    lr = FloatField()
    step_time_sec = FloatField(null=True)
    samples_per_sec = FloatField(null=True)
    recorded_at = TextField()

    class Meta:
        table_name = "train_metrics"
        constraints = (SQL("UNIQUE (job_id, step)"),)
