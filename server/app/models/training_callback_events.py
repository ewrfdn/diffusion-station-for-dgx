from peewee import CompositeKey, IntegerField, TextField

from .base_model import BaseModel


class TrainingCallbackEvent(BaseModel):
    job_id = TextField()
    run_token = TextField()
    seq = IntegerField()
    event_type = TextField()
    received_at = TextField()

    class Meta:
        table_name = "training_callback_events"
        primary_key = CompositeKey("job_id", "run_token", "seq")
