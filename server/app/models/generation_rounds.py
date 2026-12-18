from peewee import SQL, Check, Default, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .lora_eval_runs import LoraEvalRun
from .train_jobs import TrainJob


class GenerationRound(BaseModel):
    """One durable dispatch decision, even when the reply is lost or generation is skipped."""

    id = TextField(primary_key=True)
    train_job_id = ForeignKeyField(TrainJob, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    eval_run_id = ForeignKeyField(LoraEvalRun, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    run_token = TextField()
    request_id = TextField()
    request_sha256 = TextField()
    step = IntegerField(null=True)
    validation_version = IntegerField(null=True)
    action = TextField(constraints=[Check("action IN ('generate','skip')")])
    confirmed = IntegerField(constraints=[Default(0)])
    created_at = TextField()

    class Meta:
        table_name = "generation_rounds"
        constraints = (
            Check("(train_job_id IS NULL) <> (eval_run_id IS NULL)"),
            SQL("UNIQUE (train_job_id,run_token,step)"),
            SQL("UNIQUE (train_job_id,run_token,request_id)"),
            SQL("UNIQUE (eval_run_id,run_token)"),
        )
