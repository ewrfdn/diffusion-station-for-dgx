from peewee import SQL, Check, ForeignKeyField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel
from .llm_providers import LlmProvider


class LlmModel(BaseModel):
    id = AutoIncrementField(null=True)
    provider_id = ForeignKeyField(LlmProvider, index=False, lazy_load=False, on_delete="CASCADE")
    name = TextField()
    model_key = TextField()
    status = TextField(constraints=[Check("status IN ('enabled', 'disabled', 'default')")])

    class Meta:
        table_name = "llm_models"
        constraints = (SQL("UNIQUE (provider_id, model_key)"),)


LlmModel.add_index(LlmModel.status, name="llm_models_one_default", unique=True, where=LlmModel.status == "default")
