from peewee import SQL, BlobField, Check, Default, IntegerField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel


class LlmProvider(BaseModel):
    id = AutoIncrementField(null=True)
    name = TextField(collation="NOCASE", constraints=[SQL("UNIQUE")])
    base_url = TextField()
    endpoint = TextField()
    protocol = TextField(constraints=[Check("protocol IN ('openai', 'anthropic', 'gemini')")])
    auth_type = TextField(
        constraints=[
            Default("'default'"),
            Check("auth_type IN ('default', 'bearer', 'x-api-key', 'x-goog-api-key', 'both')"),
        ]
    )
    status = TextField(constraints=[Check("status IN ('enabled', 'disabled')")])
    api_key_ciphertext = BlobField()
    stream = IntegerField(constraints=[Default(0), Check("stream IN (0,1)")])

    class Meta:
        table_name = "llm_providers"
