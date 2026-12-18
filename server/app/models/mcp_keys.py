from peewee import SQL, BlobField, Check, Default, IntegerField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel


class McpKey(BaseModel):
    id = AutoIncrementField(null=True)
    name = TextField(collation="NOCASE")
    masked_key = TextField()
    token_hash = BlobField(constraints=[SQL("UNIQUE")])
    ciphertext = BlobField(null=True)
    source = TextField(constraints=[Check("source IN ('managed', 'env')")])
    enabled = IntegerField(constraints=[Default(1)])
    visible = IntegerField(constraints=[Default(1)])
    deleted = IntegerField(constraints=[Default(0)])
    created_at = TextField()
    last_used_at = TextField(null=True)

    class Meta:
        table_name = "mcp_keys"


McpKey.add_index(McpKey.name, name="mcp_keys_name", unique=True, where=McpKey.visible == 1)
