from peewee import BlobField, Check, IntegerField

from .base_model import BaseModel


class McpKeyCipher(BaseModel):
    id = IntegerField(primary_key=True, null=True, constraints=[Check("id = 1")])
    fingerprint = BlobField()

    class Meta:
        table_name = "mcp_key_cipher"
