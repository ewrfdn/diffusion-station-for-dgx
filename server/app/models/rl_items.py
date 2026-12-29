from peewee import SQL, Check, Default, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .rl_collections import RlCollection


class RlItem(BaseModel):
    """One editable sample. The collection's format defines the payload schema."""

    id = TextField(primary_key=True)
    collection_id = ForeignKeyField(RlCollection, index=False, lazy_load=False, on_delete="CASCADE")
    ordinal = IntegerField(constraints=[Check("ordinal>0")])
    prompt = TextField()
    payload_json = TextField(constraints=[Check("json_type(payload_json)='object'")])
    metadata_json = TextField(constraints=[Default("'{}'"), Check("json_type(metadata_json)='object'")])
    revision = IntegerField(constraints=[Default(1)])
    created_at = TextField()
    updated_at = TextField()
    deleted_at = TextField(null=True)

    class Meta:
        table_name = "rl_items"
        constraints = (SQL("UNIQUE(collection_id,ordinal)"),)


RlItem.add_index(SQL("CREATE INDEX IF NOT EXISTS rl_item_batch ON rl_items(json_extract(metadata_json,'$.batch_id'))"))
