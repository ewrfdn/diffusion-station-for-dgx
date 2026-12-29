from peewee import Check, Default, IntegerField, TextField

from .base_model import BaseModel


class RlCollection(BaseModel):
    """Editable offline preferences. Neither a generation run nor a training snapshot."""

    id = TextField(primary_key=True)
    name = TextField(constraints=[Check("length(trim(name)) BETWEEN 1 AND 120")])
    description = TextField(constraints=[Default("''")])
    data_format = TextField(constraints=[Default("'pair'")])
    config_json = TextField(constraints=[Default("'{}'"), Check("json_type(config_json)='object'")])
    revision = IntegerField(constraints=[Default(1)])
    export_count = IntegerField(constraints=[Default(0)])
    created_at = TextField()
    updated_at = TextField()
    deleted_at = TextField(null=True)

    class Meta:
        table_name = "rl_collections"
