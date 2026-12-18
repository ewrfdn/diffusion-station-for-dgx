from peewee import Check, Default, TextField

from .base_model import BaseModel


class CaptionCollection(BaseModel):
    id = TextField(primary_key=True, null=True)
    name = TextField(constraints=[Check("length(trim(name)) BETWEEN 1 AND 80")])
    description = TextField(constraints=[Default("''")])
    status = TextField(constraints=[Default("'active'"), Check("status IN ('active','deleted')")])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "caption_collections"
