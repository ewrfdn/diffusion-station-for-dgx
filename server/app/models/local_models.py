from peewee import SQL, Check, IntegerField, TextField

from .base_model import BaseModel


class LocalModel(BaseModel):
    id = TextField(primary_key=True, null=True)
    display_name = TextField()
    model_profile_id = TextField()
    bind_mode = TextField(constraints=[Check("bind_mode IN ('bundle_dir', 'component_assembly')")])
    source_paths_json = TextField()
    mount_dir = TextField(constraints=[SQL("UNIQUE")])
    revision_sha256 = TextField()
    total_bytes = IntegerField()
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "local_models"
