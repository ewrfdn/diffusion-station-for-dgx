from peewee import SQL, Check, Default, IntegerField, TextField

from .base_model import BaseModel


class TrainerImage(BaseModel):
    id = TextField(primary_key=True, null=True)
    backend_id = TextField()
    image_ref = TextField(constraints=[SQL("UNIQUE")])
    image_digest = TextField()
    upstream_commit = TextField(constraints=[Default("''")])
    contract_version = TextField(constraints=[Default("'v1'")])
    cache_schema_version = TextField(constraints=[Default("'v1'")])
    synced_nodes_json = TextField(constraints=[Default("'[]'")])
    is_default = IntegerField(constraints=[Default(0)])
    status = TextField(constraints=[Check("status IN ('active', 'deprecated')")])
    notes = TextField(constraints=[Default("''")])
    created_at = TextField()
    updated_at = TextField()
    deleted_at = TextField(null=True)

    class Meta:
        table_name = "trainer_images"


TrainerImage.add_index(
    TrainerImage.backend_id, TrainerImage.status, TrainerImage.is_default, name="trainer_images_backend_idx"
)
