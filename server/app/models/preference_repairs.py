from peewee import SQL, Check, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .images import StoredImage
from .preference_candidates import PreferenceCandidate
from .preference_groups import PreferenceGroup


class PreferenceRepair(BaseModel):
    """A manual candidate with its own PNG and no generation round."""

    id = TextField(primary_key=True, constraints=[Check("id GLOB 'pr_*'")])
    group_id = ForeignKeyField(PreferenceGroup, index=False, lazy_load=False, on_delete="CASCADE")
    prompt_item_id = TextField()
    source_candidate_id = ForeignKeyField(PreferenceCandidate, index=False, lazy_load=False, on_delete="CASCADE")
    ordinal = IntegerField(constraints=[Check("typeof(ordinal)='integer' AND ordinal>=0")])
    generated_image_id = TextField(constraints=[
        SQL("UNIQUE"), Check("length(generated_image_id)=67 AND generated_image_id GLOB 'gi_*'"),
    ])
    file_sha256 = TextField(constraints=[Check("length(file_sha256)=64")])
    file_size_bytes = IntegerField(constraints=[Check("file_size_bytes>0")])
    file_state = TextField(constraints=[SQL("DEFAULT 'available'"), Check("file_state IN ('available','missing','invalid')")])
    request_id = TextField()
    created_at = TextField()
    content_image_id = ForeignKeyField(StoredImage, index=False, lazy_load=False, null=True, on_delete="RESTRICT")

    class Meta:
        table_name = "preference_repairs"
        constraints = (
            SQL("UNIQUE (group_id, prompt_item_id, ordinal)"),
            SQL("UNIQUE (group_id, prompt_item_id, request_id)"),
            SQL("UNIQUE (group_id, file_sha256)"),
        )
