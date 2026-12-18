from peewee import SQL, Check, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .generated_images import GeneratedImage
from .preference_groups import PreferenceGroup


class PreferenceCandidate(BaseModel):
    """An immutable slot filled by the pc_bind_new_image trigger on image creation."""

    id = TextField(primary_key=True)
    group_id = ForeignKeyField(PreferenceGroup, index=False, lazy_load=False, on_delete="CASCADE")
    prompt_item_id = TextField()
    ordinal = IntegerField(constraints=[Check("typeof(ordinal)='integer' AND ordinal>=0")])
    generated_image_id = ForeignKeyField(
        GeneratedImage, index=False, lazy_load=False, on_delete="RESTRICT", constraints=[SQL("UNIQUE")]
    )

    class Meta:
        table_name = "preference_candidates"
        constraints = (SQL("UNIQUE (group_id, prompt_item_id, ordinal)"),)
