from peewee import SQL, Check, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .preference_groups import PreferenceGroup


class PreferenceAnnotation(BaseModel):
    """Append-only reviews. SQL permits a null request ID only for a model vote with a call ID."""

    id = TextField(primary_key=True)
    group_id = ForeignKeyField(PreferenceGroup, index=False, lazy_load=False, on_delete="CASCADE")
    prompt_item_id = TextField()
    request_id = TextField(null=True)
    revision = IntegerField(constraints=[Check("typeof(revision)='integer' AND revision>0")])
    kind = TextField(constraints=[Check("kind IN ('pairwise','rewards')")])
    role = TextField(constraints=[Check("role IN ('vote','decision')")])
    actor_type = TextField(constraints=[Check("actor_type IN ('human','model','rule')")])
    actor_ref = TextField(constraints=[Check("length(trim(actor_ref))>0")])
    rubric_version = TextField(constraints=[Check("length(trim(rubric_version))>0")])
    validate_json = TextField()
    created_at = TextField()

    class Meta:
        table_name = "preference_annotations"
        constraints = (
            SQL("UNIQUE (group_id, prompt_item_id, request_id)"),
            SQL("UNIQUE (group_id, prompt_item_id, revision)"),
        )


PreferenceAnnotation.add_index(
    PreferenceAnnotation.group_id,
    PreferenceAnnotation.prompt_item_id,
    PreferenceAnnotation.kind,
    PreferenceAnnotation.rubric_version,
    PreferenceAnnotation.role,
    PreferenceAnnotation.revision.desc(),
    name="pa_stream",
)
