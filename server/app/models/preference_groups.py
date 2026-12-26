from peewee import SQL, Check, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .lora_eval_runs import LoraEvalRun


class PreferenceGroup(BaseModel):
    """One complete prompt and seed snapshot per batch run. SQL v1 validates the JSON."""

    id = TextField(primary_key=True)
    run_id = ForeignKeyField(
        LoraEvalRun, index=False, lazy_load=False, on_delete="CASCADE", constraints=[SQL("UNIQUE")]
    )
    group_type = TextField(constraints=[Check("group_type='DPO'")])
    item_count = IntegerField(constraints=[Check("typeof(item_count)='integer' AND item_count>=1")])
    # Historical source identity survives retirement of the editable set.
    val_prompt_set_id = TextField()
    params_json = TextField()
    created_at = TextField()

    class Meta:
        table_name = "preference_groups"


PreferenceGroup.add_index(PreferenceGroup.val_prompt_set_id, PreferenceGroup.created_at.desc(), name="pg_set")
