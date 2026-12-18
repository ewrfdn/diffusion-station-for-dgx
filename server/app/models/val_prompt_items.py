from peewee import SQL, Default, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .val_prompt_sets import ValPromptSet


class ValPromptItem(BaseModel):
    id = TextField(primary_key=True, null=True)
    set_id = ForeignKeyField(ValPromptSet, index=False, lazy_load=False, on_delete="CASCADE")
    sort_order = IntegerField()
    label = TextField(constraints=[Default("''")])
    prompt_text = TextField()
    seed = IntegerField(constraints=[Default(42)])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "val_prompt_items"
        constraints = (SQL("UNIQUE (set_id, sort_order)"),)


ValPromptItem.add_index(ValPromptItem.set_id, ValPromptItem.sort_order, name="val_prompt_items_set_idx")
