from peewee import SQL, Check, Default, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .val_prompt_sets import ValPromptSet


class ValPromptItem(BaseModel):
    id = TextField(primary_key=True, null=True)
    set_id = ForeignKeyField(ValPromptSet, index=False, lazy_load=False, on_delete="CASCADE")
    sort_order = IntegerField()
    label = TextField(constraints=[Default("''")])
    prompt_text = TextField()
    use_trigger = IntegerField(constraints=[Default(0), Check("use_trigger IN (0,1)")])
    mode = TextField(constraints=[Default("'t2i'"), SQL("CHECK(mode IN ('t2i','edit','reference'))")])
    aspect_ratio = TextField(constraints=[Default("'auto'")])
    seed = IntegerField(constraints=[Default(42)])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "val_prompt_items"
        constraints = (SQL("UNIQUE (set_id, sort_order)"),)


ValPromptItem.add_index(ValPromptItem.set_id, ValPromptItem.sort_order, name="val_prompt_items_set_idx")
