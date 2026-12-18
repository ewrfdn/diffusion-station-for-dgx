from peewee import SQL, Default, TextField

from .base_model import BaseModel


class ValPromptSet(BaseModel):
    id = TextField(primary_key=True, null=True)
    name = TextField(constraints=[SQL("UNIQUE")])
    description = TextField(constraints=[Default("''")])
    created_at = TextField()
    updated_at = TextField()

    class Meta:
        table_name = "val_prompt_sets"
