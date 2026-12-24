from peewee import SQL, Check, Default, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel


class PromptTemplate(BaseModel):
    id = AutoIncrementField(null=True)
    name = TextField(collation="NOCASE", constraints=[SQL("UNIQUE")])
    description = TextField(constraints=[Default("''")])
    role = TextField(constraints=[Default("'system'"), Check("role IN ('system', 'user')")])
    content = TextField()
    created_at = TextField()
    updated_at = TextField()
    template_type = TextField(constraints=[Default("'caption'"), Check("template_type IN ('caption', 'dpo')")])

    class Meta:
        table_name = "prompt_templates"
