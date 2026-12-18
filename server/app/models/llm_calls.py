from peewee import Check, ForeignKeyField, IntegerField, TextField
from playhouse.sqlite_ext import AutoIncrementField

from .base_model import BaseModel
from .caption_items import CaptionItem
from .prompt_templates import PromptTemplate
from .tasks import Task


class LlmCall(BaseModel):
    id = AutoIncrementField(null=True)
    task_id = ForeignKeyField(Task, index=False, lazy_load=False, on_delete="CASCADE")
    item_id = ForeignKeyField(CaptionItem, index=False, lazy_load=False, null=True, on_delete="CASCADE")
    template_id = ForeignKeyField(PromptTemplate, index=False, lazy_load=False, null=True)
    model_id = IntegerField(null=True)
    model_key = TextField()
    attempt = IntegerField()
    status = TextField(constraints=[Check("status IN ('succeeded','failed')")])
    http_status = IntegerField(null=True)
    error = TextField(null=True)
    prefix_hash = TextField()
    caption = TextField(null=True)
    input_tokens = IntegerField(null=True)
    cached_tokens = IntegerField(null=True)
    cache_write_tokens = IntegerField(null=True)
    output_tokens = IntegerField(null=True)
    reasoning_tokens = IntegerField(null=True)
    total_tokens = IntegerField(null=True)
    usage_json = TextField(null=True)
    latency_ms = IntegerField(null=True)
    started_at = TextField()
    finished_at = TextField()

    class Meta:
        table_name = "llm_calls"


LlmCall.add_index(LlmCall.task_id, LlmCall.id, name="llm_calls_task_idx")
LlmCall.add_index(LlmCall.item_id, LlmCall.id, name="llm_calls_item_idx")
LlmCall.add_index(LlmCall.template_id, name="llm_calls_template_idx")
