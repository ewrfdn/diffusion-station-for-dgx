from peewee import Check, Default, IntegerField, TextField

from .base_model import BaseModel


class Task(BaseModel):
    id = TextField(primary_key=True, null=True)
    task_type = TextField()
    collection_id = TextField(null=True)
    source_task_id = TextField(null=True)
    caption_scan_json = TextField(null=True)
    status = TextField(constraints=[Check("status IN ('pending', 'running', 'succeeded', 'failed')")])
    input_dir = TextField()
    output_dir = TextField()
    params_json = TextField()
    created_at = TextField()
    started_at = TextField(null=True)
    finished_at = TextField(null=True)
    summary_json = TextField(null=True)
    created_by = TextField()
    result_dir = TextField(null=True)
    deletion_pending = IntegerField(constraints=[Default(0)])
    pause_requested = IntegerField(constraints=[Default(0)])

    class Meta:
        table_name = "tasks"


Task.add_index(Task.status, Task.created_at, Task.id, name="tasks_status_created_idx")
Task.add_index(Task.collection_id, Task.status, name="tasks_collection_idx")
