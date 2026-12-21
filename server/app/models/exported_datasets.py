from peewee import SQL, Check, Default, IntegerField, TextField

from .base_model import BaseModel


class ExportedDataset(BaseModel):
    id = TextField(primary_key=True, null=True)
    display_name = TextField()
    source_task_ids_json = TextField()
    collection_ids_json = TextField(constraints=[Default("'[]'")])
    trigger_word = TextField(constraints=[Default("''")])
    filter_rules_json = TextField()
    sample_count = IntegerField()
    shard_count = IntegerField()
    total_bytes = IntegerField()
    mount_dir = TextField(constraints=[SQL("UNIQUE")])
    manifest_sha256 = TextField()
    created_at = TextField()
    purpose = TextField(constraints=[Default("'sft'"), Check("purpose IN ('sft','preference')")])

    class Meta:
        table_name = "exported_datasets"
