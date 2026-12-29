from peewee import SQL, Check, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .exported_datasets import ExportedDataset
from .local_models import LocalModel
from .rl_collections import RlCollection


class RlExportVersion(BaseModel):
    """Immutable offline exports, including legacy snapshots without an editable source."""

    id = TextField(primary_key=True)
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False, on_delete="CASCADE",
                                 constraints=[SQL("UNIQUE")])
    source_collection_id = ForeignKeyField(RlCollection, index=False, lazy_load=False, null=True, on_delete="RESTRICT")
    source_revision = IntegerField(null=True)
    export_type = TextField()
    model_id = ForeignKeyField(LocalModel, index=False, lazy_load=False, on_delete="RESTRICT")
    model_revision_sha256 = TextField()
    item_count = IntegerField(constraints=[Check("item_count>0")])
    metadata_json = TextField(constraints=[Check("json_type(metadata_json)='object'")])
    created_at = TextField()

    class Meta:
        table_name = "rl_export_versions"


RlExportVersion.add_index(SQL(
    "CREATE UNIQUE INDEX IF NOT EXISTS rl_export_group ON rl_export_versions(json_extract(metadata_json,'$.group_id'))"
))
