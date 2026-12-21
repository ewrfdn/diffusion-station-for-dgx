from peewee import SQL, Check, ForeignKeyField, IntegerField, TextField

from .base_model import BaseModel
from .exported_datasets import ExportedDataset
from .preference_groups import PreferenceGroup


class PreferenceVersion(BaseModel):
    """Immutable decisions for a pair-neutral training dataset."""

    id = TextField(primary_key=True)
    dataset_id = ForeignKeyField(ExportedDataset, index=False, lazy_load=False, on_delete="CASCADE")
    group_id = ForeignKeyField(PreferenceGroup, index=False, lazy_load=False, on_delete="RESTRICT")
    display_name = TextField()
    pair_count = IntegerField(constraints=[Check("pair_count>0")])
    selection_sha256 = TextField(constraints=[SQL("UNIQUE")])
    pool_sha256 = TextField()
    pairs_sha256 = TextField()
    archive_sha256 = TextField()
    created_at = TextField()

    class Meta:
        table_name = "preference_versions"


PreferenceVersion.add_index(PreferenceVersion.group_id, PreferenceVersion.pool_sha256, name="pv_pool")
PreferenceVersion.add_index(PreferenceVersion.dataset_id, PreferenceVersion.created_at.desc(), name="pv_dataset")
