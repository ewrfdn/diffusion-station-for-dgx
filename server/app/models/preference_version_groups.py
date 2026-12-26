from peewee import CompositeKey, ForeignKeyField

from .base_model import BaseModel
from .preference_groups import PreferenceGroup
from .preference_versions import PreferenceVersion


class PreferenceVersionGroup(BaseModel):
    """Additional sources of a merged version. The primary group stays in preference_versions."""

    version_id = ForeignKeyField(PreferenceVersion, index=False, lazy_load=False, on_delete="CASCADE")
    group_id = ForeignKeyField(PreferenceGroup, index=False, lazy_load=False, on_delete="RESTRICT")

    class Meta:
        table_name = "preference_version_groups"
        primary_key = CompositeKey("version_id", "group_id")


PreferenceVersionGroup.add_index(PreferenceVersionGroup.group_id, name="pvg_group")
