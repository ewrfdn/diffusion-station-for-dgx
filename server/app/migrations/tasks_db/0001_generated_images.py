"""Add per-image metadata and protect each source checkpoint after its first publication."""

from server.app.migrations.generated_v1 import upgrade


def up(migrator, db):
    if db.table_exists("lora_checkpoints"):
        upgrade(db.connection())
