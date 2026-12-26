"""Legacy prompts are literal and old cache snapshots have no trigger metadata."""

from server.app.migrations import validation_triggers_v1


def up(migrator, db):
    validation_triggers_v1.upgrade(db.connection())
