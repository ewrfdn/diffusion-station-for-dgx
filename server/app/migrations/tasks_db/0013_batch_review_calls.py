"""Verify each batch review vote against its own receipt and prompt."""

from server.app.migrations import preference_calls_v2


def up(migrator, db):
    preference_calls_v2.upgrade(db.connection())
