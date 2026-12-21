"""Let model reviews identify the recorded LLM call instead of a client request."""

from server.app.migrations import preference_calls_v1


def up(migrator, db):
    preference_calls_v1.upgrade(db.connection())
