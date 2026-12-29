"""Give existing text prompts a wide frame. Future rows keep the new automatic default."""

from server.app.migrations import prompt_sizes_v1


def up(migrator, db):
    prompt_sizes_v1.upgrade_items(db.connection())
    prompt_sizes_v1.upgrade(db.connection())
