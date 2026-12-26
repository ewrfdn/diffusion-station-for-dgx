"""Allow a fixed generation seed for DPO batches with one image per prompt."""

from server.app.migrations import fixed_dpo_seed_v1


def up(migrator, db):
    fixed_dpo_seed_v1.upgrade(db.connection())
