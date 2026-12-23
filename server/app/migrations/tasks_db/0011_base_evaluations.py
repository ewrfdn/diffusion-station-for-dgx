"""Allow independent evaluation from a local base model without LoRA weights."""

from server.app.migrations import base_eval_v1


def up(migrator, db):
    base_eval_v1.upgrade(db.connection())
