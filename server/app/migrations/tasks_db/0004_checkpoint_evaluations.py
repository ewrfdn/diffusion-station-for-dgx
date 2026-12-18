"""Keep published assets and unpublished checkpoint evaluations distinct."""

from server.app.migrations import checkpoint_eval_v1


def up(migrator, db):
    checkpoint_eval_v1.upgrade(db.connection())
