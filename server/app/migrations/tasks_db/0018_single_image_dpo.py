"""Allow one generated original per prompt before a manual repair is added."""

from server.app.migrations.eval_batch_v1 import single_image


def up(migrator, db):
    single_image.upgrade(db.connection())
