"""Allow sparse human score edits while requiring complete model responses."""

from server.app.migrations import eval_batch_v1


def up(migrator, db):
    if "preference_annotations" in db.get_tables():
        eval_batch_v1.install_annotation_guard(db.connection())
