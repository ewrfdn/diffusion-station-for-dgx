"""Allow independently archived, manually scored repairs without modifying generation rounds."""

from server.app.migrations import eval_batch_v1


def up(migrator, db):
    if "preference_annotations" in db.get_tables():
        eval_batch_v1.install_annotation_guard(db.connection())
