"""Create the shared image catalog. The separate file pass runs after all legacy upgrades."""

from server.app.migrations import shared_images_v1


def up(migrator, db):
    shared_images_v1.install(db.connection())
    if db.execute_sql("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Broken foreign keys after installing the shared image catalog")
