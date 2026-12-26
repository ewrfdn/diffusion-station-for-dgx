"""Retire detached images using SQLite foreign keys. Never unlink a source path."""

import logging
import sqlite3
from pathlib import Path

from ..models.base_model import sqlite_connection
from .images import ImageConflict, managed_path, managed_root

logger = logging.getLogger("uvicorn.error")


def release_candidates(db: sqlite3.Connection, *, limit: int = 500) -> int:
    """Check the final graph, after the owner's complete mutation. Do no file I/O here."""
    if not db.in_transaction or not db.execute("PRAGMA foreign_keys").fetchone()[0]:
        raise RuntimeError("Image cleanup requires a write transaction with foreign keys enabled")
    pending = db.execute(
        "SELECT image_id FROM image_gc_queue WHERE managed_relpath IS NULL ORDER BY image_id LIMIT ?", (limit,)
    ).fetchall()
    for (image_id,) in pending:
        db.execute("DELETE FROM image_gc_queue WHERE image_id=?", (image_id,))
        try:
            # If a managed file exists, images_queue_file records its path
            # atomically with this DELETE. A rollback also undoes that ticket.
            db.execute("DELETE FROM images WHERE id=?", (image_id,))
        except sqlite3.IntegrityError as exc:
            # SQLite reports RESTRICT using SQLITE_CONSTRAINT_TRIGGER as well
            # as SQLITE_CONSTRAINT_FOREIGNKEY. Never suppress other failures.
            if str(exc) != "FOREIGN KEY constraint failed":
                raise
    return len(pending)


def collect_images(db_path: Path, *, limit: int = 500) -> None:
    """A bounded, restartable pass. Handles cascades and retries after I/O errors."""
    with sqlite_connection(db_path) as db:
        if not db.execute("SELECT 1 FROM image_gc_queue LIMIT 1").fetchone():
            return
        with db:
            db.execute("BEGIN IMMEDIATE")
            release_candidates(db, limit=limit)
        files = db.execute(
            "SELECT image_id,managed_relpath FROM image_gc_queue WHERE managed_relpath IS NOT NULL LIMIT ?", (limit,)
        ).fetchall()
        for image_id, relpath in files:
            try:
                path = managed_path(managed_root(db_path), relpath)
                # Managed names are never reused. A stale ticket must not
                # remove any file still owned by a live image.
                if db.execute("SELECT 1 FROM images WHERE managed_relpath=?", (relpath,)).fetchone():
                    continue
                path.unlink(missing_ok=True)
                with db:
                    db.execute("DELETE FROM image_gc_queue WHERE image_id=? AND managed_relpath=?", (image_id, relpath))
            except (ImageConflict, OSError, RuntimeError):
                logger.warning("Cannot retire managed file for image %s, will retry", image_id)
