"""Caption collections shared by normal requests and legacy imports."""

import sqlite3
from pathlib import Path
from uuid import uuid4

from ..models.base_model import DatabaseService
from ..utils.errors import ServiceError
from ..utils.time import utc_now
from .image_lru import ImageLRU


def create_collection(db: sqlite3.Connection, name: str, description: str, now: str) -> str:
    uid = "cc_" + uuid4().hex
    db.execute(
        "INSERT INTO caption_collections(id,name,description,created_at,updated_at) VALUES (?,?,?,?,?)",
        (uid, name, description, now, now),
    )
    return uid


def _busy(db, cid):
    return (
        db.execute(
            """SELECT 1 FROM tasks WHERE collection_id=? AND
           (status='running' OR (status='pending' AND pause_requested=0)) LIMIT 1""",
            (cid,),
        ).fetchone()
        is not None
    )


class CaptionCollectionService(DatabaseService):
    def __init__(self, db_path: Path, *, caption_capacity: int = 200):
        super().__init__(db_path)
        self.caption_sources = ImageLRU(caption_capacity)

    @staticmethod
    def require_active(db, collection_id, *, writable=False):
        row = db.execute("SELECT * FROM caption_collections WHERE id=?", (collection_id,)).fetchone()
        if not row:
            raise ServiceError.not_found("标注集合")
        if row["status"] != "active":
            raise ServiceError(409, "集合已移到回收站，请先恢复")
        if writable and _busy(db, collection_id):
            raise ServiceError(409, "请先暂停或结束该集合中正在执行或排队的任务")
        return row

    def check_scope(self, scope_id):
        with self._connect() as db:
            if scope_id.startswith("cc_"):
                self.require_active(db, scope_id)
            else:
                row = db.execute(
                    "SELECT collection_id FROM tasks WHERE id=? AND task_type='image_caption' AND deletion_pending=0",
                    (scope_id,),
                ).fetchone()
                if not row:
                    raise ServiceError(404, "标注任务不存在")
                self.require_active(db, row[0])

    def collections(self) -> list[dict]:
        with self._connect() as db:
            return [
                dict(row, busy=bool(row["busy"]))
                for row in db.execute(
                    """SELECT c.*, count(i.id) FILTER (WHERE i.status='active') AS active_total,
                          count(i.id) FILTER (WHERE i.status='deleted') AS deleted_total,
                          EXISTS(SELECT 1 FROM tasks t WHERE t.collection_id=c.id AND
                            (t.status='running' OR (t.status='pending' AND t.pause_requested=0))) AS busy
                   FROM caption_collections c LEFT JOIN caption_items i ON i.collection_id=c.id
                   GROUP BY c.id ORDER BY c.created_at DESC, c.id"""
                )
            ]

    def save_collection(self, uid=None, *, name=None, description=None, status=None) -> dict:
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = utc_now()
            if uid is None:
                uid = create_collection(db, name, description or "", now)
            else:
                if _busy(db, uid):
                    raise ServiceError(409, "请先暂停或结束集合中的标注任务")
                row = db.execute("SELECT status FROM caption_collections WHERE id=?", (uid,)).fetchone()
                if not row:
                    raise ServiceError.not_found("标注集合")
                if row["status"] == "deleted" and status != "active":
                    raise ServiceError(409, "请先恢复集合")
                db.execute(
                    """UPDATE caption_collections SET name=coalesce(?,name),
                           description=coalesce(?,description), status=coalesce(?,status),updated_at=? WHERE id=?""",
                    (name, description, status, now, uid),
                )
        if status is not None:
            self.caption_sources.forget_owner(uid)
        return next(c for c in self.collections() if c["id"] == uid)
