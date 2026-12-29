"""Collection metadata, aggregate counts, and revision checks for editable RL sources."""

from ..utils.errors import ServiceError
from ..utils.ids import make_id
from ..utils.time import utc_now_iso

STALE = "RL 训练集已变化，请刷新后重试"
_SUMMARY = """
    SELECT c.id,c.name AS display_name,c.description,c.data_format,c.revision,c.export_count,
           c.created_at,c.updated_at,c.deleted_at, count(p.ordinal) FILTER (WHERE p.deleted_at IS NULL) AS pair_count,
           count(p.ordinal) FILTER (WHERE p.deleted_at IS NOT NULL) AS trash_count,
           count(p.ordinal) FILTER (WHERE p.deleted_at IS NULL AND json_type(p.payload_json,'$.mask') IS NOT NULL)
             AS mask_count
    FROM rl_collections c LEFT JOIN rl_items p ON p.collection_id=c.id
"""


def list_collections(training):
    with training._connect() as db:
        return [dict(r) for r in db.execute(_SUMMARY + " GROUP BY c.id ORDER BY c.updated_at DESC,c.id")]


def get(db, cid, *, active=True, revision=None):
    row = db.execute(_SUMMARY + " WHERE c.id=? GROUP BY c.id", (cid,)).fetchone()
    if not row:
        raise ServiceError.not_found("RL 训练集")
    if active and row["deleted_at"]:
        raise ServiceError(409, "请先从回收站恢复 RL 训练集")
    if revision is not None and row["revision"] != revision:
        raise ServiceError(409, STALE)
    return dict(row)


def insert(db, name, description=""):
    cid, now = make_id("rl"), utc_now_iso()
    db.execute("""INSERT INTO rl_collections(id,name,description,created_at,updated_at)
                  VALUES (?,?,?,?,?)""", (cid, name, description, now, now))
    return cid


def create(training, display_name, description):
    with training._connect() as db, db:
        return get(db, insert(db, display_name, description))


def touch(db, cid):
    db.execute("UPDATE rl_collections SET updated_at=?,revision=revision+1 WHERE id=?", (utc_now_iso(), cid))


def update(training, cid, *, display_name=None, description=None, deleted=None):
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = get(db, cid, active=deleted is None)
        if display_name is not None and (display_name, description) != (current["display_name"], current["description"]):
            db.execute("UPDATE rl_collections SET name=?,description=? WHERE id=?", (display_name, description, cid))
            touch(db, cid)
        if deleted is not None and deleted != bool(current["deleted_at"]):
            db.execute("UPDATE rl_collections SET deleted_at=? WHERE id=?", (utc_now_iso() if deleted else None, cid))
            touch(db, cid)
        return get(db, cid, active=False)
