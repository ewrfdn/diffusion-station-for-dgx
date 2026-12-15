"""Collection schema and one-time import of task-local caption rows."""

import hashlib
import json
import sqlite3
from pathlib import Path
from uuid import uuid4

import imagehash
from PIL import Image

COLLECTIONS = """
CREATE TABLE IF NOT EXISTS caption_collections (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL CHECK(length(trim(name)) BETWEEN 1 AND 80),
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','deleted')),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
)"""

ITEMS = """
CREATE TABLE IF NOT EXISTS caption_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    collection_id TEXT NOT NULL REFERENCES caption_collections(id),
    rel_path TEXT NOT NULL,
    path TEXT NOT NULL,
    image_id INTEGER REFERENCES extracted_images(id) ON DELETE SET NULL,
    file_sha256 TEXT NOT NULL CHECK(length(file_sha256)=64),
    phash TEXT NOT NULL CHECK(length(phash)=16),
    tags_json TEXT NOT NULL DEFAULT '[]' CHECK(json_type(tags_json)='array'),
    attribute TEXT NOT NULL DEFAULT '{}' CHECK(json_type(attribute)='object'),
    caption TEXT,
    status TEXT NOT NULL DEFAULT 'active' CHECK(status IN ('active','deleted')),
    revision INTEGER NOT NULL DEFAULT 1,
    last_task_id TEXT NOT NULL,
    progress_json TEXT NOT NULL DEFAULT '{}' CHECK(json_type(progress_json)='object'),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE(collection_id,rel_path)
)"""

INDEXES = (
    "CREATE INDEX IF NOT EXISTS caption_items_image_idx ON caption_items(image_id)",
    "CREATE INDEX IF NOT EXISTS caption_items_path_idx ON caption_items(path)",
    "CREATE INDEX IF NOT EXISTS caption_items_sha256_idx ON caption_items(file_sha256)",
    "CREATE INDEX IF NOT EXISTS caption_items_collection_status_idx ON caption_items(collection_id,status,id)",
)


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def perceptual_hash(path: Path) -> str:
    with Image.open(path) as image:
        return str(imagehash.phash(image, hash_size=8)).lower()


def create_collection(db, name, description, now):
    uid = "cc_" + uuid4().hex
    db.execute(
        "INSERT INTO caption_collections(id,name,description,created_at,updated_at) VALUES (?,?,?,?,?)",
        (uid, name, description, now, now),
    )
    return uid


def _legacy_metadata(row):
    path = Path(row["path"])
    attrs, tags = {}, []
    caption = row["caption"]
    sidecar = Path(row["sidecar_path"])
    if sidecar == path.with_suffix(".json") and sidecar.is_file() and sidecar.resolve() == sidecar:
        attrs = json.loads(sidecar.read_text(encoding="utf-8"))
        caption = attrs.pop("caption", caption)
        tags = attrs.pop("tags", [])
        attrs.pop("phash", None)
        if not isinstance(tags, list) or any(not isinstance(t, str) for t in tags):
            raise ValueError(f"Invalid legacy tags: {sidecar}")
        if caption is not None and not isinstance(caption, str):
            raise ValueError(f"Invalid legacy caption: {sidecar}")
    return caption, tags, attrs


def _migrate(db: sqlite3.Connection, names: dict[str, str]) -> None:
    """Run under one write transaction, with foreign keys disabled on this connection only."""
    sequence = db.execute("SELECT seq FROM sqlite_sequence WHERE name='caption_items'").fetchone()
    old_columns = {r["name"] for r in db.execute("PRAGMA table_info(caption_items)")}
    db.execute(ITEMS.replace("IF NOT EXISTS caption_items", "caption_items_new"))
    groups = {}
    assigned = {}
    sources = {
        r["result_dir"]: r
        for r in db.execute("SELECT * FROM tasks WHERE task_type='video_extract' AND result_dir IS NOT NULL")
    }
    for task in db.execute("SELECT * FROM tasks WHERE task_type='image_caption' ORDER BY created_at,id").fetchall():
        root = task["input_dir"]
        source = sources.get(root)
        source_id = source["id"] if source else None
        if root not in groups:
            fallback = Path(source["input_dir"] if source else root).name[:80] or "历史标注"
            groups[root] = create_collection(db, names.get(source_id, fallback), "", task["created_at"])
        assigned[task["id"]] = groups[root]
        db.execute(
            "UPDATE tasks SET collection_id=?,source_task_id=?,caption_scan_json=CASE WHEN EXISTS(SELECT 1 FROM caption_items WHERE task_id=tasks.id) THEN '{}' END WHERE id=?",
            (groups[root], source_id, task["id"]),
        )
    if names and not names.keys() <= {sources[k]["id"] for k in groups if k in sources}:
        raise ValueError("Requested extraction sources do not all have caption tasks")
    remap = []
    for row in db.execute(
        """SELECT c.*, e.phash AS frame_phash, e.file_sha256 AS frame_hash,
                  e.tags_json AS frame_tags, e.path AS frame_path, t.created_at AS started
           FROM caption_items c LEFT JOIN extracted_images e ON e.id=c.image_id
           JOIN tasks t ON t.id=c.task_id ORDER BY t.created_at,t.id,c.id"""
    ):
        tid, rel = row["task_id"], row["rel_path"]
        cid = assigned[tid]
        data = db.execute(
            "SELECT * FROM caption_items_new WHERE collection_id=? AND rel_path=?", (cid, rel)
        ).fetchone()
        reuse = row["status"] == "skipped" or ("reused" in old_columns and bool(row["reused"]))
        state = dict(
            status="succeeded" if reuse else row["status"],
            reused=reuse,
            attempts=row["attempts"],
            last_call_id=row["last_call_id"],
            last_error=row["last_error"],
        )
        status = "deleted" if "deleted_at" in old_columns and row["deleted_at"] else "active"
        if data:
            if data["path"] != row["path"]:
                raise ValueError(f"Conflicting legacy paths: {rel}")
            progress = json.loads(data["progress_json"])
            progress[tid] = state
            # Keep a recycled image hidden if any former task had recycled it.
            db.execute(
                """UPDATE caption_items_new SET progress_json=?,last_task_id=?,
                            status=CASE WHEN status='deleted' THEN status ELSE ? END,
                            updated_at=max(updated_at,?) WHERE id=?""",
                (json.dumps(progress), tid, status, row["updated_at"], data["id"]),
            )
            remap.append((data["id"], row["id"]))
            continue
        path = Path(row["path"])
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or redirected legacy image: {path}")
        linked = row["frame_path"] == row["path"] and row["frame_hash"]
        digest = file_hash(path)
        if linked and row["frame_hash"] != digest:
            raise ValueError(f"Image changed after extraction: {path}")
        phash = row["frame_phash"] if linked else perceptual_hash(path)
        caption, tags, attrs = _legacy_metadata(row)
        tags = list(dict.fromkeys([*json.loads(row["frame_tags"] or "[]"), *tags]))
        db.execute(
            """INSERT INTO caption_items_new
                (id,collection_id,rel_path,path,image_id,file_sha256,phash,tags_json,attribute,
                 caption,status,last_task_id,progress_json,created_at,updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                row["id"],
                cid,
                rel,
                str(path),
                row["image_id"] if linked else None,
                digest,
                phash,
                json.dumps(tags),
                json.dumps(attrs, allow_nan=False),
                caption,
                status,
                tid,
                json.dumps({tid: state}),
                row["started"],
                row["updated_at"],
            ),
        )
    old_total = db.execute("SELECT COUNT(*) FROM caption_items").fetchone()[0]
    if db.execute("SELECT COUNT(*) FROM caption_items_new").fetchone()[0] + len(remap) != old_total:
        raise sqlite3.IntegrityError("Unmapped caption items")
    db.executemany("UPDATE llm_calls SET item_id=? WHERE item_id=?", remap)
    db.execute("DROP TABLE caption_items")
    db.execute("ALTER TABLE caption_items_new RENAME TO caption_items")
    if sequence:
        db.execute("UPDATE sqlite_sequence SET seq=max(seq,?) WHERE name='caption_items'", (sequence[0],))
    for table in ("caption_items", "llm_calls"):
        if db.execute(f"PRAGMA foreign_key_check({table})").fetchone():
            raise sqlite3.IntegrityError(f"Broken references after migrating {table}")


def initialize_collections(db, names, summarize):
    legacy = "task_id" in {row["name"] for row in db.execute("PRAGMA table_info(caption_items)")}
    if legacy:
        db.execute("PRAGMA foreign_keys=OFF")
    db.execute("BEGIN IMMEDIATE")
    db.execute(COLLECTIONS)
    if legacy:
        _migrate(db, names)
    else:
        db.execute(ITEMS)
    for sql in INDEXES:
        db.execute(sql)
    if legacy:
        for row in db.execute("""SELECT id, summary_json FROM tasks
                               WHERE task_type='image_caption' AND summary_json IS NOT NULL""").fetchall():
            stats = json.loads(row["summary_json"])
            stats.pop("skipped", None)
            stats.update(summarize(db, row["id"], error=stats.get("error")))
            db.execute("UPDATE tasks SET summary_json=? WHERE id=?", (json.dumps(stats), row["id"]))
