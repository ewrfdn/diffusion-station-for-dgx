"""Frozen SQLite definitions used by 0017, fresh DBs and partial service initialization.

Install only the links whose parents are ready. Never touch original files or
rebuild a business table here. The migration runner owns the transaction.
"""

import sqlite3

_SOURCES = ("extracted_images", "caption_items", "generated_images", "preference_repairs")
_LINKS = {
    "tasks": ("caption_reference_images", "task_id"),
    "val_prompt_items": ("val_prompt_item_images", "item_id"),
    "generated_images": ("generated_image_inputs", "generated_image_id"),
}


def create_catalog(db: sqlite3.Connection) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS images (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_sha256 TEXT NOT NULL UNIQUE
                CHECK(length(file_sha256)=64 AND file_sha256 NOT GLOB '*[^0-9a-f]*'),
            file_size_bytes INTEGER NOT NULL CHECK(file_size_bytes>0),
            width INTEGER NOT NULL CHECK(width>0),
            height INTEGER NOT NULL CHECK(height>0),
            media_type TEXT NOT NULL CHECK(media_type IN ('image/jpeg','image/png','image/webp','image/gif')),
            phash TEXT CHECK(phash IS NULL OR (length(phash)=16 AND phash NOT GLOB '*[^0-9a-f]*')),
            managed_relpath TEXT UNIQUE CHECK(managed_relpath IS NULL OR (
                length(managed_relpath)>0 AND substr(managed_relpath,1,1)<>'/'
                AND instr(managed_relpath,char(92))=0 AND instr(managed_relpath,':')=0
                AND instr('/'||managed_relpath||'/', '/../')=0 AND instr('/'||managed_relpath||'/', '/./')=0
                AND instr(managed_relpath,'//')=0 AND instr(managed_relpath,char(0))=0)),
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )""")
    db.execute("CREATE INDEX IF NOT EXISTS images_phash_idx ON images(phash) WHERE phash IS NOT NULL")
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS images_keep_content
        BEFORE UPDATE OF id,file_sha256,file_size_bytes,width,height,media_type ON images
        BEGIN SELECT RAISE(ABORT,'immutable image content'); END""")
    # A queued ID without a path is a candidate. A path means the row has
    # already been removed and its private file can be retired after commit.
    db.execute("""
        CREATE TABLE IF NOT EXISTS image_gc_queue (
            image_id INTEGER PRIMARY KEY, managed_relpath TEXT
        )""")
    db.execute("""
        CREATE TRIGGER IF NOT EXISTS images_queue_file AFTER DELETE ON images
        WHEN OLD.managed_relpath IS NOT NULL
        BEGIN
            INSERT INTO image_gc_queue(image_id,managed_relpath) VALUES(OLD.id,OLD.managed_relpath)
            ON CONFLICT(image_id) DO UPDATE SET managed_relpath=excluded.managed_relpath;
        END""")


def _protect(db, table, column):
    db.execute(f"CREATE INDEX IF NOT EXISTS {table}_{column}_idx ON {table}({column})")
    # Record candidates only. Replacing a collection can detach and reattach
    # the last owner within the same transaction.
    for suffix, event, extra in (
        ("deleted", "DELETE", ""),
        ("changed", f"UPDATE OF {column}", f" AND OLD.{column} IS NOT NEW.{column}"),
    ):
        db.execute(f"""
            CREATE TRIGGER IF NOT EXISTS image_gc_{table}_{suffix} AFTER {event} ON {table}
            WHEN OLD.{column} IS NOT NULL{extra}
            BEGIN
                INSERT INTO image_gc_queue(image_id) VALUES(OLD.{column}) ON CONFLICT(image_id) DO NOTHING;
            END""")


def install(db: sqlite3.Connection) -> None:
    create_catalog(db)
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
    ready = set()
    for table in _SOURCES:
        if table not in tables:
            continue
        columns = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        if table == "caption_items" and "collection_id" not in columns:
            # Task-local captions will be rebuilt by migrate_collections().
            continue
        if "content_image_id" not in columns:
            db.execute(f"ALTER TABLE {table} ADD COLUMN content_image_id INTEGER REFERENCES images(id) ON DELETE RESTRICT")
        _protect(db, table, "content_image_id")
        ready.add(table)
    if "generated_images" in ready:
        # Covers direct cleanup and the legacy lora_*_retire_image triggers.
        db.execute("""
            CREATE TRIGGER IF NOT EXISTS images_retire_output AFTER UPDATE OF file_state ON generated_images
            WHEN NEW.file_state IN ('purged','invalid','none') AND NEW.content_image_id IS NOT NULL
            BEGIN UPDATE generated_images SET content_image_id=NULL WHERE id=NEW.id; END""")
    for parent, (table, column) in _LINKS.items():
        if parent not in tables:
            continue
        name = "original_name TEXT NOT NULL," if parent == "val_prompt_items" else ""
        db.execute(f"""
            CREATE TABLE IF NOT EXISTS {table} (
                {column} TEXT NOT NULL REFERENCES {parent}(id) ON DELETE CASCADE,
                position INTEGER NOT NULL CHECK(typeof(position)='integer' AND position>=0),
                image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE RESTRICT,
                {name}
                PRIMARY KEY({column},position)
            )""")
        _protect(db, table, "image_id")
    if "val_prompt_cache_items" in tables:
        db.execute("""
            CREATE TABLE IF NOT EXISTS val_prompt_cache_images (
                feature_cache_id TEXT NOT NULL,
                prompt_index INTEGER NOT NULL,
                position INTEGER NOT NULL CHECK(typeof(position)='integer' AND position>=0),
                image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE RESTRICT,
                PRIMARY KEY(feature_cache_id,prompt_index,position),
                FOREIGN KEY(feature_cache_id,prompt_index)
                    REFERENCES val_prompt_cache_items(feature_cache_id,prompt_index) ON DELETE CASCADE
            )""")
        _protect(db, "val_prompt_cache_images", "image_id")
    if ready == set(_SOURCES):
        db.execute("""
            CREATE VIEW IF NOT EXISTS image_locations AS
            SELECT content_image_id AS image_id, 'frame' AS source, CAST(id AS TEXT) AS owner_id,
                   'absolute' AS root_kind, path AS locator FROM extracted_images WHERE content_image_id IS NOT NULL
            UNION ALL
            SELECT content_image_id, 'caption', CAST(id AS TEXT), 'absolute', path
              FROM caption_items WHERE content_image_id IS NOT NULL
            UNION ALL
            SELECT content_image_id, 'generation', id, 'train_work', file_relpath FROM generated_images
             WHERE content_image_id IS NOT NULL AND file_relpath IS NOT NULL
            UNION ALL
            SELECT content_image_id, 'repair', id, 'train_work', 'generated/'||generated_image_id||'/image.png'
              FROM preference_repairs WHERE content_image_id IS NOT NULL
            UNION ALL
            SELECT id, 'managed', CAST(id AS TEXT), 'managed', managed_relpath FROM images
             WHERE managed_relpath IS NOT NULL""")
