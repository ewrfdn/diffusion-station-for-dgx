"""Frozen v1 SQLite upgrade and schema installation."""

import hashlib
import sqlite3
from pathlib import Path

from ...services.generated_sources_v1 import (
    evaluation_rows,
    insert_image,
    training_rows,
)


def _legacy_id(origin, sample_id):
    if not sample_id:
        raise ValueError("缺少原样本 ID")
    return "gi_" + hashlib.sha256(f"legacy/{origin}/{sample_id}".encode()).hexdigest()


def _link(db, tables, table, origin, read_rows):
    if table not in tables:
        return 0
    columns = {r["name"] for r in db.execute(f"PRAGMA table_info({table})")}
    if "generated_image_id" not in columns:
        db.execute(f"""ALTER TABLE {table} ADD COLUMN generated_image_id TEXT
                       REFERENCES generated_images(id) ON DELETE RESTRICT""")
    db.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {table}_gi ON {table}(generated_image_id)")
    db.execute(f"""CREATE TRIGGER IF NOT EXISTS {table}_retire_image AFTER DELETE ON {table}
        BEGIN
            UPDATE generated_images SET file_state='purged',file_relpath=NULL
            WHERE id=OLD.generated_image_id AND status='succeeded'
              AND (file_relpath IS NULL OR file_relpath NOT LIKE 'generated/%');
        END""")
    if not db.execute(f"SELECT 1 FROM {table} WHERE generated_image_id IS NULL LIMIT 1").fetchone():
        return 0
    count = 0
    for old, data in read_rows(db, tables):
        insert_image(db, old, data, origin, _legacy_id(origin, old["id"]))
        count += 1
    changed = db.execute(
        f"""UPDATE {table} SET generated_image_id=legacy_id(?,id)
                             WHERE generated_image_id IS NULL""",
        (origin,),
    )
    compare = ["file_sha256", "file_size_bytes", "status", "finished_at", "encoding_key"]
    checks = "".join(f" OR g.{key} IS NOT s.{key}" for key in compare if key in columns)
    bad = db.execute(
        f"""
        SELECT count(*) FROM {table} s LEFT JOIN generated_images g ON g.id=s.generated_image_id
        WHERE g.origin IS NOT ?
           OR json_extract(g.params_json,'$.positive_prompt') IS NOT s.prompt_text
           OR json_extract(g.params_json,'$.seed') IS NOT CAST(s.seed AS TEXT)
           {checks}
    """,
        (origin,),
    ).fetchone()[0]
    if changed.rowcount != count or bad:
        raise ValueError(f"{table} 的关联或输入核对失败")
    return count


def _apply_sql(db, filename):
    # sqlite3.executescript 会提前提交当前事务。
    sql = ""
    for line in Path(__file__).with_name(filename).read_text(encoding="utf-8").splitlines(True):
        sql += line
        if sqlite3.complete_statement(sql):
            db.execute(sql)
            sql = ""
    if sql.strip():
        raise ValueError("不完整的建表语句")


def _protect_checkpoints(db, tables):
    if not {"lora_checkpoints", "lora_assets"} <= tables:
        return
    if "published_once" not in {r["name"] for r in db.execute("PRAGMA table_info(lora_checkpoints)")}:
        db.execute("""ALTER TABLE lora_checkpoints ADD COLUMN published_once INTEGER
                      NOT NULL DEFAULT 0 CHECK (published_once IN (0,1))""")
    _apply_sql(db, "checkpoint_protection.sql")
    # Older installations may already have more than one asset per checkpoint.
    # The trigger still enforces one-time publication on those databases.
    if not db.execute("""SELECT 1 FROM lora_assets WHERE source_checkpoint_id IS NOT NULL
                         GROUP BY source_checkpoint_id HAVING count(*)>1 LIMIT 1""").fetchone():
        db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS lora_asset_source_once
                      ON lora_assets(source_checkpoint_id) WHERE source_checkpoint_id IS NOT NULL""")
    if "lora_eval_runs" in tables:
        # 历史资产即使已被删除，快照仍证明曾经发布。原始 Checkpoint 评测不计为发布。
        db.execute("""
            UPDATE lora_checkpoints SET published_once=1
            WHERE published_once=0 AND (id,job_id) IN (
                SELECT json_extract(asset_snapshot_json,'$.source_checkpoint_id'),
                       json_extract(asset_snapshot_json,'$.source_job_id')
                FROM lora_eval_runs
                WHERE json_extract(asset_snapshot_json,'$.source_type') IS NOT 'checkpoint'
            )
        """)


def create_table(db):
    _apply_sql(db, "schema.sql")


def upgrade(db):
    """Called inside the migration or repository initialization transaction."""
    tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    _protect_checkpoints(db, tables)
    create_table(db)
    db.create_function("legacy_id", 2, _legacy_id, deterministic=True)
    count = _link(db, tables, "lora_samples", "train_sample", training_rows)
    count += _link(db, tables, "lora_eval_samples", "eval_sample", evaluation_rows)
    if "lora_eval_runs" in tables and "retry_count" not in {
        r["name"] for r in db.execute("PRAGMA table_info(lora_eval_runs)")
    }:
        db.execute("ALTER TABLE lora_eval_runs ADD COLUMN retry_count INTEGER NOT NULL DEFAULT 0")
    if count and db.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("生成图片迁移外键校验失败")
    return count
