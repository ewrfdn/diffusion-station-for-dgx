"""Frozen v1 SQL and input format shared by SQLite upgrades and initial setup."""

import hashlib
import json
import re
import sqlite3
from pathlib import Path, PurePosixPath, PureWindowsPath


def _legacy_id(origin, sample_id):
    if not sample_id:
        raise ValueError("缺少原样本 ID")
    return "gi_" + hashlib.sha256(f"legacy/{origin}/{sample_id}".encode()).hexdigest()


def _train_path(row):
    job = row["job_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job):
        return None
    path = PureWindowsPath if PureWindowsPath(row["output_dir"]).drive else PurePosixPath
    root, image = path(row["output_dir"]), path(row["image_path"])
    if not root.is_absolute() or root.parts[-2:] != ("jobs", job) or ".." in root.parts:
        return None
    if not image.is_relative_to(root / "samples") or ".." in image.parts:
        return None
    rel = image.relative_to(root.parent.parent).as_posix()
    if any(char in rel for char in (":", "\\", "\x00")) or image.suffix.lower() != ".png":
        return None
    return rel


def params_json(row, runtime, source, *, width, height, steps, lora_weight=None, legacy=True):
    # 输出尺寸只有在成图后才能确认，缺少请求参数时不拿文件宽高反推。
    if not all(type(n) is int and n > 0 for n in (width, height)):
        width = height = None
    params = {
        "version": 1,
        "positive_prompt": row["prompt_text"],
        "negative_prompt": None,
        "seed": str(row["seed"]),
        "width": width,
        "height": height,
        "steps": steps,
        "cfg_scale": row["cfg_scale"],
        "lora_weight": lora_weight,
        "sampler": None,
        "scheduler": None,
        "runtime": runtime,
        "source": {**source, "legacy": legacy, "sample_id": row["id"], "prompt_index": row["prompt_index"]},
    }
    return json.dumps(params, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def training_rows(db, tables=None, *, job_id=None, step=None, manifest=None):
    key, joins = "NULL", ""
    if tables is None or {"val_prompt_cache_items", "val_prompt_embeddings"} <= tables:
        key = "e.encoding_key"
        joins = """
            LEFT JOIN val_prompt_cache_items i ON i.feature_cache_id=j.val_cache_id
                AND i.prompt_index=s.prompt_index AND i.seed=s.seed
            LEFT JOIN val_prompt_embeddings e ON e.encoding_key=i.encoding_key
                AND e.prompt_text=s.prompt_text"""
    scope = "s.job_id=? AND s.step=?" if job_id else "s.generated_image_id IS NULL"
    rows = db.execute(
        f"""
        SELECT s.*, j.output_dir, j.model_id, j.backend_id, j.val_cache_id, j.train_cache_id,
               j.image_digest, j.model_profile_id, c.id AS matched_checkpoint_id,
               c.sha256 AS checkpoint_sha256, {key} AS encoding_key,
               json_extract(j.spec_json,'$.validation.width') AS req_w,
               json_extract(j.spec_json,'$.validation.height') AS req_h
        FROM lora_samples s JOIN train_jobs j ON j.id=s.job_id
        LEFT JOIN lora_checkpoints c ON c.id=s.checkpoint_id AND c.job_id=j.id AND c.step=s.step
        {joins}
        WHERE {scope}
    """,
        (job_id, step) if job_id else (),
    )
    for row in rows:
        runtime = {
            "backend_id": row["backend_id"],
            "model_profile_id": row["model_profile_id"],
            "image_digest": row["image_digest"],
            "checkpoint_id": row["checkpoint_id"],
            "checkpoint_sha256": row["checkpoint_sha256"],
        }
        source = {"job_id": row["job_id"], "step": row["step"], "train_cache_id": row["train_cache_id"]}
        if manifest:
            source["manifest_created_at"] = manifest
        yield (
            dict(row),
            {
                "status": "succeeded",
                "created_at": row["created_at"],
                "file_relpath": _train_path(row),
                "file_width": row["width"],
                "file_height": row["height"],
                "params_json": params_json(
                    row,
                    runtime,
                    source,
                    width=row["req_w"],
                    height=row["req_h"],
                    steps=row["steps"],
                    legacy=job_id is None,
                ),
                "model_id": row["model_id"],
                "checkpoint_id": row["matched_checkpoint_id"],
                "prompt_cache_id": row["val_cache_id"],
            },
        )


def evaluation_rows(db, _tables=None, *, run_id=None):
    scope = "s.run_id=?" if run_id else "s.generated_image_id IS NULL"
    rows = db.execute(
        f"""
        SELECT s.*, r.created_at AS requested_at, r.runtime_json, r.asset_snapshot_json,
               r.val_cache_id, r.lora_weight, r.lora_sha256, r.width, r.height,
               r.inference_steps, r.cfg_scale, c.id AS matched_checkpoint_id
        FROM lora_eval_samples s JOIN lora_eval_runs r ON r.id=s.run_id
        LEFT JOIN lora_assets a ON a.id=json_extract(r.asset_snapshot_json,'$.id')
                               AND a.sha256=r.lora_sha256
        LEFT JOIN lora_checkpoints c
          ON c.id=coalesce(json_extract(r.asset_snapshot_json,'$.source_checkpoint_id'),a.source_checkpoint_id)
         AND c.job_id=coalesce(json_extract(r.asset_snapshot_json,'$.source_job_id'),a.source_job_id)
         AND r.lora_weight<>0
        WHERE {scope}
    """,
        (run_id,) if run_id else (),
    )
    for row in rows:
        runtime = json.loads(row["runtime_json"])
        asset = json.loads(row["asset_snapshot_json"])
        name = f"prompt_{row['prompt_index']:02d}.png"
        run = row["run_id"]
        valid = re.fullmatch(r"eval_[0-9]{8}_[0-9a-f]{8}", run) and row["image_relpath"] == name
        generation_runtime = {
            "model_revision_sha256": runtime.get("model_revision_sha256"),
            "backend_id": runtime.get("backend_id"),
            "model_profile_id": runtime.get("model_profile_id"),
            "image_digest": runtime.get("trainer_image", {}).get("expected_digest"),
            "lora_sha256": row["lora_sha256"],
        }
        source = {
            "run_id": run,
            "lora_asset_id": asset["id"],
            "label": row["label"],
            "lora_name": asset["name"],
            "lora_version": asset["version"],
            "cache_key": runtime.get("cache_key"),
        }
        if row["lora_weight"] != 0:
            generation_runtime["checkpoint_id"] = (
                asset.get("source_checkpoint_id") or row["matched_checkpoint_id"]
            )
        yield (
            dict(row),
            {
                "status": row["status"],
                "created_at": row["requested_at"],
                "finished_at": row["finished_at"],
                "error_detail": row["error_detail"],
                "file_relpath": f"lora-evals/{run}/{name}" if valid else None,
                "params_json": params_json(
                    row,
                    generation_runtime,
                    source,
                    width=row["width"],
                    height=row["height"],
                    steps=row["inference_steps"],
                    lora_weight=row["lora_weight"],
                    legacy=run_id is None,
                ),
                "model_id": runtime.get("model_id") or asset["base_model_id"],
                "prompt_cache_id": runtime.get("val_cache_id") or row["val_cache_id"],
                "checkpoint_id": row["matched_checkpoint_id"],
            },
        )


def insert_image(db, old, data, origin, image_id):
    state = "none"
    if data["status"] == "succeeded":
        state = "unverified" if data["file_relpath"] else "invalid"
    data.update(
        id=image_id,
        origin=origin,
        file_state=state,
        encoding_key=old["encoding_key"],
        file_sha256=old.get("file_sha256"),
        file_size_bytes=old.get("file_size_bytes"),
    )
    keys = ",".join(data)
    values = ",".join(":" + k for k in data)
    db.execute(f"INSERT INTO generated_images ({keys}) VALUES ({values})", data)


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
        # 发布资产可能已经被清理，评测快照仍能证明这份权重曾经发布。
        db.execute("""
            UPDATE lora_checkpoints SET published_once=1
            WHERE published_once=0 AND (id,job_id) IN (
                SELECT json_extract(asset_snapshot_json,'$.source_checkpoint_id'),
                       json_extract(asset_snapshot_json,'$.source_job_id')
                FROM lora_eval_runs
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
