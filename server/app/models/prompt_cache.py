"""Persist immutable v2 prompt manifests and shared embedding receipts."""

import json
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path

from ..services.errors import ServiceError


def register_manifest(repo, *, cache, prompt_set, prompts, encoder, image, job_id, now, ready, verified):
    """Resolve a set once. Nothing visible to a job until the complete snapshot commits."""
    cache_id = cache["id"]
    keys = {p["encoding_key"] for p in prompts}
    config = json.dumps(encoder, ensure_ascii=False, sort_keys=True)
    with closing(repo._connect()) as db, db:
        db.execute("BEGIN IMMEDIATE")
        if repo._read_val_prompt_set(db, prompt_set["id"]) != prompt_set:
            raise ServiceError(409, "验证集合已修改，请刷新后重试")
        active = db.execute(
            """SELECT id FROM precache_jobs WHERE feature_cache_id=?
               AND status IN ('queued','running','pausing','paused')""",
            (cache_id,),
        ).fetchone()
        existing = db.execute("SELECT * FROM feature_caches WHERE id=?", (cache_id,)).fetchone()
        if existing and existing["cache_key"] != cache["cache_key"]:
            raise ServiceError(409, "验证清单 ID 冲突")
        if not existing:
            db.execute(
                """INSERT INTO feature_caches (
                    id,cache_type,cache_key,val_prompt_set_id,prompts_snapshot_json,model_id,backend_id,
                    cache_schema_version,text_encoder_precision,item_count,mount_dir,status,created_at,updated_at)
                   VALUES (?,'val_prompt',?,?,?,?,?,?,?,?,?,'building',?,?)""",
                (
                    cache_id,
                    cache["cache_key"],
                    prompt_set["id"],
                    json.dumps(cache["prompts_snapshot"], ensure_ascii=False),
                    cache["model_id"],
                    cache["backend_id"],
                    image["cache_schema_version"],
                    encoder["text_encoder_precision"],
                    len(prompts),
                    cache["mount_dir"],
                    now,
                    now,
                ),
            )
            for p, src in zip(prompts, prompt_set["items"], strict=True):
                first = {
                    "set_id": prompt_set["id"],
                    "item_id": src["id"],
                    "index": p["index"],
                    "label": p["label"],
                    "seed": p["seed"],
                    "model_id": cache["model_id"],
                    "requested_precision": encoder["text_encoder_precision"],
                }
                db.execute(
                    """INSERT INTO val_prompt_embeddings
                       (encoding_key,prompt_text,encoder_config_json,first_prompt_json,created_at,updated_at)
                       VALUES (?,?,?,?,?,?) ON CONFLICT(encoding_key) DO NOTHING""",
                    (
                        p["encoding_key"],
                        p["text"],
                        config,
                        json.dumps(first, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                db.execute(
                    "INSERT INTO val_prompt_cache_items VALUES(?,?,?,?,?)",
                    (cache_id, p["index"], p["encoding_key"], p["label"], p["seed"]),
                )
        rows = db.execute(
            """SELECT i.encoding_key,i.prompt_index,e.prompt_text,e.encoder_config_json,e.status
               FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING(encoding_key)
               WHERE i.feature_cache_id=? ORDER BY i.prompt_index""",
            (cache_id,),
        ).fetchall()
        if len(rows) != len(prompts) or any(
            r["encoding_key"] != p["encoding_key"]
            or r["prompt_text"] != p["text"]
            or json.loads(r["encoder_config_json"]) != encoder
            or r["prompt_index"] != p["index"]
            for r, p in zip(rows, prompts)
        ):
            raise ServiceError(409, "验证清单与原始编码不一致")
        hits = sum(r["encoding_key"] in verified for r in rows)
        missing = len(keys - verified)
        db.executemany(
            "UPDATE val_prompt_embeddings SET last_used_at=? WHERE encoding_key=?",
            [(now, key) for key in keys],
        )
        if active:
            return active["id"], hits, missing
        if (
            ready
            and existing
            and existing["status"] == "ready"
            and not missing
            and all(r["status"] == "ready" for r in rows)
        ):
            return None, hits, 0
        db.execute(
            "UPDATE feature_caches SET status='building',updated_at=? WHERE id=?",
            (now, cache_id),
        )
        db.execute(
            """INSERT INTO precache_jobs
               (id,feature_cache_id,trainer_image_id,image_digest,target_nodes_json,status,current_stage,total_count,created_at)
               VALUES (?,?,?,?,'["spark-0"]','queued','P_QUEUED',?,?)""",
            (job_id, cache_id, image["id"], image["image_digest"], len(prompts), now),
        )
        # Agent serializes actual writers and checks the files again under its cluster lock.
        expires = (datetime.now(UTC) + timedelta(hours=1)).isoformat().replace("+00:00", "Z")
        db.executemany(
            """UPDATE val_prompt_embeddings SET status='building',build_token=?,lease_until=?,updated_at=?,error_detail=NULL
               WHERE encoding_key=? AND (status IN ('pending','failed','evicted') OR
                    (status='building' AND lease_until<?))""",
            [(job_id, expires, now, k, now) for k in keys],
        )
        return job_id, hits, missing


def apply_embedding_result(db: sqlite3.Connection, cache_id, job_id, result, status, now):
    if not result:
        if status == "succeeded":
            raise ServiceError(409, "缺少单条编码回执")
        if status in ("failed", "cancelled"):
            db.execute(
                """UPDATE val_prompt_embeddings SET status='failed',build_token=NULL,lease_until=NULL,
                   updated_at=?,error_detail=? WHERE build_token=?""",
                (now, status, job_id),
            )
        return
    manifest = db.execute("SELECT cache_key,mount_dir FROM feature_caches WHERE id=?", (cache_id,)).fetchone()
    items = db.execute(
        """SELECT i.encoding_key,e.file_sha256,e.build_token
           FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING (encoding_key)
           WHERE feature_cache_id=?""",
        (cache_id,),
    ).fetchall()
    keys = {i["encoding_key"]: i for i in items}
    receipts = result.get("embeddings") or []
    if (
        not manifest
        or result.get("feature_cache_id") != cache_id
        or result.get("cache_key") != manifest["cache_key"]
        or result.get("item_count") != len(items)
        or len(receipts) != len(keys)
        or {r.get("encoding_key") for r in receipts} != keys.keys()
    ):
        raise ServiceError(409, "单条编码回执与验证清单不一致")
    for r in receipts:
        if not re.fullmatch("[a-f0-9]{64}", r.get("file_sha256") or "") or not (
            isinstance(r.get("file_bytes"), int) and r["file_bytes"] > 0
        ):
            raise ServiceError(409, "单条编码缺少校验信息")
        key = r["encoding_key"]
        row = keys[key]
        # Another set can finish first, or an older callback can arrive after
        # a repair. Only accept conflicting receipts backed by the current file.
        if row["build_token"] not in (None, job_id) or row["file_sha256"] not in (None, r["file_sha256"]):
            marker = Path(manifest["mount_dir"]).parent / "_entries" / key[:2] / key / ".verified"
            try:
                verified = not marker.is_symlink() and json.loads(marker.read_text(encoding="utf-8")) == r
            except (OSError, ValueError):
                verified = False
            if not verified:
                raise ServiceError(409, "共享编码已更新，拒绝过期回执")
        db.execute(
            """UPDATE val_prompt_embeddings SET status='ready',file_sha256=?,file_bytes=?,
               updated_at=?,last_used_at=?,build_token=NULL,lease_until=NULL,error_detail=NULL
               WHERE encoding_key=?""",
            (r["file_sha256"], r["file_bytes"], now, now, r["encoding_key"]),
        )


def record_evictions(repo, evicted, now):
    with closing(repo._connect()) as db, db:
        db.executemany(
            """UPDATE val_prompt_embeddings SET status='evicted',updated_at=?,file_bytes=0,
               build_token=NULL,lease_until=NULL WHERE encoding_key=? AND NOT EXISTS (
                   SELECT 1 FROM val_prompt_cache_items i JOIN feature_caches c ON c.id=i.feature_cache_id
                   WHERE i.encoding_key=val_prompt_embeddings.encoding_key AND c.status IN ('building','ready')
               )""",
            [(now, key) for key in evicted],
        )
