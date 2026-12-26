"""Register immutable v2 prompt manifests in a single transaction."""

import json
from datetime import UTC, datetime, timedelta

from ..utils.errors import ServiceError
from .val_prompt_cache_images import snapshot_inputs


def register_manifest(training, *, cache, prompt_set, prompts, encoder, image, job_id, now, ready, verified):
    """Resolve a set once. Nothing visible to a job until the complete snapshot commits."""
    cache_id = cache["id"]
    keys = {p["encoding_key"] for p in prompts}
    config = json.dumps(encoder, ensure_ascii=False, sort_keys=True)
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        if training.val_prompt_sets.read_in_transaction(db, prompt_set["id"]) != prompt_set:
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
                    id,cache_type,cache_key,val_prompt_set_id,prompts_snapshot_json,trigger_word,model_id,backend_id,
                    cache_schema_version,text_encoder_precision,item_count,mount_dir,status,created_at,updated_at)
                   VALUES (?,'val_prompt',?,?,?,?,?,?,?,?,?,?,'building',?,?)""",
                (
                    cache_id,
                    cache["cache_key"],
                    prompt_set["id"],
                    json.dumps(cache["prompts_snapshot"], ensure_ascii=False),
                    cache["trigger_word"],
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
                if src.get("images"):
                    snapshot_inputs(db, cache_id, p["index"], src["id"])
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
