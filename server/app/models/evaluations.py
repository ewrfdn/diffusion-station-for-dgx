"""Independent evaluations own their images and immutable model/input snapshots."""

from __future__ import annotations

import hashlib
import json
from contextlib import suppress
from pathlib import Path

from ..services.errors import ServiceError
from . import generated_images, generation
from .image_cache import eval_source
from .training import make_id, sample_file_info, utc_now_iso

ACTIVE = ("queued", "running")
FINISHED = ("succeeded", "partial", "cancelled", "failed")

_SAMPLE = """
    SELECT s.*, g.retry_count, g.file_state, g.file_relpath FROM lora_eval_samples s
    JOIN generated_images g ON g.id=s.generated_image_id
"""

_SUMMARY = """
    SELECT r.*, count(s.id) AS total,
           count(CASE WHEN s.status='succeeded' THEN 1 END) AS generated,
           count(CASE WHEN s.verdict IN ('pass','fail') THEN 1 END) AS decided,
           count(CASE WHEN s.verdict='pass' THEN 1 END) AS passed
    FROM lora_eval_runs r LEFT JOIN lora_eval_samples s ON s.run_id=r.id
"""


def _run(row):
    if row is None:
        raise ServiceError(404, "找不到评测批次")
    data = dict(row)
    data.pop("last_seq")
    for key in ("asset_snapshot", "runtime"):
        data[key] = json.loads(data.pop(key + "_json"))
    return data


def _sample(row):
    if row is None:
        raise ServiceError(404, "找不到评测图片记录")
    return {**row, "seed_text": str(row["seed"])}


def create_runs(repo, body, asset, image, prompt_set, cache, config):
    snapshot = {
        k: asset[k]
        for k in (
            "id",
            "name",
            "version",
            "trigger_word",
            "base_model_id",
            "model_profile_id",
            "source_job_id",
            "source_checkpoint_id",
            "rank",
            "alpha",
        )
    }
    runtime = {
        "node_mode": body.node_mode,
        "model_id": asset["base_model_id"],
        "model_profile_id": asset["model_profile_id"],
        "model_revision_sha256": config["model_revision_sha256"],
        "backend_id": image["backend_id"],
        "trainer_image": {
            "id": image["id"],
            "image_ref": image["image_ref"],
            "expected_digest": image["image_digest"],
        },
        "lora_filename": Path(asset["file_path"]).name,
        "encoder": config,
        "val_cache_id": cache["id"],
        "val_prompt_set_id": prompt_set["id"],
        "cache_key": cache["cache_key"],
    }
    prompt_data = json.dumps(cache["prompts_snapshot"], ensure_ascii=False, sort_keys=True).encode()
    ids = []
    with repo._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        for weight in body.weights:
            run_id = make_id("eval")
            db.execute(
                """INSERT INTO lora_eval_runs(
                       id,lora_asset_id,asset_snapshot_json,lora_sha256,val_prompt_set_id,set_name,
                       prompts_sha256,val_cache_id,lora_weight,width,height,inference_steps,cfg_scale,runtime_json,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    asset["id"],
                    json.dumps(snapshot, ensure_ascii=False),
                    asset["sha256"],
                    prompt_set["id"],
                    prompt_set["name"],
                    hashlib.sha256(prompt_data).hexdigest(),
                    cache["id"],
                    weight,
                    body.width,
                    body.height,
                    body.inference_steps,
                    body.cfg_scale,
                    json.dumps(runtime),
                    utc_now_iso(),
                ),
            )
            if cache["id"].startswith("vc_"):
                # Keep a separate namespace for legacy fingerprints. Their original
                # encoder configuration is insufficient to populate the v2 cache.
                for p in cache["prompts_snapshot"]:
                    key = hashlib.sha256(json.dumps([config, p["text"]], sort_keys=True).encode()).hexdigest()
                    db.execute(
                        """INSERT INTO lora_eval_samples
                        (id,run_id,encoding_key,prompt_index,label,prompt_text,seed) VALUES(?,?,?,?,?,?,?)""",
                        (
                            f"{run_id}_p{p['index']}",
                            run_id,
                            key,
                            p["index"],
                            p.get("label", ""),
                            p["text"],
                            p["seed"],
                        ),
                    )
                generated_images.link_evaluation(db, run_id)
                generation.plan_evaluation(db, run_id, 0)
                ids.append(run_id)
                continue
            copied = db.execute(
                """INSERT INTO lora_eval_samples(id,run_id,encoding_key,prompt_index,label,prompt_text,seed)
                   SELECT ? || '_p' || i.prompt_index,?,i.encoding_key,i.prompt_index,i.label,e.prompt_text,i.seed
                   FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING (encoding_key)
                   WHERE i.feature_cache_id=?""",
                (run_id, run_id, cache["id"]),
            )
            if copied.rowcount != len(cache["prompts_snapshot"]):
                raise ServiceError(409, "验证清单不完整")
            generated_images.link_evaluation(db, run_id)
            generation.plan_evaluation(db, run_id, 0)
            ids.append(run_id)
    return ids


def list_runs(repo, asset_id=None, offset=0, limit=100):
    where = " WHERE json_extract(r.asset_snapshot_json,'$.id')=?" if asset_id else ""
    params = (asset_id,) if asset_id else ()
    with repo._connect() as db:
        db.execute("BEGIN")
        total = db.execute("SELECT count(*) FROM lora_eval_runs r" + where, params).fetchone()[0]
        rows = db.execute(
            _SUMMARY + where + " GROUP BY r.id ORDER BY r.created_at DESC,r.id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"items": [_run(r) for r in rows], "total": total}


def detail(repo, run_id):
    generation = repo.eval_sources.generation
    with repo._connect() as db:
        db.execute("BEGIN")
        run = _run(db.execute(_SUMMARY + " WHERE r.id=? GROUP BY r.id", (run_id,)).fetchone())
        samples = db.execute(
            _SAMPLE + " WHERE s.run_id=? ORDER BY s.prompt_index",
            (run_id,),
        )
        rows = [_sample(s) for s in samples]
    for row in rows:
        if row["status"] == "succeeded":
            with suppress(FileNotFoundError):
                repo.eval_sources.remember(row["id"], eval_source(row), generation)
    return {"run": run, "samples": rows}


def sample(repo, sample_id):
    with repo._connect() as db:
        return _sample(db.execute(_SAMPLE + " WHERE s.id=?", (sample_id,)).fetchone())


def review(repo, sample_id, verdict, note):
    with repo._connect() as db, db:
        changed = db.execute(
            """UPDATE lora_eval_samples SET verdict=?,review_note=?
                              WHERE id=? AND status='succeeded'""",
            (verdict, note, sample_id),
        )
        row = _sample(db.execute(_SAMPLE + " WHERE s.id=?", (sample_id,)).fetchone())
        if not changed.rowcount:
            raise ServiceError(409, "仅可评价已成功生成的图片")
        return row


def active_ids(repo):
    with repo._connect() as db:
        rows = db.execute(
            "SELECT id FROM lora_eval_runs WHERE status IN ('queued','running') ORDER BY created_at"
        )
        return [row["id"] for row in rows]


def protect_inputs(repo, *, cache_id=None, job_id=None, image_id=None):
    with repo._connect() as db:
        row = db.execute(
            """SELECT id FROM lora_eval_runs WHERE status IN ('queued','running') AND
               (val_cache_id=? OR json_extract(runtime_json,'$.trainer_image.id')=?
                OR lora_asset_id IN (SELECT id FROM lora_assets WHERE source_job_id=?)) LIMIT 1""",
            (cache_id, image_id, job_id),
        ).fetchone()
        if row:
            raise ServiceError(409, f"独立评测 {row['id']} 正在使用该资源，请先取消评测或等待结束")


def apply_state(repo, run_id, state, *, event=None):
    """Merge callbacks and recovery snapshots. Never overwrite finalized image data or reviews."""
    now = utc_now_iso()
    with repo._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute("SELECT * FROM lora_eval_runs WHERE id=?", (run_id,)).fetchone()
        if not current or current["status"] not in ACTIVE:
            return False
        seq = state.get("seq")
        attempt = current["retry_count"]
        if state.get("run_token", f"{run_id}:r0") != f"{run_id}:r{attempt}":
            return False
        if seq is not None and seq <= current["last_seq"]:
            return False
        managed = generation.confirm_evaluation(db, run_id, attempt, state.get("round_id"))
        updates = [state] if event == "eval_sample" else state.get("samples") or []
        for item in updates:
            idx = int(item["prompt_index"])
            status = item["status"]
            name = item.get("image_relpath")
            if status not in ("failed", "succeeded") or name != (
                f"prompt_{idx:02d}.png" if status == "succeeded" else None
            ):
                raise ServiceError(409, "评测结果状态或图片路径不匹配")
            old = db.execute(
                "SELECT status,image_relpath,generated_image_id,file_sha256 FROM lora_eval_samples WHERE run_id=? AND prompt_index=?",
                (run_id, idx),
            ).fetchone()
            if not old or (old["status"] not in ("pending", "running") and tuple(old)[:2] != (status, name)):
                raise ServiceError(409, "评测结果与已保存记录冲突")
            if managed or item.get("generated_image_id") is not None:
                # An aggregate snapshot is not authorization to publish an unverified file.
                if (item.get("generated_image_id") != old["generated_image_id"] or old["status"] != status
                        or item.get("file_sha256", old["file_sha256"]) != old["file_sha256"]):
                    raise ServiceError(409, "评测快照与已验收的生成记录不匹配")
                continue
            digest, size = sample_file_info(item) if status == "succeeded" else (None, None)
            db.execute(
                """UPDATE lora_eval_samples SET status=?,image_relpath=?,file_sha256=?,file_size_bytes=?,
                         error_detail=?,finished_at=?
                         WHERE run_id=? AND prompt_index=? AND status IN ('pending','running')""",
                (status, name, digest, size, item.get("error_detail"), now, run_id, idx),
            )
        status = (
            "running" if event in ("stage_changed", "eval_sample") else state.get("status", current["status"])
        )
        if status not in ACTIVE + FINISHED:
            raise ServiceError(409, "无法识别评测状态")
        terminal = status in FINISHED
        stage = state.get("to_stage") or state.get("current_stage") or status
        error = None if event == "eval_sample" else state.get("error_detail") or state.get("error_code")
        if terminal:
            db.execute(
                """UPDATE lora_eval_samples SET status=?,error_detail=?,finished_at=?
                          WHERE run_id=? AND status IN ('pending','running')""",
                (
                    "cancelled" if status == "cancelled" else "failed",
                    error or "任务结束时未收到该图",
                    now,
                    run_id,
                ),
            )
            count, generated = db.execute(
                "SELECT count(*),sum(status='succeeded') FROM lora_eval_samples WHERE run_id=?",
                (run_id,),
            ).fetchone()
            if status != "cancelled":
                status = (
                    "succeeded"
                    if generated == count and status == "succeeded"
                    else "partial"
                    if generated
                    else "failed"
                )
            stage = status
        elif status == "running":
            db.execute("UPDATE lora_eval_samples SET status='running' WHERE run_id=? AND status='pending'", (run_id,))
        generated_images.sync_evaluation(db, run_id, attempt, status == "running", now)
        db.execute(
            """UPDATE lora_eval_runs SET status=?,stage=?,error_detail=?,last_seq=coalesce(?,last_seq),
               started_at=coalesce(started_at,?),finished_at=? WHERE id=?""",
            (
                status,
                stage,
                error,
                seq,
                now if status == "running" else None,
                now if terminal else None,
                run_id,
            ),
        )
        return True


def requeue(repo, run):
    with repo._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        changed = db.execute("""
            UPDATE lora_eval_runs SET status='queued',stage='waiting_cache',last_seq=-1,
                retry_count=retry_count+1,started_at=NULL,finished_at=NULL,error_detail=NULL
            WHERE id=? AND retry_count=? AND status IN ('failed','partial','cancelled')
        """, (run["id"],run["retry_count"]))
        if not changed.rowcount:
            raise ServiceError(409, "该评测没有可重试的图片")
        generated_images.retry_evaluation(db, run["id"], run["retry_count"])
        generation.plan_evaluation(db, run["id"], run["retry_count"] + 1)


def claim_submission(repo, run_id):
    with repo._connect() as db, db:
        return (
            db.execute(
                """UPDATE lora_eval_runs SET stage='submitting'
            WHERE id=? AND status='queued' AND stage='waiting_cache'""",
                (run_id,),
            ).rowcount
            == 1
        )


def delete_run(repo, run_id):
    with repo._connect() as db, db:
        if not db.execute(
            "DELETE FROM lora_eval_runs WHERE id=? AND status NOT IN ('queued','running')",
            (run_id,),
        ).rowcount:
            raise ServiceError(409, "评测状态已变化，请刷新后重试")
    repo.eval_sources.forget_owner(run_id)
