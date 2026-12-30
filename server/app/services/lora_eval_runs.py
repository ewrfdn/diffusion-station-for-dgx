"""Independent evaluations own their images and immutable model/input snapshots."""

from __future__ import annotations

import hashlib
import json
import secrets
from contextlib import suppress
from datetime import datetime
from pathlib import Path

from ..migrations.image_backfill import bind_legacy_outputs
from ..schemas.training import sample_file_info
from ..utils.errors import ServiceError
from ..utils.ids import make_id
from ..utils.time import utc_now_iso
from . import (
    generated_images,
    generation_rounds,
    generation_sizes,
    image_conditioning,
    lora_eval_samples,
    preference_generation,
    preference_groups,
)
from .image_gc_queue import release_candidates
from .image_profiles import VERSIONED_PROFILES
from .preference_version_groups import bound_dataset

ACTIVE = ("queued", "running")
UNFINISHED = ACTIVE + ("pausing", "paused")
FINISHED = ("succeeded", "partial", "cancelled", "failed")

_SUMMARY = """
    SELECT r.*, p.id AS group_id, coalesce(p.item_count,count(s.id)) AS total,
           CASE WHEN r.type='batch' THEN (
               SELECT count(*) FROM preference_candidates c
               JOIN generated_images g ON g.id=c.generated_image_id
               WHERE c.group_id=p.id AND g.status='succeeded'
           ) ELSE count(CASE WHEN s.status='succeeded' THEN 1 END) END AS generated,
           CASE WHEN r.retry_count > 0 THEN (
               SELECT sum(g.status='succeeded')
               FROM generation_rounds gr
               JOIN generation_round_items i ON i.round_id=gr.id
               JOIN generated_images g ON g.id=i.generated_image_id AND g.retry_count=i.retry_count
               WHERE gr.eval_run_id=r.id AND gr.run_token=r.id || ':r' || r.retry_count
           ) END AS attempt_generated,
           count(CASE WHEN s.verdict IN ('pass','fail') THEN 1 END) AS decided,
           count(CASE WHEN s.verdict='pass' THEN 1 END) AS passed
    FROM lora_eval_runs r LEFT JOIN lora_eval_samples s ON s.run_id=r.id
    LEFT JOIN preference_groups p ON p.run_id=r.id
"""


def _run(row):
    if row is None:
        raise ServiceError(404, "找不到评测批次")
    data = dict(row)
    data.pop("last_seq")
    # Keep the DB status active so all existing resource and checkpoint guards
    # continue to pin the inputs while the scheduler holds the job.
    if data["stage"] in ("pausing", "paused"):
        data["status"] = data["stage"]
    # Agent attempts also fence old callbacks on resume. Only explicit retries
    # reset user-facing throughput and increment the displayed retry count.
    data["attempt"] = data["retry_count"]
    data["retry_count"] -= data.pop("resume_count")
    prior = data.pop("prior_generated")
    if not data["retry_count"]:
        data["attempt_generated"] = data["generated"]
    elif data["attempt_generated"] is not None:
        data["attempt_generated"] += prior
    for key in ("asset_snapshot", "runtime"):
        data[key] = json.loads(data.pop(key + "_json"))
    data["runtime"].setdefault("images_per_prompt", 1)
    return data


def _evaluation_prompts(db, cache, config):
    snapshot = cache["prompts_snapshot"]
    if cache["id"].startswith("vc_"):
        # Legacy manifests lack enough encoder information to identify shared v2 entries.
        prompts = []
        for p in snapshot:
            key = hashlib.sha256(json.dumps([config, p["text"]], sort_keys=True).encode()).hexdigest()
            prompts.append({"label": "", **p, "encoding_key": key})
        return prompts
    rows = db.execute(
        """SELECT i.prompt_index AS 'index', i.encoding_key, i.label, e.prompt_text AS text, i.seed
           FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING (encoding_key)
           WHERE i.feature_cache_id=? ORDER BY i.prompt_index""",
        (cache["id"],),
    ).fetchall()
    if len(rows) != len(snapshot) or any(
        any(r[key] != p[key] for key in ("index", "label", "text", "seed"))
        for r, p in zip(rows, snapshot)
    ):
        raise ServiceError(409, "验证清单不完整或已改变")
    if "image_conditioning" in config:
        image_conditioning.check_pins(db, cache)
    prompts = []
    for row, item in zip(rows, snapshot, strict=True):
        prompt = {**item, "encoding_key": row["encoding_key"]}
        if not item.get("image_sha256s"):
            prompt["aspect_ratio"] = generation_sizes.snapshot_ratio(item)
        if "source_text" in item:
            # Matrix alignment uses the original case. The actual encoding key still binds
            # the rendered text, and literal cases stay comparable with previous runs.
            prompt["comparison_key"] = generated_images.snapshot_digest({
                "kind": "validation_source_v1", "text": item["source_text"], "use_trigger": True,
                "encoder": config, **image_conditioning.fields(item),
            }) if item["use_trigger"] else row["encoding_key"]
        prompts.append(prompt)
    return prompts


def create_runs(training, body, model, asset, image, prompt_set, cache, config, *, prompt_sizes=None):
    if body.base_only:
        snapshot = {
            "source_type": "base", "id": model["id"], "name": model["display_name"], "version": "",
            "base_model_id": model["id"], "model_profile_id": model["model_profile_id"],
        }
    else:
        snapshot = {
            k: asset[k] for k in (
                "id", "name", "version", "trigger_word", "base_model_id", "model_profile_id",
                "source_job_id", "source_checkpoint_id", "rank", "alpha",
            )
        }
    runtime = {
        "node_mode": body.node_mode,
        "seed_mode": body.seed_mode,
        "seed": body.seed,
        "model_id": model["id"],
        "model_profile_id": model["model_profile_id"],
        "model_revision_sha256": config["model_revision_sha256"],
        "backend_id": image["backend_id"],
        "trainer_image": {
            "id": image["id"],
            "image_ref": image["image_ref"],
            "expected_digest": image["image_digest"],
        },
        "encoder": config,
        "val_cache_id": cache["id"],
        "val_prompt_set_id": prompt_set["id"],
        "cache_key": cache["cache_key"],
        "trigger_word": cache.get("trigger_word"),
    }
    if body.resolution_tier:
        runtime["resolution_tier"] = body.resolution_tier
    if prompt_sizes:
        runtime["output_sizes"] = sorted({
            prompt_sizes.get(str(p["index"]), (body.width, body.height)) for p in cache["prompts_snapshot"]
        })
    if body.checkpoint_id is not None:
        snapshot.update(source_type="checkpoint", source_sha256=asset["sha256"], step=asset["step"])
        if asset.get("target_modules"):
            snapshot["target_modules"] = asset["target_modules"]
    elif body.lora_asset_id is not None:
        runtime["lora_filename"] = Path(asset["file_path"]).name
    if model["model_profile_id"] in VERSIONED_PROFILES:
        runtime.update(negative_prompt=body.negative_prompt, cache_schema_version=config["cache_schema_version"])
    prompt_data = json.dumps(cache["prompts_snapshot"], ensure_ascii=False, sort_keys=True).encode()
    ids = []
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        prompts = _evaluation_prompts(db, cache, config)
        # Resolve once per prompt so all weights are compared with identical noise.
        # The persisted image plan is reused verbatim on retry.
        cache_seeds = {p["index"]: p["seed"] for p in prompts}
        if body.type == "batch":
            runtime["images_per_prompt"] = body.images_per_prompt
            if prompt_sizes:
                # The database verifies each candidate against this frozen per-prompt size.
                runtime["prompt_sizes"] = prompt_sizes
            frozen = preference_generation.freeze_prompts(
                db, prompts, prompt_set["id"], body.images_per_prompt, fixed_seed=body.seed,
            )
        elif body.seed_mode == "random":
            seeds = {idx: secrets.randbits(63) for idx in cache_seeds}
        elif body.seed_mode == "fixed":
            seeds = {idx: int(body.seed) for idx in cache_seeds}
        else:
            seeds = cache_seeds
        for weight in body.weights:
            run_id = make_id("eval")
            db.execute(
                """INSERT INTO lora_eval_runs(
                       id,type,lora_asset_id,asset_snapshot_json,lora_sha256,val_prompt_set_id,set_name,
                       prompts_sha256,val_cache_id,lora_weight,width,height,inference_steps,cfg_scale,runtime_json,created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    body.type,
                    body.lora_asset_id,
                    json.dumps(snapshot, ensure_ascii=False),
                    None if body.base_only else asset["sha256"],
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
            if body.type == "batch":
                preference_generation.create_group(db, run_id, body, frozen, prompt_sizes=prompt_sizes)
            else:
                lora_eval_samples.create(db, run_id, prompts, seeds)
                generated_images.link_evaluation(
                    db, run_id, prompt_sizes=prompt_sizes, cache_seeds=cache_seeds if body.seed_mode != "cached" else None,
                    checkpoint_id=body.checkpoint_id,
                    image_prompts={p["index"]: image_conditioning.fields(p) for p in prompts if p.get("image_sha256s")},
                )
            generation_rounds.plan_evaluation(db, run_id, 0)
            ids.append(run_id)
    return ids


def list_runs(training, asset_id=None, offset=0, limit=100, *, ordinary_only=False):
    filters = ["r.type='evaluation'"] if ordinary_only else []
    if asset_id:
        filters.append("json_extract(r.asset_snapshot_json,'$.id')=?")
    where = " WHERE " + " AND ".join(filters) if filters else ""
    params = (asset_id,) if asset_id else ()
    with training._connect() as db:
        db.execute("BEGIN")
        total = db.execute("SELECT count(*) FROM lora_eval_runs r" + where, params).fetchone()[0]
        rows = db.execute(
            _SUMMARY + where + " GROUP BY r.id ORDER BY r.created_at DESC,r.id DESC LIMIT ? OFFSET ?",
            (*params, limit, offset),
        )
        return {"items": [_run(r) for r in rows], "total": total}


def summary(training, run_id):
    with training._connect() as db:
        return _run(db.execute(_SUMMARY + " WHERE r.id=? GROUP BY r.id", (run_id,)).fetchone())


def detail(training, run_id, *, min_score=None, max_score=None):
    generation = training.eval_sources.generation
    with training._connect() as db:
        db.execute("BEGIN")
        run = _run(db.execute(_SUMMARY + " WHERE r.id=? GROUP BY r.id", (run_id,)).fetchone())
        if run["type"] == "batch":
            if min_score is not None or max_score is not None:
                raise ServiceError(422, "仅普通 LoRA 验证支持质量评分")
            return {"run": run, "samples": [], "group": preference_groups.detail(db, run["group_id"])}
        rows = lora_eval_samples.list_for_run(db, run_id, min_score=min_score, max_score=max_score)
    for row in rows:
        if row["status"] == "succeeded":
            with suppress(FileNotFoundError):
                training.eval_sources.remember(row["id"], lora_eval_samples.eval_source(row), generation)
    return {"run": run, "samples": rows}


def active_ids(training):
    with training._connect() as db:
        rows = db.execute(
            """SELECT id FROM lora_eval_runs WHERE status IN ('queued','running')
               AND stage <> 'paused' ORDER BY created_at"""
        )
        return [row["id"] for row in rows]


def protect_inputs(training, *, cache_id=None, job_id=None, image_id=None):
    with training._connect() as db:
        row = db.execute(
            """SELECT id FROM lora_eval_runs WHERE status IN ('queued','running') AND
               (val_cache_id=? OR json_extract(runtime_json,'$.trainer_image.id')=?
                OR json_extract(asset_snapshot_json,'$.source_job_id')=?
                OR lora_asset_id IN (SELECT id FROM lora_assets WHERE source_job_id=?)) LIMIT 1""",
            (cache_id, image_id, job_id, job_id),
        ).fetchone()
        if row:
            raise ServiceError(409, f"独立评测 {row['id']} 正在使用该资源，请先取消评测或等待结束")


def protected_image_ids(db, digest: str) -> set[str]:
    """Include resumable and retryable evaluation and batch snapshots with their original image ID."""
    rows = db.execute(
        _SUMMARY + """
        JOIN trainer_images t ON t.id=json_extract(r.runtime_json,'$.trainer_image.id')
        WHERE t.image_digest=? AND t.deleted_at IS NULL AND (
            r.status IN ('queued','running')
            OR (r.status IN ('partial','cancelled','failed')
                AND EXISTS (SELECT 1 FROM feature_caches WHERE id=r.val_cache_id AND status='ready')
                  AND (json_extract(r.asset_snapshot_json,'$.source_type')='base'
                       OR EXISTS (SELECT 1 FROM lora_assets WHERE id=r.lora_asset_id AND status='active')
                     OR EXISTS (SELECT 1 FROM lora_checkpoints
                                WHERE id=json_extract(r.asset_snapshot_json,'$.source_checkpoint_id')
                                AND json_extract(r.asset_snapshot_json,'$.source_type')='checkpoint' AND is_pruned=0)))
        )
        GROUP BY r.id HAVING r.status IN ('queued','running') OR total>generated""",
        (digest,),
    )
    return {json.loads(row["runtime_json"])["trainer_image"]["id"] for row in rows}


def change_stage(training, run, stage, *, expected=None):
    """Claim a scheduler transition without racing an Agent callback."""
    with training._connect() as db, db:
        changed = db.execute(
            """UPDATE lora_eval_runs SET stage=? WHERE id=? AND retry_count=?
               AND stage=? AND status IN ('queued','running')""",
            (stage, run["id"], run["attempt"], expected or run["stage"]),
        )
        if not changed.rowcount:
            raise ServiceError(409, "评测状态已变化，请刷新后重试")


def apply_state(training, run_id, state, *, event=None):
    """Merge callbacks and recovery snapshots. Never overwrite finalized image data or reviews."""
    now = utc_now_iso()
    legacy = []
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        current = db.execute("SELECT * FROM lora_eval_runs WHERE id=?", (run_id,)).fetchone()
        if not current or current["status"] not in ACTIVE:
            return False
        if current["stage"] == "paused" and event != "local_cancel":
            return False
        seq = state.get("seq")
        attempt = current["retry_count"]
        if state.get("run_token", f"{run_id}:r0") != f"{run_id}:r{attempt}":
            return False
        if seq is not None and seq <= current["last_seq"]:
            return False
        managed = generation_rounds.confirm_evaluation(db, run_id, attempt, state.get("round_id"))
        updates = [state] if event == "eval_sample" else state.get("samples") or []
        batch = current["type"] == "batch"
        if batch:
            preference_generation.verify_snapshot(db, current, updates)
            updates = []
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
            if status == "succeeded" and old["status"] in ("pending", "running"):
                legacy.append(old["generated_image_id"])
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
        if batch:
            status = preference_generation.sync_state(db, current, status, terminal, error, now)
            if terminal:
                stage = status
        elif terminal:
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
        if not batch:
            generated_images.sync_evaluation(db, run_id, attempt, status == "running", now)
        if current["stage"] == "pausing":
            if status == "cancelled":
                # The Agent has stopped. Fence late receipts and hold a fresh
                # plan with just the missing images, all in this transaction.
                run = _run(db.execute(_SUMMARY + " WHERE r.id=? GROUP BY r.id", (run_id,)).fetchone())
                if run["generated"] < run["total"]:
                    _next_attempt(db, run, paused_at=now)
                    return True
                # The last image was accepted before the stop reached the Agent.
                status = stage = "succeeded"
                error = None
            elif not terminal:
                stage = "pausing"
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
    bind_legacy_outputs(training, legacy)
    return True


def _next_attempt(db, run, *, paused_at=None):
    """Assign a fresh token to unfinished slots, keeping completed images immutable."""
    elapsed = None
    if paused_at:
        elapsed = run["prior_runtime_ms"]
        if run["started_at"]:
            delta = datetime.fromisoformat(paused_at) - datetime.fromisoformat(run["started_at"])
            elapsed = (elapsed or 0) + max(0, round(delta.total_seconds() * 1000))
    changed = db.execute(
        """UPDATE lora_eval_runs SET status='queued',stage=?,last_seq=-1,
               retry_count=retry_count+1,started_at=NULL,finished_at=NULL,error_detail=NULL,
               resume_count=resume_count+?,prior_runtime_ms=?,prior_generated=?
           WHERE id=? AND retry_count=? AND stage=?
             AND (status IN ('failed','partial','cancelled') OR stage='pausing')""",
        (
            "paused" if paused_at else "waiting_cache", int(bool(paused_at)), elapsed,
            (run["attempt_generated"] or 0) if paused_at else 0,
            run["id"], run["attempt"], run["stage"],
        ),
    )
    if not changed.rowcount:
        raise ServiceError(409, "评测状态已变化，请刷新后重试")
    if run["type"] == "batch":
        preference_generation.retry_failed(db, run["id"], run["attempt"])
    else:
        generated_images.retry_evaluation(db, run["id"], run["attempt"])
    generation_rounds.plan_evaluation(db, run["id"], run["attempt"] + 1)


def requeue(training, run):
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        _next_attempt(db, run)


def claim_submission(training, run_id):
    with training._connect() as db, db:
        return (
            db.execute(
                """UPDATE lora_eval_runs SET stage='submitting'
            WHERE id=? AND status='queued' AND stage='waiting_cache'""",
                (run_id,),
            ).rowcount
            == 1
        )


def has_agent_record(training, run_id):
    # A queued dispatch can have an acknowledgement but no start time or
    # output directory. Pausing also resets the sequence for the next token.
    with training._connect() as db:
        return db.execute(
            """SELECT 1 FROM lora_eval_runs
               WHERE id=? AND (last_seq>=0 OR started_at IS NOT NULL OR resume_count>0)""",
            (run_id,),
        ).fetchone() is not None


def ensure_group_removable(db, group_id):
    bound = bound_dataset(db, group_id)
    if bound:
        raise ServiceError(409, f"素材组仍被 RL 数据集 {bound} 引用，请先删除对应数据集")
    if preference_groups.active_review(db, group_id):
        raise ServiceError(409, "素材组仍有未结束的模型评审任务，请先结束评审")


def delete_run(training, run_id, *, group_id=None):
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        if group_id:
            # Check under the write lock too. Group deletion cascades to review tasks and receipts.
            ensure_group_removable(db, group_id)
        if not db.execute(
            """DELETE FROM lora_eval_runs WHERE id=? AND status NOT IN ('queued','running')
               AND ((type='evaluation' AND ? IS NULL) OR (type='batch' AND EXISTS (
                    SELECT 1 FROM preference_groups WHERE run_id=lora_eval_runs.id AND id=?)))""",
            (run_id, group_id, group_id),
        ).rowcount:
            raise ServiceError(409, "评测状态已变化，请刷新后重试")
        release_candidates(db)
    if group_id:
        training.candidate_sources.forget_owner(group_id)
    else:
        training.eval_sources.forget_owner(run_id)
