"""Preallocate immutable image identities before authorizing any GPU work."""

from __future__ import annotations

import hashlib
import json
from uuid import uuid4

from ..services.errors import ServiceError
from .generated_images import _new_id
from .training import utc_now_iso


def snapshot_digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _plan(db, round_id):
    rows = db.execute(
        """
        SELECT i.generated_image_id,i.retry_count,i.prompt_index,g.params_json
        FROM generation_round_items i JOIN generated_images g ON g.id=i.generated_image_id
        WHERE i.round_id=? ORDER BY i.prompt_index""",
        (round_id,),
    )
    images = [
        {
            "generated_image_id": r["generated_image_id"],
            "retry_count": r["retry_count"],
            "prompt_index": r["prompt_index"],
            "params": json.loads(r["params_json"]),
        }
        for r in rows
    ]
    if not images:
        raise ServiceError(409, "生成清单为空")
    return {"round_id": round_id, "images": images}


def plan_evaluation(db, run_id, attempt):
    token = f"{run_id}:r{attempt}"
    rid = "gr_" + uuid4().hex
    items = db.execute(
        """
        SELECT g.id,g.retry_count,s.prompt_index FROM lora_eval_samples s
        JOIN generated_images g ON g.id=s.generated_image_id
        WHERE s.run_id=? AND s.status='pending' AND g.status='pending' AND g.retry_count=?
        ORDER BY s.prompt_index""",
        (run_id, attempt),
    ).fetchall()
    if not items:
        raise ServiceError(409, "没有可执行的评测图片")
    db.execute(
        """
        INSERT INTO generation_rounds(id,eval_run_id,run_token,request_id,request_sha256,action,created_at)
        VALUES (?,?,?,?,?,'generate',?)""",
        (rid, run_id, token, token, snapshot_digest([tuple(i) for i in items]), utc_now_iso()),
    )
    db.executemany(
        """
        INSERT INTO generation_round_items(round_id,generated_image_id,retry_count,prompt_index)
        VALUES (?,?,?,?)""",
        [(rid, *i) for i in items],
    )


def evaluation_plan(repo, run_id, attempt):
    with repo._connect() as db:
        row = db.execute(
            "SELECT id FROM generation_rounds WHERE eval_run_id=? AND run_token=?",
            (run_id, f"{run_id}:r{attempt}"),
        ).fetchone()
        # An old queued evaluation predating this protocol still uses its original file layout.
        return _plan(db, row["id"]) if row else {}


def confirm_evaluation(db, run_id, attempt, round_id):
    row = db.execute(
        "SELECT id,confirmed FROM generation_rounds WHERE eval_run_id=? AND run_token=?",
        (run_id, f"{run_id}:r{attempt}"),
    ).fetchone()
    if round_id is not None:
        if not row or row["id"] != round_id:
            raise ServiceError(409, "评测回执轮次不匹配")
        db.execute("UPDATE generation_rounds SET confirmed=1 WHERE id=?", (round_id,))
        return True
    return bool(row and row["confirmed"])


def _create_validation(db, job, spec, request, version):
    """Bind a new version without moving the visible (job, step, prompt) pointers yet."""
    cfg = spec["validation"]
    cache = db.execute(
        """
        SELECT * FROM feature_caches WHERE id=? AND cache_type='val_prompt' AND model_id=? AND status='ready'
        """,
        (job["val_cache_id"], job["model_id"]),
    ).fetchone()
    if not cache:
        raise ServiceError(409, "验证提示词缓存已不可用")
    prompts = json.loads(cache["prompts_snapshot_json"])
    expected = spec.get("validation_prompts_sha256")
    if (
        not isinstance(prompts, list)
        or not prompts
        or (expected and snapshot_digest(prompts) != expected)
        or any(
            not isinstance(p, dict)
            or type(p.get("index")) is not int
            or p["index"] < 0
            or not isinstance(p.get("text"), str)
            or not p["text"].strip()
            or type(p.get("seed")) is not int
            or not 0 <= p["seed"] < 2**63
            for p in prompts
        )
        or len({p["index"] for p in prompts}) != len(prompts)
    ):
        raise ServiceError(409, "验证词快照不完整或已改变")
    keys = dict(
        db.execute(
            "SELECT prompt_index,encoding_key FROM val_prompt_cache_items WHERE feature_cache_id=?",
            (cache["id"],),
        )
    )
    # A weights-only restart can leave a previous execution's row at the same step.
    # The current index digest is authoritative even if checkpoint_saved is still in flight.
    ckpt = db.execute(
        "SELECT id FROM lora_checkpoints WHERE job_id=? AND step=? AND sha256=? AND is_pruned=0",
        (job["id"], request.step, request.checkpoint_sha256),
    ).fetchone()
    runtime = {k: job[k] for k in ("backend_id", "model_profile_id", "image_digest")}
    runtime.update(
        checkpoint_id=ckpt["id"] if ckpt else None,
        checkpoint_sha256=request.checkpoint_sha256,
    )
    for prompt in prompts:
        idx = prompt["index"]
        if cache["id"].startswith("vc2_") and idx not in keys:
            raise ServiceError(409, "验证缓存缺少单条编码")
        gid = _new_id()
        params = {
            "version": 1,
            "positive_prompt": prompt["text"],
            "negative_prompt": None,
            "seed": str(prompt["seed"]),
            "width": cfg.get("width", 1920),
            "height": cfg.get("height", 1088),
            "steps": cfg.get("steps", 6),
            "cfg_scale": cfg.get("cfg_scale", 1.0),
            "lora_weight": None,
            "sampler": None,
            "scheduler": None,
            "runtime": runtime,
            "source": {
                "job_id": job["id"],
                "step": request.step,
                "prompt_index": idx,
                "train_cache_id": job["train_cache_id"],
                "validation_version": version,
            },
        }
        db.execute(
            """
            INSERT INTO generated_images(id,origin,created_at,model_id,prompt_cache_id,encoding_key,checkpoint_id,params_json)
            VALUES (?,'train_sample',?,?,?,?,?,?)""",
            (
                gid,
                utc_now_iso(),
                job["model_id"],
                cache["id"],
                keys.get(idx),
                runtime["checkpoint_id"],
                json.dumps(params, ensure_ascii=False, allow_nan=False),
            ),
        )
        db.execute(
            """
            INSERT INTO train_validation_items(job_id,step,validation_version,prompt_index,generated_image_id)
            VALUES (?,?,?,?,?)""",
            (job["id"], request.step, version, idx, gid),
        )


def _resume_items(db, request, version):
    # The training process may request its exact restored step before taking another optimizer step.
    # Successful images remain bound to the existing version, only unfinished images are retried.
    args = (request.job_id, request.step, version)
    ids = "SELECT generated_image_id FROM train_validation_items WHERE job_id=? AND step=? AND validation_version=?"
    db.execute(
        f"""UPDATE generated_images SET status='cancelled', finished_at=?
                  WHERE id IN ({ids}) AND status IN ('pending','running')""",
        (utc_now_iso(), *args),
    )
    changed = db.execute(
        f"""
        UPDATE generated_images SET status='pending',retry_count=retry_count+1,
            started_at=NULL,finished_at=NULL,elapsed_ms=NULL,error_detail=NULL,file_width=NULL,file_height=NULL
        WHERE id IN ({ids}) AND status IN ('cancelled','failed')""",
        args,
    )
    return bool(changed.rowcount)


def validation_decision(repo, request, *, abandon=False):
    base = {
        "step": request.step,
        "request_id": request.request_id,
        "run_token": request.run_token,
    }
    fingerprint = snapshot_digest(request.model_dump())
    with repo.resource_lock, repo._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        job = db.execute("SELECT * FROM train_jobs WHERE id=?", (request.job_id,)).fetchone()
        if (
            not job
            or job["status"] not in ("queued", "running")
            or request.run_token != f"{request.job_id}:r{job['retry_count']}"
        ):
            return {**base, "action": "abort"}
        prior = db.execute(
            """SELECT * FROM generation_rounds WHERE train_job_id=? AND run_token=?
                              AND (step=? OR request_id=?)""",
            (request.job_id, request.run_token, request.step, request.request_id),
        ).fetchone()
        if prior:
            if prior["request_sha256"] != fingerprint:
                raise ServiceError(409, "同一验证请求的输入不一致")
            if prior["action"] == "skip":
                return {**base, "action": "skip"}
            if abandon:
                if prior["confirmed"]:
                    raise ServiceError(409, "该轮已有结果，不能作为未启动的验证放弃")
                db.execute(
                    """
                    UPDATE generated_images SET status='cancelled',finished_at=?,error_detail='验证决策等待超时'
                    WHERE status='pending' AND id IN (SELECT generated_image_id FROM generation_round_items WHERE round_id=?)
                """,
                    (utc_now_iso(), prior["id"]),
                )
                db.execute(
                    "UPDATE generation_rounds SET action='skip' WHERE id=?",
                    (prior["id"],),
                )
                return {**base, "action": "skip"}
            return {**base, "action": "generate", **_plan(db, prior["id"])}

        spec = json.loads(job["spec_json"])
        cfg = spec.get("validation", {})
        if not cfg.get("parallel_generation"):
            return {**base, "action": "skip"}
        if (
            request.step > request.total_steps
            or (request.reason == "resume" and request.step != job["latest_resume_step"])
            or (request.reason == "initial" and request.step != 0)
            or (request.reason == "final" and request.step != request.total_steps)
        ):
            raise ServiceError(409, "验证请求与训练进度不一致")
        if not abandon and (
            request.step < job["current_step"] or job["total_steps"] not in (0, request.total_steps)
        ):
            return {**base, "action": "abort"}
        interval = int(spec.get("training", {}).get("eval_every_steps", 250))
        due = (
            cfg.get("eval_at_step_zero", True)
            if request.step == 0
            else request.step == request.total_steps or request.step % interval == 0
        )
        generate = not abandon and cfg.get("enabled", False) and due
        version = None
        rid = "gr_" + uuid4().hex
        if generate:
            last = db.execute(
                """
                SELECT max(validation_version) FROM train_validation_items WHERE job_id=? AND step=?""",
                (request.job_id, request.step),
            ).fetchone()[0]
            if request.reason == "resume" and last and _can_resume(db, job, spec, request, last):
                version = last
                generate = _resume_items(db, request, version)
            else:
                version = (last or 0) + 1
                _create_validation(db, job, spec, request, version)
        action = "generate" if generate else "skip"
        db.execute(
            """
            INSERT INTO generation_rounds(id,train_job_id,run_token,request_id,request_sha256,step,
                                          validation_version,action,created_at)
            VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                rid,
                request.job_id,
                request.run_token,
                request.request_id,
                fingerprint,
                request.step,
                version,
                action,
                utc_now_iso(),
            ),
        )
        if not abandon:
            db.execute(
                "UPDATE train_jobs SET current_step=?,total_steps=? WHERE id=?",
                (request.step, request.total_steps, request.job_id),
            )
        if not generate:
            return {**base, "action": action}
        db.execute(
            """
            INSERT INTO generation_round_items(round_id,generated_image_id,retry_count,prompt_index)
            SELECT ?,g.id,g.retry_count,i.prompt_index FROM train_validation_items i
            JOIN generated_images g ON g.id=i.generated_image_id
            WHERE i.job_id=? AND i.step=? AND i.validation_version=? AND g.status='pending'
        """,
            (rid, request.job_id, request.step, version),
        )
        return {**base, "action": action, **_plan(db, rid)}


def _can_resume(db, job, spec, request, version):
    # An exact snapshot may predate its validation request. Do not reuse a validation
    # at this step from a different weights-only run of the same training job.
    row = db.execute(
        """
        SELECT r.run_token, json_extract(g.params_json,'$.runtime.checkpoint_sha256') AS digest
        FROM generation_rounds r JOIN generation_round_items i ON i.round_id=r.id
        JOIN generated_images g ON g.id=i.generated_image_id
        WHERE r.train_job_id=? AND r.step=? AND r.validation_version=?
        ORDER BY r.created_at DESC LIMIT 1""",
        (job["id"], request.step, version),
    ).fetchone()
    if not row or int(row["run_token"].rsplit(":r", 1)[1]) < spec.get("validation_base_attempt", 0):
        return False
    return not request.checkpoint_sha256 or not row["digest"] or request.checkpoint_sha256 == row["digest"]


def result_target(db, result):
    """Validate both the dispatched attempt and the still-current business relationship."""
    row = db.execute(
        """
        SELECT g.*, r.step,r.train_job_id,r.eval_run_id,r.validation_version,
               coalesce(j.status,e.status) AS owner_status,coalesce(j.retry_count,e.retry_count) AS owner_attempt
        FROM generation_rounds r JOIN generation_round_items i ON i.round_id=r.id
        JOIN generated_images g ON g.id=i.generated_image_id AND g.retry_count=i.retry_count
        LEFT JOIN train_jobs j ON j.id=r.train_job_id
        LEFT JOIN lora_eval_runs e ON e.id=r.eval_run_id
        WHERE r.id=? AND r.action='generate' AND r.run_token=? AND coalesce(j.id,e.id)=?
          AND i.generated_image_id=? AND i.retry_count=? AND i.prompt_index=?
          AND ((g.origin='eval_sample' AND EXISTS (
            SELECT 1 FROM lora_eval_samples s WHERE s.run_id=e.id AND s.prompt_index=i.prompt_index
              AND s.generated_image_id=g.id))
           OR (g.origin='train_sample' AND EXISTS (
            SELECT 1 FROM train_validation_items t WHERE t.job_id=j.id AND t.step=r.step
              AND t.validation_version=r.validation_version AND t.prompt_index=i.prompt_index
              AND t.generated_image_id=g.id)))
        """,
        (
            result.round_id,
            result.run_token,
            result.job_id,
            result.generated_image_id,
            result.retry_count,
            result.prompt_index,
        ),
    ).fetchone()
    if not row or result.run_token != f"{result.job_id}:r{row['owner_attempt']}":
        raise ServiceError(409, "生成轮次、任务或图片关联不匹配")
    if row["status"] in ("succeeded", "failed"):
        if (
            row["status"] != result.status
            or row["file_sha256"] != result.file_sha256
            or row["file_size_bytes"] != result.file_size_bytes
            or row["file_width"] != result.width
            or row["file_height"] != result.height
        ):
            raise ServiceError(409, "生成结果与已保存的记录冲突")
        return row, True
    if row["owner_status"] not in ("running", "queued") or row["status"] not in (
        "running",
        "pending",
    ):
        raise ServiceError(409, "该生成请求已结束")
    params = json.loads(row["params_json"])
    if result.status == "succeeded" and (params["width"], params["height"]) != (
        result.width,
        result.height,
    ):
        raise ServiceError(409, "生成尺寸与请求不一致")
    return row, False


def _publish_training(db, row, root):
    args = (row["train_job_id"], row["step"], row["validation_version"])
    items = db.execute(
        """
        SELECT g.*,i.prompt_index FROM train_validation_items i JOIN generated_images g ON g.id=i.generated_image_id
        WHERE i.job_id=? AND i.step=? AND i.validation_version=?""",
        args,
    ).fetchall()
    if not items or any(i["status"] != "succeeded" or i["file_state"] != "available" for i in items):
        return []
    sample_ids = []
    for item in items:
        params = json.loads(item["params_json"])
        idx = item["prompt_index"]
        saved = db.execute(
            """
            INSERT INTO lora_samples(id,job_id,step,prompt_index,generated_image_id,checkpoint_id,prompt_text,
                                     seed,steps,cfg_scale,width,height,image_path,file_sha256,file_size_bytes,created_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(job_id,step,prompt_index) DO UPDATE SET
                generated_image_id=excluded.generated_image_id,checkpoint_id=excluded.checkpoint_id,
                prompt_text=excluded.prompt_text,seed=excluded.seed,steps=excluded.steps,cfg_scale=excluded.cfg_scale,
                width=excluded.width,height=excluded.height,image_path=excluded.image_path,thumb_path=NULL,
                file_sha256=excluded.file_sha256,file_size_bytes=excluded.file_size_bytes,created_at=excluded.created_at
            RETURNING id""",
            (
                f"smp_{args[0]}_s{args[1]}_p{idx}",
                args[0],
                args[1],
                idx,
                item["id"],
                item["checkpoint_id"],
                params["positive_prompt"],
                int(params["seed"]),
                params["steps"],
                params["cfg_scale"],
                item["file_width"],
                item["file_height"],
                str(root / item["file_relpath"]),
                item["file_sha256"],
                item["file_size_bytes"],
                item["created_at"],
            ),
        ).fetchone()
        sample_ids.append(saved["id"])
    return sample_ids


def save_result(db, row, result, root, relpath):
    now = utc_now_iso()
    changed = db.execute(
        """
        UPDATE generated_images SET status=?,started_at=coalesce(started_at,?),finished_at=?,elapsed_ms=?,
            file_state=?,file_relpath=?,file_width=?,file_height=?,file_sha256=?,file_size_bytes=?,error_detail=?
        WHERE id=? AND retry_count=? AND status IN ('pending','running')""",
        (
            result.status,
            now,
            now,
            result.elapsed_ms,
            "available" if relpath else "none",
            relpath,
            result.width,
            result.height,
            result.file_sha256,
            result.file_size_bytes,
            result.error_detail,
            result.generated_image_id,
            result.retry_count,
        ),
    )
    if changed.rowcount != 1:
        raise ServiceError(409, "图片已结束或已开始新的重试")
    db.execute("UPDATE generation_rounds SET confirmed=1 WHERE id=?", (result.round_id,))
    if row["eval_run_id"]:
        saved = db.execute(
            """
            UPDATE lora_eval_samples SET status=?,image_relpath=?,file_sha256=?,file_size_bytes=?,
                   error_detail=?,finished_at=?
            WHERE generated_image_id=? AND run_id=? AND status IN ('pending','running') RETURNING id""",
            (
                result.status,
                f"prompt_{result.prompt_index:02d}.png" if relpath else None,
                result.file_sha256,
                result.file_size_bytes,
                result.error_detail,
                now,
                result.generated_image_id,
                result.job_id,
            ),
        ).fetchone()
        if not saved:
            raise ServiceError(409, "评测图片不在当前清单")
        return [saved["id"]]
    return _publish_training(db, row, root) if relpath else []
