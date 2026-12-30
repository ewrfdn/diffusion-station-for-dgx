"""Manage versioned validation prompts and publish a step only when all images succeed."""

import json

from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from . import generated_images, image_conditioning
from .image_profiles import VERSIONED_PROFILES


def prepare_validation(db, job, spec, request):
    """Return the version and whether there are pending images to dispatch."""
    last = db.execute(
        """
        SELECT max(validation_version) FROM train_validation_items WHERE job_id=? AND step=?""",
        (request.job_id, request.step),
    ).fetchone()[0]
    if request.reason == "resume" and last and _can_resume(db, job, spec, request, last):
        return last, _resume_items(db, request, last)
    version = (last or 0) + 1
    _create_validation(db, job, spec, request, version)
    return version, True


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
        or (expected and generated_images.snapshot_digest(prompts) != expected)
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
    condition = cfg.get("image_conditioning")
    if any(bool(p.get("image_sha256s")) != bool(condition) for p in prompts):
        raise ServiceError(409, "训练任务和验证缓存的图像条件不一致")
    if condition:
        if not expected or not cache["id"].startswith("vc2_") or condition.get("version") != 1:
            raise ServiceError(409, "训练任务缺少图像验证快照")
        image_conditioning.check_pins(db, {"id": cache["id"], "prompts_snapshot": prompts})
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
    versioned = job["model_profile_id"] in VERSIONED_PROFILES
    if versioned:
        runtime["model_revision_sha256"] = spec["model_revision_sha256"]
    runtime.update(
        checkpoint_id=ckpt["id"] if ckpt else None,
        checkpoint_sha256=request.checkpoint_sha256,
    )
    for prompt in prompts:
        idx = prompt["index"]
        width, height = cfg.get("prompt_sizes", {}).get(str(idx), (cfg.get("width", 1920), cfg.get("height", 1088)))
        if cache["id"].startswith("vc2_") and idx not in keys:
            raise ServiceError(409, "验证缓存缺少单条编码")
        params = {
            "version": 1,
            "positive_prompt": prompt["text"],
            **({"image_conditioning_version": condition["version"], **image_conditioning.fields(prompt)}
               if condition else {}),
            "negative_prompt": cfg.get("negative_prompt"),
            "seed": str(prompt["seed"]),
            "width": width,
            "height": height,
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
                **({"cache_key": cache["cache_key"]} if versioned else {}),
                "validation_version": version,
            },
        }
        gid = generated_images.create_validation_image(
            db, job["model_id"], cache["id"], keys.get(idx), runtime["checkpoint_id"], params
        )
        db.execute(
            """
            INSERT INTO train_validation_items(job_id,step,validation_version,prompt_index,generated_image_id)
            VALUES (?,?,?,?,?)""",
            (job["id"], request.step, version, idx, gid),
        )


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


def publish_training(db, row, root):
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
