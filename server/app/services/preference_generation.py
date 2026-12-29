"""Materialize the batch branch of a LoRA run. Only verified image callbacks publish files."""

import json
import secrets
from uuid import uuid4

from ..schemas.val_prompts import MAX_VAL_PROMPTS
from ..utils.errors import ServiceError
from . import generated_images, image_conditioning, preference_groups
from .val_prompt_item_images import attach_inputs, inputs_for_set
from .val_prompt_items import list_items


def freeze_prompts(db, prompts, set_id, count, *, fixed_seed: str | None = None):
    if not 1 <= len(prompts) <= MAX_VAL_PROMPTS:
        raise ServiceError(409, f"批量任务需要 1 至 {MAX_VAL_PROMPTS} 条提示词")
    items = {
        (r["sort_order"], r["label"], r["prompt_text"], bool(r["use_trigger"]), r["seed"], r["mode"], r["aspect_ratio"],
         tuple(i["file_sha256"] for i in r.get("images", []))): r["id"]
        for r in attach_inputs(list_items(db, set_id), inputs_for_set(db, set_id))
    }
    frozen = []
    for p in prompts:
        idx = p["index"]
        item = items.get((idx, p["label"], p.get("source_text", p["text"]), p.get("use_trigger", False),
                          p["seed"], p.get("mode", "t2i"), p.get("aspect_ratio", "auto"), tuple(p.get("image_sha256s", ()))))
        # The manifest can outlive an edit of its prompt set. Never associate a new
        # prompt at the same position with the original text by position alone.
        if fixed_seed is not None:
            seeds = [fixed_seed]
        else:
            distinct = {}
            while len(distinct) < count:
                distinct[str(secrets.randbits(63))] = None
            seeds = list(distinct)
        frozen.append(
            {
                "prompt_item_id": item or f"snap_{idx}",
                "item_id_source": "set" if item else "snapshot",
                "index": idx,
                "label": p["label"],
                "text": p["text"],
                **({k: p[k] for k in ("source_text", "use_trigger")} if "source_text" in p else {}),
                **({"aspect_ratio": p["aspect_ratio"]} if p.get("aspect_ratio") else {}),
                "encoding_key": p["encoding_key"],
                "cache_seed": str(p["seed"]),
                "seeds": seeds,
                **image_conditioning.fields(p),
            }
        )
    return frozen


def create_group(db, run_id, body, prompts, *, prompt_sizes=None):
    run = dict(
        db.execute(
            """SELECT id,type,lora_asset_id,lora_sha256,val_prompt_set_id,val_cache_id,set_name,prompts_sha256,
                  lora_weight,width,height,inference_steps,cfg_scale,asset_snapshot_json,runtime_json,created_at
           FROM lora_eval_runs WHERE id=?""",
            (run_id,),
        ).fetchone()
    )
    runtime = run["runtime"] = json.loads(run.pop("runtime_json"))
    asset = run["asset_snapshot"] = json.loads(run.pop("asset_snapshot_json"))
    group_id = preference_groups.create(db, run, body, prompts)
    model = {
        "model_revision_sha256": runtime["model_revision_sha256"],
        "backend_id": runtime["backend_id"],
        "model_profile_id": runtime["model_profile_id"],
        "image_digest": runtime["trainer_image"]["expected_digest"],
        "lora_sha256": run["lora_sha256"],
    }
    checkpoint = asset.get("source_checkpoint_id") if run["lora_weight"] else None
    if checkpoint:
        model["checkpoint_id"] = checkpoint
        if not db.execute(
            "SELECT 1 FROM lora_checkpoints WHERE id=?", (checkpoint,)
        ).fetchone():
            checkpoint = None
    for prompt in prompts:
        width, height = (prompt_sizes or {}).get(str(prompt["index"]), (run["width"], run["height"]))
        for ordinal, seed in enumerate(prompt["seeds"]):
            params = {
                "version": 1,
                "positive_prompt": prompt["text"],
                **({"image_conditioning_version": 1, **image_conditioning.fields(prompt)}
                   if prompt.get("image_sha256s") else {}),
                "negative_prompt": runtime.get("negative_prompt"),
                "seed": seed,
                "cache_seed": prompt["cache_seed"],
                "width": width,
                "height": height,
                "steps": run["inference_steps"],
                "cfg_scale": run["cfg_scale"],
                "lora_weight": run["lora_weight"],
                "sampler": None,
                "scheduler": None,
                "runtime": model,
                "source": {
                    "run_id": run_id,
                    "group_id": group_id,
                    "candidate_id": "pc_" + uuid4().hex,
                    "prompt_item_id": prompt["prompt_item_id"],
                    "prompt_index": prompt["index"],
                    "ordinal": ordinal,
                    "label": prompt["label"],
                    "lora_asset_id": run["lora_asset_id"],
                    **({"source_checkpoint_id": asset["source_checkpoint_id"]} if asset.get("source_type") == "checkpoint" else {}),
                    "lora_name": asset["name"],
                    "lora_version": asset["version"],
                    "cache_key": runtime["cache_key"],
                },
            }
            # pc_bind_new_image creates the unique member in this same statement.
            generated_images.create_validation_image(
                db,
                runtime["model_id"],
                run["val_cache_id"],
                prompt["encoding_key"],
                checkpoint,
                params,
                origin="preference_candidate",
                created_at=run["created_at"],
            )


def verify_snapshot(db, run, updates):
    """Aggregate events can confirm a result but cannot substitute for the file upload."""
    if not updates:
        return
    dispatched = {
        row["prompt_index"]: row
        for row in db.execute(
            """SELECT i.prompt_index,g.id,g.status,g.retry_count,g.file_sha256,g.file_size_bytes
               FROM generation_rounds r JOIN generation_round_items i ON r.id=i.round_id
               JOIN generated_images g ON g.id=i.generated_image_id AND i.retry_count=g.retry_count
               WHERE r.eval_run_id=?""",
            (run["id"],),
        )
    }
    for item in updates:
        idx = item.get("prompt_index")
        row = dispatched.get(idx) if type(idx) is int else None
        if (
            not row
            or row["status"] not in ("succeeded", "failed")
            or item.get("generated_image_id") != row["id"]
            or any(
                item.get(k, row[k]) != row[k]
                for k in ("retry_count", "file_sha256", "file_size_bytes")
            )
            or item.get("status") != row["status"]
            or item.get("image_relpath")
            != (f"prompt_{idx:02d}.png" if row["status"] == "succeeded" else None)
        ):
            raise ServiceError(409, "批量快照与已验收的生成记录不匹配")


_OWNED = """SELECT c.generated_image_id FROM preference_candidates c
            JOIN preference_groups p ON p.id=c.group_id WHERE p.run_id=?"""


def sync_state(db, run, status, terminal, error, now):
    if terminal:
        db.execute(
            f"""UPDATE generated_images SET status=?,error_detail=?,finished_at=?
                WHERE retry_count=? AND status IN ('pending','running') AND id IN ({_OWNED})""",
            (
                "cancelled" if status == "cancelled" else "failed",
                error or "任务结束时未收到该图",
                now,
                run["retry_count"],
                run["id"],
            ),
        )
        if status != "cancelled":
            count, generated = db.execute(
                f"SELECT count(*),sum(status='succeeded') FROM generated_images WHERE id IN ({_OWNED})",
                (run["id"],),
            ).fetchone()
            if count != generated or status != "succeeded":
                return "partial" if generated else "failed"
    elif status == "running":
        db.execute(
            f"""UPDATE generated_images SET status='running',started_at=?
                WHERE retry_count=? AND status='pending' AND id IN ({_OWNED})""",
            (now, run["retry_count"], run["id"]),
        )
    return status


def retry_failed(db, run_id, attempt):
    changed = db.execute(
        f"""UPDATE generated_images SET status='pending',retry_count=retry_count+1,
            started_at=NULL,finished_at=NULL,elapsed_ms=NULL,error_detail=NULL,file_width=NULL,file_height=NULL
            WHERE retry_count=? AND status IN ('failed','cancelled') AND id IN ({_OWNED})""",
        (attempt, run_id),
    )
    if not changed.rowcount:
        raise ServiceError(409, "该批量任务没有可重试的图片")
