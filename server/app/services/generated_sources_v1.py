"""Frozen v1 sample queries shared by live writes and the generated-image upgrade.

Keep this module independent of current ORM models. A changed source schema
needs a new query version so old databases can still run the v1 migration.
"""

import json
import re
from pathlib import PurePosixPath, PureWindowsPath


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


def params_json(row, runtime, source, *, width, height, steps, lora_weight=None, legacy=True, negative_prompt=None):
    # 输出尺寸只有在成图后才能确认，缺少请求参数时不拿文件宽高反推。
    if not all(type(n) is int and n > 0 for n in (width, height)):
        width = height = None
    params = {
        "version": 1,
        "positive_prompt": row["prompt_text"],
        "negative_prompt": negative_prompt,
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
               json_extract(j.spec_json,'$.validation.negative_prompt') AS negative_prompt,
               json_extract(j.spec_json,'$.model_revision_sha256') AS model_revision_sha256,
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
        if row["model_profile_id"] in ("qwen_image_21", "moss_image_base"):
            runtime["model_revision_sha256"] = row["model_revision_sha256"]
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
                    negative_prompt=row["negative_prompt"],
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
        }
        source = {
            "run_id": run,
            "label": row["label"],
            "cache_key": runtime.get("cache_key"),
        }
        # A zero-strength comparison can still carry an explicit LoRA source.
        # Only genuinely base-only runs use the model as the frozen source.
        if asset.get("source_type") == "base":
            source.update(source_type="base", base_model_id=asset["id"], base_model_name=asset["name"])
        else:
            generation_runtime["lora_sha256"] = row["lora_sha256"]
            source.update(lora_asset_id=asset["id"], lora_name=asset["name"], lora_version=asset["version"])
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
                    negative_prompt=runtime.get("negative_prompt"),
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
