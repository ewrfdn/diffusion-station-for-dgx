"""Server-side checks for versioned training inputs and native LoRA checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

from ..schemas.training import CreateTrainJobRequest
from ..utils.errors import ServiceError
from .feature_caches import training_features
from .image_profiles import MOSS_PROFILE
from .train_batches import batch_sizes
from .train_validation_inputs import verify_cache
from .training_profiles import configure_training, generation_image, resolve_profile


def checked_image(agent, request, cache, image, profile, *, resume=False) -> dict:
    sizes = batch_sizes(agent, request, cache, profile, image, resume=resume)
    if sizes.reason is not None or not sizes.encoder_image_digest:
        raise ServiceError(409, sizes.reason or "无法确认训练镜像")
    batch = request.training["micro_batch_size"]
    if batch not in sizes.micro_batch_sizes:
        if batch * len(request.target_nodes) > cache["item_count"]:
            raise ServiceError(409, "训练缓存样本不足以让所有节点完成一次所选批量，请减少每机 Batch Size 或节点数。")
        raise ServiceError(409, "所选训练镜像或节点不支持该批量，请重新核对每机 Batch Size。")
    checked = {**image, "encoder_image_digest": sizes.encoder_image_digest}
    val = request.validation
    if val.get("enabled") and (profile.id == MOSS_PROFILE or val.get("parallel_generation") or val["cfg_scale"] > 1):
        mode = "dual" if val.get("parallel_generation") and len(request.target_nodes) > 1 else "single"
        return generation_image(agent, profile, checked, "train_dit", mode)
    return checked


def check_snapshot(work_root: Path, job) -> None:
    """Confirm the same snapshot as the callback. The Agent verifies its files and all ranks."""
    directory = work_root.resolve() / "jobs" / job["id"] / "resume_states"
    latest = directory / "latest.json"
    try:
        if latest.resolve() != latest or latest.stat().st_size > 1024 * 1024:
            raise ValueError
        info = json.loads(latest.read_bytes())
        folder = directory / info["state_dir"]
        if (folder.parent != directory or folder.resolve() != folder or not folder.is_dir()
                or folder != Path(job["latest_resume_state_dir"]) or info["step"] != job["latest_resume_step"]
                or sorted(info["complete_ranks"]) != list(range(len(job["target_nodes"])))):
            raise ValueError
        # Bind the Server's saved settings to the snapshot too. The Agent separately
        # verifies its persisted spec, the sampler cursor, and every rank's files.
        spec = job["spec"]
        cfg = spec["training"]
        meta = folder / "trainer_meta.json"
        if job["model_profile_id"] == MOSS_PROFILE or cfg.get("micro_batch_size", 1) > 1 or meta.exists():
            if meta.resolve() != meta or meta.stat().st_size > 1024 * 1024:
                raise ValueError
            plan = json.loads(meta.read_bytes())["batch_plan"]
            expected = {
                "world_size": len(job["target_nodes"]),
                "samples": spec["preference"]["pair_count"] if spec.get("preference") else spec["train_cache_item_count"],
                "micro_batch_size": cfg.get("micro_batch_size", 1),
                "gradient_accumulation_steps": cfg.get("gradient_accumulation_steps", 8),
            }
            if any(type(plan[k]) is not int or plan[k] != v for k, v in expected.items()):
                raise ValueError
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
        raise ServiceError(409, "续训快照与记录的步数或节点不符，请检查原始快照") from exc


def validate_resume(training, settings, agent, job, cache, model) -> None:
    """Recheck the frozen inputs against the original image even when the default has changed."""
    spec = job["spec"]
    image = training.trainer_images.get(job["trainer_image_id"])
    if not image or image["deleted_at"]:
        raise ServiceError(409, "原训练镜像已删除")
    profile = resolve_profile(agent, job["model_profile_id"], job["backend_id"], "train_dit",
                              precision=cache["text_encoder_precision"], image=image)
    try:
        req = CreateTrainJobRequest.model_validate({
            "display_name": job["display_name"], "train_cache_id": cache["id"],
            "target_nodes": spec["target_nodes"], "backend_id": spec["backend_id"],
            "model_precision": spec["model_weights"]["precision"], "training_adapter": spec["model_weights"]["training_adapter"],
            "preference_version_id": (spec.get("preference") or {}).get("version_id"),
            "lora": spec["lora"], "training": spec["training"], "validation": spec["validation"],
        })
        configure_training(profile, req)
        features = training_features(training, settings.train_work_root, cache, model, profile,
                                     frozen=spec["resolution_profile"])
        required = {
            **features, "model_profile_id": profile.id, "model_revision_sha256": model["revision_sha256"],
            "train_cache_key": cache["cache_key"], "cache_schema_version": cache["cache_schema_version"],
            "checkpoint_format": profile.capabilities.checkpoint_format, "upstream_commit": image["upstream_commit"],
            "job_id": job["id"], "dataset_id": cache["dataset_id"], "backend_id": job["backend_id"],
            "target_nodes": job["target_nodes"], "train_cache_id": cache["id"],
        }
        if (model["id"] != job["model_id"] or model["model_profile_id"] != profile.id
                or job["dataset_id"] != cache["dataset_id"] or job["image_digest"] != image["image_digest"]
                or spec["runtime"]["trainer_image"] != {"id": image["id"], "image_ref": image["image_ref"],
                                                       "expected_digest": image["image_digest"]}
                or spec["model_weights"]["model_id"] != model["id"]
                or spec["model_weights"]["text_encoder_precision"] != cache["text_encoder_precision"]
                or spec["validation"]["val_cache_id"] != job["val_cache_id"]
                or any(spec[k] != v for k, v in required.items())):
            raise ValueError
    except (ValueError, KeyError, TypeError) as exc:
        raise ServiceError(409, "原训练参数、模型、缓存或镜像已变化，请从兼容权重新建子任务") from exc
    checked = checked_image(agent, req, cache, image, profile, resume=True)
    if req.validation["enabled"]:
        val = training.feature_caches.get(job["val_cache_id"])
        if (not val or val["cache_type"] != "val_prompt" or val["model_id"] != model["id"]
                or val["status"] != "ready" or val["backend_id"] != job["backend_id"]
                or val["cache_schema_version"] != image["cache_schema_version"]):
            raise ServiceError(409, "无法使用原任务的验证词缓存")
        verify_cache(training, settings, agent, model, checked, profile, val, req.validation, resume_spec=spec)
