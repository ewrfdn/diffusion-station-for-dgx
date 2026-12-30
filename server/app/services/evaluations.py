"""Dispatch persisted evaluation batches only after their prompt manifest is ready."""

from __future__ import annotations

import logging
import re
import shutil
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.paths import is_link
from . import generation_rounds, generation_sizes, image_conditioning, native_lora
from . import lora_eval_runs as store
from .generation import owned_images, protect_caption_sources, purge_unreferenced
from .image_profiles import MOSS_PROFILE, QWEN_PROFILE, VERSIONED_PROFILES
from .lora_checkpoints import checkpoint_file, checkpoint_parameters
from .prompt_cache import resolve_manifest, selected_manifest_config
from .training_profiles import (
    LEGACY,
    check_precache_image,
    configure_evaluation,
    generation_image,
    resolve_profile,
)

logger = logging.getLogger("uvicorn.error")


def _require_agent(agent, *, batch: bool, checkpoint: bool, base_only: bool = False):
    if not (batch or checkpoint or base_only):
        return
    status = agent.get_cluster_status()
    if status.get("agent_online") is False:
        raise ServiceError(503, "无法连接 Train Agent，请检查训练端状态后重试")
    if base_only and status.get("supports_base_evaluation") is not True:
        raise ServiceError(409, "训练端尚不支持仅基模评测，请升级 Train Agent")
    if checkpoint and status.get("supports_checkpoint_evaluation") is not True:
        raise ServiceError(409, "训练端尚不支持原始 Checkpoint，请升级 Master Agent 至 0.5.0 或以上")
    if batch and status.get("supports_batch_evaluation") is not True:
        raise ServiceError(409, "训练端尚不支持批量候选图，请升级 Train Agent 至 0.4.0 或以上")


def _checkpoint_input(training, settings, checkpoint_id):
    sources = training.lora_checkpoints.evaluation_sources(settings.train_work_root, checkpoint_id)
    if not sources:
        raise ServiceError(409, "所选 Checkpoint 已清理、文件异常或基座模型不可用")
    checkpoint = sources[0]
    job = training.train_jobs.get(checkpoint["job_id"])
    if not job:
        raise ServiceError.not_found("训练任务")
    rank, alpha = checkpoint_parameters(job)
    extra = {}
    try:
        digest = file_hash(checkpoint_file(settings.train_work_root, checkpoint))
    except OSError as exc:
        raise ServiceError(409, "所选 Checkpoint 已清理、文件异常或基座模型不可用") from exc
    if digest != checkpoint["sha256"]:
        raise ServiceError(409, "Checkpoint 文件与记录不一致")
    if job["model_profile_id"] in VERSIONED_PROFILES:
        expected = native_lora.provenance(job, checkpoint)
        model = training.local_models.get(job["model_id"])
        if (not model or model["model_profile_id"] != job["model_profile_id"]
                or model["revision_sha256"] != expected["model_revision_sha256"]):
            raise ServiceError(409, "原生权重与基座版本不一致")
        native_lora.validate(Path(checkpoint["file_path"]), rank, alpha, expected=expected,
                             profile_id=job["model_profile_id"])
        extra["target_modules"] = expected["target_modules"]
    return {
        **extra,
        "id": checkpoint_id,
        "name": checkpoint["job_name"],
        "version": f"Step {checkpoint['step']}",
        "trigger_word": checkpoint["trigger_word"],
        "base_model_id": checkpoint["base_model_id"],
        "model_profile_id": checkpoint["model_profile_id"],
        "source_job_id": checkpoint["job_id"],
        "source_checkpoint_id": checkpoint_id,
        "step": checkpoint["step"],
        "rank": rank,
        "alpha": alpha,
        "sha256": digest,
    }


def _published_input(training, settings, asset_id):
    asset = training.lora_assets.get(asset_id)
    if not asset or asset["status"] != "active":
        raise ServiceError(409, "请选择未归档的 LoRA 资产")
    source = Path(asset["file_path"])
    if (
        is_link(source)
        or not source.is_file()
        or source.resolve().parent != settings.lora_assets_root.resolve() / asset["id"]
    ):
        raise ServiceError(409, "LoRA 权重文件不存在或不在资产目录")
    if asset["model_profile_id"] == MOSS_PROFILE:
        raise ServiceError(409, "MOSS-Image-Base 仅支持原生 Checkpoint 或基模评测")
    if asset["model_profile_id"] == QWEN_PROFILE:
        model = training.local_models.get(asset["base_model_id"])
        job = training.train_jobs.get(asset["source_job_id"])
        checkpoint = training.lora_checkpoints.get(asset["source_checkpoint_id"])
        if (not model or not job or not checkpoint or job["model_profile_id"] != QWEN_PROFILE
                or job["model_id"] != model["id"] or job["id"] != checkpoint["job_id"]
                or job["spec"].get("model_revision_sha256") != model["revision_sha256"]
                or checkpoint_parameters(job) != (asset["rank"], asset["alpha"])
                or source.stat().st_size != asset["file_size_bytes"] or file_hash(source) != asset["sha256"]):
            raise ServiceError(409, "Qwen 已发布权重摘要、模型版本或来源与记录不一致")
        native_lora.validate(source, asset["rank"], asset["alpha"], published=True,
                           expected=native_lora.provenance(job, checkpoint))
    return asset


def start(training, agent, settings, body, image):
    with training.resource_lock:
        if image["backend_id"] != "diffsynth_studio" or image["status"] != "active":
            raise ServiceError(409, "请选择可用的 DiffSynth-Studio 镜像")
        _require_agent(agent, batch=body.type == "batch", checkpoint=body.checkpoint_id is not None,
                       base_only=body.base_only)
        asset = None
        if body.checkpoint_id is not None:
            asset = _checkpoint_input(training, settings, body.checkpoint_id)
        elif body.lora_asset_id is not None:
            asset = _published_input(training, settings, body.lora_asset_id)
        # Requests from older clients may only identify the weights.
        model_id = body.base_model_id if body.base_model_id is not None else asset["base_model_id"]
        model = training.local_models.get(model_id)
        if not model:
            raise ServiceError(409, "所选基座模型不可用")
        if asset and (model_id != asset["base_model_id"] or model["model_profile_id"] != asset["model_profile_id"]):
            raise ServiceError(409, "所选权重与基座模型不匹配")
        profile = resolve_profile(agent, model["model_profile_id"], image["backend_id"], body.type, image=image)
        explicit_size = bool({"width", "height"} & body.model_fields_set)
        configure_evaluation(profile, body)
        image = generation_image(agent, profile, image, body.type, body.node_mode)
        if body.val_cache_id:
            cache = training.feature_caches.get(body.val_cache_id)
            prompt_set = training.val_prompt_sets.get(body.val_prompt_set_id)
            if (
                not cache
                or not prompt_set
                or cache["cache_type"] != "val_prompt"
                or cache["status"] != "ready"
                or not re.fullmatch(r"vc2?_[a-zA-Z0-9_-]{1,128}", cache["id"])
                or not cache.get("prompts_snapshot")
                or cache["model_id"] != model["id"]
                or cache["backend_id"] != image["backend_id"]
                or cache["cache_schema_version"] != image["cache_schema_version"]
                or cache["val_prompt_set_id"] != body.val_prompt_set_id
            ):
                raise ServiceError(409, "所选验证词缓存不可用，或与集合、基模、镜像不匹配")
            if cache["id"].startswith("vc2_"):
                config = selected_manifest_config(settings, cache, model, image, profile, sampling=body)
                if "image_conditioning" in config:
                    image_conditioning.require_support(agent)
            else:
                if profile.id != LEGACY.id:
                    raise ServiceError(409, "该模型需要匹配的单条验证词清单")
                config = {
                    "encoding_version": "legacy",
                    "model_revision_sha256": model["revision_sha256"],
                    "backend_id": cache["backend_id"],
                    "text_encoder_precision": cache["text_encoder_precision"],
                    "cache_schema_version": cache["cache_schema_version"],
                }
        else:
            if profile.id in VERSIONED_PROFILES:
                encoder = check_precache_image(agent, profile, image, "precache_val", ["spark-0"])
                if encoder["encoder_image_digest"] != image["encoder_image_digest"]:
                    raise ServiceError(409, "生图与验证词编码镜像不兼容")
            result, prompt_set, config = resolve_manifest(
                training,
                agent,
                settings,
                set_id=body.val_prompt_set_id,
                model=model,
                profile=profile,
                image=image,
                precision=body.text_encoder_precision,
                sampling=body,
                trigger_word=body.trigger_word if body.trigger_word is not None else (asset or {}).get("trigger_word", ""),
            )
            cache = result["feature_cache"]
        body.width, body.height, sizes = generation_sizes.resolve_sizes(
            cache["prompts_snapshot"], body.width, body.height, body.resolution_tier,
            profile.capabilities.resolution_multiple, limit=4096, explicit_size=explicit_size,
        )
        if sizes:
            generation_sizes.require_mixed_sizes(agent)
        ids = store.create_runs(training, body, model, asset, image, prompt_set, cache, config, prompt_sizes=sizes)
    if cache["status"] == "ready":
        for run_id in ids:
            _dispatch(training, agent, settings, run_id)
    return {"items": [store.summary(training, rid) for rid in ids]}


def _spec(data, settings, plan):
    run = data["run"]
    runtime = run["runtime"]
    snapshot = run["asset_snapshot"]
    if snapshot.get("source_type") == "base":
        weights = {"base_only": True}
    elif snapshot.get("source_type") == "checkpoint":
        weights = {"checkpoint": {
            "job_id": snapshot["source_job_id"],
            "step": snapshot["step"],
            "rank": snapshot["rank"],
            "alpha": snapshot["alpha"],
            **({"target_modules": snapshot["target_modules"]} if snapshot.get("target_modules") else {}),
        }}
    else:
        weights = {"lora_asset_id": run["lora_asset_id"], "lora_filename": runtime["lora_filename"]}
    # The manifest retains cache seeds. The image plan carries actual generation seeds.
    batch = run["type"] == "batch"
    if batch:
        prompts = [
            {**{key: p[key] for key in ("index", "text", "label", "encoding_key")}, "seed": int(p["cache_seed"]),
             **image_conditioning.fields(p)}
            for p in data["group"]["params"]["prompts"]
        ]
    else:
        prompts = [
            {
                "index": s["prompt_index"],
                "text": s["prompt_text"],
                "seed": int(s["cache_seed"]) if s["cache_seed"] is not None else s["seed"],
                "label": s["label"],
                "encoding_key": s["encoding_key"],
                **image_conditioning.fields(s),
            }
            for s in data["samples"]
        ]
    # A retry may dispatch only a handful of slots. Always read the original,
    # immutable per-image parameters, never the current collection.
    sizes = {}
    for item in plan.get("images", ()):
        params = item["params"]
        size = (params["width"], params["height"])
        if size != (run["width"], run["height"]):
            sizes[str(params["source"]["prompt_index"])] = size
    if run["val_cache_id"].startswith("vc_"):
        for p in prompts:
            p.pop("encoding_key")
    return {
        "job_id": run["id"],
        **({"type": "batch", "images_per_prompt": runtime["images_per_prompt"]} if batch else {}),
        **({"node_mode": runtime.get("node_mode", "single"), **plan} if plan else {}),
        **({"prompt_sizes": sizes} if sizes else {}),
        **({
            "retry_count": run["attempt"],
            "retry_indices": [i["prompt_index"] for i in plan["images"]] if batch else [
                s["prompt_index"] for s in data["samples"] if s["status"] == "pending"
            ],
        } if run["attempt"] else {}),
        **{
            k: runtime[k]
            for k in (
                "backend_id",
                "model_profile_id",
                "model_id",
                "model_revision_sha256",
                "trainer_image",
            )
        },
        **weights,
        **{k: runtime[k] for k in ("negative_prompt", "cache_schema_version") if k in runtime},
        **{
            k: run[k]
            for k in (
                "lora_sha256",
                "lora_weight",
                "val_cache_id",
                "width",
                "height",
                "inference_steps",
                "cfg_scale",
            )
        },
        "prompts": prompts,
        "callback_url": f"{settings.train_callback_base_url}/api/internal/training/events",
        "callback_token": settings.effective_train_agent_token,
    }


def _token(run):
    return f"{run['id']}:r{run['attempt']}"


def _fail(training, run, message):
    store.apply_state(training, run["id"], {
        "status": "failed", "error_detail": message,
        "run_token": _token(run),
    })


def _dispatch(training, agent, settings, run_id, *, after_wait=False):
    with training.resource_lock:
        if not store.claim_submission(training, run_id):
            return
        data = store.detail(training, run_id)
        run = data["run"]
        if after_wait and (run["asset_snapshot"].get("source_type") == "base"
                           or run["runtime"]["encoder"].get("image_conditioning")):
            # The model or Agent may have changed while the encoder was running.
            try:
                cache = training.feature_caches.get(run["val_cache_id"])
                _validate_inputs(training, agent, settings, run, cache)
            except ServiceError as error:
                if error.status_code >= 500:
                    # No submission was attempted. Retry preflight on the next sync.
                    store.change_stage(training, run, "waiting_cache")
                    raise
                _fail(training, run, str(error))
                return
        try:
            plan = generation_rounds.evaluation_plan(training, run_id, run["attempt"])
            state = agent.submit_eval_job(_spec(data, settings, plan))
        except ServiceError as error:
            # A request timeout may mask an accepted job. Reconcile the same ID;
            # never start a second inference or release its input protections.
            if error.status_code < 500:
                _fail(training, run, str(error))
            return
        if run["attempt"] and state.get("run_token") != _token(run):
            _fail(training, run, "评测重试提交失败，请检查训练端版本")
            return
        store.apply_state(training, run_id, state)


def _stop_for_pause(training, agent, run, previous_stage):
    """Stop the current Agent dispatch. Either its callback or the reply can arrive first."""
    try:
        result = agent.cancel_job(run["id"])
    except ServiceError as exc:
        if exc.status_code >= 500:
            # A timeout can mean the stop is still draining. Reconcile it
            # before making the next dispatch available to the user.
            logger.warning("Waiting for evaluation pause acknowledgement: %s", run["id"])
            return
        if exc.status_code == 404:
            _fail(training, run, "训练端找不到该评测，请重新发起")
            return
        store.change_stage(training, run, previous_stage, expected="pausing")
        raise
    if result.get("status") in store.FINISHED:
        store.apply_state(training, run["id"], result)


def pause(training, agent, run_id):
    with training.resource_lock:
        run = store.summary(training, run_id)
        if run["status"] in ("pausing", "paused"):
            return run
        if run["status"] not in store.ACTIVE:
            raise ServiceError(409, "该评测已结束")
        if run["stage"] == "waiting_cache":
            store.change_stage(training, run, "paused")
        else:
            store.change_stage(training, run, "pausing")
            _stop_for_pause(training, agent, run, run["stage"])
        return store.summary(training, run_id)


def _validate_inputs(training, agent, settings, run, cache):
    if not cache or cache["status"] != "ready":
        raise ServiceError(409, "验证词缓存不可用，请检查缓存构建记录")
    runtime = run["runtime"]
    snapshot = run["asset_snapshot"]
    raw = snapshot.get("source_type") == "checkpoint"
    base_only = snapshot.get("source_type") == "base"
    _require_agent(agent, batch=run["type"] == "batch", checkpoint=raw, base_only=base_only)
    asset = None
    if base_only:
        if (run["type"] != "evaluation" or run["lora_weight"] != 0 or run["lora_sha256"] is not None
                or run["lora_asset_id"] is not None or snapshot["base_model_id"] != runtime["model_id"]
                or snapshot["model_profile_id"] != runtime["model_profile_id"]):
            raise ServiceError(409, "仅基模评测的模型快照不匹配")
    elif raw:
        asset = _checkpoint_input(training, settings, snapshot["source_checkpoint_id"])
        if any(asset[k] != snapshot[k] for k in ("source_job_id", "step", "rank", "alpha", "base_model_id")):
            raise ServiceError(409, "评测使用的模型或权重已变更")
    else:
        if runtime["model_profile_id"] in VERSIONED_PROFILES:
            asset = _published_input(training, settings, run["lora_asset_id"])
        else:
            asset = training.lora_assets.get(run["lora_asset_id"]) if run["lora_asset_id"] else None
        if not asset or asset["status"] != "active":
            raise ServiceError(409, "评测使用的 LoRA 或验证缓存已不可用")
    model = training.local_models.get(runtime["model_id"])
    if (
        not model or model["revision_sha256"] != runtime["model_revision_sha256"]
        or model["model_profile_id"] != runtime["model_profile_id"]
        or (asset is not None and asset["sha256"] != run["lora_sha256"])
        or cache["cache_key"] != runtime["cache_key"] or cache["model_id"] != runtime["model_id"]
    ):
        raise ServiceError(409, "评测使用的模型或权重已变更")
    visual = runtime.get("encoder", {}).get("image_conditioning")
    if visual:
        image_conditioning.require_support(agent)
    if visual or base_only or run["type"] == "batch" or runtime["model_profile_id"] in VERSIONED_PROFILES:
        image = training.trainer_images.get(runtime["trainer_image"]["id"])
        if not image or image["image_digest"] != runtime["trainer_image"]["expected_digest"]:
            raise ServiceError(409, "原评测任务使用的镜像已变更")
        profile = resolve_profile(agent, model["model_profile_id"], image["backend_id"], run["type"], image=image)
        image = generation_image(agent, profile, image, run["type"], runtime.get("node_mode", "single"))
        if base_only and (image.get("deleted_at") or image["image_ref"] != runtime["trainer_image"]["image_ref"]):
            raise ServiceError(409, "原评测任务使用的镜像已变更")
        if not cache["id"].startswith("vc2_") and profile.id == LEGACY.id:
            return
        config = selected_manifest_config(settings, cache, model, image, profile, frozen=visual)
        if visual and config != runtime["encoder"]:
            raise ServiceError(409, "图像验证缓存与原评测快照不一致")
        if runtime["model_profile_id"] in VERSIONED_PROFILES and (
            config != runtime["encoder"] or model["model_profile_id"] != profile.id
            or (asset is not None and (asset["model_profile_id"] != profile.id or asset["base_model_id"] != model["id"]))
            or image["image_ref"] != runtime["trainer_image"]["image_ref"]
            or (raw and asset["target_modules"] != snapshot["target_modules"])
        ):
            raise ServiceError(409, "验证词编码器与评测快照不匹配")


def resume(training, agent, settings, run_id):
    """Release the held plan. The shared prompt cache may still be building."""
    with training.resource_lock:
        run = store.summary(training, run_id)
        if run["status"] != "paused":
            raise ServiceError(409, "只能继续已暂停的评测")
        cache = training.feature_caches.get(run["val_cache_id"])
        waiting = cache and cache["status"] == "building"
        if not waiting:
            _validate_inputs(training, agent, settings, run, cache)
        store.change_stage(training, run, "waiting_cache")
        if not waiting:
            _dispatch(training, agent, settings, run_id)
        return store.summary(training, run_id)


def retry(training, agent, settings, run_id):
    """Reuse the original snapshot and positions. Never regenerate a successful image."""
    with training.resource_lock:
        run = store.summary(training, run_id)
        if run["status"] not in ("partial", "failed", "cancelled") or run["total"] == run["generated"]:
            raise ServiceError(409, "该评测没有可重试的图片")
        cache = training.feature_caches.get(run["val_cache_id"]) if run["val_cache_id"] else None
        _validate_inputs(training, agent, settings, run, cache)
        store.requeue(training, run)
        _dispatch(training, agent, settings, run_id)
        return store.detail(training, run_id)


def _reconcile_dispatch(training, agent, run):
    rid = run["id"]
    # Do not race the initial POST with a GET that could return 404.
    with training.resource_lock if run["stage"] == "submitting" else nullcontext():
        try:
            snapshot = agent.get_job(rid)
        except ServiceError as exc:
            if exc.status_code == 404:
                _fail(training, run, "训练端找不到该评测，请重新发起")
            return
        if snapshot.get("run_token", f"{rid}:r0") != _token(run):
            if run["stage"] == "submitting":
                _fail(training, run, "评测重试提交失败，请检查训练端版本")
            return
        store.apply_state(training, rid, snapshot)
    if run["status"] == "pausing" and snapshot.get("status") in store.ACTIVE:
        # A timeout may mean the original stop never arrived. Recheck ownership
        # under the dispatch lock before sending it again.
        with training.resource_lock:
            current = store.summary(training, rid)
            if current["status"] == "pausing" and current["attempt"] == run["attempt"]:
                _stop_for_pause(training, agent, current, snapshot.get("current_stage") or snapshot["status"])


def reconcile(training, agent, settings):
    """Resume queued work after restarts, including a lost completion callback."""
    refreshed = set()
    for rid in store.active_ids(training):
        try:
            run = store.summary(training, rid)
            if run["status"] == "paused" or run["status"] in store.FINISHED:
                continue
            if run["stage"] == "waiting_cache":
                cid = run["val_cache_id"]
                cache = training.feature_caches.get(cid)
                if cache and cache["status"] == "building" and cid not in refreshed:
                    refreshed.add(cid)
                    jobs = training.precache_jobs.list(cache_id=cid)
                    if jobs and jobs[0]["status"] in store.ACTIVE:
                        job_id = jobs[0]["id"]
                        try:
                            training.precache_jobs.apply_state(job_id, agent.get_job(job_id))
                        except ServiceError as exc:
                            if exc.status_code != 404:
                                raise
                            training.precache_jobs.apply_state(
                                job_id,
                                {"status": "failed", "error_detail": "缓存任务不存在"},
                            )
                    cache = training.feature_caches.get(cid)
                if not cache or cache["status"] in ("failed", "evicted"):
                    _fail(training, run, "验证词缓存不可用，请检查缓存构建记录")
                elif cache["status"] == "ready":
                    _dispatch(training, agent, settings, rid, after_wait=True)
            else:
                _reconcile_dispatch(training, agent, run)
        except ServiceError as exc:
            logger.warning("Cannot reconcile evaluation %s: %s", rid, exc)


def cancel(training, agent, run_id):
    with training.resource_lock:
        run = store.summary(training, run_id)
        if run["status"] == "pausing":
            raise ServiceError(409, "评测状态已变化，请刷新后重试")
        if run["status"] not in store.UNFINISHED:
            raise ServiceError(409, "该评测已结束")
        if run["stage"] in ("waiting_cache", "paused"):
            # The cache may be shared by another request.
            store.apply_state(training, run_id, {"status": "cancelled", "run_token": _token(run)}, event="local_cancel")
        else:
            result = agent.cancel_job(run_id)
            if result.get("status") in store.FINISHED:
                store.apply_state(training, run_id, result)
    return store.summary(training, run_id)


def evaluation_directory(settings, run_id):
    root = settings.train_work_root.resolve() / "lora-evals"
    path = root / run_id
    if (
        not re.fullmatch(r"eval_[0-9]{8}_[0-9a-f]{8}", run_id)
        or root.is_symlink()
        or path.is_symlink()
        or path.resolve() != path
    ):
        raise ServiceError(409, "不安全的评测目录")
    return path


def remove(training, agent, settings, run_id, *, group_id=None):
    with training.resource_lock:
        run = store.summary(training, run_id)
        if run["group_id"] != group_id or (run["type"] == "batch" and not group_id):
            raise ServiceError(409, "批量任务仅可从对应的素材组整组删除")
        if run["status"] in store.UNFINISHED:
            raise ServiceError(409, "请先取消评测或等待结束")
        repair_ids = []
        if group_id:
            with training._connect() as db:
                store.ensure_group_removable(db, group_id)
                repair_ids = [r[0] for r in db.execute(
                    "SELECT generated_image_id FROM preference_repairs WHERE group_id=?", (group_id,),
                )]
        path = evaluation_directory(settings, run_id)
        image_ids = owned_images(training, run_id=run_id)
        protect_caption_sources(training, settings.train_work_root.resolve(), path, image_ids + repair_ids)
        # Agent owns its own persisted scheduler state. It must not touch the
        # shared validation cache, released weights or the evaluation images.
        if path.exists() or store.has_agent_record(training, run_id):
            try:
                agent.delete_job(run_id, target_nodes=["spark-0"])
            except ServiceError as exc:
                if exc.status_code != 404:
                    raise
        staged = path.with_name(".deleting-" + uuid4().hex) if path.is_dir() else None
        if staged:
            path.rename(staged)
        try:
            store.delete_run(training, run_id, group_id=group_id)
        except Exception:
            if staged:
                staged.rename(path)
            raise
        if staged:
            shutil.rmtree(staged)
        purge_unreferenced(training, settings.train_work_root, image_ids)
        if group_id:
            from .preference_repairs import cleanup_repairs

            cleanup_repairs(settings.train_work_root, repair_ids)
        return {"deleted": True, "id": group_id or run_id}
