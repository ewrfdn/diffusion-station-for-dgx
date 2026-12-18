"""Dispatch persisted evaluation batches only after their prompt manifest is ready."""

from __future__ import annotations

import logging
import re
import shutil
from contextlib import nullcontext
from pathlib import Path
from uuid import uuid4

from ..models import evaluations as store
from ..models import generation
from .errors import ServiceError
from .generation import owned_images, purge_unreferenced
from .prompt_cache import resolve_manifest

logger = logging.getLogger("uvicorn.error")


def start(repo, agent, settings, body, image):
    with repo.resource_lock:
        asset = repo.get_lora_asset(body.lora_asset_id)
        if not asset or asset["status"] != "active":
            raise ServiceError(409, "请选择未归档的 LoRA 资产")
        source = Path(asset["file_path"])
        if (
            source.is_symlink()
            or not source.is_file()
            or source.resolve().parent != settings.lora_assets_root.resolve() / asset["id"]
        ):
            raise ServiceError(409, "LoRA 权重文件不存在或不在资产目录")
        model = repo.get_local_model(asset["base_model_id"])
        if not model or model["model_profile_id"] != asset["model_profile_id"]:
            raise ServiceError(409, "LoRA 对应的基座模型不可用")
        if body.val_cache_id:
            cache = repo.get_feature_cache(body.val_cache_id)
            prompt_set = repo.get_val_prompt_set(body.val_prompt_set_id)
            if (
                not cache
                or not prompt_set
                or cache["cache_type"] != "val_prompt"
                or cache["status"] != "ready"
                or not cache["id"].startswith("vc_")
                or not cache.get("prompts_snapshot")
                or cache["model_id"] != model["id"]
                or cache["backend_id"] != image["backend_id"]
                or cache["val_prompt_set_id"] != body.val_prompt_set_id
            ):
                raise ServiceError(409, "所选旧版缓存不可用，或与集合、基模不匹配")
            config = {
                "encoding_version": "legacy",
                "model_revision_sha256": model["revision_sha256"],
                "backend_id": cache["backend_id"],
                "text_encoder_precision": cache["text_encoder_precision"],
                "cache_schema_version": cache["cache_schema_version"],
            }
        else:
            result, prompt_set, config = resolve_manifest(
                repo,
                agent,
                settings,
                set_id=body.val_prompt_set_id,
                model=model,
                image=image,
                precision=body.text_encoder_precision,
            )
            cache = result["feature_cache"]
        ids = store.create_runs(repo, body, asset, image, prompt_set, cache, config)
    if cache["status"] == "ready":
        for run_id in ids:
            _dispatch(repo, agent, settings, run_id)
    return {"items": [store.detail(repo, rid)["run"] for rid in ids]}


def _spec(data, settings, plan):
    run = data["run"]
    runtime = run["runtime"]
    prompts = [
        {
            "index": s["prompt_index"],
            "text": s["prompt_text"],
            "seed": s["seed"],
            "label": s["label"],
            "encoding_key": s["encoding_key"],
        }
        for s in data["samples"]
    ]
    if run["val_cache_id"].startswith("vc_"):
        for p in prompts:
            p.pop("encoding_key")
    return {
        "job_id": run["id"],
        **({"node_mode": runtime.get("node_mode", "single"), **plan} if plan else {}),
        **({
            "retry_count": run["retry_count"],
            "retry_indices": [s["prompt_index"] for s in data["samples"] if s["status"] == "pending"],
        } if run["retry_count"] else {}),
        **{
            k: runtime[k]
            for k in (
                "backend_id",
                "model_profile_id",
                "model_id",
                "model_revision_sha256",
                "trainer_image",
                "lora_filename",
            )
        },
        **{
            k: run[k]
            for k in (
                "lora_asset_id",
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


def _fail(repo, run, message):
    store.apply_state(repo, run["id"], {
        "status": "failed", "error_detail": message,
        "run_token": f"{run['id']}:r{run['retry_count']}",
    })


def _dispatch(repo, agent, settings, run_id):
    with repo.resource_lock:
        if not store.claim_submission(repo, run_id):
            return
        data = store.detail(repo, run_id)
        try:
            plan = generation.evaluation_plan(repo, run_id, data["run"]["retry_count"])
            state = agent.submit_eval_job(_spec(data, settings, plan))
        except ServiceError as error:
            # A request timeout may mask an accepted job. Reconcile the same ID;
            # never start a second inference or release its input protections.
            if error.status_code < 500:
                _fail(repo, data["run"], str(error))
            return
        if data["run"]["retry_count"] and state.get("run_token") != f"{run_id}:r{data['run']['retry_count']}":
            _fail(repo, data["run"], "评测重试提交失败，请检查训练端版本")
            return
        store.apply_state(repo, run_id, state)


def retry(repo, agent, settings, run_id):
    """Reuse the original snapshot and positions. Never regenerate a successful image."""
    with repo.resource_lock:
        run = store.detail(repo, run_id)["run"]
        if run["status"] not in ("partial", "failed", "cancelled") or run["total"] == run["generated"]:
            raise ServiceError(409, "该评测没有可重试的图片")
        asset = repo.get_lora_asset(run["lora_asset_id"]) if run["lora_asset_id"] else None
        cache = repo.get_feature_cache(run["val_cache_id"]) if run["val_cache_id"] else None
        if not asset or asset["status"] != "active" or not cache or cache["status"] != "ready":
            raise ServiceError(409, "评测使用的 LoRA 或验证缓存已不可用")
        runtime = run["runtime"]
        model = repo.get_local_model(runtime["model_id"])
        if (
            not model or model["revision_sha256"] != runtime["model_revision_sha256"]
            or asset["sha256"] != run["lora_sha256"] or cache["cache_key"] != runtime["cache_key"]
        ):
            raise ServiceError(409, "评测使用的模型或权重已变更")
        store.requeue(repo, run)
        _dispatch(repo, agent, settings, run_id)
        return store.detail(repo, run_id)


def reconcile(repo, agent, settings):
    """Resume queued work after restarts, including a lost completion callback."""
    refreshed = set()
    for rid in store.active_ids(repo):
        try:
            run = store.detail(repo, rid)["run"]
            if run["status"] not in store.ACTIVE:
                continue
            if run["stage"] == "waiting_cache":
                cid = run["val_cache_id"]
                cache = repo.get_feature_cache(cid)
                if cache and cache["status"] == "building" and cid not in refreshed:
                    refreshed.add(cid)
                    jobs = repo.list_precache_jobs(cache_id=cid)
                    if jobs and jobs[0]["status"] in store.ACTIVE:
                        job_id = jobs[0]["id"]
                        try:
                            repo.apply_precache_state(job_id, agent.get_job(job_id))
                        except ServiceError as exc:
                            if exc.status_code != 404:
                                raise
                            repo.apply_precache_state(
                                job_id,
                                {"status": "failed", "error_detail": "缓存任务不存在"},
                            )
                    cache = repo.get_feature_cache(cid)
                if not cache or cache["status"] in ("failed", "evicted"):
                    _fail(repo, run, "验证词缓存不可用，请检查缓存构建记录")
                elif cache["status"] == "ready":
                    _dispatch(repo, agent, settings, rid)
            else:
                # Do not race the initial POST with a GET that could return 404.
                with repo.resource_lock if run["stage"] == "submitting" else nullcontext():
                    try:
                        snapshot = agent.get_job(rid)
                    except ServiceError as exc:
                        if exc.status_code == 404:
                            _fail(repo, run, "训练端找不到该评测，请重新发起")
                        continue
                    if run["stage"] == "submitting" and run["retry_count"] and snapshot.get("run_token") != f"{rid}:r{run['retry_count']}":
                        _fail(repo, run, "评测重试提交失败，请检查训练端版本")
                        continue
                    store.apply_state(repo, rid, snapshot)
        except ServiceError as exc:
            logger.warning("Cannot reconcile evaluation %s: %s", rid, exc)


def cancel(repo, agent, run_id):
    with repo.resource_lock:
        run = store.detail(repo, run_id)["run"]
        if run["status"] not in store.ACTIVE:
            raise ServiceError(409, "该评测已结束")
        if run["stage"] == "waiting_cache":
            # The cache may be shared by another request.
            store.apply_state(repo, run_id, {"status": "cancelled", "run_token": f"{run_id}:r{run['retry_count']}"})
        else:
            result = agent.cancel_job(run_id)
            if result.get("status") in store.FINISHED:
                store.apply_state(repo, run_id, result)
    return store.detail(repo, run_id)["run"]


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


def remove(repo, agent, settings, run_id):
    with repo.resource_lock:
        run = store.detail(repo, run_id)["run"]
        if run["status"] in store.ACTIVE:
            raise ServiceError(409, "请先取消评测或等待结束")
        path = evaluation_directory(settings, run_id)
        image_ids = owned_images(repo, run_id=run_id)
        # Agent owns its own persisted scheduler state. It must not touch the
        # shared validation cache, released weights or the evaluation images.
        if run["started_at"] or path.exists():
            try:
                agent.delete_job(run_id, target_nodes=["spark-0"])
            except ServiceError as exc:
                if exc.status_code != 404:
                    raise
        staged = path.with_name(".deleting-" + uuid4().hex) if path.is_dir() else None
        if staged:
            path.rename(staged)
        try:
            store.delete_run(repo, run_id)
        except Exception:
            if staged:
                staged.rename(path)
            raise
        if staged:
            shutil.rmtree(staged)
        purge_unreferenced(repo, settings.train_work_root, image_ids)
        return {"deleted": True, "id": run_id}
