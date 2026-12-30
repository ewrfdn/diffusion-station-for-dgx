from __future__ import annotations

import asyncio
import re
import sqlite3
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, Form, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile as FormFile

from ..schemas.training import (
    CreateTrainFeatureCacheRequest,
    CreateTrainJobRequest,
    CreateValPromptCacheRequest,
    DatasetExportRequest,
    DatasetPreviewRequest,
    InternalCallbackEnvelope,
    PreferenceExportRequest,
    PreferencePreviewRequest,
    RegisterImageRequest,
    RegisterModelRequest,
    RenameModelRequest,
    ResumeTrainJobRequest,
    TrainBatchQuery,
    TrainBatchSizes,
    UpdateImageStatusRequest,
)
from ..schemas.val_prompts import (
    MAX_VAL_PROMPTS,
    ValPromptItemsRequest,
    ValPromptSetRequest,
)
from ..schemas.validation_cases import ImageCollection
from ..services import (
    generated_images,
    generation_sizes,
    lora_eval_runs,
    native_lora,
    preference_training,
    preference_versions,
    qwen_training,
    rl_export_versions,
    train_validation_inputs,
    validation_archive,
    validation_collections,
)
from ..services.caption_archive import MAX_IMAGE_BYTES
from ..services.feature_caches import training_cache_id, training_features, training_key
from ..services.generation import (
    owned_images,
    protect_caption_sources,
    purge_unreferenced,
)
from ..services.image_profiles import MOSS_PROFILE, VERSIONED_PROFILES
from ..services.lora_checkpoints import checkpoint_file
from ..services.prompt_cache import resolve_manifest
from ..services.train_batches import (
    H3_BATCH_UNAVAILABLE,
    batch_sizes,
    check_resume_batch,
    effective_batch_plan,
)
from ..services.training_profiles import (
    LEGACY,
    check_precache_image,
    configure_training,
    generation_image,
    resolve_profile,
)
from ..services.val_prompt_embeddings import record_evictions
from ..services.val_prompt_sets import val_prompt_revision
from ..utils.errors import ServiceError, ValPromptSetConflict
from ..utils.ids import make_id
from ..utils.time import utc_now_iso
from .dependencies import (
    AppSettings,
    DatasetExporter,
    LocalModels,
    LoraAssets,
    TrainAgent,
    Training,
    require_auth,
    require_internal_training_auth,
)
from .rl_collections import pair_response
from .rl_collections import router as rl_router

router = APIRouter(prefix="/training", tags=["training"], dependencies=[Depends(require_auth)])
internal_router = APIRouter(
    prefix="/internal/training",
    tags=["internal-training"],
    dependencies=[Depends(require_internal_training_auth)],
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _resolve_trainer_image(training: Training, backend_id: str, trainer_image_id: str | None) -> dict[str, Any]:
    if trainer_image_id:
        img = training.trainer_images.get(trainer_image_id)
        if not img or img.get("deleted_at"):
            raise ServiceError(404, f"训练镜像不存在：{trainer_image_id}")
        if img["backend_id"] != backend_id or img["status"] != "active":
            raise ServiceError(409, "所选训练镜像已停用或与训练后端不匹配")
        return img
    img = training.trainer_images.get_default(backend_id)
    if not img:
        raise ServiceError(400, f"后端 {backend_id} 尚未登记默认训练镜像，请先在「镜像版本管理」登记")
    return img


# ---------------------------------------------------------------------------
# Cluster & Plugins
# ---------------------------------------------------------------------------


@router.get("/cluster/status")
def cluster_status(agent: TrainAgent) -> dict[str, Any]:
    return agent.get_cluster_status()


@router.get("/plugins")
def plugins_discovery(agent: TrainAgent) -> dict[str, Any]:
    return agent.get_plugins()


# ---------------------------------------------------------------------------
# 1. Local Models
# ---------------------------------------------------------------------------


@router.get("/models")
def list_local_models(training: Training) -> dict[str, Any]:
    return {"items": training.local_models.list()}


@router.post("/models", status_code=201)
def register_local_model(body: RegisterModelRequest, service: LocalModels, agent: TrainAgent) -> dict[str, Any]:
    resolve_profile(agent, body.model_profile_id)
    return service.register_model(
        display_name=body.display_name.strip(),
        model_profile_id=body.model_profile_id,
        bind_mode=body.bind_mode,
        source_paths=body.source_paths,
        compute_file_hashes=body.compute_file_hashes,
    )


@router.patch("/models/{model_id}")
def rename_local_model(model_id: str, body: RenameModelRequest, training: Training) -> dict[str, Any]:
    updated = training.local_models.rename(model_id, body.display_name.strip())
    if not updated:
        raise ServiceError.not_found("本地模型")
    return updated


@router.delete("/models/{model_id}")
def delete_local_model(model_id: str, service: LocalModels) -> dict[str, bool]:
    service.delete_model(model_id)
    return {"deleted": True}


# ---------------------------------------------------------------------------
# 2. Trainer Images
# ---------------------------------------------------------------------------


@router.get("/images")
def list_trainer_images(training: Training, backend_id: str | None = None) -> dict[str, Any]:
    return {"items": training.trainer_images.list(backend_id=backend_id)}


@router.get("/images/verify")
def verify_trainer_images(training: Training, agent: TrainAgent, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    return agent.verify_images([
        {key: image[key] for key in ("id", "image_ref", "image_digest", "synced_nodes")}
        for image in training.trainer_images.list()
    ])


@router.post("/images/gc/{action}")
async def registry_gc(
    action: Literal["preview", "collect"], request: Request, agent: TrainAgent, response: Response
) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    # FastAPI validation errors include the input. Never reflect a panel password.
    try:
        body = await request.json()
    except ValueError:
        body = None
    keys = {"password"} if action == "preview" else {"preview", "confirm"}
    if (not isinstance(body, dict) or set(body) != keys
            or not all(isinstance(v, str) and 1 <= len(v) <= 128 for v in body.values())):
        raise ServiceError(400, "仓库维护参数无效")
    return await asyncio.to_thread(agent.registry_gc, action, body)


@router.post("/images", status_code=201)
def register_trainer_image(body: RegisterImageRequest, training: Training) -> dict[str, Any]:
    if body.image_ref.strip().endswith(":latest"):
        raise ServiceError(400, "生产镜像严禁使用 :latest 标签，请使用显式不可变版本 Tag")
    try:
        with training.resource_lock:
            return training.trainer_images.create(body.model_dump())
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, f"镜像地址已存在：{body.image_ref}") from exc


@router.post("/images/{image_id}/default")
def set_default_trainer_image(image_id: str, training: Training) -> dict[str, Any]:
    with training.resource_lock:
        updated = training.trainer_images.set_default(image_id)
    if not updated:
        raise ServiceError.not_found("镜像版本")
    return updated


@router.patch("/images/{image_id}")
def update_trainer_image_status(image_id: str, body: UpdateImageStatusRequest, training: Training) -> dict[str, Any]:
    with training.resource_lock:
        updated = training.trainer_images.update_status(image_id, body.status)
    if not updated:
        raise ServiceError.not_found("镜像版本")
    return updated


@router.delete("/images/{image_id}")
def delete_trainer_image(
    image_id: str,
    training: Training,
    agent: TrainAgent,
    delete_from_registry: bool = True,
    run_gc: bool = True,
) -> dict[str, Any]:
    with training.resource_lock:
        return _delete_trainer_image(image_id, training, agent, delete_from_registry, run_gc)


def _delete_trainer_image(
    image_id: str,
    training: Training,
    agent: TrainAgent,
    delete_from_registry: bool = True,
    run_gc: bool = True,
) -> dict[str, Any]:
    img = training.trainer_images.get(image_id)
    if not img or img.get("deleted_at"):
        raise ServiceError.not_found("镜像版本")
    if img.get("is_default"):
        raise ServiceError(409, "当前默认生产镜像不可删除，请先将其他版本设为默认后再删除")

    shared = training.trainer_images.check_deletion(img)
    # Legacy registries remove the whole manifest. NUC removes just this tag
    # with a digest precondition, even when another tag references that manifest.
    skip_shared = delete_from_registry and shared and agent.get_cluster_status().get("registry_mode") != "nuc"
    should_delete_registry = delete_from_registry and not skip_shared

    agent_res = agent.delete_image(
        image_ref=img["image_ref"],
        image_digest=img.get("image_digest") or "",
        delete_from_registry=should_delete_registry,
        run_gc=bool(run_gc) and should_delete_registry,
        target_nodes=list(img.get("synced_nodes") or []),
    )

    registry_status = str(agent_res.get("registry_status") or "skipped")
    registry_deleted = bool(agent_res.get("registry_deleted", False))
    if should_delete_registry and not registry_deleted and registry_status != "skipped_external":
        detail = agent_res.get("registry_error") or f"远端私有仓库返回异常状态（{registry_status}）"
        raise ServiceError(502, f"删除远端镜像仓库版本失败：{detail}")

    deleted_nodes = list(agent_res.get("deleted_nodes") or [])
    failed_nodes = set(agent_res.get("failed_nodes") or {}) | (set(img["synced_nodes"]) - set(deleted_nodes))
    if not deleted_nodes or failed_nodes:
        # The registry tag may already be gone. Retain the original identity and
        # node list for an idempotent retry, but don't offer an incomplete image.
        if registry_deleted or deleted_nodes:
            training.trainer_images.update_status(image_id, "deprecated")
        missing = "、".join(sorted(failed_nodes)) or "未知节点"
        raise ServiceError(502, f"节点 {missing} 未确认镜像清理完成，已保留镜像登记，请确认节点在线后重试")
    mode = training.trainer_images.delete(image_id)
    return {
        "deleted": True,
        "mode": mode,
        "image_id": image_id,
        "image_ref": img["image_ref"],
        "image_digest": img["image_digest"],
        "registry_deleted": registry_deleted,
        "registry_status": "skipped_shared_digest" if skip_shared else registry_status,
        "registry_job_id": agent_res.get("registry_job_id"),
        "gc_ran": bool(agent_res.get("gc_ran", False)),
        "gc_status": agent_res.get("gc_status") or ("completed" if agent_res.get("gc_ran") else "skipped"),
        "gc_error": agent_res.get("gc_error"),
        "deleted_nodes": deleted_nodes,
        "failed_nodes": {},
    }


# ---------------------------------------------------------------------------
# 3. Exported Datasets (Caption Collections + WebDataset .tar Shards)
# ---------------------------------------------------------------------------


@router.get("/datasets")
def list_exported_datasets(training: Training) -> dict[str, Any]:
    return {"items": training.exported_datasets.list()}


@router.delete("/datasets/{dataset_id}")
def delete_exported_dataset(dataset_id: str, exporter: DatasetExporter) -> dict[str, bool]:
    exporter.delete_dataset(dataset_id)
    return {"deleted": True}


@router.post("/datasets/preview")
def preview_dataset_export(body: DatasetPreviewRequest, exporter: DatasetExporter) -> dict[str, Any]:
    return exporter.preview_export(
        collection_ids=body.collection_ids,
        source_task_ids=body.source_task_ids,
        source_dirs=body.source_dirs,
        rules=body.filter_rules.to_rules(),
    )


@router.post("/datasets/export", status_code=201)
def execute_dataset_export(body: DatasetExportRequest, exporter: DatasetExporter) -> dict[str, Any]:
    return exporter.execute_export(
        display_name=body.display_name.strip(),
        preview_snapshot_id=body.preview_snapshot_id,
        collection_ids=body.collection_ids,
        source_task_ids=body.source_task_ids,
        source_dirs=body.source_dirs,
        rules=body.filter_rules.to_rules(),
        target_shard_bytes=body.target_shard_mb * 1024 * 1024,
    )


router.include_router(rl_router)


@router.get("/mask-dpo/{dataset_id}/pairs")
def mask_pairs(dataset_id: str, exporter: DatasetExporter,
               offset: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=100)):
    return rl_export_versions.list_pairs(exporter, dataset_id, offset, limit)


@router.get("/mask-dpo/{dataset_id}/pairs/{pair_id}/{role}", response_class=Response)
def mask_pair_image(dataset_id: str, pair_id: str, role: Literal["chosen", "rejected", "mask"],
                    exporter: DatasetExporter, thumbnail: bool = False):
    return pair_response(*rl_export_versions.pair_image(exporter, dataset_id, pair_id, role), thumbnail)


@router.get("/preference/checkpoints")
def preference_checkpoints(training: Training, settings: AppSettings, model_id: str):
    sources = training.lora_checkpoints.evaluation_sources(settings.train_work_root, dpo_model_id=model_id)
    fields = ("id", "job_id", "job_name", "step", "base_model_id", "trigger_word", "is_final", "sha256", "objective")
    return {"items": [{k: row[k] for k in fields} for row in sources]}


@router.post("/preference/datasets/preview")
def preview_preference_dataset(body: PreferencePreviewRequest, exporter: DatasetExporter):
    return preference_versions.preview(exporter, body.selected_groups)


@router.post("/preference/datasets/export", status_code=201)
def export_preference_dataset(body: PreferenceExportRequest, exporter: DatasetExporter):
    return preference_versions.export(
        exporter, body.selected_groups, body.display_name, body.selection_sha256,
        target_shard_bytes=body.target_shard_mb * 1024 * 1024,
    )


@router.get("/preference/versions/{version_id}/pairs.jsonl", response_class=Response)
def download_preference_pairs(version_id: str, exporter: DatasetExporter) -> Response:
    return Response(
        preference_versions.pairs(exporter, version_id), media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="pairs.jsonl"'},
    )


# ---------------------------------------------------------------------------
# 4 & 5. Validation Prompt Sets & Items
# ---------------------------------------------------------------------------


def _prompt_set_response(group: dict[str, Any]) -> dict[str, Any]:
    return {
        **group,
        "revision": val_prompt_revision(group),
        "items": [{**row, "seed_text": str(row["seed"])} for row in group["items"]],
    }


@router.get("/val-prompt-sets")
def list_val_prompt_sets(training: Training) -> dict[str, Any]:
    return {"items": [_prompt_set_response(group) for group in training.val_prompt_sets.list()]}


@router.post("/val-prompt-sets/import")
def import_val_prompt_set(
    training: Training, file: UploadFile, response: Response, preview: bool = Form(False), name: str | None = Form(None),
):
    group = validation_archive.import_set(
        training, file.file, file.filename or "validation.zip", preview=preview, name=name,
    )
    if preview:
        return group
    response.status_code = 201
    return _prompt_set_response(group)


@router.get("/val-prompt-sets/{set_id}/export", response_class=StreamingResponse)
def export_val_prompt_set(set_id: str, training: Training):
    name, stream, size = validation_archive.export_set(training, set_id)
    filename = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", name).strip(". ") or "validation"
    return StreamingResponse(
        iter(partial(stream.read, 1024 * 1024), b""), media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}.zip",
                 "Content-Length": str(size), "Cache-Control": "private, no-store"},
        background=BackgroundTask(stream.close),
    )


def _save_image_set(training: Training, data: str, files: list[FormFile], set_id: str | None = None):
    try:
        group = ImageCollection.model_validate_json(data)
    except ValidationError as exc:
        raise validation_collections.invalid_fields(exc, "验证集合") from exc
    uploads = [(file.filename or "", partial(file.file.read, MAX_IMAGE_BYTES + 1)) for file in files]
    return _prompt_set_response(validation_collections.save_image_set(training, group, uploads, set_id))


async def _image_form(request: Request):
    # Only the image editor needs more than Starlette's 1000 files / 1 MiB metadata field.
    async with request.form(max_files=MAX_VAL_PROMPTS, max_fields=1, max_part_size=MAX_VAL_PROMPTS * 32 * 1024) as form:
        data = form.get("data")
        files = form.getlist("files")
        if not isinstance(data, str) or not all(isinstance(file, FormFile) for file in files):
            raise ServiceError(422, "请提供验证集合 data 和有效的图片文件")
        yield data, files


ImageForm = Annotated[tuple[str, list[FormFile]], Depends(_image_form)]
IMAGE_FORM_DOC = {"requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
    "type": "object", "required": ["data"], "properties": {
        "data": {"type": "string"}, "files": {"type": "array", "items": {"type": "string", "format": "binary"}},
    },
}}}}}


@router.post("/val-prompt-sets/image", status_code=201, openapi_extra=IMAGE_FORM_DOC)
def create_image_set(training: Training, form: ImageForm):
    return _save_image_set(training, *form)


@router.put("/val-prompt-sets/{set_id}/image", openapi_extra=IMAGE_FORM_DOC)
def update_image_set(set_id: str, training: Training, form: ImageForm):
    return _save_image_set(training, *form, set_id=set_id)


@router.post("/val-prompt-sets", status_code=201)
def create_val_prompt_set(body: ValPromptSetRequest, training: Training) -> dict[str, Any]:
    try:
        created = training.val_prompt_sets.create(
            name=body.name.strip(),
            description=body.description.strip(),
            items=[item.model_dump() for item in body.items],
        )
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, f"验证词集合名称已存在：{body.name}") from exc
    return _prompt_set_response(created)


@router.put("/val-prompt-sets/{set_id}")
def update_val_prompt_set(set_id: str, body: ValPromptSetRequest, training: Training) -> dict[str, Any]:
    try:
        updated = training.val_prompt_sets.update(
            set_id=set_id,
            name=body.name.strip(),
            description=body.description.strip(),
            items=[item.model_dump(exclude_unset=True) for item in body.items],
        )
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, f"验证词集合名称已存在：{body.name}") from exc
    if not updated:
        raise ServiceError.not_found("验证词集合")
    return _prompt_set_response(updated)


@router.patch("/val-prompt-sets/{set_id}/items")
def upsert_val_prompt_items(set_id: str, body: ValPromptItemsRequest, training: Training) -> dict[str, Any]:
    try:
        updated = training.val_prompt_sets.upsert_items(set_id, body.items, expected_revision=body.revision)
    except ValPromptSetConflict as exc:
        raise ServiceError(409, "验证词集合已变更，请刷新后重试") from exc
    return _prompt_set_response(updated)


@router.delete("/val-prompt-sets/{set_id}")
def delete_val_prompt_set(set_id: str, training: Training) -> dict[str, bool]:
    if not training.val_prompt_sets.delete(set_id):
        raise ServiceError.not_found("验证词集合")
    return {"deleted": True}


# ---------------------------------------------------------------------------
# 6 & 7. Feature Caches (train_feature & val_prompt) & Precache Jobs
# ---------------------------------------------------------------------------


@router.get("/caches")
def list_feature_caches(
    training: Training, cache_type: str | None = None, include_evicted: bool = False
) -> dict[str, Any]:
    caches = training.feature_caches.list(cache_type=cache_type, include_evicted=include_evicted)
    for cache in caches:
        for item in cache.get("prompts_snapshot") or ():
            if not item.get("image_sha256s"):
                item["aspect_ratio"] = generation_sizes.snapshot_ratio(item)
            if item.get("seed") is not None:
                item["seed_text"] = str(item["seed"])
    return {"items": caches}


@router.delete("/caches/{cache_id}")
def delete_feature_cache(
    cache_id: str,
    training: Training,
    agent: TrainAgent,
) -> dict[str, Any]:
    with training.resource_lock:
        lora_eval_runs.protect_inputs(training, cache_id=cache_id)
        return _delete_feature_cache(cache_id, training, agent)


def _delete_feature_cache(
    cache_id: str,
    training: Training,
    agent: TrainAgent,
) -> dict[str, Any]:
    cache = training.feature_caches.get(cache_id)
    if not cache:
        raise ServiceError(404, "特征缓存不存在")

    active_precache, active_train = training.feature_caches.count_active_jobs(cache_id)
    if active_precache > 0 or active_train > 0:
        raise ServiceError(409, "该缓存正被运行中或排队中的任务使用，请先取消相关任务后再删除")

    synced_nodes = list(cache.get("synced_nodes") or [])
    if cache["cache_type"] == "train_feature" and not synced_nodes:
        # Unmerged shards have no synced_nodes yet. A disconnected Worker must
        # be reported as pending cleanup even if it hasn't sent its first heartbeat.
        jobs = training.precache_jobs.list(cache_id=cache_id)
        if jobs:
            synced_nodes = jobs[0]["target_nodes"]
    agent_res = agent.delete_cache(
        cache_id,
        cache_type=cache["cache_type"],
        target_nodes=synced_nodes,
    )
    failed_nodes: dict[str, str] = dict(agent_res.get("failed_nodes") or {})
    deleted_nodes: list[str] = list(agent_res.get("deleted_nodes") or [])
    total_freed = int(agent_res.get("total_freed_bytes") or 0)

    if failed_nodes:
        # Keep record visible with remaining uncleaned nodes so the user can retry once offline node returns
        remaining_nodes = sorted(set(failed_nodes.keys()))
        training.feature_caches.update_status(
            cache_id,
            status=cache["status"],
            synced_nodes=remaining_nodes,
        )
        return {
            "deleted": False,
            "partial": True,
            "mode": "partial",
            "cache_id": cache_id,
            "deleted_nodes": deleted_nodes,
            "failed_nodes": failed_nodes,
            "total_freed_bytes": total_freed,
            "results": agent_res.get("results") or [],
        }

    mode = training.feature_caches.delete(cache_id)
    if cache_id.startswith("vc2_"):
        record_evictions(training, agent_res.get("evicted_keys", []), utc_now_iso())
    return {
        "deleted": True,
        "partial": False,
        "mode": mode,
        "cache_id": cache_id,
        "deleted_nodes": deleted_nodes,
        "failed_nodes": {},
        "total_freed_bytes": total_freed,
        "results": agent_res.get("results") or [],
    }


def _refresh_precache_job(job: dict[str, Any], training: Training, agent: TrainAgent) -> dict[str, Any]:
    # A power loss can interrupt the final callback. Only poll live jobs and
    # legacy failures whose partial shards have never been counted.
    if job["status"] in ("queued", "running", "pausing") or (job["can_resume"] and not job["total_count"]):
        try:
            snapshot = agent.get_job(job["id"])
        except ServiceError:
            return job
        if training.precache_jobs.apply_state(job["id"], snapshot):
            return training.precache_jobs.get(job["id"]) or job
    return job


@router.get("/precache-jobs")
def list_precache_jobs(training: Training, agent: TrainAgent) -> dict[str, Any]:
    return {"items": [_refresh_precache_job(job, training, agent) for job in training.precache_jobs.list()]}


@router.post("/precache-jobs/{job_id}/pause", status_code=202)
def pause_precache_job(job_id: str, training: Training, agent: TrainAgent) -> dict[str, Any]:
    job = training.precache_jobs.get(job_id)
    if not job:
        raise ServiceError.not_found("预缓存任务")
    if not job["can_pause"]:
        raise ServiceError(409, "只能暂停正在编码的训练特征缓存任务")
    snapshot = agent.pause_precache_job(job_id)
    training.precache_jobs.apply_state(job_id, snapshot)
    return training.precache_jobs.get(job_id) or job


@router.post("/precache-jobs/{job_id}/resume", status_code=202)
def resume_precache_job(job_id: str, training: Training, agent: TrainAgent) -> dict[str, Any]:
    job = training.precache_jobs.get(job_id)
    if not job:
        raise ServiceError.not_found("预缓存任务")
    if not job["can_resume"]:
        job = _refresh_precache_job(job, training, agent)
    if not job["can_resume"]:
        raise ServiceError(409, "只能继续已暂停或失败的最新训练特征缓存任务")
    snapshot = agent.resume_precache_job(job_id)
    training.precache_jobs.apply_state(job_id, snapshot, resume=True)
    return training.precache_jobs.get(job_id) or job


@router.post("/caches/train", status_code=202)
def create_train_feature_cache(
    body: CreateTrainFeatureCacheRequest,
    training: Training,
    agent: TrainAgent,
    settings: AppSettings,
    exporter: DatasetExporter,
) -> dict[str, Any]:
    with training.resource_lock:
        return _create_train_feature_cache(body, training, agent, settings, exporter)


def _create_train_feature_cache(
    body: CreateTrainFeatureCacheRequest,
    training: Training,
    agent: TrainAgent,
    settings: AppSettings,
    exporter: DatasetExporter,
) -> dict[str, Any]:
    dataset = training.exported_datasets.get(body.dataset_id)
    if not dataset:
        raise ServiceError.not_found("导出数据集")
    model = training.local_models.get(body.model_id)
    if not model:
        raise ServiceError.not_found("本地模型")
    image = _resolve_trainer_image(training, body.backend_id, body.trainer_image_id)

    profile = resolve_profile(
        agent, model["model_profile_id"], body.backend_id, "precache_train", precision=body.text_encoder_precision,
        image=image,
    )
    if dataset["purpose"] == "preference":
        if "flow_dpo" not in profile.capabilities.objectives:
            raise ServiceError(422, f"{profile.id} 不支持偏好数据集，请使用普通图文数据集")
        if any(v["model_id"] != model["id"] or v["model_revision_sha256"] != model["revision_sha256"]
               for v in dataset["preference_versions"]):
            raise ServiceError(409, "RL 数据集与所选基模或版本不一致")
        exporter.verify_preference_pool(dataset)
    resolution = body.resolution_profile
    if profile.id == MOSS_PROFILE and "align_multiple" not in resolution.model_fields_set:
        resolution.align_multiple = profile.capabilities.resolution_multiple
    if resolution.align_multiple != profile.capabilities.resolution_multiple:
        raise ServiceError(422, f"{profile.id} 训练分辨率需要按 {profile.capabilities.resolution_multiple} 对齐")
    res_dict = resolution.model_dump()
    # HTTP and MCP clients may send only a preset name. Resolve it before hashing or dispatch.
    if (profile.id in (LEGACY.id, MOSS_PROFILE) and resolution.mode == "max_pixels"
            and "max_pixels" not in resolution.model_fields_set):
        for preset in profile.resolution_presets:
            if preset.get("name") == resolution.name and preset.get("mode") == "max_pixels":
                res_dict["max_pixels"] = preset["max_pixels"]
                break
    version = profile.capabilities.feature_version
    if version:
        if res_dict["mode"] == "fixed":
            if any(not n or n < 256 or n % res_dict["align_multiple"] for n in (res_dict["width"], res_dict["height"])):
                raise ServiceError(422, f"固定宽高应为不小于 256 的 {res_dict['align_multiple']} 倍数")
        elif (res_dict["width"] is not None or res_dict["height"] is not None
              or (res_dict["max_pixels"] or 0) < 65536):
            raise ServiceError(422, "动态分辨率需要至少 65536 像素，且不指定固定宽高")
    check_precache_image(agent, profile, image, "precache_train", body.target_nodes)
    feature_fields = {"feature_version": version} if version else {}
    cache_key = training_key(dataset, model, body.text_encoder_precision, res_dict, body.backend_id,
                             image["cache_schema_version"], version)

    existing = training.feature_caches.get_by_key(cache_key)
    if existing and existing["model_id"] != model["id"]:
        raise ServiceError(409, "已有训练缓存关联其他本地基座，请检查模型版本和内容摘要")
    if existing and existing["dataset_purpose"] != dataset["purpose"]:
        raise ServiceError(409, "已有缓存的数据集用途不匹配")
    if existing and existing["status"] == "ready":
        return {"reused": True, "feature_cache": existing, "precache_job": None}

    if existing:
        cache_id = existing["id"]
        previous = training.precache_jobs.list(cache_id=cache_id)
        if previous and previous[0]["can_resume"]:
            raise ServiceError(409, "该缓存已有可恢复的任务，请在预缓存任务列表中点击继续，保留已有进度")
        training.feature_caches.update_status(cache_id, status="building")
        cache = training.feature_caches.get(cache_id)
    else:
        cache_id = training_cache_id(resolution.name, cache_key)
        mount_dir = str(settings.train_work_root / "cache" / cache_id)
        cache = training.feature_caches.create(
            {
                "id": cache_id,
                "cache_type": "train_feature",
                "cache_key": cache_key,
                "dataset_id": dataset["id"],
                "model_id": model["id"],
                "backend_id": body.backend_id,
                "cache_schema_version": image["cache_schema_version"],
                "resolution_profile": resolution.name,
                "text_encoder_precision": body.text_encoder_precision,
                "mount_dir": mount_dir,
                "status": "building",
            }
        )

    job_id = make_id("precache")
    try:
        pjob = training.precache_jobs.create(
            {
                "id": job_id,
                "feature_cache_id": cache_id,
                "trainer_image_id": image["id"],
                "image_digest": image["image_digest"],
                "target_nodes": body.target_nodes,
                "total_count": dataset["sample_count"],
                "status": "queued",
                "current_stage": "P_QUEUED",
            }
        )
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, "该训练特征缓存已存在正在运行中的构建任务") from exc

    spec = {
        "job_id": job_id,
        "feature_cache_id": cache_id,
        "cache_type": "train_feature",
        **feature_fields,
        "backend_id": body.backend_id,
        "model_profile_id": model["model_profile_id"],
        "target_nodes": body.target_nodes,
        "dataset_id": dataset["id"],
        "dataset_manifest_sha256": dataset["manifest_sha256"],
        "model_id": model["id"],
        "model_revision_sha256": model["revision_sha256"],
        "text_encoder_precision": body.text_encoder_precision,
        "cache_schema_version": image["cache_schema_version"],
        "resolution_profile": res_dict,
        "trainer_image": {
            "id": image["id"],
            "image_ref": image["image_ref"],
            "expected_digest": image["image_digest"],
        },
        "callback_url": f"{settings.train_callback_base_url}/api/internal/training/events",
        "callback_token": settings.effective_train_agent_token,
    }
    try:
        snapshot = agent.submit_precache_job(spec)
        training.precache_jobs.apply_state(job_id, snapshot)
    except ServiceError as exc:
        training.precache_jobs.update(job_id, status="failed", error_code="AGENT_UNAVAILABLE", error_detail=str(exc))
        training.feature_caches.update_status(cache_id, status="failed")
        raise

    return {"reused": False, "feature_cache": cache, "precache_job": pjob}


@router.post("/caches/val", status_code=202)
def create_val_prompt_cache(
    body: CreateValPromptCacheRequest,
    training: Training,
    agent: TrainAgent,
    settings: AppSettings,
) -> dict[str, Any]:
    with training.resource_lock:
        return _create_val_prompt_cache(body, training, agent, settings)


def _create_val_prompt_cache(
    body: CreateValPromptCacheRequest,
    training: Training,
    agent: TrainAgent,
    settings: AppSettings,
) -> dict[str, Any]:
    model = training.local_models.get(body.model_id)
    if not model:
        raise ServiceError.not_found("本地模型")
    image = _resolve_trainer_image(training, body.backend_id, body.trainer_image_id)
    profile = resolve_profile(
        agent, model["model_profile_id"], body.backend_id, "precache_val", precision=body.text_encoder_precision,
        image=image,
    )
    image = check_precache_image(agent, profile, image, "precache_val", ["spark-0"])
    result, _, _ = resolve_manifest(
        training, agent, settings, set_id=body.val_prompt_set_id, model=model, image=image, profile=profile,
        precision=body.text_encoder_precision, reuse_only=body.reuse_only, sampling=body, trigger_word=body.trigger_word,
    )
    return result


# ---------------------------------------------------------------------------
# 8. Pure DiT Train Jobs (single stage per job)
# ---------------------------------------------------------------------------


def _sanitize_job_for_response(job: dict[str, Any] | None) -> dict[str, Any] | None:
    if not job:
        return job
    sanitized = dict(job)
    # decode_json_fields retains the raw DB column, including the callback token and host paths.
    sanitized.pop("spec_json", None)
    spec = sanitized.get("spec")
    if isinstance(spec, dict):
        spec_copy = dict(spec)
        spec_copy.pop("init_checkpoint_source_path", None)
        if isinstance(spec.get("preference"), dict):
            spec_copy["preference"] = {
                k: v for k, v in spec["preference"].items() if k != "reference_source_path"
            }
            weights = dict(spec.get("model_weights", {}))
            if weights.get("training_adapter"):
                weights["training_adapter"] = Path(weights["training_adapter"]).name
            spec_copy["model_weights"] = weights
        runtime = spec_copy.get("runtime")
        if isinstance(runtime, dict) and "callback_token" in runtime:
            runtime_copy = dict(runtime)
            runtime_copy.pop("callback_token", None)
            spec_copy["runtime"] = runtime_copy
        sanitized["spec"] = spec_copy
    return sanitized


@router.get("/training-adapters")
def list_training_adapters(training: Training, settings: AppSettings) -> dict[str, Any]:
    """Scan local model root & registered model directories for .safetensors Training Adapter files."""
    recommended_dir = settings.train_model_root / "training_adapters"
    seen: set[str] = set()
    items: list[dict[str, Any]] = []

    def _add_candidate(path: Path, source: str, model_id: str | None = None) -> None:
        if not path.is_file() or path.suffix.lower() != ".safetensors":
            return
        try:
            resolved = str(path.resolve())
        except OSError:
            resolved = str(path)
        if resolved in seen:
            return
        seen.add(resolved)
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        items.append(
            {
                "name": path.name,
                "path": resolved,
                "file_size_bytes": size,
                "source": source,
                "model_id": model_id,
            }
        )

    if recommended_dir.is_dir():
        for cand in sorted(recommended_dir.rglob("*.safetensors")):
            _add_candidate(cand, "training_adapters")

    for mdl in training.local_models.list():
        mid = str(mdl["id"])
        mount_files = Path(mdl["mount_dir"]) / "files"
        if (mount_files / "training_adapters").is_dir():
            for cand in sorted((mount_files / "training_adapters").rglob("*.safetensors")):
                _add_candidate(cand, f"model:{mdl['display_name']}", model_id=mid)
        if mount_files.is_dir():
            for cand in sorted(mount_files.glob("*adapter*.safetensors")):
                _add_candidate(cand, f"model:{mdl['display_name']}", model_id=mid)
        src_paths = mdl.get("source_paths") or {}
        raw_root = src_paths.get("root") if isinstance(src_paths, dict) else None
        if raw_root:
            src_root = Path(str(raw_root)).expanduser()
            if (src_root / "training_adapters").is_dir():
                for cand in sorted((src_root / "training_adapters").rglob("*.safetensors")):
                    _add_candidate(cand, f"source:{mdl['display_name']}", model_id=mid)
            if src_root.is_dir():
                for cand in sorted(src_root.glob("*adapter*.safetensors")):
                    _add_candidate(cand, f"source:{mdl['display_name']}", model_id=mid)

    return {
        "recommended_dir": str(recommended_dir),
        "items": items,
    }


@router.get("/jobs")
def list_train_jobs(
    training: Training,
    limit: int | None = Query(None, ge=1, le=100),
    offset: int = Query(0, ge=0, le=2**53 - 1),
) -> dict[str, Any]:
    # Existing clients omit limit and expect the complete list.
    page = training.train_jobs.list_page(limit=limit, offset=offset)
    return {**page, "items": [_sanitize_job_for_response(j) for j in page["items"]]}


@router.get("/jobs/{job_id}")
def get_train_job_detail(job_id: str, training: Training, settings: AppSettings) -> dict[str, Any]:
    job = training.train_jobs.get(job_id)
    if not job:
        raise ServiceError.not_found("训练任务")
    return {
        "job": _sanitize_job_for_response(job),
        "batch_plan": effective_batch_plan(settings.train_work_root, job),
        "metrics": training.train_metrics.list(job_id),
        "checkpoints": training.lora_checkpoints.list(job_id),
        "samples": training.lora_samples.list(job_id),
        "lora_assets": training.lora_assets.list_by_job(job_id),
    }


@router.delete("/jobs/{job_id}")
def delete_train_job(
    job_id: str,
    training: Training,
    agent: TrainAgent,
    lora_service: LoraAssets,
) -> dict[str, Any]:
    with training.resource_lock:
        lora_eval_runs.protect_inputs(training, job_id=job_id)
        return _delete_train_job(job_id, training, agent, lora_service)


def _delete_train_job(
    job_id: str,
    training: Training,
    agent: TrainAgent,
    lora_service: LoraAssets,
) -> dict[str, Any]:
    job = training.train_jobs.get(job_id)
    if not job:
        raise ServiceError.not_found("训练任务")
    if job["status"] in ("queued", "running"):
        raise ServiceError(409, "训练任务正在运行或排队中，请先早停/取消后再删除")

    # Check before asking the Agent to delete the job directory, not just at DB commit.
    training.lora_checkpoints.check_protection(job_id)
    checkpoints_count = len(training.lora_checkpoints.list(job_id))
    samples_count = len(training.lora_samples.list(job_id))
    image_ids = owned_images(training, job_id=job_id)
    work = lora_service.settings.train_work_root.resolve()
    protect_caption_sources(training, work, work / "jobs" / job_id, image_ids)

    # 1. Delete job artifacts (checkpoints, resume_states, samples, logs) across Master + Worker nodes
    agent_res = agent.delete_job(job_id, target_nodes=list(job.get("target_nodes") or []))
    failed_nodes: dict[str, str] = dict(agent_res.get("failed_nodes") or {})
    deleted_nodes: list[str] = list(agent_res.get("deleted_nodes") or [])
    master_failed = "spark-0" in failed_nodes
    if master_failed:
        raise ServiceError(500, f"主节点清理训练目录失败：{failed_nodes['spark-0']}")

    # 2. Cascade delete all formal LoRA assets published from this job (disk + ComfyUI links + DB)
    deleted_lora_assets, assets_freed = lora_service.delete_assets_for_job(job_id)

    # 3. Delete train_job DB record (cascades train_metrics, lora_checkpoints, lora_samples & callback logs)
    training.train_jobs.delete(job_id)

    archive_freed = purge_unreferenced(training, lora_service.settings.train_work_root, image_ids)
    total_freed = int(agent_res.get("total_freed_bytes") or 0) + assets_freed + archive_freed
    return {
        "deleted": True,
        "job_id": job_id,
        "deleted_lora_assets": deleted_lora_assets,
        "deleted_checkpoints_count": checkpoints_count,
        "deleted_samples_count": samples_count,
        "deleted_nodes": deleted_nodes,
        "failed_nodes": failed_nodes,
        "total_freed_bytes": total_freed,
    }


def _training_inputs(
    training: Training, train_cache_id: str, *, flow_dpo: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    train_cache = training.feature_caches.get(train_cache_id)
    if not train_cache or train_cache["cache_type"] != "train_feature":
        raise ServiceError(404, "指定的训练特征缓存不存在")
    if not flow_dpo and train_cache["dataset_purpose"] == "preference":
        raise ServiceError(409, "RL 缓存含有劣选图，不能用于普通 LoRA 训练")
    if train_cache["status"] != "ready":
        raise ServiceError(400, f"训练特征缓存尚未就绪（当前状态：{train_cache['status']}）")

    model = training.local_models.get(train_cache["model_id"])
    if not model:
        raise ServiceError(404, "缓存关联的本地基座模型不存在")
    return train_cache, model


@router.get("/batch-sizes", response_model_exclude_unset=True)
def get_batch_sizes(
    query: Annotated[TrainBatchQuery, Query()], training: Training, agent: TrainAgent, response: Response,
) -> TrainBatchSizes:
    response.headers["Cache-Control"] = "no-store"
    cache, model = _training_inputs(training, query.train_cache_id, flow_dpo=True)
    if cache["dataset_purpose"] == "preference" and model["model_profile_id"] != MOSS_PROFILE:
        raise ServiceError(409, "RL 缓存含有劣选图，不能用于普通 LoRA 训练")
    image = _resolve_trainer_image(training, query.backend_id, query.trainer_image_id)
    profile = resolve_profile(agent, model["model_profile_id"], query.backend_id, "train_dit", image=image)
    return batch_sizes(agent, query, cache, profile, image)


@router.get("/generation-image")
def check_generation_image(
    model_profile_id: Literal["qwen_image_21", "moss_image_base"], task: Literal["evaluation", "batch", "train_dit"],
    training: Training, agent: TrainAgent, response: Response,
    node_mode: Literal["single", "dual", "auto"] = "single", trainer_image_id: str | None = None,
) -> dict[str, str]:
    response.headers["Cache-Control"] = "no-store"
    image = _resolve_trainer_image(training, "diffsynth_studio", trainer_image_id)
    profile = resolve_profile(agent, model_profile_id, image["backend_id"], task, image=image)
    checked = generation_image(agent, profile, image, task, node_mode)
    return {k: checked[k] for k in ("image_digest", "encoder_image_digest", "cache_schema_version")}


@router.post("/jobs", status_code=202)
def create_train_job(
    body: CreateTrainJobRequest,
    training: Training,
    agent: TrainAgent,
    settings: AppSettings,
) -> dict[str, Any]:
    flow_dpo = body.training.get("objective") == "flow_dpo"
    # Serialize image selection and job registration with image removal.
    with training.resource_lock:
        return _submit_train_job(body, training, agent, settings, flow_dpo=flow_dpo)


def _submit_train_job(
    body: CreateTrainJobRequest, training: Training, agent: TrainAgent, settings: AppSettings, *, flow_dpo: bool,
) -> dict[str, Any]:
    train_cache, model = _training_inputs(training, body.train_cache_id, flow_dpo=flow_dpo)
    image = _resolve_trainer_image(training, body.backend_id, body.trainer_image_id)
    if (train_cache["backend_id"] != body.backend_id
            or train_cache["cache_schema_version"] != image["cache_schema_version"]):
        raise ServiceError(409, "训练特征缓存与所选后端或镜像缓存版本不匹配")
    profile = resolve_profile(
        agent, model["model_profile_id"], body.backend_id, "train_dit", precision=train_cache["text_encoder_precision"],
        image=image,
    )
    if "prompt_sizes" in body.validation:
        raise ServiceError(422, "逐条尺寸由验证词比例决定，请勿手动指定")
    explicit_size = bool({"width", "height"} & body.validation.keys())
    if "image_conditioning" in body.validation:
        raise ServiceError(422, "图像验证配置由所选缓存决定，请勿手动指定")
    val_cache = training.feature_caches.get(body.val_cache_id) if body.val_cache_id else None
    if body.val_cache_id:
        if not val_cache or val_cache["cache_type"] != "val_prompt":
            raise ServiceError(404, "指定的验证词缓存不存在")
        if val_cache["status"] != "ready":
            raise ServiceError(400, f"验证词缓存尚未就绪（当前状态：{val_cache['status']}）")
        if val_cache["model_id"] != model["id"]:
            raise ServiceError(400, "验证词缓存与训练特征缓存绑定的基座模型不一致")
        if (val_cache["backend_id"] != body.backend_id
                or val_cache["cache_schema_version"] != image["cache_schema_version"]):
            raise ServiceError(409, "验证词缓存与所选后端或镜像缓存版本不匹配")
        train_validation_inputs.apply_defaults(val_cache, body.validation)
    configure_training(profile, body)
    feature_binding = {}
    if profile.id in VERSIONED_PROFILES:
        if body.parent_job_id and not body.init_checkpoint_id:
            raise ServiceError(422, "子任务必须指定起步 Checkpoint")
        feature_binding = training_features(training, settings.train_work_root, train_cache, model, profile)
        image = qwen_training.checked_image(agent, body, train_cache, image, profile)
    preference = None
    if flow_dpo:
        preference, parent = preference_training.resolve(
            training, settings, body.preference_version_id, training.exported_datasets.get(train_cache["dataset_id"]),
            train_cache, model, image, checkpoint_id=body.init_checkpoint_id,
        )
        preference_training.configure(body, preference, parent)

    val_enabled = bool(body.validation.get("enabled", False))
    condition = None
    if val_cache:
        condition = train_validation_inputs.verify_cache(
            training, settings, agent, model, image, profile, val_cache, body.validation,
        )
        interval = body.training.get("eval_every_steps", 250)
        if condition and (type(interval) is not int or interval < 1):
            raise ServiceError(422, "图像验证需要有效的验证间隔")
    elif val_enabled:
        raise ServiceError(400, "开启中途验证出图时必须选择一份已就绪的验证词缓存")

    init_ckpt_sha256: str | None = None
    init_ckpt_source_path: str | None = None
    if body.init_checkpoint_id:
        ckpt = training.lora_checkpoints.get(body.init_checkpoint_id)
        if not ckpt:
            raise ServiceError(404, "指定的起步 Checkpoint 不存在")
        if ckpt["is_pruned"]:
            raise ServiceError(400, "指定的起步 Checkpoint 磁盘文件已被清理")
        parent_job = training.train_jobs.get(ckpt["job_id"])
        if (not parent_job or parent_job["model_id"] != model["id"]
                or parent_job["model_profile_id"] != profile.id
                or parent_job["backend_id"] != body.backend_id
                or (body.parent_job_id and body.parent_job_id != ckpt["job_id"])):
            raise ServiceError(409, "起步 Checkpoint 与所选基座、后端或父任务不匹配")
        if profile.id in VERSIONED_PROFILES:
            native_lora.check_checkpoint(
                settings.train_work_root, ckpt, parent_job, model["revision_sha256"],
                profile.capabilities.checkpoint_format, body.lora,
            )
            body.parent_job_id = ckpt["job_id"]
        init_ckpt_sha256 = ckpt["sha256"]
        init_ckpt_source_path = ckpt["file_path"]

    training_adapter_path: str | None = None
    raw_ta = (body.training_adapter or "").strip()
    if raw_ta:
        ta_file = Path(raw_ta).expanduser().resolve()
        if not ta_file.is_file():
            if flow_dpo:
                raise ServiceError(409, "父任务的 Training Adapter 不可用，请检查文件")
            raise ServiceError(404, f"指定的 Training Adapter 文件不存在：{ta_file}")
        if ta_file.suffix.lower() != ".safetensors":
            raise ServiceError(400, f"Training Adapter 必须是 .safetensors 文件：{ta_file.name}")
        training_adapter_path = str(ta_file)

    batch = body.training["micro_batch_size"]
    if profile.id not in VERSIONED_PROFILES and batch > 1:
        sizes = batch_sizes(agent, body, train_cache, profile, image)
        if batch not in sizes.micro_batch_sizes:
            if 0 < train_cache["item_count"] < batch * len(body.target_nodes):
                raise ServiceError(409, "训练缓存样本不足以让所有节点完成一次所选批量，请减少每机 Batch Size 或节点数。")
            raise ServiceError(409, sizes.reason or H3_BATCH_UNAVAILABLE)
        if profile.id == LEGACY.id and batch > 2 and train_cache["item_count"]:
            feature_binding["train_cache_item_count"] = train_cache["item_count"]
    job_id = make_id("train")
    output_dir = str(settings.train_work_root / "jobs" / job_id)

    tier = body.validation.pop("resolution_tier", None)
    sizes = {}
    if val_enabled and val_cache:
        body.validation["width"], body.validation["height"], sizes = generation_sizes.resolve_sizes(
            val_cache["prompts_snapshot"], body.validation["width"], body.validation["height"],
            tier, profile.capabilities.resolution_multiple, limit=8192, explicit_size=explicit_size,
        )
        if sizes:
            generation_sizes.require_mixed_sizes(agent)
    val_spec = {
        **body.validation,
        **({"prompt_sizes": sizes} if sizes else {}),
        **({"image_conditioning": condition} if condition else {}),
        "enabled": val_enabled and bool(body.val_cache_id),
        "parallel_generation": val_enabled and bool(body.validation.get("parallel_generation")),
        "val_cache_id": body.val_cache_id,
    }
    agent_spec = {
        "job_id": job_id,
        **feature_binding,
        "backend_id": body.backend_id,
        "model_profile_id": model["model_profile_id"],
        "target_nodes": body.target_nodes,
        "dataset_id": train_cache["dataset_id"],
        "train_cache_id": train_cache["id"],
        "init_checkpoint_id": body.init_checkpoint_id,
        "init_checkpoint_sha256": init_ckpt_sha256,
        "init_checkpoint_source_path": init_ckpt_source_path,
        "model_weights": {
            "model_id": model["id"],
            "precision": body.model_precision,
            "text_encoder_precision": train_cache["text_encoder_precision"],
            "training_adapter": training_adapter_path,
        },
        "lora": body.lora,
        "training": body.training,
        "validation": val_spec,
        "runtime": {
            "trainer_image": {
                "id": image["id"],
                "image_ref": image["image_ref"],
                "expected_digest": image["image_digest"],
            },
            "pg_timeout_seconds": body.pg_timeout_seconds,
            "progress_stall_timeout_seconds": body.progress_stall_timeout_seconds,
            "callback_url": f"{settings.train_callback_base_url}/api/internal/training/events",
            "callback_token": settings.effective_train_agent_token,
        },
        "retry_count": 0,
        "resume_mode": "none",
    }

    if preference is not None:
        agent_spec["preference"] = preference
    if profile is not LEGACY or condition:
        # Profile capability discovery also identifies agents supporting these additional fields.
        agent_spec.update(
            model_revision_sha256=model["revision_sha256"],
            train_cache_key=train_cache["cache_key"],
            cache_schema_version=train_cache["cache_schema_version"],
            upstream_commit=image["upstream_commit"],
        )
    saved_spec = dict(agent_spec)
    # Older H3 agents omit this field. Keep the base revision locally for future LoRA reuse.
    saved_spec["model_revision_sha256"] = model["revision_sha256"]
    if profile is not LEGACY:
        # Publication must use the source format, even if the default model or agent later changes.
        saved_spec["checkpoint_format"] = profile.capabilities.checkpoint_format
        saved_spec["comfyui_lora_format"] = None if profile.id == MOSS_PROFILE else profile.comfyui_lora_format
    if val_spec["enabled"] and train_validation_inputs.uses_rounds(val_spec):
        saved_spec["validation_prompts_sha256"] = generated_images.snapshot_digest(val_cache["prompts_snapshot"])
    job = training.train_jobs.create(
        {
            "id": job_id,
            "display_name": body.display_name.strip(),
            "model_id": model["id"],
            "model_profile_id": model["model_profile_id"],
            "backend_id": body.backend_id,
            "trainer_image_id": image["id"],
            "image_digest": image["image_digest"],
            "dataset_id": train_cache["dataset_id"],
            "train_cache_id": train_cache["id"],
            "val_cache_id": body.val_cache_id,
            "parent_job_id": body.parent_job_id,
            "init_checkpoint_id": body.init_checkpoint_id,
            "target_nodes": body.target_nodes,
            "spec": saved_spec,
            "output_dir": output_dir,
        }
    )
    training.feature_caches.touch(train_cache["id"])

    try:
        agent.submit_train_job(agent_spec)
    except ServiceError as exc:
        training.train_jobs.update(job_id, status="failed", error_code="AGENT_UNAVAILABLE", error_detail=str(exc))
        raise

    return _sanitize_job_for_response(job) or job


@router.post("/jobs/{job_id}/cancel")
def cancel_train_job(job_id: str, training: Training, agent: TrainAgent) -> dict[str, Any]:
    job = training.train_jobs.get(job_id)
    if not job:
        raise ServiceError.not_found("训练任务")
    agent.cancel_job(job_id)
    updated = training.train_jobs.update(job_id, status="cancelled", error_code="USER_CANCELLED")
    return _sanitize_job_for_response(updated or job) or job


@router.post("/jobs/{job_id}/resume", status_code=202)
def resume_train_job(
    job_id: str, body: ResumeTrainJobRequest, training: Training, agent: TrainAgent, lora_service: LoraAssets
) -> dict[str, Any]:
    with training.resource_lock:
        return _resume_train_job(job_id, body, training, agent, lora_service)


def _resume_train_job(
    job_id: str, body: ResumeTrainJobRequest, training: Training, agent: TrainAgent, lora_service: LoraAssets
) -> dict[str, Any]:
    job = training.train_jobs.get(job_id)
    if not job:
        raise ServiceError.not_found("训练任务")
    if job["status"] in ("queued", "running"):
        raise ServiceError(409, "训练任务正在运行中，无法发起续训")

    versioned = job["model_profile_id"] in VERSIONED_PROFILES
    if versioned:
        if body.resume_mode == "weights_only" and not body.weights_fallback_checkpoint_id:
            raise ServiceError(400, "热启动必须明确选择一份原生 Checkpoint")
        cache, model = _training_inputs(
            training, job["train_cache_id"], flow_dpo=job["spec"]["training"].get("objective") == "flow_dpo",
        )
        qwen_training.validate_resume(training, lora_service.settings, agent, job, cache, model)
    else:
        check_resume_batch(agent, job["spec"])
        train_validation_inputs.check_h3_resume(training, lora_service.settings, agent, job)
    flow_dpo = preference_training.validate_resume(training, lora_service.settings, job)
    policy = None
    payload = {"resume_mode": body.resume_mode, "weights_fallback_checkpoint_path": None}
    resume_step: int | None = None
    if body.resume_mode == "exact_state":
        if (versioned or flow_dpo) and body.weights_fallback_checkpoint_id is not None:
            raise ServiceError(400, "精确续训不能同时指定热启动权重")
        if job.get("latest_resume_step") is None or not job.get("latest_resume_state_dir"):
            raise ServiceError(400, "该任务尚无完整故障恢复快照，请改用 weights_only 热启动")
        resume_step = int(job["latest_resume_step"])
        if versioned:
            qwen_training.check_snapshot(lora_service.settings.train_work_root, job)
        if flow_dpo or job["spec"].get("checkpoint_format"):
            payload["expected_resume_step"] = resume_step
        training.lora_checkpoints.check_protection(job_id, resume_step)
        lora_service.restore_publication_markers(job_id)
    else:
        # In-place weights-only training starts from step zero and reuses the same filenames.
        training.lora_checkpoints.check_protection(job_id)
        if flow_dpo:
            if not body.weights_fallback_checkpoint_id:
                raise ServiceError(400, "请选择本次 DPO 任务的策略 Checkpoint")
            policy = preference_training.verified_checkpoint(
                training, lora_service.settings, body.weights_fallback_checkpoint_id, job_id,
            )
            if versioned:
                native_lora.check_checkpoint(
                    lora_service.settings.train_work_root, policy, job, job["spec"]["model_revision_sha256"],
                    job["spec"]["checkpoint_format"], job["spec"]["lora"],
                )
            payload.update(
                weights_fallback_checkpoint_path=policy["file_path"],
                weights_fallback_checkpoint_id=policy["id"],
                weights_fallback_checkpoint_sha256=policy["sha256"],
            )
        elif body.weights_fallback_checkpoint_id:
            ckpt = training.lora_checkpoints.get(body.weights_fallback_checkpoint_id)
            if not ckpt or ckpt["is_pruned"]:
                raise ServiceError(400, "指定的热启动 Checkpoint 不可用")
            source = training.train_jobs.get(ckpt["job_id"])
            if not source or any(source[k] != job[k] for k in ("model_id", "model_profile_id", "backend_id")):
                raise ServiceError(409, "热启动 Checkpoint 与所选基座或后端不匹配")
            if job["spec"].get("checkpoint_format"):
                if versioned:
                    native_lora.check_checkpoint(
                        lora_service.settings.train_work_root, ckpt, source, job["spec"]["model_revision_sha256"],
                        job["spec"]["checkpoint_format"], job["spec"]["lora"],
                    )
                # Old H3 agents only understand the path. New agents bind all three
                # together so a restart cannot accidentally reuse the parent's ID.
                path = checkpoint_file(lora_service.settings.train_work_root, ckpt)
                if (not path.is_file() or not ckpt["sha256"] or path.stat().st_size != ckpt["file_size_bytes"]
                        or source["spec"].get("checkpoint_format", job["spec"]["checkpoint_format"])
                        != job["spec"]["checkpoint_format"]):
                    raise ServiceError(409, "热启动 Checkpoint 文件或格式与训练任务不匹配")
                policy = ckpt
                payload.update(
                    weights_fallback_checkpoint_id=ckpt["id"],
                    weights_fallback_checkpoint_sha256=ckpt["sha256"],
                )
            payload["weights_fallback_checkpoint_path"] = ckpt["file_path"]

    agent.resume_job(job_id, payload)
    # Don't discard metrics or sample records if the Agent refused a protected resume.
    if resume_step is not None:
        training.train_metrics.prune_job_tail_after_step(job_id, resume_step)
    elif policy is not None or train_validation_inputs.uses_rounds(job["spec"].get("validation", {})):
        restarted = training.train_jobs.restart_validation_training(job_id, policy=policy)
        return _sanitize_job_for_response(restarted or job) or {}
    updated = training.train_jobs.update(
        job_id,
        status="queued",
        current_stage="T_QUEUED",
        retry_count=int(job["retry_count"]) + 1,
        exact_resume_step=resume_step if versioned else None,
        error_code=None,
        error_detail=None,
    )
    return _sanitize_job_for_response(updated or job) or job


# ---------------------------------------------------------------------------
# Internal Callback Receiver (Master Agent -> Labeling Server)
# ---------------------------------------------------------------------------


@internal_router.post("/events")
def receive_training_event(body: InternalCallbackEnvelope, training: Training) -> dict[str, Any]:
    payload = body.payload
    if body.job_id.startswith("eval_"):
        applied = lora_eval_runs.apply_state(
            training, body.job_id, {**payload, "seq": body.seq, "run_token": body.run_token}, event=body.type
        )
        return {"accepted": True, "duplicate": not applied}
    if training.precache_jobs.get(body.job_id):
        state: dict[str, Any] = {}
        if body.type == "stage_changed":
            state = {"status": "running", "current_stage": payload["to_stage"]}
        elif body.type == "precache_progress":
            # Initial shard counts arrive during P_CHECKING, before encoding can be paused.
            state = {**payload, "status": "running"}
        elif body.type == "feature_cache_ready":
            state = {"cache_result": payload}
        elif body.type == "job_finished":
            state = payload
        applied = training.precache_jobs.apply_state(
            body.job_id, {**state, "run_token": body.run_token, "seq": body.seq}, event_type=body.type
        )
        return {"accepted": True, "duplicate": not applied}

    tjob = training.train_jobs.get(body.job_id)
    if tjob and train_validation_inputs.uses_rounds(tjob["spec"].get("validation", {})):
        if body.run_token != f"{body.job_id}:r{tjob['retry_count']}" or tjob["status"] not in ("queued", "running"):
            return {"accepted": True, "duplicate": True}
        if body.type == "validation_samples":
            # An old manifest discovered on disk has no authority to reassign a preallocated ID.
            return {"accepted": True, "duplicate": True}
    if body.type == "validation_samples":
        images = payload.get("images") or []
        if not isinstance(images, list):
            raise ServiceError(400, "采样图片列表格式错误")
        result = training.lora_samples.upsert(
            body.job_id, int(payload.get("step", 0)), images, checkpoint_id=payload.get("checkpoint_id"),
            callback=(body.run_token, body.seq), manifest=payload.get("created_at"),
        )
        return {"accepted": True, "duplicate": result is None}

    # Guaranteed idempotency via (job_id, run_token, seq) primary key
    is_new = training.training_callback_events.record(body.job_id, body.run_token, body.seq, body.type)
    if not is_new:
        return {"accepted": True, "duplicate": True}

    if body.type == "stage_changed" and tjob is not None:
        to_stage = str(payload.get("to_stage") or "")
        training.train_jobs.update(body.job_id, status="running", current_stage=to_stage)

    elif body.type == "metric_batch" and tjob is not None:
        points = payload.get("points")
        if isinstance(points, list) and points:
            training.train_metrics.upsert(body.job_id, points, total_steps=payload.get("total_steps"))
        elif "step" in payload:
            # Backwards-tolerant fallback for single-point payloads
            training.train_metrics.upsert(body.job_id, [payload], total_steps=payload.get("total_steps"))

    elif body.type == "checkpoint_saved" and tjob is not None:
        training.lora_checkpoints.upsert(body.job_id, payload)

    elif body.type == "resume_state_saved" and tjob is not None:
        state_dir = str(payload.get("state_dir") or "")
        full_dir = str(Path(tjob["output_dir"]) / "resume_states" / state_dir) if state_dir else ""
        training.train_jobs.update(
            body.job_id,
            latest_resume_state_dir=full_dir or None,
            latest_resume_step=int(payload["step"]) if "step" in payload else None,
        )

    elif body.type == "job_finished" and tjob is not None:
        final_status = str(payload.get("status") or "failed")
        err_code = payload.get("error_code")
        err_detail = payload.get("error_detail")
        training.train_jobs.update(
            body.job_id,
            status=final_status,
            current_stage="T_SUCCEEDED" if final_status == "succeeded" else tjob["current_stage"],
            error_code=err_code,
            error_detail=err_detail,
        )

    return {"accepted": True, "duplicate": False}
