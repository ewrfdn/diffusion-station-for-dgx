from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..models import evaluations, generation
from ..models.prompt_cache import record_evictions
from ..models.training import make_id, utc_now_iso
from ..models.val_prompts import ValPromptSetRequest
from ..services.dataset_export import DEFAULT_REFUSAL_PHRASES, ExportFilterRules
from ..services.errors import ServiceError
from ..services.generation import owned_images, purge_unreferenced
from ..services.prompt_cache import resolve_manifest
from .dependencies import (
    AppSettings,
    DatasetExporter,
    LocalModels,
    LoraAssets,
    TrainAgent,
    TrainingRepo,
    require_auth,
    require_internal_training_auth,
)

router = APIRouter(prefix="/training", tags=["training"], dependencies=[Depends(require_auth)])
internal_router = APIRouter(
    prefix="/internal/training",
    tags=["internal-training"],
    dependencies=[Depends(require_internal_training_auth)],
)


# ---------------------------------------------------------------------------
# Request Schemas
# ---------------------------------------------------------------------------


class RegisterModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Annotated[str, Field(min_length=1, max_length=120)]
    model_profile_id: Annotated[str, Field(min_length=1, max_length=80)] = "minimax_h3_image"
    bind_mode: Literal["bundle_dir", "component_assembly"] = "bundle_dir"
    source_paths: dict[str, str]
    compute_file_hashes: bool = True


class RenameModelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Annotated[str, Field(min_length=1, max_length=120)]


class RegisterImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    backend_id: Annotated[str, Field(min_length=1, max_length=80)] = "diffsynth_studio"
    image_ref: Annotated[str, Field(min_length=1, max_length=256)]
    image_digest: Annotated[str, Field(min_length=1, max_length=128)]
    upstream_commit: str = ""
    contract_version: str = "v1"
    cache_schema_version: str = "v1"
    synced_nodes: list[str] = Field(default_factory=lambda: ["spark-0"])
    is_default: bool = False
    notes: str = ""


class UpdateImageStatusRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["active", "deprecated"]


class DatasetFilterInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trigger_word: str = ""
    min_caption_chars: int = Field(default=8, ge=1, le=500)
    max_caption_chars: int = Field(default=4000, ge=32, le=20000)
    blacklist_words: list[str] = Field(default_factory=list)
    refusal_phrases: list[str] = Field(default_factory=lambda: list(DEFAULT_REFUSAL_PHRASES))
    min_width: int = Field(default=256, ge=64)
    min_height: int = Field(default=256, ge=64)

    def to_rules(self) -> ExportFilterRules:
        return ExportFilterRules(
            trigger_word=self.trigger_word,
            min_caption_chars=self.min_caption_chars,
            max_caption_chars=self.max_caption_chars,
            blacklist_words=tuple(w for w in self.blacklist_words if w.strip()),
            refusal_phrases=tuple(p for p in self.refusal_phrases if p.strip()),
            min_width=self.min_width,
            min_height=self.min_height,
        )


class DatasetPreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection_ids: list[str] = Field(default_factory=list)
    source_task_ids: list[str] = Field(default_factory=list)
    source_dirs: list[str] = Field(default_factory=list)
    filter_rules: DatasetFilterInput = Field(default_factory=DatasetFilterInput)


class DatasetExportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Annotated[str, Field(min_length=1, max_length=120)]
    preview_snapshot_id: str | None = None
    collection_ids: list[str] = Field(default_factory=list)
    source_task_ids: list[str] = Field(default_factory=list)
    source_dirs: list[str] = Field(default_factory=list)
    filter_rules: DatasetFilterInput = Field(default_factory=DatasetFilterInput)
    target_shard_mb: int = Field(default=768, ge=1, le=4096)


class ResolutionProfileInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=64)
    mode: Literal["max_pixels", "fixed"] = "max_pixels"
    max_pixels: int | None = 921600
    width: int | None = None
    height: int | None = None
    align_multiple: int = 32


class CreateTrainFeatureCacheRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    model_id: str
    backend_id: str = "diffsynth_studio"
    trainer_image_id: str | None = None
    target_nodes: list[str] = Field(default_factory=lambda: ["spark-0", "spark-1"])
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"
    resolution_profile: ResolutionProfileInput


class CreateValPromptCacheRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    val_prompt_set_id: str
    reuse_only: bool = False
    model_id: str
    backend_id: str = "diffsynth_studio"
    trainer_image_id: str | None = None
    text_encoder_precision: Literal["bf16", "fp8", "int8"] = "bf16"


class CreateTrainJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    display_name: Annotated[str, Field(min_length=1, max_length=160)]
    train_cache_id: str
    val_cache_id: str | None = None
    backend_id: str = "diffsynth_studio"
    trainer_image_id: str | None = None
    target_nodes: list[str] = Field(default_factory=lambda: ["spark-0", "spark-1"])
    parent_job_id: str | None = None
    init_checkpoint_id: str | None = None
    model_precision: Literal["bf16", "fp8"] = "bf16"
    training_adapter: str | None = None
    lora: dict[str, Any] = Field(
        default_factory=lambda: {
            "rank": 64,
            "alpha": 32,
            "target_modules": ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"],
            "extra_exclude": ["adaln_proj"],
        }
    )
    training: dict[str, Any] = Field(
        default_factory=lambda: {
            "epochs": 2,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 8,
            "learning_rate": 4e-5,
            "lr_scheduler": "cosine",
            "timestep_weighting": "pdd_balanced",
            "training_adapter_strength": 1.0,
            "warmup_ratio": 0.05,
            "optimizer": "adamw8bit",
            "weight_decay": 0.01,
            "caption_dropout": 0.08,
            "save_every_steps": 250,
            "eval_every_steps": 250,
            "keep_last_snapshots": 2,
        }
    )
    validation: dict[str, Any] = Field(
        default_factory=lambda: {
            "enabled": True,
            "steps": 6,
            "cfg_scale": 1.0,
            "width": 1920,
            "height": 1088,
            "eval_at_step_zero": True,
            "parallel_generation": False,
        }
    )
    pg_timeout_seconds: int = Field(default=1800, ge=60, le=7200)
    # Rank 0 publishes validation progress only after the whole batch is rendered.
    progress_stall_timeout_seconds: int = Field(default=2400, ge=120, le=14400)

    @model_validator(mode="after")
    def keep_single_node_timeouts(self) -> CreateTrainJobRequest:
        parallel = self.validation.get("parallel_generation", False)
        if type(parallel) is not bool:
            raise ValueError("parallel_generation 必须是布尔值")
        if parallel and (
            self.validation.get("steps", 6) != 6 or self.validation.get("cfg_scale", 1.0) != 1
            or any(type(n) is not int or n < 256 or n > 8192 for n in (
                self.validation.get("width", 1920), self.validation.get("height", 1088)
            ))
            or type(self.training.get("eval_every_steps", 250)) is not int
            or self.training.get("eval_every_steps", 250) < 1
        ):
            raise ValueError("并行验证需要有效的尺寸、间隔和 H3 六步 CFG 1 参数")
        if len(self.target_nodes) == 1:
            if "pg_timeout_seconds" not in self.model_fields_set:
                self.pg_timeout_seconds = 600
            if "progress_stall_timeout_seconds" not in self.model_fields_set:
                self.progress_stall_timeout_seconds = 1200
        return self


class ResumeTrainJobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resume_mode: Literal["exact_state", "weights_only"] = "exact_state"
    weights_fallback_checkpoint_id: str | None = None


class InternalCallbackEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")

    event_id: str
    seq: int
    job_id: str
    run_token: str
    timestamp: str
    type: str
    payload: dict[str, Any]


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _compute_cache_key(parts: dict[str, Any]) -> str:
    blob = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _resolve_trainer_image(repo: TrainingRepo, backend_id: str, trainer_image_id: str | None) -> dict[str, Any]:
    if trainer_image_id:
        img = repo.get_trainer_image(trainer_image_id)
        if not img or img.get("deleted_at"):
            raise ServiceError(404, f"训练镜像不存在：{trainer_image_id}")
        return img
    img = repo.get_default_trainer_image(backend_id)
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
def list_local_models(repo: TrainingRepo) -> dict[str, Any]:
    return {"items": repo.list_local_models()}


@router.post("/models", status_code=201)
def register_local_model(body: RegisterModelRequest, service: LocalModels) -> dict[str, Any]:
    return service.register_model(
        display_name=body.display_name.strip(),
        model_profile_id=body.model_profile_id,
        bind_mode=body.bind_mode,
        source_paths=body.source_paths,
        compute_file_hashes=body.compute_file_hashes,
    )


@router.patch("/models/{model_id}")
def rename_local_model(model_id: str, body: RenameModelRequest, repo: TrainingRepo) -> dict[str, Any]:
    updated = repo.update_local_model_name(model_id, body.display_name.strip())
    if not updated:
        raise ServiceError(404, "本地模型不存在")
    return updated


@router.delete("/models/{model_id}")
def delete_local_model(model_id: str, service: LocalModels) -> dict[str, bool]:
    service.delete_model(model_id)
    return {"deleted": True}


# ---------------------------------------------------------------------------
# 2. Trainer Images
# ---------------------------------------------------------------------------


@router.get("/images")
def list_trainer_images(repo: TrainingRepo, backend_id: str | None = None) -> dict[str, Any]:
    return {"items": repo.list_trainer_images(backend_id=backend_id)}


@router.post("/images", status_code=201)
def register_trainer_image(body: RegisterImageRequest, repo: TrainingRepo) -> dict[str, Any]:
    if body.image_ref.strip().endswith(":latest"):
        raise ServiceError(400, "生产镜像严禁使用 :latest 标签，请使用显式不可变版本 Tag")
    try:
        return repo.create_trainer_image(body.model_dump())
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, f"镜像地址已存在：{body.image_ref}") from exc


@router.post("/images/{image_id}/default")
def set_default_trainer_image(image_id: str, repo: TrainingRepo) -> dict[str, Any]:
    updated = repo.set_default_trainer_image(image_id)
    if not updated:
        raise ServiceError(404, "镜像版本不存在")
    return updated


@router.patch("/images/{image_id}")
def update_trainer_image_status(image_id: str, body: UpdateImageStatusRequest, repo: TrainingRepo) -> dict[str, Any]:
    updated = repo.update_trainer_image_status(image_id, body.status)
    if not updated:
        raise ServiceError(404, "镜像版本不存在")
    return updated


@router.delete("/images/{image_id}")
def delete_trainer_image(
    image_id: str,
    repo: TrainingRepo,
    agent: TrainAgent,
    delete_from_registry: bool = True,
    run_gc: bool = True,
) -> dict[str, Any]:
    with repo.resource_lock:
        evaluations.protect_inputs(repo, image_id=image_id)
        return _delete_trainer_image(image_id, repo, agent, delete_from_registry, run_gc)


def _delete_trainer_image(
    image_id: str,
    repo: TrainingRepo,
    agent: TrainAgent,
    delete_from_registry: bool = True,
    run_gc: bool = True,
) -> dict[str, Any]:
    img = repo.get_trainer_image(image_id)
    if not img or img.get("deleted_at"):
        raise ServiceError(404, "镜像版本不存在")
    if img.get("is_default"):
        raise ServiceError(409, "当前默认生产镜像不可删除，请先将其他版本设为默认后再删除")

    active_precache, active_train = repo.count_active_jobs_using_image(image_id)
    if active_precache > 0 or active_train > 0:
        raise ServiceError(409, "该镜像仍有未完成的任务，请先处理关联任务（包括已暂停的缓存任务）")

    shared_digest_count = repo.count_other_images_with_digest(img.get("image_digest") or "", image_id)
    should_delete_registry = bool(delete_from_registry) and shared_digest_count == 0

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

    mode = repo.delete_trainer_image(image_id)
    return {
        "deleted": True,
        "mode": mode,
        "image_id": image_id,
        "image_ref": img["image_ref"],
        "image_digest": img["image_digest"],
        "registry_deleted": registry_deleted,
        "registry_status": "skipped_shared_digest" if (delete_from_registry and shared_digest_count > 0) else registry_status,
        "gc_ran": bool(agent_res.get("gc_ran", False)),
        "deleted_nodes": list(agent_res.get("deleted_nodes") or []),
        "failed_nodes": dict(agent_res.get("failed_nodes") or {}),
    }


# ---------------------------------------------------------------------------
# 3. Exported Datasets (Caption Collections + WebDataset .tar Shards)
# ---------------------------------------------------------------------------


@router.get("/datasets")
def list_exported_datasets(repo: TrainingRepo) -> dict[str, Any]:
    return {"items": repo.list_exported_datasets()}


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


# ---------------------------------------------------------------------------
# 4 & 5. Validation Prompt Sets & Items
# ---------------------------------------------------------------------------


@router.get("/val-prompt-sets")
def list_val_prompt_sets(repo: TrainingRepo) -> dict[str, Any]:
    sets = repo.list_val_prompt_sets()
    for group in sets:
        for item in group["items"]:
            item["seed_text"] = str(item["seed"])
    return {"items": sets}


@router.post("/val-prompt-sets", status_code=201)
def create_val_prompt_set(body: ValPromptSetRequest, repo: TrainingRepo) -> dict[str, Any]:
    try:
        return repo.create_val_prompt_set(
            name=body.name.strip(),
            description=body.description.strip(),
            items=[item.model_dump() for item in body.items],
        )
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, f"验证词集合名称已存在：{body.name}") from exc


@router.put("/val-prompt-sets/{set_id}")
def update_val_prompt_set(set_id: str, body: ValPromptSetRequest, repo: TrainingRepo) -> dict[str, Any]:
    try:
        updated = repo.update_val_prompt_set(
            set_id=set_id,
            name=body.name.strip(),
            description=body.description.strip(),
            items=[item.model_dump() for item in body.items],
        )
    except sqlite3.IntegrityError as exc:
        raise ServiceError(409, f"验证词集合名称已存在：{body.name}") from exc
    if not updated:
        raise ServiceError(404, "验证词集合不存在")
    return updated


@router.delete("/val-prompt-sets/{set_id}")
def delete_val_prompt_set(set_id: str, repo: TrainingRepo) -> dict[str, bool]:
    if not repo.delete_val_prompt_set(set_id):
        raise ServiceError(404, "验证词集合不存在")
    return {"deleted": True}


# ---------------------------------------------------------------------------
# 6 & 7. Feature Caches (train_feature & val_prompt) & Precache Jobs
# ---------------------------------------------------------------------------


@router.get("/caches")
def list_feature_caches(
    repo: TrainingRepo, cache_type: str | None = None, include_evicted: bool = False
) -> dict[str, Any]:
    caches = repo.list_feature_caches(cache_type=cache_type, include_evicted=include_evicted)
    for cache in caches:
        for item in cache.get("prompts_snapshot") or ():
            if item.get("seed") is not None:
                item["seed_text"] = str(item["seed"])
    return {"items": caches}


@router.delete("/caches/{cache_id}")
def delete_feature_cache(
    cache_id: str,
    repo: TrainingRepo,
    agent: TrainAgent,
) -> dict[str, Any]:
    with repo.resource_lock:
        evaluations.protect_inputs(repo, cache_id=cache_id)
        return _delete_feature_cache(cache_id, repo, agent)


def _delete_feature_cache(
    cache_id: str,
    repo: TrainingRepo,
    agent: TrainAgent,
) -> dict[str, Any]:
    cache = repo.get_feature_cache(cache_id)
    if not cache:
        raise ServiceError(404, "特征缓存不存在")

    active_precache, active_train = repo.count_active_jobs_using_cache(cache_id)
    if active_precache > 0 or active_train > 0:
        raise ServiceError(409, "该缓存正被运行中或排队中的任务使用，请先取消相关任务后再删除")

    synced_nodes = list(cache.get("synced_nodes") or [])
    if cache["cache_type"] == "train_feature" and not synced_nodes:
        # Unmerged shards have no synced_nodes yet. A disconnected Worker must
        # be reported as pending cleanup even if it hasn't sent its first heartbeat.
        jobs = repo.list_precache_jobs(cache_id=cache_id)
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
        repo.update_feature_cache_status(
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

    mode = repo.delete_feature_cache(cache_id)
    if cache_id.startswith("vc2_"):
        record_evictions(repo, agent_res.get("evicted_keys", []), utc_now_iso())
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


def _refresh_precache_job(job: dict[str, Any], repo: TrainingRepo, agent: TrainAgent) -> dict[str, Any]:
    # A power loss can interrupt the final callback. Only poll live jobs and
    # legacy failures whose partial shards have never been counted.
    if job["status"] in ("queued", "running", "pausing") or (job["can_resume"] and not job["total_count"]):
        try:
            snapshot = agent.get_job(job["id"])
        except ServiceError:
            return job
        if repo.apply_precache_state(job["id"], snapshot):
            return repo.get_precache_job(job["id"]) or job
    return job


@router.get("/precache-jobs")
def list_precache_jobs(repo: TrainingRepo, agent: TrainAgent) -> dict[str, Any]:
    return {"items": [_refresh_precache_job(job, repo, agent) for job in repo.list_precache_jobs()]}


@router.post("/precache-jobs/{job_id}/pause", status_code=202)
def pause_precache_job(job_id: str, repo: TrainingRepo, agent: TrainAgent) -> dict[str, Any]:
    job = repo.get_precache_job(job_id)
    if not job:
        raise ServiceError(404, "预缓存任务不存在")
    if not job["can_pause"]:
        raise ServiceError(409, "只能暂停正在编码的训练特征缓存任务")
    snapshot = agent.pause_precache_job(job_id)
    repo.apply_precache_state(job_id, snapshot)
    return repo.get_precache_job(job_id) or job


@router.post("/precache-jobs/{job_id}/resume", status_code=202)
def resume_precache_job(job_id: str, repo: TrainingRepo, agent: TrainAgent) -> dict[str, Any]:
    job = repo.get_precache_job(job_id)
    if not job:
        raise ServiceError(404, "预缓存任务不存在")
    if not job["can_resume"]:
        job = _refresh_precache_job(job, repo, agent)
    if not job["can_resume"]:
        raise ServiceError(409, "只能继续已暂停或失败的最新训练特征缓存任务")
    snapshot = agent.resume_precache_job(job_id)
    repo.apply_precache_state(job_id, snapshot, resume=True)
    return repo.get_precache_job(job_id) or job


@router.post("/caches/train", status_code=202)
def create_train_feature_cache(
    body: CreateTrainFeatureCacheRequest,
    repo: TrainingRepo,
    agent: TrainAgent,
    settings: AppSettings,
) -> dict[str, Any]:
    dataset = repo.get_exported_dataset(body.dataset_id)
    if not dataset:
        raise ServiceError(404, "导出数据集不存在")
    model = repo.get_local_model(body.model_id)
    if not model:
        raise ServiceError(404, "本地模型不存在")
    image = _resolve_trainer_image(repo, body.backend_id, body.trainer_image_id)

    res_dict = body.resolution_profile.model_dump()
    cache_key = _compute_cache_key(
        {
            "cache_type": "train_feature",
            "dataset_manifest_sha256": dataset["manifest_sha256"],
            "model_revision_sha256": model["revision_sha256"],
            "model_profile_id": model["model_profile_id"],
            "text_encoder_precision": body.text_encoder_precision,
            "resolution_profile": res_dict,
            "backend_id": body.backend_id,
            "cache_schema_version": image["cache_schema_version"],
        }
    )

    existing = repo.get_feature_cache_by_key(cache_key)
    if existing and existing["status"] == "ready":
        return {"reused": True, "feature_cache": existing, "precache_job": None}

    if existing:
        cache_id = existing["id"]
        previous = repo.list_precache_jobs(cache_id=cache_id)
        if previous and previous[0]["can_resume"]:
            raise ServiceError(409, "该缓存已有可恢复的任务，请在预缓存任务列表中点击继续，保留已有进度")
        repo.update_feature_cache_status(cache_id, status="building")
        cache = repo.get_feature_cache(cache_id)
    else:
        cache_id = f"fc_{body.resolution_profile.name}_{cache_key[:8]}"
        mount_dir = str(settings.train_work_root / "cache" / cache_id)
        cache = repo.create_feature_cache(
            {
                "id": cache_id,
                "cache_type": "train_feature",
                "cache_key": cache_key,
                "dataset_id": dataset["id"],
                "model_id": model["id"],
                "backend_id": body.backend_id,
                "cache_schema_version": image["cache_schema_version"],
                "resolution_profile": body.resolution_profile.name,
                "text_encoder_precision": body.text_encoder_precision,
                "mount_dir": mount_dir,
                "status": "building",
            }
        )

    job_id = make_id("precache")
    try:
        pjob = repo.create_precache_job(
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
        repo.apply_precache_state(job_id, snapshot)
    except ServiceError as exc:
        repo.update_precache_job(job_id, status="failed", error_code="AGENT_UNAVAILABLE", error_detail=str(exc))
        repo.update_feature_cache_status(cache_id, status="failed")
        raise

    return {"reused": False, "feature_cache": cache, "precache_job": pjob}


@router.post("/caches/val", status_code=202)
def create_val_prompt_cache(
    body: CreateValPromptCacheRequest,
    repo: TrainingRepo,
    agent: TrainAgent,
    settings: AppSettings,
) -> dict[str, Any]:
    model = repo.get_local_model(body.model_id)
    if not model:
        raise ServiceError(404, "本地模型不存在")
    image = _resolve_trainer_image(repo, body.backend_id, body.trainer_image_id)
    result, _, _ = resolve_manifest(
        repo, agent, settings, set_id=body.val_prompt_set_id, model=model, image=image,
        precision=body.text_encoder_precision, reuse_only=body.reuse_only,
    )
    return result


# ---------------------------------------------------------------------------
# 8. Pure DiT Train Jobs (single stage per job)
# ---------------------------------------------------------------------------


def _sanitize_job_for_response(job: dict[str, Any] | None) -> dict[str, Any] | None:
    if not job:
        return job
    sanitized = dict(job)
    spec = sanitized.get("spec")
    if isinstance(spec, dict):
        spec_copy = dict(spec)
        runtime = spec_copy.get("runtime")
        if isinstance(runtime, dict) and "callback_token" in runtime:
            runtime_copy = dict(runtime)
            runtime_copy.pop("callback_token", None)
            spec_copy["runtime"] = runtime_copy
        sanitized["spec"] = spec_copy
    return sanitized


@router.get("/training-adapters")
def list_training_adapters(repo: TrainingRepo, settings: AppSettings) -> dict[str, Any]:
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

    for mdl in repo.list_local_models():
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
def list_train_jobs(repo: TrainingRepo) -> dict[str, Any]:
    return {"items": [_sanitize_job_for_response(j) for j in repo.list_train_jobs()]}


@router.get("/jobs/{job_id}")
def get_train_job_detail(job_id: str, repo: TrainingRepo) -> dict[str, Any]:
    job = repo.get_train_job(job_id)
    if not job:
        raise ServiceError(404, "训练任务不存在")
    return {
        "job": _sanitize_job_for_response(job),
        "metrics": repo.list_train_metrics(job_id),
        "checkpoints": repo.list_checkpoints(job_id),
        "samples": repo.list_samples(job_id),
        "lora_assets": repo.list_lora_assets_by_job(job_id),
    }


@router.delete("/jobs/{job_id}")
def delete_train_job(
    job_id: str,
    repo: TrainingRepo,
    agent: TrainAgent,
    lora_service: LoraAssets,
) -> dict[str, Any]:
    with repo.resource_lock:
        evaluations.protect_inputs(repo, job_id=job_id)
        return _delete_train_job(job_id, repo, agent, lora_service)


def _delete_train_job(
    job_id: str,
    repo: TrainingRepo,
    agent: TrainAgent,
    lora_service: LoraAssets,
) -> dict[str, Any]:
    job = repo.get_train_job(job_id)
    if not job:
        raise ServiceError(404, "训练任务不存在")
    if job["status"] in ("queued", "running"):
        raise ServiceError(409, "训练任务正在运行或排队中，请先早停/取消后再删除")

    # Check before asking the Agent to delete the job directory, not just at DB commit.
    repo.check_checkpoint_protection(job_id)
    checkpoints_count = len(repo.list_checkpoints(job_id))
    samples_count = len(repo.list_samples(job_id))
    image_ids = owned_images(repo, job_id=job_id)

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
    repo.delete_train_job(job_id)

    archive_freed = purge_unreferenced(repo, lora_service.settings.train_work_root, image_ids)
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


@router.post("/jobs", status_code=202)
def create_train_job(
    body: CreateTrainJobRequest,
    repo: TrainingRepo,
    agent: TrainAgent,
    settings: AppSettings,
) -> dict[str, Any]:
    train_cache = repo.get_feature_cache(body.train_cache_id)
    if not train_cache or train_cache["cache_type"] != "train_feature":
        raise ServiceError(404, "指定的训练特征缓存不存在")
    if train_cache["status"] != "ready":
        raise ServiceError(400, f"训练特征缓存尚未就绪（当前状态：{train_cache['status']}）")

    model = repo.get_local_model(train_cache["model_id"])
    if not model:
        raise ServiceError(404, "缓存关联的本地基座模型不存在")

    val_enabled = bool(body.validation.get("enabled", False))
    if body.val_cache_id:
        val_cache = repo.get_feature_cache(body.val_cache_id)
        if not val_cache or val_cache["cache_type"] != "val_prompt":
            raise ServiceError(404, "指定的验证词缓存不存在")
        if val_cache["status"] != "ready":
            raise ServiceError(400, f"验证词缓存尚未就绪（当前状态：{val_cache['status']}）")
        if val_cache["model_id"] != model["id"]:
            raise ServiceError(400, "验证词缓存与训练特征缓存绑定的基座模型不一致")
    elif val_enabled:
        raise ServiceError(400, "开启中途验证出图时必须选择一份已就绪的验证词缓存")

    init_ckpt_sha256: str | None = None
    init_ckpt_source_path: str | None = None
    if body.init_checkpoint_id:
        ckpt = repo.get_checkpoint(body.init_checkpoint_id)
        if not ckpt:
            raise ServiceError(404, "指定的起步 Checkpoint 不存在")
        if ckpt["is_pruned"]:
            raise ServiceError(400, "指定的起步 Checkpoint 磁盘文件已被清理")
        init_ckpt_sha256 = ckpt["sha256"]
        init_ckpt_source_path = ckpt["file_path"]

    training_adapter_path: str | None = None
    raw_ta = (body.training_adapter or "").strip()
    if raw_ta:
        ta_file = Path(raw_ta).expanduser().resolve()
        if not ta_file.is_file():
            raise ServiceError(404, f"指定的 Training Adapter 文件不存在：{ta_file}")
        if ta_file.suffix.lower() != ".safetensors":
            raise ServiceError(400, f"Training Adapter 必须是 .safetensors 文件：{ta_file.name}")
        training_adapter_path = str(ta_file)

    image = _resolve_trainer_image(repo, body.backend_id, body.trainer_image_id)
    job_id = make_id("train")
    output_dir = str(settings.train_work_root / "jobs" / job_id)

    val_spec = {
        **body.validation,
        "enabled": val_enabled and bool(body.val_cache_id),
        "parallel_generation": val_enabled and bool(body.validation.get("parallel_generation")),
        "val_cache_id": body.val_cache_id,
    }
    agent_spec = {
        "job_id": job_id,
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

    saved_spec = dict(agent_spec)
    if val_spec["enabled"] and val_spec["parallel_generation"]:
        saved_spec["validation_prompts_sha256"] = generation.snapshot_digest(val_cache["prompts_snapshot"])
    job = repo.create_train_job(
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
    repo.touch_feature_cache_used(train_cache["id"])

    try:
        agent.submit_train_job(agent_spec)
    except ServiceError as exc:
        repo.update_train_job(job_id, status="failed", error_code="AGENT_UNAVAILABLE", error_detail=str(exc))
        raise

    return _sanitize_job_for_response(job) or job


@router.post("/jobs/{job_id}/cancel")
def cancel_train_job(job_id: str, repo: TrainingRepo, agent: TrainAgent) -> dict[str, Any]:
    job = repo.get_train_job(job_id)
    if not job:
        raise ServiceError(404, "训练任务不存在")
    agent.cancel_job(job_id)
    updated = repo.update_train_job(job_id, status="cancelled", error_code="USER_CANCELLED")
    return _sanitize_job_for_response(updated or job) or job


@router.post("/jobs/{job_id}/resume", status_code=202)
def resume_train_job(
    job_id: str, body: ResumeTrainJobRequest, repo: TrainingRepo, agent: TrainAgent, lora_service: LoraAssets
) -> dict[str, Any]:
    with repo.resource_lock:
        return _resume_train_job(job_id, body, repo, agent, lora_service)


def _resume_train_job(
    job_id: str, body: ResumeTrainJobRequest, repo: TrainingRepo, agent: TrainAgent, lora_service: LoraAssets
) -> dict[str, Any]:
    job = repo.get_train_job(job_id)
    if not job:
        raise ServiceError(404, "训练任务不存在")
    if job["status"] in ("queued", "running"):
        raise ServiceError(409, "训练任务正在运行中，无法发起续训")

    fallback_path: str | None = None
    resume_step: int | None = None
    if body.resume_mode == "exact_state":
        if job.get("latest_resume_step") is None or not job.get("latest_resume_state_dir"):
            raise ServiceError(400, "该任务尚无完整故障恢复快照，请改用 weights_only 热启动")
        resume_step = int(job["latest_resume_step"])
        repo.check_checkpoint_protection(job_id, resume_step)
        lora_service.restore_publication_markers(job_id)
    else:
        # In-place weights-only training starts from step zero and reuses the same filenames.
        repo.check_checkpoint_protection(job_id)
        if body.weights_fallback_checkpoint_id:
            ckpt = repo.get_checkpoint(body.weights_fallback_checkpoint_id)
            if not ckpt or ckpt["is_pruned"]:
                raise ServiceError(400, "指定的热启动 Checkpoint 不可用")
            fallback_path = ckpt["file_path"]

    agent.resume_job(
        job_id,
        {
            "resume_mode": body.resume_mode,
            "weights_fallback_checkpoint_path": fallback_path,
        },
    )
    # Don't discard metrics or sample records if the Agent refused a protected resume.
    if resume_step is not None:
        repo.prune_job_tail_after_step(job_id, resume_step)
    elif job["spec"].get("validation", {}).get("parallel_generation"):
        return _sanitize_job_for_response(repo.restart_validation_training(job_id)) or job
    updated = repo.update_train_job(
        job_id,
        status="queued",
        current_stage="T_QUEUED",
        retry_count=int(job["retry_count"]) + 1,
        error_code=None,
        error_detail=None,
    )
    return _sanitize_job_for_response(updated or job) or job


# ---------------------------------------------------------------------------
# Internal Callback Receiver (Master Agent -> Labeling Server)
# ---------------------------------------------------------------------------


@internal_router.post("/events")
def receive_training_event(body: InternalCallbackEnvelope, repo: TrainingRepo) -> dict[str, Any]:
    payload = body.payload
    if body.job_id.startswith("eval_"):
        applied = evaluations.apply_state(
            repo, body.job_id, {**payload, "seq": body.seq, "run_token": body.run_token}, event=body.type
        )
        return {"accepted": True, "duplicate": not applied}
    if repo.get_precache_job(body.job_id):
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
        applied = repo.apply_precache_state(
            body.job_id, {**state, "run_token": body.run_token, "seq": body.seq}, event_type=body.type
        )
        return {"accepted": True, "duplicate": not applied}

    tjob = repo.get_train_job(body.job_id)
    if tjob and tjob["spec"].get("validation", {}).get("parallel_generation"):
        if body.run_token != f"{body.job_id}:r{tjob['retry_count']}" or tjob["status"] not in ("queued", "running"):
            return {"accepted": True, "duplicate": True}
        if body.type == "validation_samples":
            # An old manifest discovered on disk has no authority to reassign a preallocated ID.
            return {"accepted": True, "duplicate": True}
    if body.type == "validation_samples":
        images = payload.get("images") or []
        if not isinstance(images, list):
            raise ServiceError(400, "采样图片列表格式错误")
        result = repo.upsert_samples(
            body.job_id, int(payload.get("step", 0)), images, checkpoint_id=payload.get("checkpoint_id"),
            callback=(body.run_token, body.seq), manifest=payload.get("created_at"),
        )
        return {"accepted": True, "duplicate": result is None}

    # Guaranteed idempotency via (job_id, run_token, seq) primary key
    is_new = repo.record_callback_event(body.job_id, body.run_token, body.seq, body.type)
    if not is_new:
        return {"accepted": True, "duplicate": True}

    if body.type == "stage_changed" and tjob is not None:
        to_stage = str(payload.get("to_stage") or "")
        repo.update_train_job(body.job_id, status="running", current_stage=to_stage)

    elif body.type == "metric_batch" and tjob is not None:
        points = payload.get("points")
        if isinstance(points, list) and points:
            repo.upsert_train_metrics(body.job_id, points, total_steps=payload.get("total_steps"))
        elif "step" in payload:
            # Backwards-tolerant fallback for single-point payloads
            repo.upsert_train_metrics(body.job_id, [payload], total_steps=payload.get("total_steps"))

    elif body.type == "checkpoint_saved" and tjob is not None:
        repo.upsert_checkpoint(body.job_id, payload)

    elif body.type == "resume_state_saved" and tjob is not None:
        state_dir = str(payload.get("state_dir") or "")
        full_dir = str(Path(tjob["output_dir"]) / "resume_states" / state_dir) if state_dir else ""
        repo.update_train_job(
            body.job_id,
            latest_resume_state_dir=full_dir or None,
            latest_resume_step=int(payload["step"]) if "step" in payload else None,
        )

    elif body.type == "job_finished" and tjob is not None:
        final_status = str(payload.get("status") or "failed")
        err_code = payload.get("error_code")
        err_detail = payload.get("error_detail")
        repo.update_train_job(
            body.job_id,
            status=final_status,
            current_stage="T_SUCCEEDED" if final_status == "succeeded" else tjob["current_stage"],
            error_code=err_code,
            error_detail=err_detail,
        )

    return {"accepted": True, "duplicate": False}
