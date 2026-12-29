"""Find training inputs and check cache readiness without exposing host configuration."""

from asyncio import to_thread
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ..config import Settings
from ..controllers.training import _refresh_precache_job
from ..schemas.mcp import Offset, PageSize, StringId
from ..schemas.training import ResolutionProfileInput
from ..services.train_agent_client import TrainAgentClient
from ..services.training import TrainingService
from ..utils.errors import ServiceError

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
Resource = Literal["models", "datasets", "images", "profiles", "checkpoints"]
CacheType = Literal["train_feature", "val_prompt"]
CacheStatus = Literal["building", "ready", "failed", "evicted"]


def _pick(row, fields):
    return {key: row[key] for key in fields if key in row}


def _resources(training, agent, settings, kind, offset, limit):
    if kind == "models":
        rows = training.local_models.list()
        fields = ("id", "display_name", "model_profile_id", "revision_sha256")
    elif kind == "images":
        rows = training.trainer_images.list()
        fields = ("id", "backend_id", "is_default", "status", "image_digest", "cache_schema_version")
    elif kind == "datasets":
        rows = training.exported_datasets.list()
        fields = ("id", "display_name", "purpose", "sample_count", "rl_export_type", "rl_collection_id",
                  "mask_count", "mask_collection_id",
                  "mask_revision", "mask_is_latest", "trigger_word", "created_at")
    elif kind == "checkpoints":
        rows = training.lora_checkpoints.evaluation_sources(settings.train_work_root)
        fields = ("id", "job_id", "job_name", "step", "base_model_id", "trigger_word", "objective", "is_final")
    else:
        plugins = agent.get_plugins()
        rows = plugins["models"]
        fields = ("id", "display_name", "compatible_backends")

    page = rows[offset:offset + limit]
    items = [_pick(row, fields) for row in page]
    for item, row in zip(items, page, strict=True):
        if kind == "datasets" and row["purpose"] == "preference":
            item["preference_versions"] = [
                _pick(v, ("id", "display_name", "pair_count", "mask_count", "model_id", "source_checkpoint_id"))
                for v in row["preference_versions"]
            ]
        elif kind == "profiles":
            item["source"] = plugins.get("source")
            item["resolution_presets"] = [
                _pick(preset, ResolutionProfileInput.model_fields) for preset in row.get("resolution_presets", [])
            ]
            item["capabilities"] = _pick(row.get("capabilities", {}), (
                "objectives", "model_precisions", "text_encoder_precisions", "micro_batch_sizes", "tasks",
            ))
    return {"items": items, "total": len(rows)}


def _caches(training, filters, offset, limit):
    # Select only summaries. A single cache may have a snapshot of 4096 long prompts.
    clauses, values = [], []
    for field, value in filters.items():
        if value is not None:
            clauses.append(f"c.{field}=?")
            values.append(value)
    if filters["status"] is None:
        clauses.append("c.status!='evicted'")
    where = " AND ".join(clauses)
    with training._connect() as db:
        db.execute("BEGIN")
        total = db.execute(f"SELECT count(*) FROM feature_caches c WHERE {where}", values).fetchone()[0]
        rows = db.execute(
            f"""SELECT c.id, c.cache_type, c.status, c.model_id, c.backend_id, c.dataset_id,
                       c.val_prompt_set_id, coalesce(c.trigger_word, d.trigger_word) AS trigger_word,
                       c.text_encoder_precision, c.resolution_profile,
                       c.item_count, c.created_at, d.purpose AS dataset_purpose,
                       (SELECT p.id FROM precache_jobs p WHERE p.feature_cache_id=c.id
                        ORDER BY p.rowid DESC LIMIT 1) AS job_id
                FROM feature_caches c LEFT JOIN exported_datasets d ON d.id=c.dataset_id
                WHERE {where} ORDER BY c.created_at DESC, c.id DESC LIMIT ? OFFSET ?""",
            (*values, limit, offset),
        ).fetchall()
    return {"items": [dict(row) for row in rows], "total": total}


def _status(training, agent, cache_id, job_id):
    if (cache_id is None) == (job_id is None):
        raise ServiceError(422, "请在 cache_id 和 job_id 中选填一项")
    jobs = training.precache_jobs.list(cache_id=cache_id, job_id=job_id)
    if job_id and not jobs:
        raise ServiceError.not_found("预缓存任务")
    job = _refresh_precache_job(jobs[0], training, agent) if jobs else None
    # The Agent's completion callback updates the cache in the same transaction.
    cache = training.feature_caches.get(cache_id or job["feature_cache_id"])
    if not cache:
        raise ServiceError.not_found("特征缓存")
    summary = _pick(cache, (
        "id", "cache_type", "status", "model_id", "backend_id", "cache_schema_version",
        "dataset_id", "dataset_purpose", "val_prompt_set_id", "trigger_word", "text_encoder_precision",
        "resolution_profile", "item_count", "total_bytes", "created_at", "updated_at",
    ))
    if cache["cache_type"] == "val_prompt":
        summary["use_trigger_count"] = sum(bool(p.get("use_trigger")) for p in cache["prompts_snapshot"])
    else:
        dataset = training.exported_datasets.get(cache["dataset_id"])
        summary["trigger_word"] = dataset["trigger_word"] if dataset else None
    return {"cache": summary, "job": _pick(job, (
        "id", "status", "current_stage", "processed_count", "total_count", "progress_pct", "eta_seconds",
        "error_code", "created_at", "started_at", "finished_at",
    )) if job else None}


def register_cache_query_tools(
    mcp: FastMCP, training: TrainingService, agent: TrainAgentClient, settings: Settings,
) -> None:
    @mcp.tool(annotations=READ_ONLY)
    async def list_training_resources(
        kind: Resource = "models", offset: Offset = 0, limit: PageSize = 20,
    ) -> dict[str, Any]:
        """查询模型、数据集、镜像、模型能力与分辨率预设或可用 Checkpoint。创建缓存用 models 的 id 作为 model_id。"""
        return await to_thread(_resources, training, agent, settings, kind, offset, limit)

    @mcp.tool(annotations=READ_ONLY)
    async def list_feature_caches(
        cache_type: CacheType | None = None, status: CacheStatus | None = None,
        model_id: StringId | None = None, dataset_id: StringId | None = None,
        val_prompt_set_id: StringId | None = None, offset: Offset = 0, limit: PageSize = 20,
    ) -> dict[str, Any]:
        """分页查训练特征缓存及验证词缓存，默认隐藏已清理项。创建训练请选 ready 的 train_feature 和可选 val_prompt。"""
        filters = {
            "cache_type": cache_type, "status": status, "model_id": model_id,
            "dataset_id": dataset_id, "val_prompt_set_id": val_prompt_set_id,
        }
        return await to_thread(_caches, training, filters, offset, limit)

    @mcp.tool(annotations=READ_ONLY)
    async def get_cache_status(
        cache_id: StringId | None = None, job_id: StringId | None = None,
    ) -> dict[str, Any]:
        """按 cache_id 查看缓存和最近任务，或按 job_id 查看指定预缓存任务。两项只填一项。cache.status 为 ready 才可用。"""
        return await to_thread(_status, training, agent, cache_id, job_id)
