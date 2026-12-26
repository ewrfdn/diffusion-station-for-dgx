"""Submit the same cache requests as the workbench without returning internal job specs."""

import re
from asyncio import to_thread
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field, StrictBool

from ..config import Settings
from ..controllers import training as training_api
from ..schemas.mcp import StringId
from ..schemas.training import (
    CreateTrainFeatureCacheRequest,
    CreateValPromptCacheRequest,
    ResolutionProfileInput,
)
from ..services.dataset_export import DatasetExportService
from ..services.train_agent_client import TrainAgentClient
from ..services.training import TrainingService
from ..utils.errors import ServiceError

CREATE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
Precision = Literal["bf16", "fp8", "int8"]
Prompt = Annotated[str, Field(max_length=4000)]
Dimension = Annotated[int, Field(ge=256, le=4096)]
NodeId = Annotated[str, Field(max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
TargetNodes = Annotated[list[NodeId], Field(min_length=1, max_length=2)]


def _summary(training: TrainingService, result: dict[str, Any]) -> dict[str, Any]:
    cache = result["feature_cache"]
    job = result["precache_job"]
    if job and cache["cache_type"] == "train_feature":
        # The HTTP train route returns the rows from before it applied the Agent's initial state.
        job = training.precache_jobs.get(job["id"]) or job
        cache = training.feature_caches.get(cache["id"]) or cache
    summary = {
        "cache_id": cache["id"],
        "cache_status": cache["status"],
        "reused": result["reused"],
        "job_id": job["id"] if job else None,
        "job_status": job["status"] if job else None,
        "progress_pct": job["progress_pct"] if job else 100,
        **{k: cache[k] for k in ("cache_type", "model_id", "backend_id", "text_encoder_precision", "item_count")},
    }
    if job:
        summary.update({k: job[k] for k in ("trainer_image_id", "current_stage", "processed_count", "total_count")})
    if cache["cache_type"] == "val_prompt":
        summary.update(
            val_prompt_set_id=cache["val_prompt_set_id"], trigger_word=cache["trigger_word"],
            use_trigger_count=sum(bool(p.get("use_trigger")) for p in cache["prompts_snapshot"]),
            reused_count=result["reused_count"], missing_count=result["missing_count"],
        )
    else:
        dataset = training.exported_datasets.get(cache["dataset_id"])
        summary.update(
            dataset_id=cache["dataset_id"], dataset_purpose=cache["dataset_purpose"],
            resolution_profile=cache["resolution_profile"], trigger_word=dataset["trigger_word"] if dataset else None,
        )
    return summary


def register_cache_creation_tools(
    mcp: FastMCP, training: TrainingService, agent: TrainAgentClient, settings: Settings, exporter: DatasetExportService,
) -> None:
    def submit(body: CreateValPromptCacheRequest | CreateTrainFeatureCacheRequest) -> dict[str, Any]:
        try:
            if isinstance(body, CreateValPromptCacheRequest):
                result = training_api.create_val_prompt_cache(body, training, agent, settings)
            else:
                result = training_api.create_train_feature_cache(body, training, agent, settings, exporter)
        except ServiceError as exc:
            # Even Agent 4xx responses may echo the private job spec. Keep known local guidance only.
            if str(exc) in (
                "含未编码或已失效的提示词，请手动补算缓存",
                "该缓存已有可恢复的任务，请在预缓存任务列表中点击继续，保留已有进度",
                "该训练特征缓存已存在正在运行中的构建任务",
                "图像验证缓存需要指定目标宽度和高度",
                "RL 数据集与所选基模或版本不一致",
            ):
                raise
            detail = {
                400: "请核对所选后端的默认训练镜像",
                404: "找不到指定的集合、数据集、模型或镜像",
                409: "请核对数据、训练镜像和已有缓存任务",
                422: "请核对编码精度、分辨率、触发词和模型支持的配置",
            }.get(exc.status_code, "请检查工作台和训练服务状态")
            raise ServiceError(exc.status_code, f"缓存提交失败，{detail}。重试前请先查询 list_feature_caches") from None
        return _summary(training, result)

    @mcp.tool(annotations=CREATE)
    async def create_val_prompt_cache(
        val_prompt_set_id: StringId,
        model_id: StringId,
        trigger_word: Prompt = "",
        backend_id: StringId = "diffsynth_studio",
        trainer_image_id: StringId | None = None,
        text_encoder_precision: Precision = "bf16",
        reuse_only: StrictBool = False,
        width: Dimension | None = None,
        height: Dimension | None = None,
        cfg_scale: Annotated[float, Field(ge=0, le=20)] | None = None,
        negative_prompt: Prompt = "",
    ) -> dict[str, Any]:
        """按用户明确要求创建或复用验证词缓存，可能占用 GPU。文生图传 val_prompt_set_id、model_id，
        可选 trigger_word 只添加到 use_trigger=true 的条目，留空按原文。图像集合另传 width、height。
        reuse_only=true 只复用已有编码。用返回的 cache_id 调用 get_cache_status 检查完成情况。"""
        body = CreateValPromptCacheRequest(
            val_prompt_set_id=val_prompt_set_id, model_id=model_id, trigger_word=trigger_word,
            backend_id=backend_id, trainer_image_id=trainer_image_id, text_encoder_precision=text_encoder_precision,
            reuse_only=reuse_only, width=width, height=height, cfg_scale=cfg_scale, negative_prompt=negative_prompt,
        )
        return await to_thread(submit, body)

    @mcp.tool(annotations=CREATE)
    async def create_train_feature_cache(
        dataset_id: StringId,
        model_id: StringId,
        resolution_profile: ResolutionProfileInput,
        backend_id: StringId = "diffsynth_studio",
        trainer_image_id: StringId | None = None,
        target_nodes: TargetNodes | None = None,
        text_encoder_precision: Precision = "bf16",
    ) -> dict[str, Any]:
        """按用户明确要求为已导出的普通或 RL 数据集创建训练特征缓存，可能占用 GPU，不启动训练。
        用 list_training_resources(kind="profiles") 选择分辨率预设。
        H3 示例 resolution_profile={"name":"720p_ar","mode":"max_pixels","max_pixels":921600,"align_multiple":32}。
        默认双机，单机传 target_nodes=["spark-0"]。用返回的 cache_id 调用 get_cache_status 检查完成情况。"""
        # The preset name is part of the cache ID and the on-disk directory name.
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", resolution_profile.name):
            raise ServiceError(422, "分辨率名称应以字母或数字开头，仅可包含字母、数字、点、下划线和短横线")
        if target_nodes is not None and (target_nodes[0] != "spark-0" or len(set(target_nodes)) != len(target_nodes)):
            raise ServiceError(422, "请以 spark-0 为首节点，选择 1 到 2 个不同的训练节点")
        if resolution_profile.mode == "max_pixels":
            if ((resolution_profile.max_pixels or 0) < 65536
                    or resolution_profile.width is not None or resolution_profile.height is not None):
                raise ServiceError(422, "动态分辨率需要至少 65536 像素，且不指定固定宽高")
        elif min(resolution_profile.width or 0, resolution_profile.height or 0) < 256:
            raise ServiceError(422, "固定宽高不应小于 256 像素")
        body = CreateTrainFeatureCacheRequest(
            dataset_id=dataset_id, model_id=model_id, resolution_profile=resolution_profile,
            backend_id=backend_id, trainer_image_id=trainer_image_id, text_encoder_precision=text_encoder_precision,
            **({"target_nodes": target_nodes} if target_nodes is not None else {}),
        )
        return await to_thread(submit, body)
