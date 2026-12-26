"""Submit a training job through the workbench's normal validation and resource lock."""

from asyncio import to_thread
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import field_validator
from pydantic.json_schema import SkipJsonSchema

from ..config import Settings
from ..controllers.training import create_train_job
from ..schemas.training import CreateTrainJobRequest
from ..services.train_agent_client import TrainAgentClient
from ..services.training import TrainingService
from ..utils.errors import ServiceError


class TrainingJobInput(CreateTrainJobRequest):
    # The HTTP form accepts local paths. Only the server may resolve an adapter
    # for MCP submissions, e.g. from the parent of a Flow-DPO checkpoint.
    training_adapter: SkipJsonSchema[None] = None

    @field_validator("display_name", "train_cache_id")
    @classmethod
    def nonempty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("任务名称和训练特征缓存 ID 不能为空")
        return value.strip()


def register_job_creation_tools(
    mcp: FastMCP, training: TrainingService, agent: TrainAgentClient, settings: Settings,
) -> None:
    @mcp.tool(annotations=ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False,
    ))
    async def create_training_job(request: TrainingJobInput) -> dict[str, Any]:
        """创建并提交 GPU 训练任务。仅在用户明确要求启动训练时调用，重复调用会创建新任务。
        request 必填 display_name、train_cache_id。默认开启中途验证，请提供就绪的 val_cache_id，
        或显式设置 validation.enabled=false。普通训练默认 sft。Flow-DPO 设置 training.objective
        为 flow_dpo，并传 preference_version_id。可用返回的 id 查询 get_training_status。
        """
        try:
            job = await to_thread(create_train_job, request, training, agent, settings)
        except ServiceError as exc:
            # Agent errors may include callback credentials, addresses and local paths.
            detail = {
                400: "请核对训练和验证缓存是否就绪，关闭中途验证需设置 validation.enabled=false",
                404: "找不到指定的缓存、模型、镜像或检查点",
                409: "请核对缓存、镜像、检查点和训练目标是否兼容",
                422: "请核对训练参数和模型支持的配置",
            }.get(exc.status_code, "请检查工作台和训练服务状态")
            raise ServiceError(exc.status_code, f"训练提交失败，{detail}。重试前请先查询 list_training_jobs") from None

        # Keep paths, target node names, the full spec and unstructured logs private.
        return {
            **{key: job[key] for key in (
                "id", "display_name", "status", "current_stage", "created_at", "model_id",
                "dataset_id", "train_cache_id", "val_cache_id", "parent_job_id", "init_checkpoint_id",
            )},
            "objective": request.training.get("objective", "sft"),
            "preference_version_id": request.preference_version_id,
        }
