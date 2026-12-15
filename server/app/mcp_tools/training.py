import sqlite3
from asyncio import to_thread
from typing import Annotated, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from ..models.training import TrainingRepository, ValPromptSetConflict, val_prompt_revision
from ..models.val_prompts import ValPromptDescription, ValPromptItems, ValPromptName
from ..services.errors import ServiceError


TrainingStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
PageSize = Annotated[int, Field(ge=1, le=100)]
SetId = Annotated[str, Field(min_length=1, max_length=128)]
READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _prompt_set_result(record: dict[str, Any] | None, *, include_items: bool = False) -> dict[str, Any]:
    if record is None:
        raise ServiceError(404, "验证词集合不存在")
    result = {key: record[key] for key in ("id", "name", "description", "created_at", "updated_at")}
    result["revision"] = val_prompt_revision(record)
    result["item_count"] = len(record["items"])
    if include_items:
        # Return exactly the writable fields so the client can reuse items in an edit.
        result["items"] = [
            {key: item[key] for key in ("label", "prompt_text", "seed")} for item in record["items"]
        ]
    return result


def _save_prompt_set(
    repo: TrainingRepository, name: str | None, description: str | None, items: ValPromptItems | None,
    *, set_id: str | None = None, revision: str | None = None,
) -> dict[str, Any]:
    if name is None and description is None and items is None:
        raise ServiceError(422, "请至少提供要修改的名称、说明或验证词列表")
    if name is not None:
        name = name.strip()
        if not name:
            raise ServiceError(422, "验证词集合名称不能为空")
    if description is not None:
        description = description.strip()
    rows = None
    if items is not None:
        rows = []
        for index, item in enumerate(items, start=1):
            text = item.prompt_text.strip()
            if not text:
                raise ServiceError(422, f"第 {index} 条验证词不能为空")
            rows.append({"label": item.label.strip(), "prompt_text": text, "seed": item.seed})
    try:
        if set_id is None:
            assert name is not None and rows is not None
            saved = repo.create_val_prompt_set(name, description or "", rows)
        else:
            saved = repo.update_val_prompt_set(set_id, name, description, rows, expected_revision=revision)
    except ValPromptSetConflict as exc:
        raise ServiceError(409, "验证词集合已变更，请重新调用 get_val_prompt_set 核对内容") from exc
    except sqlite3.IntegrityError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
            raise
        raise ServiceError(409, "验证词集合名称已存在") from exc
    return _prompt_set_result(saved)


def register_training_tools(mcp: FastMCP, repo: TrainingRepository) -> None:
    @mcp.tool(annotations=READ_ONLY)
    async def list_training_jobs(
        status: TrainingStatus | None = None,
        offset: Annotated[int, Field(ge=0, le=2**53 - 1)] = 0,
        limit: PageSize = 20,
    ) -> dict[str, Any]:
        """按创建时间倒序分页查看训练任务，可按状态筛选。用返回的 id 查询单个任务。"""
        items, total = await to_thread(repo.list_train_job_summaries, status=status, offset=offset, limit=limit)
        return {"items": items, "total": total}

    @mcp.tool(annotations=READ_ONLY)
    async def get_training_status(
        job_id: Annotated[str, Field(min_length=1, max_length=128)],
        metric_limit: PageSize = 10,
    ) -> dict[str, Any]:
        """查看工作台已收到的训练进度和最近 metric_limit 条指标（按步数升序）。总步数未知时 progress_pct 为空。"""
        result = await to_thread(repo.get_train_job_status, job_id, metric_limit=metric_limit)
        if result is None:
            raise ServiceError(404, "训练任务不存在")
        return result

    @mcp.tool(annotations=READ_ONLY)
    async def list_val_prompt_sets(
        offset: Annotated[int, Field(ge=0, le=2**53 - 1)] = 0,
        limit: PageSize = 20,
    ) -> dict[str, Any]:
        """分页列出训练验证词集合的名称、说明和条数。将 id 作为 set_id 查询详情。"""
        return await to_thread(repo.list_val_prompt_set_summaries, offset=offset, limit=limit)

    @mcp.tool(annotations=READ_ONLY)
    async def get_val_prompt_set(set_id: SetId) -> dict[str, Any]:
        """读取训练验证词集合的完整有序条目和版本 revision。编辑前先核对内容。"""
        return _prompt_set_result(await to_thread(repo.get_val_prompt_set, set_id), include_items=True)

    @mcp.tool(annotations=ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False,
    ))
    async def create_val_prompt_set(
        name: ValPromptName, items: ValPromptItems, description: ValPromptDescription = "",
    ) -> dict[str, Any]:
        """新建训练验证词集合，按顺序保存 1–24 条验证词。每条必填 prompt_text，可选 label 和 seed（默认 42）。不会生成缓存或启动训练。"""
        return await to_thread(_save_prompt_set, repo, name, description, items)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False))
    async def edit_val_prompt_set(
        set_id: SetId,
        revision: Annotated[str, Field(pattern="^[a-f0-9]{64}$")],
        name: ValPromptName | None = None,
        description: ValPromptDescription | None = None,
        items: ValPromptItems | None = None,
    ) -> dict[str, Any]:
        """用 get_val_prompt_set 的 revision 编辑集合。省略的字段不变，description 传空串可清空说明。传 items 会全量替换条目，须保留需要的原条目。已有缓存不变。"""
        return await to_thread(_save_prompt_set, repo, name, description, items, set_id=set_id, revision=revision)
