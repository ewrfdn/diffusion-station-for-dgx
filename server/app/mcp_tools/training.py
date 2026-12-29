import sqlite3
from asyncio import to_thread
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from ..schemas.mcp import Offset, PageSize, Revision, StringId, TrainingStatus
from ..schemas.val_prompts import (
    MAX_VAL_PROMPTS,
    ValPromptChanges,
    ValPromptDescription,
    ValPromptItems,
    ValPromptName,
)
from ..services.training import TrainingService
from ..services.val_prompt_sets import val_prompt_revision
from ..utils.errors import ServiceError, ValPromptSetConflict

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _prompt_set_result(record: dict[str, Any] | None, *, include_items: bool = False) -> dict[str, Any]:
    if record is None:
        raise ServiceError.not_found("验证词集合")
    result = {key: record[key] for key in ("id", "name", "description", "created_at", "updated_at")}
    result["revision"] = val_prompt_revision(record)
    if record.get("kind") == "image":
        result["kind"] = "image"
    result["item_count"] = len(record["items"])
    if include_items:
        # Keep the original items writable by edit_val_prompt_set. Each ID is at the same index.
        result["item_ids"] = [item["id"] for item in record["items"]]
        result["items"] = [
            {key: item[key] for key in ("label", "prompt_text", "use_trigger", "seed")}
            | ({"aspect_ratio": item["aspect_ratio"]} if item.get("aspect_ratio", "auto") != "auto" else {})
            | ({"mode": item["mode"], "images": item["images"]} if item.get("images") else {})
            for item in record["items"]
        ]
    return result


def _save_prompt_set(
    training: TrainingService, name: str | None, description: str | None, items: ValPromptItems | None,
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
            rows.append({**item.model_dump(exclude_unset=True), "label": item.label.strip(), "prompt_text": text})
    try:
        if set_id is None:
            assert name is not None and rows is not None
            saved = training.val_prompt_sets.create(name, description or "", rows)
        else:
            saved = training.val_prompt_sets.update(set_id, name, description, rows, expected_revision=revision)
    except ValPromptSetConflict as exc:
        raise ServiceError(409, "验证词集合已变更，请重新调用 get_val_prompt_set 核对内容") from exc
    except sqlite3.IntegrityError as exc:
        if exc.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_UNIQUE:
            raise
        raise ServiceError(409, "验证词集合名称已存在") from exc
    return _prompt_set_result(saved)


def register_training_tools(mcp: FastMCP, training: TrainingService) -> None:
    @mcp.tool(annotations=READ_ONLY)
    async def list_training_jobs(
        status: TrainingStatus | None = None,
        offset: Offset = 0,
        limit: PageSize = 20,
    ) -> dict[str, Any]:
        """按创建时间倒序分页查看训练任务，可按状态筛选。用返回的 id 查询单个任务。"""
        items, total = await to_thread(training.train_jobs.list_summaries, status=status, offset=offset, limit=limit)
        return {"items": items, "total": total}

    @mcp.tool(annotations=READ_ONLY)
    async def get_training_status(
        job_id: StringId,
        metric_limit: PageSize = 10,
    ) -> dict[str, Any]:
        """查看工作台已收到的训练进度和最近 metric_limit 条指标（按步数升序）。总步数未知时 progress_pct 为空。"""
        result = await to_thread(training.train_jobs.get_status, job_id, metric_limit=metric_limit)
        if result is None:
            raise ServiceError.not_found("训练任务")
        return result

    @mcp.tool(annotations=READ_ONLY)
    async def list_val_prompt_sets(
        offset: Offset = 0,
        limit: PageSize = 20,
    ) -> dict[str, Any]:
        """分页列出训练验证词集合的名称、说明和条数。将 id 作为 set_id 查询详情。"""
        return await to_thread(training.val_prompt_sets.list_summaries, offset=offset, limit=limit)

    @mcp.tool(annotations=READ_ONLY)
    async def get_val_prompt_set(set_id: StringId) -> dict[str, Any]:
        """读取有序验证词、同序条目 ID（item_ids）和版本 revision。局部编辑用 upsert_val_prompt_items。"""
        return _prompt_set_result(await to_thread(training.val_prompt_sets.get, set_id), include_items=True)

    @mcp.tool(
        description=(
            f"新建 1–{MAX_VAL_PROMPTS} 条验证词。每条必填 prompt_text，可选 label、aspect_ratio（默认 auto）、seed（默认 42）"
            "和 use_trigger（默认 false，设为 true 时生成缓存会加上指定触发词）。"
        ),
        annotations=ToolAnnotations(
            readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False,
        ),
    )
    async def create_val_prompt_set(
        name: ValPromptName, items: ValPromptItems, description: ValPromptDescription = "",
    ) -> dict[str, Any]:
        return await to_thread(_save_prompt_set, training, name, description, items)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False))
    async def edit_val_prompt_set(
        set_id: StringId,
        revision: Revision,
        name: ValPromptName | None = None,
        description: ValPromptDescription | None = None,
        items: ValPromptItems | None = None,
    ) -> dict[str, Any]:
        """编辑集合信息或全量替换 items。局部修改或追加请用 upsert_val_prompt_items。已有缓存不变。"""
        return await to_thread(_save_prompt_set, training, name, description, items, set_id=set_id, revision=revision)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False))
    async def upsert_val_prompt_items(
        set_id: StringId, revision: Revision, items: ValPromptChanges,
    ) -> dict[str, Any]:
        """用 get_val_prompt_set 的 revision 和 item_ids 局部更新正文、标签、比例 aspect_ratio、种子或 use_trigger。省略 id 追加（必填 prompt_text）。返回同序变更 ID。"""
        try:
            saved = await to_thread(training.val_prompt_sets.upsert_items, set_id, items, expected_revision=revision)
        except ValPromptSetConflict as exc:
            raise ServiceError(409, "验证词集合已变更，请重新调用 get_val_prompt_set 核对内容") from exc
        result = _prompt_set_result(saved)
        added = sum(change.id is None for change in items)
        new_rows = iter(saved["items"][len(saved["items"]) - added:])
        result["item_ids"] = [change.id or next(new_rows)["id"] for change in items]
        return result
