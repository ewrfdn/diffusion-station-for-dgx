import json
from asyncio import to_thread
from hashlib import sha256
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations
from pydantic import Field

from ..schemas.captions import CaptionItem, ProcessingStatus, caption_chars
from ..schemas.mcp import (
    MAX_CAPTION,
    CaptionGrade,
    CaptionLength,
    CaptionPageSize,
    CaptionQuery,
    CaptionReason,
    CaptionText,
    CaptionTotalScore,
    Offset,
    RecordId,
    Revision,
    StringId,
)
from ..services.task_workflow import TaskService
from ..utils.errors import ServiceError
from .preview import image_link, image_preview

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
# Keep plain argument types so FastMCP preserves JSON-looking text and rejects explicit null.
OMITTED = Field(default_factory=lambda: None)
GRADE_RANGES = {
    "S": range(90, 101),
    "A": range(80, 90),
    "B": range(65, 80),
    "C": range(50, 65),
    "D": range(50),
}


def _item_info(item: CaptionItem) -> dict[str, Any]:
    return {
        "task_id": item.task_id,
        "item_id": item.id,
        "filename": Path(item.rel_path).name,
        "status": item.status,
        "processing_status": item.processing_status,
        "collection_id": item.collection_id,
        "tags": item.tags,
        "total_score": item.attribute.get("total_score"),
        "grade": item.attribute.get("grade"),
        "reason": item.attribute.get("reason"),
        "updated_at": item.updated_at.isoformat(),
    }


def _revision(item: CaptionItem, caption: str | None) -> str:
    # Bind to the specific collection, revision and text, including whitespace and null.
    return sha256(json.dumps([item.collection_id, item.id, item.revision, caption]).encode()).hexdigest()


def _current_caption(tasks: TaskService, task_id: str, item_id: int) -> tuple[CaptionItem, str | None]:
    item = tasks.get_caption_item_detail(task_id, item_id)
    if item.status != "active":
        raise ServiceError.not_found("标注项")
    caption = item.caption
    if caption is not None and len(caption) > MAX_CAPTION:
        raise ServiceError(409, "标注过长，请在工作台审阅")
    return item, caption


def _preview(tasks: TaskService, item: CaptionItem) -> ImageContent:
    path = tasks.resolve_caption_item_image(item.collection_id, item.id)
    if path != Path(item.path):
        raise ServiceError(409, "图片路径已变化")
    return image_preview(path)


def _review(tasks: TaskService, task_id: str, item_id: int, include_image: bool) -> CallToolResult:
    item, caption = _current_caption(tasks, task_id, item_id)
    detail = {
        **_item_info(item),
        **image_link("caption_items", item.id, item.file_sha256),
        "caption": caption,
        "caption_chars": caption_chars(caption),
        "revision": _revision(item, caption),
    }
    detail.update(attribute=item.attribute, file_sha256=item.file_sha256, phash=item.phash)
    result = CallToolResult(
        content=[TextContent(type="text", text=json.dumps(detail, ensure_ascii=False))],
        structuredContent=detail,
    )
    if include_image:
        result.content.append(_preview(tasks, item))
    return result


def _validate_grade(score: Any, grade: Any) -> None:
    # One value may come from an existing, free-form workbench attribute.
    if score is None or grade is None:
        return
    if type(score) is not int or not isinstance(grade, str) or score not in GRADE_RANGES.get(grade, ()):
        raise ServiceError(422, "总分与等级不匹配，请同时核对 total_score 和 grade")


def _edit(
    tasks: TaskService,
    task_id: str,
    item_id: int,
    revision: str,
    caption: str | None,
    score_changes: dict[str, int | str],
) -> dict[str, Any]:
    if caption is None and not score_changes:
        raise ServiceError(422, "请至少提供 caption、total_score、grade 或 reason 中的一项")
    item, original = _current_caption(tasks, task_id, item_id)
    if _revision(item, original) != revision:
        raise ServiceError(409, "标注项或内容已变更，请重新调用 review_caption")
    attribute = None
    if score_changes:
        attribute = {**item.attribute, **score_changes}
        if "total_score" in score_changes or "grade" in score_changes:
            _validate_grade(attribute.get("total_score"), attribute.get("grade"))
    updated = tasks.edit_caption_item(
        task_id, item_id, caption, expected_caption=original, expected_revision=item.revision, attribute=attribute,
    )
    return {
        **_item_info(updated),
        "caption": updated.caption,
        "caption_chars": caption_chars(updated.caption),
        "revision": _revision(updated, updated.caption),
    }


def register_caption_tools(mcp: FastMCP, tasks: TaskService) -> None:
    @mcp.tool(annotations=READ_ONLY)
    async def list_caption_tasks(offset: Offset = 0, limit: CaptionPageSize = 20) -> dict[str, Any]:
        """按创建时间倒序分页列出图片标注任务，remark 为任务备注（旧任务可能为空），collection_name 为所属标注集合名。用 task_id 调用 list_caption_items。"""
        return await to_thread(tasks.data.list_caption_task_summaries, offset=offset, limit=limit)

    @mcp.tool(annotations=READ_ONLY)
    async def list_caption_items(
        task_id: StringId,
        status: Literal["active"] | ProcessingStatus | None = None,
        processing_status: ProcessingStatus | None = None,
        query: CaptionQuery = "",
        min_caption_chars: CaptionLength | None = None,
        max_caption_chars: CaptionLength | None = None,
        min_total_score: CaptionTotalScore | None = None,
        max_total_score: CaptionTotalScore | None = None,
        offset: Offset = 0,
        limit: CaptionPageSize = 20,
    ) -> dict[str, Any]:
        """task_id 可填标注任务 ID 或集合 ID。按 processing_status、关键词、标注文本长度和总分筛选正常项。
        长度按全文去首尾空白后计字符，缺失算 0。总分为 0–100 的整数，按分数筛选时排除未评分项。两种范围均含边界，可只填一端。
        返回最多 256 字的摘要、total_score、grade、reason 和 24 小时有效的原图 image_url，用 review_caption 核对原文。"""
        records, total, counts = await to_thread(
            tasks.list_caption_items,
            task_id,
            status=processing_status or (None if status == "active" else status),
            query=query,
            offset=offset,
            limit=limit,
            min_caption_chars=min_caption_chars,
            max_caption_chars=max_caption_chars,
            min_total_score=min_total_score,
            max_total_score=max_total_score,
        )
        items = [
            {
                **_item_info(item),
                **image_link("caption_items", item.id, item.file_sha256),
                "caption_excerpt": (item.caption or "")[:256],
                "caption_chars": caption_chars(item.caption),
            }
            for item in records
        ]
        return {"items": items, "total": total, "counts": counts.model_dump()}

    @mcp.tool(annotations=READ_ONLY)
    async def review_caption(task_id: StringId, item_id: RecordId, include_image: bool = True) -> CallToolResult:
        """查看集合中的 caption、attribute、评分 total_score、grade、reason、版本 revision 和 24 小时有效的原图 image_url。include_image=false 仅省略内嵌预览。空字符串表示空标注，null 表示缺失。"""
        return await to_thread(_review, tasks, task_id, item_id, include_image)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False))
    async def edit_caption(
        task_id: StringId,
        item_id: RecordId,
        revision: Revision,
        caption: CaptionText = OMITTED,
        total_score: CaptionTotalScore = OMITTED,
        grade: CaptionGrade = OMITTED,
        reason: CaptionReason = OMITTED,
    ) -> dict[str, Any]:
        """仅在用户明确要求时，使用 review_caption 返回的 revision 修改正文或评分。省略的字段不变，caption 传空串可清空正文。
        评分只写入 attribute 的 total_score（0–100 整数）、grade（S 90–100、A 80–89、B 65–79、C 50–64、D 0–49）和 reason（1–2000 字）。
        只评分时省略 caption。不能提交整个 attribute、标签或其他属性。版本冲突时请重新审阅。"""
        fields = {"total_score": total_score, "grade": grade, "reason": reason}
        changes = {key: value for key, value in fields.items() if value is not None}
        return await to_thread(_edit, tasks, task_id, item_id, revision, caption, changes)
