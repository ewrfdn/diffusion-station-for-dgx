"""Review ordinary LoRA evaluation images without exposing training paths or DPO data."""

import json
from asyncio import to_thread
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.types import CallToolResult, TextContent, ToolAnnotations

from ..schemas.evaluations import QualityScore, ReviewItems
from ..schemas.mcp import Offset, PageSize, StringId
from ..services import lora_eval_runs, lora_eval_samples
from ..services.image_cache import ImageCacheService
from ..services.training import TrainingService
from ..utils.errors import ServiceError
from .preview import image_link, image_preview

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)


def _run_info(run):
    source = run["asset_snapshot"]
    return {
        **{key: run[key] for key in (
            "id", "set_name", "lora_weight", "width", "height", "status", "created_at",
            "total", "generated", "decided", "passed",
        )},
        "source_type": source.get("source_type", "asset"),
        "source_id": source["id"],
        "name": source["name"],
        "version": source["version"],
    }


def _sample_info(row):
    return {
        "sample_id": row["id"],
        **{key: row[key] for key in (
            "run_id", "prompt_index", "label", "prompt_text", "seed_text",
            "verdict", "review_note", "quality_score", "revision",
        )},
    }


def _sample_with_link(row, *, verified=False):
    available = verified or row["file_state"] in ("available", "unverified")
    version = row["generated_image_id"] if available else None
    return {**_sample_info(row), **image_link("lora_eval_samples", row["id"], version)}


def register_evaluation_tools(mcp: FastMCP, training: TrainingService, images: ImageCacheService) -> None:
    @mcp.tool(annotations=READ_ONLY)
    async def list_lora_evaluations(offset: Offset = 0, limit: PageSize = 20) -> dict[str, Any]:
        """按创建时间倒序列出基模、已发布 LoRA 和 Checkpoint 评测。纯基模的 source_type 为 base，source_id 为模型 ID。用 id 作为 run_id 查询图片。排除 DPO。"""
        page = await to_thread(lora_eval_runs.list_runs, training, offset=offset, limit=limit, ordinary_only=True)
        return {"items": [_run_info(run) for run in page["items"]], "total": page["total"]}

    @mcp.tool(annotations=READ_ONLY)
    async def list_lora_eval_samples(
        run_id: StringId,
        min_score: QualityScore | None = None,
        max_score: QualityScore | None = None,
        offset: Offset = 0,
        limit: PageSize = 20,
    ) -> dict[str, Any]:
        """列出普通验证图的 quality_score、评价、revision 和 24 小时有效的原图 image_url。按 0–100 分筛选时含边界，排除未评分图片。"""
        page = await to_thread(
            lora_eval_samples.review_page, training, run_id,
            min_score=min_score, max_score=max_score, offset=offset, limit=limit,
        )
        return {"items": [_sample_with_link(row) for row in page["items"]], "total": page["total"]}

    @mcp.tool(annotations=READ_ONLY)
    async def review_lora_eval_sample(sample_id: StringId, include_image: bool = True) -> CallToolResult:
        """查看普通 LoRA 验证图、提示词、quality_score、评价、revision 和 24 小时有效的原图 image_url。include_image=false 仅省略内嵌预览。"""
        row = await to_thread(lora_eval_samples.sample, training, sample_id)
        if row["status"] != "succeeded":
            raise ServiceError(409, "仅可评价已成功生成的图片")
        preview = None
        if include_image:
            image = await images.get("eval_sample", sample_id, "original")
            if image is None or image.generated_image_id != row["generated_image_id"]:
                raise ServiceError(404, "评测图片不可用，请设置 include_image=false 查看评价")
            preview = await to_thread(image_preview, image.path)
        # Reading the original may have revalidated a previously missing file.
        info = _sample_with_link(row, verified=preview is not None)
        content = [TextContent(type="text", text=json.dumps(info, ensure_ascii=False))]
        if preview is not None:
            content.append(preview)
        return CallToolResult(content=content, structuredContent=info)

    @mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False))
    async def batch_edit_lora_eval_samples(items: ReviewItems) -> dict[str, Any]:
        """仅按用户明确要求批量修改 1–100 张普通验证图的评价。每项必填 sample_id、revision。
        quality_score 为 0–100 整数，分数和 verdict 传 null 可清空，review_note 传空串清空。
        省略字段保留，任一项冲突则整批不写入。返回同序结果及新 revision。"""
        changes = [(item.sample_id, item) for item in items]
        rows = await to_thread(lora_eval_samples.review_many, training, changes)
        return {"items": [_sample_info(row) for row in rows]}
