"""Browse DPO originals and repairs by effective score, without requesting a model review."""

from asyncio import to_thread
from base64 import b64decode
from typing import Annotated, Any

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field, StrictBool

from ..config import Settings
from ..schemas.mcp import Offset, PageSize, StringId
from ..schemas.preferences import AbsoluteScore, Id, RepairRequest
from ..services.preference_repairs import MAX_REPAIR_BYTES, add_repair
from ..services.preference_scores import effective_scores
from ..services.training import TrainingService
from ..utils.errors import ServiceError
from .preview import image_link

READ_ONLY = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
Revision = Annotated[int, Field(strict=True, ge=0, lt=2**63 - 1)]
RepairImage = Annotated[str, Field(min_length=1, max_length=4 * ((MAX_REPAIR_BYTES + 2) // 3))]
RepairEvidence = Annotated[str, Field(max_length=2000)]
_AVAILABLE = """FROM preference_review_candidates
                WHERE group_id=? AND status='succeeded' AND file_state='available'"""


def _score_index(db, group_id, rows=None):
    """Take maxima before filtering or paging, using only the reviewable image pool."""
    scores = effective_scores(db, group_id)
    current, maxima = {}, {}
    if scores:
        if rows is None:
            rows = db.execute("SELECT id,prompt_item_id " + _AVAILABLE, (group_id,))
        for row in rows:
            pid, cid = row["prompt_item_id"], row["id"]
            value = scores.get(pid, {}).get(cid)
            if value is not None:
                current[cid] = value
                maxima[pid] = max(maxima.get(pid, 0), value["score"])
    return current, maxima, max(maxima.values(), default=None)


def _matches(score, threshold, include_unscored):
    if score is None:
        return include_unscored and threshold is None
    return threshold is None or score > threshold


def _groups(training, val_prompt_set_id, group_max_score_gt, include_unscored, offset, limit):
    items, total = [], 0
    with training._connect() as db:
        db.execute("BEGIN")
        groups = db.execute(
            """SELECT p.id AS group_id,p.run_id,p.val_prompt_set_id,p.created_at,
                      json_array_length(p.params_json,'$.prompts') AS prompt_count,
                      json_extract(r.runtime_json,'$.images_per_prompt') AS images_per_prompt,
                      json_extract(r.runtime_json,'$.seed_mode') AS seed_mode,
                      json_extract(r.runtime_json,'$.seed') AS seed,
                      coalesce(json_extract(r.asset_snapshot_json,'$.source_type'),'asset') AS source_type,
                      json_extract(r.asset_snapshot_json,'$.id') AS source_id,
                      json_extract(r.asset_snapshot_json,'$.name') AS source_name,
                      json_extract(r.asset_snapshot_json,'$.version') AS source_version,
                      r.set_name,r.lora_weight,
                      CASE WHEN r.stage IN ('pausing','paused') THEN r.stage ELSE r.status END AS status
               FROM preference_groups p JOIN lora_eval_runs r ON r.id=p.run_id
               WHERE p.group_type='DPO' AND (? IS NULL OR p.val_prompt_set_id=?)
               ORDER BY p.created_at DESC,p.id DESC""",
            (val_prompt_set_id, val_prompt_set_id),
        )
        for group in groups:
            scores, _, maximum = _score_index(db, group["group_id"])
            if not _matches(maximum, group_max_score_gt, include_unscored):
                continue
            if offset <= total < offset + limit:
                items.append({**group, "group_max_score": maximum, "scored_count": len(scores)})
            total += 1
    return {"items": items, "total": total}


def _candidates(
    training, group_id, *, prompt_item_id, prompt_max_score_gt, score_gt, winner_only,
    group_max_score_gt, group_winner_only, include_unscored, offset, limit,
):
    with training._connect() as db:
        db.execute("BEGIN")
        prompts = {row["prompt_item_id"]: row for row in db.execute(
            """SELECT p.prompt_item_id,p.prompt_index,p.label,p.prompt_text,
                      (SELECT coalesce(max(a.revision),0) FROM preference_annotations a
                       WHERE a.group_id=p.group_id AND a.prompt_item_id=p.prompt_item_id) AS revision
               FROM preference_group_prompts p JOIN preference_groups g ON g.id=p.group_id
               WHERE p.group_id=? AND g.group_type='DPO'""", (group_id,),
        )}
        if not prompts or (prompt_item_id is not None and prompt_item_id not in prompts):
            raise ServiceError(404, "找不到 DPO 素材组或提示词")
        rows = db.execute(
            """SELECT id,prompt_item_id,ordinal,source_candidate_id,generated_image_id,
                      width,height,seed_text,file_sha256 """ + _AVAILABLE + " ORDER BY prompt_index,ordinal,id",
            (group_id,),
        ).fetchall()
        scores, maxima, maximum = _score_index(db, group_id, rows)

    page: dict[str, Any] = {"items": [], "total": 0, "group_max_score": maximum}
    if not _matches(maximum, group_max_score_gt, include_unscored):
        return page
    for row in rows:
        pid, cid = row["prompt_item_id"], row["id"]
        if prompt_item_id is not None and pid != prompt_item_id:
            continue
        info = scores.get(cid, {})
        score, best = info.get("score"), maxima.get(pid)
        if not _matches(best, prompt_max_score_gt, include_unscored) or not _matches(score, score_gt, include_unscored):
            continue
        if winner_only and (score is None or score != best):
            continue
        if group_winner_only and (score is None or score != maximum):
            continue
        page["total"] += 1
        if offset < page["total"] <= offset + limit:
            page["items"].append({
                "group_id": group_id, **prompts[pid], "candidate_id": cid,
                "ordinal": row["ordinal"], "source_candidate_id": row["source_candidate_id"],
                "width": row["width"], "height": row["height"], "file_sha256": row["file_sha256"],
                "seed_text": str(row["seed_text"]) if row["seed_text"] is not None else None,
                "score": score, "score_source": info.get("source"), "score_evidence": info.get("evidence"),
                "score_components": info.get("components", {}), "score_revision": info.get("revision"),
                "annotation_id": info.get("annotation_id"), "prompt_max_score": best, "group_max_score": maximum,
                **image_link("preference_candidates", cid, row["generated_image_id"]),
            })
    return page


def _repair(training, settings, group_id, body, image_base64):
    try:
        content = b64decode(image_base64, validate=True)
    except ValueError:
        raise ServiceError(422, "image_base64 必须是图片的纯 Base64 编码，不接受路径或网址") from None
    if len(content) > MAX_REPAIR_BYTES:
        raise ServiceError(413, "修复图片不能超过 16 MiB")
    row = add_repair(training, settings, group_id, body, content)
    return {
        "group_id": row["group_id"], "prompt_item_id": row["prompt_item_id"], "candidate_id": row["id"],
        "source_candidate_id": row["source_candidate_id"], "revision": row["revision"],
        "score": row["score"], "score_source": row["score_source"], "file_sha256": row["file_sha256"],
        **image_link("preference_candidates", row["id"], row["generated_image_id"]),
    }


def register_preference_tools(mcp: FastMCP, training: TrainingService, settings: Settings) -> None:
    @mcp.tool(annotations=READ_ONLY)
    async def list_dpo_groups(
        val_prompt_set_id: StringId | None = None,
        group_max_score_gt: AbsoluteScore | None = None,
        include_unscored: StrictBool = False,
        offset: Offset = 0,
        limit: PageSize = 20,
    ) -> dict[str, Any]:
        """按新到旧列出 DPO 素材组及组内最高分，用 group_id 查询候选图。默认排除无分组。
        group_max_score_gt 要求全组可用图的最高有效分严格大于阈值（0–100）。"""
        return await to_thread(_groups, training, val_prompt_set_id, group_max_score_gt, include_unscored, offset, limit)

    @mcp.tool(annotations=READ_ONLY)
    async def list_dpo_candidates(
        group_id: Id,
        prompt_item_id: Id | None = None,
        prompt_max_score_gt: AbsoluteScore | None = None,
        score_gt: AbsoluteScore | None = None,
        winner_only: StrictBool = False,
        group_max_score_gt: AbsoluteScore | None = None,
        group_winner_only: StrictBool = False,
        include_unscored: StrictBool = False,
        offset: Offset = 0,
        limit: PageSize = 20,
    ) -> dict[str, Any]:
        """分页列出可用的 DPO 候选图及修复图、原始提示词、种子、评分依据、当前 revision 和 24 小时原图链接。
        人工评分优先，默认排除无分图。prompt_max_score_gt 筛同词最高分，score_gt 筛逐图分，group_max_score_gt 筛全组最高分。
        阈值均为严格大于。winner_only 只取同词最高分图，group_winner_only 只取全组最高分图，含并列。条件可叠加。"""
        return await to_thread(
            _candidates, training, group_id, prompt_item_id=prompt_item_id, prompt_max_score_gt=prompt_max_score_gt,
            score_gt=score_gt, winner_only=winner_only, group_max_score_gt=group_max_score_gt,
            group_winner_only=group_winner_only, include_unscored=include_unscored, offset=offset, limit=limit,
        )

    @mcp.tool(annotations=ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False,
    ))
    async def add_dpo_repair(
        group_id: Id,
        prompt_item_id: Id,
        source_candidate_id: Id,
        expected_revision: Revision,
        request_id: Id,
        score: AbsoluteScore,
        image_base64: RepairImage,
        evidence: RepairEvidence | None = None,
    ) -> dict[str, Any]:
        """仅在用户明确要求保存时，为同组同词的来源图追加人工修复图与 0–100 分评分。使用刚查询的 revision 和唯一 request_id。
        image_base64 只传与原图同分辨率的 PNG、JPEG 或 WebP 文件的纯 Base64，原文件最多 16 MiB。禁止路径和 URL。"""
        body = RepairRequest(
            prompt_item_id=prompt_item_id, source_candidate_id=source_candidate_id,
            expected_revision=expected_revision, request_id=request_id, score=score, evidence=evidence,
        )
        return await to_thread(_repair, training, settings, group_id, body, image_base64)
