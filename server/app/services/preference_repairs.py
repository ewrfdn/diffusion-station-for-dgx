"""Append a scored manual repair without altering a generated image or its dispatch plan."""

import hashlib
import json
import logging
import os
import re
from contextlib import suppress
from io import BytesIO
from uuid import uuid4

from PIL import Image, ImageOps

from ..schemas.image_cache import ImageInfo
from ..schemas.preferences import ManualScore, RepairRequest, ScorePatch
from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from . import preference_annotations as annotations
from .generation import _checked_path
from .images import register_image
from .preference_groups import active_review

MAX_REPAIR_BYTES = 16 * 1024 * 1024
logger = logging.getLogger("uvicorn.error")


def _normalize(content, size):
    if len(content) > MAX_REPAIR_BYTES:
        raise ServiceError(413, "修复图不能超过 16 MiB")
    try:
        with Image.open(BytesIO(content), formats=["PNG", "JPEG", "WEBP"]) as image:
            if image.size not in (size, size[::-1]) or getattr(image, "is_animated", False):
                raise ServiceError(422, "请上传与原图尺寸一致的静态修复图")
            image = ImageOps.exif_transpose(image)
            if image.size != size:
                raise ServiceError(422, "请上传与原图尺寸一致的静态修复图")
            rgba = image.convert("RGBA")
            if rgba.getextrema()[3][0] != 255:
                raise ServiceError(422, "请先将修复图合并到不透明背景")
            rgb = rgba.convert("RGB")
            rgb.info.clear()
            buffer = BytesIO()
            rgb.save(buffer, format="PNG")
            return buffer.getvalue(), hashlib.sha256(rgb.tobytes()).digest()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise ServiceError(422, "请上传有效的 PNG、JPEG 或 WebP 图片") from exc


def _response(row, body):
    return {
        "id": row["id"], "group_id": row["group_id"], "prompt_item_id": row["prompt_item_id"],
        "source_candidate_id": row["source_candidate_id"], "generated_image_id": row["generated_image_id"],
        "ordinal": row["ordinal"], "file_sha256": row["file_sha256"], "score": body.score,
        "score_source": "human", "revision": body.expected_revision + 1,
    }


def _patch(body, cid):
    return ScorePatch(
        prompt_item_id=body.prompt_item_id, expected_revision=body.expected_revision, request_id=body.request_id,
        scores=[ManualScore(candidate_id=cid, score=body.score)], evidence=body.evidence,
    )


def _value(patch, body):
    return {**annotations._human_value(patch), "repair_source_candidate_id": body.source_candidate_id}


def _check(db, training, group_id, body, patch, digest):
    from ..llm.preference_review import single_review_active

    args = (group_id, body.prompt_item_id)
    prior = db.execute(
        """SELECT a.revision,a.validate_json,r.* FROM preference_annotations a
           LEFT JOIN preference_repairs r ON a.group_id=r.group_id AND a.prompt_item_id=r.prompt_item_id
                                         AND a.request_id=r.request_id
           WHERE a.group_id=? AND a.prompt_item_id=? AND a.request_id=?""", (*args, body.request_id),
    ).fetchone()
    if prior:
        if (prior["id"] and prior["file_sha256"] == digest and prior["revision"] == body.expected_revision + 1
                and json.loads(prior["validate_json"]) == _value(_patch(body, prior["id"]), body)):
            return _response(prior, body)
        raise ServiceError(409, "同一个请求 ID 已用于其他标注")
    annotations.check_request(db, group_id, patch, replay=False)
    if active_review(db, group_id) or single_review_active(training, group_id):
        raise ServiceError(409, "请等待当前模型评审结束后再添加修复图")
    if db.execute(
        "SELECT 1 FROM preference_review_candidates WHERE group_id=? AND file_sha256=?", (group_id, digest),
    ).fetchone():
        raise ServiceError(409, "这张图片已在素材组中")
    return None


def _verify_originals(root, rows, pixel_hash):
    for row in rows:
        path = _checked_path(root, f"generated/{row['generated_image_id']}/image.png")
        try:
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != row["file_sha256"]:
                    raise ServiceError(409, "有候选图缺失或内容已改变，请刷新后重试")
                stream.seek(0)
                with Image.open(stream, formats=["PNG"]) as image:
                    if hashlib.sha256(image.convert("RGB").tobytes()).digest() == pixel_hash:
                        raise ServiceError(409, "这张图片已在素材组中")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ServiceError(409, "有候选图缺失或内容已改变，请刷新后重试") from exc


def add_repair(training, settings, group_id: str, body: RepairRequest, content: bytes):
    """The archive, manual score and revision become visible together on commit."""
    args = (group_id, body.prompt_item_id)
    with training._connect() as db:
        originals = db.execute(
            """SELECT id,generated_image_id,width,height,file_sha256 FROM preference_review_candidates
               WHERE group_id=? AND prompt_item_id=? AND source_candidate_id IS NULL""", args,
        ).fetchall()
    source = next((r for r in originals if r["id"] == body.source_candidate_id), None)
    if not source:
        raise ServiceError(422, "来源图必须是该组同一条提示词下的原始候选图")
    if not source["width"] or not source["height"]:
        raise ServiceError(409, "该提示词尚有图片未生成或不可用")
    data, pixels = _normalize(content, (source["width"], source["height"]))
    digest = hashlib.sha256(data).hexdigest()
    cid, gid = "pr_" + uuid4().hex, "gi_" + uuid4().hex + uuid4().hex
    patch = _patch(body, cid)
    with training._connect() as db:
        db.execute("BEGIN")
        prior = _check(db, training, group_id, body, patch, digest)
        if prior:
            return prior
    root = settings.train_work_root.resolve()
    _verify_originals(root, originals, pixels)
    target = _checked_path(root, f"generated/{gid}/image.png")
    with training.resource_lock:
        target.parent.mkdir(parents=True, exist_ok=False)
        committed = False
        try:
            with target.open("xb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            with training._connect() as db, db:
                db.execute("BEGIN IMMEDIATE")
                prior = _check(db, training, group_id, body, patch, digest)
                if prior:
                    return prior
                info = ImageInfo(digest, len(data), source["width"], source["height"], "image/png")
                row = db.execute(
                    """INSERT INTO preference_repairs
                       (id,group_id,prompt_item_id,source_candidate_id,ordinal,generated_image_id,file_sha256,
                        file_size_bytes,request_id,created_at,content_image_id)
                       VALUES (?,?,?,?,(SELECT count(*) FROM preference_review_candidates
                                        WHERE group_id=? AND prompt_item_id=?),?,?,?,?,?,?) RETURNING *""",
                    (cid, *args, body.source_candidate_id, *args, gid, digest, len(data), body.request_id,
                     utc_now_iso(), register_image(db, info)),
                ).fetchone()
                annotations._insert(db, group_id, patch, actor="human", ref="operator", role="decision",
                                    value=_value(patch, body), request_id=body.request_id)
            committed = True
            return _response(row, body)
        finally:
            if not committed:
                target.unlink(missing_ok=True)
                with suppress(OSError):
                    target.parent.rmdir()


def cleanup_repairs(root, ids):
    """Called only after successful group deletion under the training resource lock."""
    for gid in ids:
        if not re.fullmatch(r"gi_[a-f0-9]{64}", gid):
            continue
        try:
            path = _checked_path(root.resolve(), f"generated/{gid}/image.png")
            path.unlink(missing_ok=True)
            with suppress(OSError):
                path.parent.rmdir()
        except (OSError, ServiceError):
            logger.warning("Could not remove deleted repair %s", gid)
