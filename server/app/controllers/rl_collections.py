from __future__ import annotations

import asyncio
import re
from functools import partial
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask
from starlette.datastructures import UploadFile

from ..schemas.training import (
    RlAppend,
    RlCollectionName,
    RlCommit,
    RlExport,
    RlPairEdit,
    RlPart,
)
from ..services import mask_dpo_zip, rl_collections, rl_imports, rl_items, thumbnails
from .archive_form import archive_form, limited_form
from .dependencies import DatasetExporter, Training

router = APIRouter(prefix="/rl-collections")


@router.get("")
def collections(training: Training):
    return {"items": rl_collections.list_collections(training)}


@router.post("", status_code=201)
def create_collection(body: RlCollectionName, training: Training):
    return rl_collections.create(training, **body.model_dump())


@router.post("/import", status_code=201, openapi_extra={
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["file", "display_name"],
        "properties": {"file": {"type": "string", "format": "binary"}, **RlCollectionName.model_json_schema()["properties"]},
    }}}},
})
async def import_zip(request: Request, exporter: DatasetExporter):
    async with archive_form(request, RlCollectionName, mask_dpo_zip.MAX_BYTES, field="file") as (file, body):
        return await asyncio.to_thread(rl_imports.import_zip, exporter, file.file, file.filename or "",
                                       file.size, **body.model_dump())


@router.post("/imports", status_code=201)
def start_import(body: RlCollectionName | RlAppend, exporter: DatasetExporter):
    return rl_imports.create(exporter, **body.model_dump())


@router.get("/imports/{uid}")
def import_status(uid: str, exporter: DatasetExporter):
    return rl_imports.status(exporter, uid)


@router.post("/imports/{uid}/parts", openapi_extra={
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["file"], "properties": {"file": {"type": "string", "format": "binary"}},
    }}}},
})
async def add_part(uid: str, request: Request, exporter: DatasetExporter):
    async with archive_form(request, RlPart, mask_dpo_zip.MAX_BYTES, field="file") as (file, _):
        return await asyncio.to_thread(rl_imports.add_part, exporter, uid, file.file, file.filename or "", file.size)


@router.delete("/imports/{uid}/parts/{part_id}")
def remove_part(uid: str, part_id: str, exporter: DatasetExporter):
    return rl_imports.remove(exporter, uid, part_id)


@router.delete("/imports/{uid}")
def discard_import(uid: str, exporter: DatasetExporter):
    return rl_imports.remove(exporter, uid)


@router.post("/imports/{uid}/recheck")
def recheck_import(uid: str, exporter: DatasetExporter):
    return rl_imports.recheck(exporter, uid)


@router.post("/imports/{uid}/commit", status_code=201)
def commit_import(uid: str, body: RlCommit, exporter: DatasetExporter):
    return rl_imports.commit(exporter, uid, body.part_ids)


@router.patch("/{cid}")
def rename_collection(cid: str, body: RlCollectionName, training: Training):
    return rl_collections.update(training, cid, **body.model_dump())


@router.delete("/{cid}")
def trash_collection(cid: str, training: Training):
    return rl_collections.update(training, cid, deleted=True)


@router.post("/{cid}/restore")
def restore_collection(cid: str, training: Training):
    return rl_collections.update(training, cid, deleted=False)


@router.get("/{cid}/pairs")
def pairs(cid: str, training: Training, deleted: bool = False,
          offset: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=100)):
    return rl_items.list_pairs(training, cid, offset, limit, deleted)


@router.post("/{cid}/pairs", status_code=201, openapi_extra={
    "requestBody": {"required": True, "content": {"multipart/form-data": {"schema": {
        "type": "object", "required": ["chosen", "rejected", "prompt"],
        "properties": {"prompt": {"type": "string"}, **{
            role: {"type": "string", "format": "binary"} for role in ("chosen", "rejected", "mask")
        }},
    }}}},
})
async def add_pair(cid: str, request: Request, exporter: DatasetExporter):
    invalid = "请上传优选图、劣选图和完整提示词，可附加一张掩码"
    too_large = "单个图片文件不能超过 16 MiB"
    async with limited_form(request, max_bytes=3 * mask_dpo_zip.MAX_FILE_BYTES, max_files=3,
                            max_fields=1, invalid=invalid, too_large=too_large) as form:
        prompt = form.get("prompt")
        if not isinstance(prompt, str) or set(form) - {"chosen", "rejected", "mask", "prompt"}:
            raise HTTPException(422, invalid)
        files = {}
        for role in ("chosen", "rejected", "mask"):
            if role == "mask" and role not in form:
                continue
            file = form.get(role)
            if not isinstance(file, UploadFile) or not file.size:
                raise HTTPException(422, invalid)
            if file.size > mask_dpo_zip.MAX_FILE_BYTES:
                raise HTTPException(413, too_large)
            files[role] = file
        return await asyncio.to_thread(rl_items.add_pair, exporter, cid, prompt, files)


@router.patch("/{cid}/pairs/{pid}")
def edit_pair(cid: str, pid: str, body: RlPairEdit, training: Training):
    return rl_items.change_pair(training, cid, pid, **body.model_dump())


@router.delete("/{cid}/pairs/{pid}")
def trash_pair(cid: str, pid: str, training: Training):
    return rl_items.change_pair(training, cid, pid, deleted=True)


@router.post("/{cid}/pairs/{pid}/restore")
def restore_pair(cid: str, pid: str, training: Training):
    return rl_items.change_pair(training, cid, pid, deleted=False)


def pair_response(data, mime, thumbnail):
    if thumbnail:
        data, mime = thumbnails.encode_thumbnail(data), "image/webp"
    return Response(data, media_type=mime, headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/{cid}/pairs/{pid}/{role}", response_class=Response)
def pair_image(cid: str, pid: str, role: Literal["chosen", "rejected", "mask"], exporter: DatasetExporter,
               thumbnail: bool = False):
    return pair_response(*rl_items.pair_image(exporter, cid, pid, role), thumbnail)


@router.post("/{cid}/export", status_code=201)
def export_dataset(cid: str, body: RlExport, exporter: DatasetExporter):
    return rl_items.export(exporter, cid, **body.model_dump())


@router.get("/{cid}/download", response_class=StreamingResponse)
def download_zip(cid: str, exporter: DatasetExporter):
    name, stream, size = rl_items.download(exporter, cid)
    filename = re.sub(r'[\x00-\x1f<>:"/\\|?*]', "_", name).strip(". ") or "rl"
    return StreamingResponse(
        iter(partial(stream.read, 1024 * 1024), b""), media_type="application/zip",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}.zip",
                 "Content-Length": str(size), "Cache-Control": "private, no-store"},
        background=BackgroundTask(stream.close),
    )
