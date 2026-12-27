from asyncio import to_thread
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi import Path as ApiPath
from fastapi.responses import FileResponse
from pydantic import BaseModel, ValidationError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import ClientDisconnect

from ..schemas.captions import CaptionItem, CaptionItemStatus, ProcessingStatus
from ..schemas.task_requests import (
    CaptionArchiveCreate,
    CaptionContinueOptions,
    CaptionEditRequest,
    CaptionItemBatchRequest,
    CaptionItemBatchResponse,
    CaptionItemList,
    CaptionItemResponse,
    CaptionRelabelOptions,
    CaptionTaskCreate,
    CollectionCreate,
    CollectionImport,
    CollectionImportResult,
    CollectionPatch,
    DuplicateDeletionRequest,
    DuplicateReport,
    DuplicateSearch,
    DuplicateSelection,
    ImageDeletion,
    ImageDeletionRequest,
    ImageList,
    ImageSelection,
    LlmCallList,
    TaskCreate,
    TaskList,
)
from ..schemas.tasks import Task
from ..services.caption_archive import MAX_ARCHIVE_BYTES
from .dependencies import Tasks, require_auth
from .images import get_image

collections_router = APIRouter(
    prefix="/caption-collections", tags=["标注集合"], dependencies=[Depends(require_auth)]
)
router = APIRouter(prefix="/tasks", tags=["tasks"], dependencies=[Depends(require_auth)])


@collections_router.get("")
def list_collections(service: Tasks):
    return {"items": service.captions.collections()}


@collections_router.post("", status_code=201)
def create_collection(service: Tasks, body: CollectionCreate):
    return service.captions.save_collection(**body.model_dump())


@collections_router.patch("/{collection_id}")
def update_collection(collection_id: str, service: Tasks, body: CollectionPatch):
    return service.captions.save_collection(collection_id, **body.model_dump(exclude_none=True))


@router.post("", status_code=201)
def create_task(body: TaskCreate, service: Tasks) -> Task:
    if isinstance(body, CaptionTaskCreate):
        return service.create_caption(
            body.input_dir, body.params, collection_id=body.collection_id, source_task_id=body.source_task_id
        )
    return service.create(body.input_dir, body.output_dir, body.params)


@asynccontextmanager
async def _archive_form(request: Request, model: type[BaseModel]):
    # Parse after authentication. Limit the stream as well as the file, including chunked requests.
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "multipart/form-data":
        raise HTTPException(415, "请选择一个 ZIP 压缩包")
    max_request = MAX_ARCHIVE_BYTES + 1024**2
    too_large = "ZIP 压缩包不能超过 2 GB"
    length = request.headers.get("content-length", "")
    if length.isdecimal() and int(length) > max_request:
        raise HTTPException(413, too_large)

    async def limited_body():
        received = 0
        async for chunk in request.stream():
            received += len(chunk)
            if received > max_request:
                raise HTTPException(413, too_large)
            yield chunk

    try:
        form = await MultiPartParser(
            request.headers, limited_body(), max_files=1, max_fields=len(model.model_fields),
        ).parse()
    except ClientDisconnect as error:
        raise HTTPException(400, "上传已中断") from error
    except (MultiPartException, ValueError) as error:
        raise HTTPException(400, "请上传一个 ZIP 压缩包并填写标注参数") from error
    except OSError as error:
        raise HTTPException(500, "无法暂存 ZIP，请检查服务器临时目录和磁盘空间") from error

    try:
        archive = form.get("archive")
        if not isinstance(archive, UploadFile) or not archive.size:
            raise HTTPException(422, "请选择一个非空的 ZIP 压缩包")
        if archive.size > MAX_ARCHIVE_BYTES:
            raise HTTPException(413, too_large)
        if len(form.multi_items()) != len(form):
            raise HTTPException(400, "请上传一个 ZIP 压缩包并填写标注参数")
        try:
            body = model.model_validate({k: v for k, v in form.items() if k != "archive"})
        except ValidationError as error:
            raise HTTPException(422, error.errors(include_input=False, include_context=False)) from error
        yield archive, body
    finally:
        await form.close()


@collections_router.post("/import", status_code=201, response_model=CollectionImportResult, openapi_extra={
    "requestBody": {
        "required": True,
        "content": {"multipart/form-data": {"schema": {
            "type": "object",
            "required": ["archive", "name"],
            "properties": {
                "archive": {"type": "string", "format": "binary", "description": "图片与同名标注 JSON 的 ZIP"},
                **CollectionImport.model_json_schema()["properties"],
            },
        }}},
    },
})
async def import_caption_collection(request: Request, service: Tasks):
    """从 ZIP 直接创建标注集合，默认跳过没有同名 JSON 的图片。"""
    async with _archive_form(request, CollectionImport) as (archive, body):
        return await run_in_threadpool(
            service.captions.import_collection, service.directories.output_roots[0],
            archive.file, archive.filename or "", **body.model_dump(),
        )


@router.post("/caption-archive", status_code=201, openapi_extra={
    "requestBody": {
        "required": True,
        "content": {"multipart/form-data": {"schema": {
            "type": "object",
            "required": ["archive", "collection_id", "params"],
            "properties": {
                "archive": {"type": "string", "format": "binary", "description": "ZIP 图片压缩包"},
                "collection_id": {"type": "string"},
                "params": {"type": "string", "example": '{"template_id":1,"remark":"第一批"}'},
            },
        }}},
    },
})
async def create_caption_archive(request: Request, service: Tasks) -> Task:
    """从 ZIP 创建标注任务。params 是与目录标注相同的 JSON 参数字符串。"""
    async with _archive_form(request, CaptionArchiveCreate) as (archive, body):
        return await run_in_threadpool(
            service.create_caption_archive, archive.file, archive.filename or "", body.params,
            collection_id=body.collection_id,
        )


@router.get("")
def get_tasks(service: Tasks) -> TaskList:
    return TaskList(items=service.list())


@router.get("/{task_id}")
def get_task(task_id: str, service: Tasks) -> Task:
    return service.get(task_id)


@router.delete("/{task_id}")
def delete_task(task_id: str, service: Tasks) -> dict[str, bool]:
    service.delete(task_id)
    return {"deleted": True}


@router.post("/{task_id}/pause")
def pause_task(task_id: str, service: Tasks) -> Task:
    return service.control(task_id, "pause")


@router.post("/{task_id}/resume")
def resume_task(task_id: str, service: Tasks, body: CaptionContinueOptions | None = None) -> Task:
    options = body or CaptionContinueOptions()
    return service.control(task_id, "resume", options.concurrency, model_id=options.model_id)


@router.post("/{task_id}/retry")
def retry_task(task_id: str, service: Tasks, body: CaptionContinueOptions | None = None) -> Task:
    options = body or CaptionContinueOptions()
    return service.control(task_id, "retry", options.concurrency, model_id=options.model_id)


@router.post("/{task_id}/relabel")
def relabel_task(task_id: str, service: Tasks, body: CaptionRelabelOptions | None = None) -> Task:
    options = body or CaptionRelabelOptions()
    return service.control(
        task_id, "relabel", options.concurrency,
        model_id=options.model_id, template_id=options.template_id, overwrite=options.overwrite,
    )


@router.get("/{task_id}/images", response_model=ImageList)
def get_images(
    task_id: str,
    service: Tasks,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
) -> dict:
    return service.list_images(task_id, offset, limit)


@router.post("/{task_id}/images/delete-preview", response_model=ImageDeletion)
def preview_image_deletion(task_id: str, body: ImageSelection, service: Tasks) -> dict:
    return service.preview_image_deletion(task_id, body.paths)


@router.post("/{task_id}/images/batch-delete", response_model=ImageDeletion)
def delete_images(task_id: str, body: ImageDeletionRequest, service: Tasks) -> dict:
    return service.delete_images(task_id, body.paths, body.token)


@router.get("/{task_id}/images/{image_path:path}", response_class=Response, deprecated=True)
async def get_frame_image(request: Request, task_id: str, image_path: str, service: Tasks) -> Response:
    try:
        item_id = await to_thread(service.frame_image_id, task_id, image_path)
    except FileNotFoundError as error:
        raise HTTPException(404, "图片不存在") from error
    return await get_image(request, str(item_id), "frame")


@router.post("/{task_id}/duplicates", response_model=DuplicateReport)
def get_duplicates(task_id: str, body: DuplicateSearch, service: Tasks) -> dict:
    return service.find_duplicates(task_id, body.threshold)


@router.post("/{task_id}/duplicates/delete-preview", response_model=ImageDeletion)
def preview_duplicate_deletion(task_id: str, body: DuplicateSelection, service: Tasks) -> dict:
    return service.process_duplicates(task_id, body.threshold, body.report_token)


@router.post("/{task_id}/duplicates/delete", response_model=ImageDeletion)
def delete_duplicates(task_id: str, body: DuplicateDeletionRequest, service: Tasks) -> dict:
    return service.process_duplicates(task_id, body.threshold, body.report_token, token=body.token)


def _caption_item_response(item: CaptionItem) -> CaptionItemResponse:
    return CaptionItemResponse(
        **item.model_dump(),
        image_url=f"/api/images/{item.id}?type=caption&variant=original",
    )


@collections_router.get("/{task_id}/caption-items", response_model=CaptionItemList)
@router.get("/{task_id}/caption-items", response_model=CaptionItemList)
def get_caption_items(
    task_id: str,
    service: Tasks,
    status: CaptionItemStatus | ProcessingStatus | None = None,
    processing_status: ProcessingStatus | None = None,
    deleted: Literal["active", "deleted", "all"] = "active",
    q: str | None = None,
    min_caption_chars: Annotated[int | None, Query(ge=0, le=2**53 - 1)] = None,
    max_caption_chars: Annotated[int | None, Query(ge=0, le=2**53 - 1)] = None,
    min_total_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    max_total_score: Annotated[int | None, Query(ge=0, le=100)] = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CaptionItemList:
    if status in ("active", "deleted"):
        deleted, status = status, None
    items, total, counts = service.list_caption_items(
        task_id,
        status=processing_status or status,
        deleted=deleted,
        query=q,
        min_caption_chars=min_caption_chars,
        max_caption_chars=max_caption_chars,
        min_total_score=min_total_score,
        max_total_score=max_total_score,
        offset=offset,
        limit=limit,
    )
    return CaptionItemList(
        items=[_caption_item_response(item) for item in items],
        total=total,
        counts=counts,
    )


@collections_router.post("/{task_id}/caption-items/batch-delete", response_model=CaptionItemBatchResponse)
@router.post("/{task_id}/caption-items/batch-delete", response_model=CaptionItemBatchResponse)
def batch_delete_caption_items(
    task_id: str,
    body: CaptionItemBatchRequest,
    service: Tasks,
) -> CaptionItemBatchResponse:
    affected, counts = service.batch_soft_delete_caption_items(task_id, body.item_ids)
    return CaptionItemBatchResponse(affected=affected, counts=counts)


@collections_router.post("/{task_id}/caption-items/batch-restore", response_model=CaptionItemBatchResponse)
@router.post("/{task_id}/caption-items/batch-restore", response_model=CaptionItemBatchResponse)
def batch_restore_caption_items(
    task_id: str,
    body: CaptionItemBatchRequest,
    service: Tasks,
) -> CaptionItemBatchResponse:
    affected, counts = service.batch_restore_caption_items(task_id, body.item_ids)
    return CaptionItemBatchResponse(affected=affected, counts=counts)


@collections_router.get("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
@router.get("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
def get_caption_item_detail(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    service: Tasks,
) -> CaptionItemResponse:
    return _caption_item_response(service.get_caption_item_detail(task_id, item_id))


@collections_router.patch("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
@router.patch("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
def edit_caption_item(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    body: CaptionEditRequest,
    service: Tasks,
) -> CaptionItemResponse:
    item = service.edit_caption_item(task_id, item_id, **body.model_dump())
    return _caption_item_response(item)


@collections_router.delete("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
@router.delete("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
def delete_caption_item(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    service: Tasks,
) -> CaptionItemResponse:
    item = service.soft_delete_caption_item(task_id, item_id)
    return _caption_item_response(item)


@collections_router.post("/{task_id}/caption-items/{item_id}/restore", response_model=CaptionItemResponse)
@router.post("/{task_id}/caption-items/{item_id}/restore", response_model=CaptionItemResponse)
def restore_caption_item(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    service: Tasks,
) -> CaptionItemResponse:
    item = service.restore_caption_item(task_id, item_id)
    return _caption_item_response(item)


@collections_router.get("/{task_id}/caption-items/{item_id}/image", response_class=Response, deprecated=True)
@router.get("/{task_id}/caption-items/{item_id}/image", response_class=Response, deprecated=True)
async def get_caption_item_image(
    request: Request,
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    service: Tasks,
) -> Response:
    await to_thread(service.get_caption_item_detail, task_id, item_id)
    return await get_image(request, str(item_id), "caption")


@router.get("/{task_id}/references/{index}", response_class=FileResponse)
def get_task_reference(
    task_id: str,
    index: Annotated[int, ApiPath(ge=1, le=100)],
    service: Tasks,
) -> FileResponse:
    ref_file, mime = service.resolve_reference(task_id, index)
    return FileResponse(ref_file, media_type=mime, headers={"Cache-Control": "private, max-age=300"})


@router.get("/{task_id}/llm-calls", response_model=LlmCallList)
def get_llm_calls(
    task_id: str,
    service: Tasks,
    item_id: Annotated[int, Query(gt=0, le=2**53 - 1)] | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> LlmCallList:
    items, total = service.list_llm_calls(task_id, item_id=item_id, offset=offset, limit=limit)
    return LlmCallList(items=items, total=total)
