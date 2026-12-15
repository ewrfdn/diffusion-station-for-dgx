from typing import Annotated, Any, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi import Path as ApiPath
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from ..models.captions import (
    CaptionItem,
    CaptionItemStatus,
    CaptionTaskCounts,
    LlmCallRecord,
    ProcessingStatus,
    Tags,
)
from ..models.tasks import (
    CaptionConcurrency,
    CaptionModelId,
    CaptionParamsInput,
    ExtractionParams,
    Task,
)
from ..services.directories import PREVIEW_IMAGE_MIME
from ..services.gallery import (
    ResultDataError,
    find_duplicates,
    list_images,
    resolve_image,
)
from .dependencies import Tasks, require_auth

collections_router = APIRouter(
    prefix="/caption-collections", tags=["标注集合"], dependencies=[Depends(require_auth)]
)
router = APIRouter(prefix="/tasks", tags=["tasks"], dependencies=[Depends(require_auth)])


class ExtractTaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["video_extract"]
    input_dir: Annotated[str, Field(min_length=1)]
    output_dir: Annotated[str, Field(min_length=1)]
    params: ExtractionParams


class CaptionTaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["image_caption"]
    input_dir: Annotated[str, Field(min_length=1)]
    collection_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    source_task_id: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None
    ) = None
    output_dir: Annotated[str, Field(min_length=1)] | None = None
    params: CaptionParamsInput


TaskCreate = Annotated[ExtractTaskCreate | CaptionTaskCreate, Field(discriminator="task_type")]


class CaptionRunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concurrency: CaptionConcurrency | None = None


class CaptionContinueOptions(CaptionRunOptions):
    model_id: CaptionModelId | None = None


class CaptionRelabelOptions(CaptionRunOptions):
    overwrite: StrictBool = False


class TaskList(BaseModel):
    items: list[Task]


class ImageRecord(BaseModel):
    path: str
    video: str
    phash: str
    file_sha256: str | None
    tags: list[str]
    url: str


class ImageList(BaseModel):
    items: list[ImageRecord]
    total: int


class ImageSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    paths: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=1024)]], Field(min_length=1, max_length=500)
    ]


class ImageDeletionRequest(ImageSelection):
    token: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ImageDeletion(BaseModel):
    images: int
    captions: int
    calls: int
    remaining: int
    token: str


class DuplicateSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threshold: Annotated[int, Field(strict=True, ge=0, le=64)]


class DuplicateSelection(DuplicateSearch):
    report_token: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class DuplicateDeletionRequest(DuplicateSelection):
    token: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class DuplicateImage(ImageRecord):
    distance: int


class DuplicateGroup(BaseModel):
    representative: ImageRecord
    duplicates: list[DuplicateImage]


class DuplicateReport(BaseModel):
    report_token: str
    threshold: int
    total: int
    duplicate_count: int
    groups: list[DuplicateGroup]


class CaptionItemResponse(CaptionItem):
    image_url: str


class CollectionCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] = ""


class CollectionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)] | None = None
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] | None = None
    status: CaptionItemStatus | None = None


@collections_router.get("")
def list_collections(service: Tasks):
    return {"items": service.captions.collections()}


@collections_router.post("", status_code=201)
def create_collection(service: Tasks, body: CollectionCreate):
    return service.captions.save_collection(**body.model_dump())


@collections_router.patch("/{collection_id}")
def update_collection(collection_id: str, service: Tasks, body: CollectionPatch):
    return service.captions.save_collection(collection_id, **body.model_dump(exclude_none=True))


class CaptionEditRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    caption: str
    expected_caption: str | None
    expected_revision: Annotated[int, Field(strict=True, ge=1)] | None = None
    tags: Tags | None = None
    attribute: dict[str, Any] | None = None


class CaptionItemList(BaseModel):
    items: list[CaptionItemResponse]
    total: int
    counts: CaptionTaskCounts


class CaptionItemBatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item_ids: Annotated[
        list[Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]], Field(min_length=1, max_length=500)
    ]


class CaptionItemBatchResponse(BaseModel):
    affected: int
    counts: CaptionTaskCounts


class LlmCallList(BaseModel):
    items: list[LlmCallRecord]
    total: int


@router.post("", status_code=201)
def create_task(body: TaskCreate, service: Tasks) -> Task:
    if isinstance(body, CaptionTaskCreate):
        return service.create_caption(
            body.input_dir, body.params, collection_id=body.collection_id, source_task_id=body.source_task_id
        )
    return service.create(body.input_dir, body.output_dir, body.params)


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
    return service.control(task_id, "relabel", options.concurrency, overwrite=options.overwrite)


@router.get("/{task_id}/images", response_model=ImageList)
def get_images(
    task_id: str,
    service: Tasks,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
) -> dict:
    try:
        return list_images(service.repository, service.result_dir(task_id), task_id, offset, limit)
    except ResultDataError as error:
        raise HTTPException(409, "任务图片索引不完整或无法读取") from error


@router.post("/{task_id}/images/delete-preview", response_model=ImageDeletion)
def preview_image_deletion(task_id: str, body: ImageSelection, service: Tasks) -> dict:
    return service.preview_image_deletion(task_id, body.paths)


@router.post("/{task_id}/images/batch-delete", response_model=ImageDeletion)
def delete_images(task_id: str, body: ImageDeletionRequest, service: Tasks) -> dict:
    return service.delete_images(task_id, body.paths, body.token)


@router.get("/{task_id}/images/{image_path:path}", response_class=FileResponse)
def get_image(task_id: str, image_path: str, service: Tasks) -> FileResponse:
    try:
        image = resolve_image(service.result_dir(task_id), image_path)
    except FileNotFoundError as error:
        raise HTTPException(404, "图片不存在") from error
    except ResultDataError as error:
        raise HTTPException(409, "任务图片索引不完整或无法读取") from error
    return FileResponse(image, media_type="image/jpeg", headers={"Cache-Control": "private, no-cache"})


@router.post("/{task_id}/duplicates", response_model=DuplicateReport)
def get_duplicates(task_id: str, body: DuplicateSearch, service: Tasks) -> dict:
    try:
        return find_duplicates(service.repository, service.result_dir(task_id), task_id, body.threshold)
    except ResultDataError as error:
        raise HTTPException(409, "任务图片索引不完整或无法读取") from error


@router.post("/{task_id}/duplicates/delete-preview", response_model=ImageDeletion)
def preview_duplicate_deletion(task_id: str, body: DuplicateSelection, service: Tasks) -> dict:
    return service.process_duplicates(task_id, body.threshold, body.report_token)


@router.post("/{task_id}/duplicates/delete", response_model=ImageDeletion)
def delete_duplicates(task_id: str, body: DuplicateDeletionRequest, service: Tasks) -> dict:
    return service.process_duplicates(task_id, body.threshold, body.report_token, token=body.token)


def _caption_item_response(task_id: str, item: CaptionItem) -> CaptionItemResponse:
    encoded_task = quote(task_id, safe="")
    prefix = "caption-collections" if task_id.startswith("cc_") else "tasks"
    return CaptionItemResponse(
        **item.model_dump(),
        image_url=f"/api/{prefix}/{encoded_task}/caption-items/{item.id}/image",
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
        offset=offset,
        limit=limit,
    )
    return CaptionItemList(
        items=[_caption_item_response(task_id, item) for item in items],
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
    return _caption_item_response(task_id, service.get_caption_item_detail(task_id, item_id))


@collections_router.patch("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
@router.patch("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
def edit_caption_item(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    body: CaptionEditRequest,
    service: Tasks,
) -> CaptionItemResponse:
    item = service.edit_caption_item(task_id, item_id, **body.model_dump())
    return _caption_item_response(task_id, item)


@collections_router.delete("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
@router.delete("/{task_id}/caption-items/{item_id}", response_model=CaptionItemResponse)
def delete_caption_item(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    service: Tasks,
) -> CaptionItemResponse:
    item = service.soft_delete_caption_item(task_id, item_id)
    return _caption_item_response(task_id, item)


@collections_router.post("/{task_id}/caption-items/{item_id}/restore", response_model=CaptionItemResponse)
@router.post("/{task_id}/caption-items/{item_id}/restore", response_model=CaptionItemResponse)
def restore_caption_item(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    service: Tasks,
) -> CaptionItemResponse:
    item = service.restore_caption_item(task_id, item_id)
    return _caption_item_response(task_id, item)


@collections_router.get("/{task_id}/caption-items/{item_id}/image", response_class=FileResponse)
@router.get("/{task_id}/caption-items/{item_id}/image", response_class=FileResponse)
def get_caption_item_image(
    task_id: str,
    item_id: Annotated[int, ApiPath(gt=0, le=2**53 - 1)],
    service: Tasks,
) -> FileResponse:
    image = service.resolve_caption_item_image(task_id, item_id)
    mime = PREVIEW_IMAGE_MIME.get(image.suffix.lower(), "application/octet-stream")
    return FileResponse(image, media_type=mime, headers={"Cache-Control": "private, no-cache"})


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
