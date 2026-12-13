from typing import Annotated, Literal
from urllib.parse import quote

from fastapi import APIRouter, Depends, HTTPException, Path as ApiPath, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from ..models.captions import CaptionItem, CaptionItemStatus, LlmCallRecord
from ..models.tasks import CaptionParamsInput, ExtractionParams, Task
from ..services.directories import PREVIEW_IMAGE_MIME
from ..services.gallery import ResultDataError, find_duplicates, list_images, resolve_image
from .dependencies import Tasks, require_auth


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
    output_dir: Annotated[str, Field(min_length=1)] | None = None
    params: CaptionParamsInput


TaskCreate = Annotated[ExtractTaskCreate | CaptionTaskCreate, Field(discriminator="task_type")]


class TaskList(BaseModel):
    items: list[Task]


class ImageRecord(BaseModel):
    path: str
    video: str
    phash: str
    tags: list[str]
    url: str


class ImageList(BaseModel):
    items: list[ImageRecord]
    total: int


class DuplicateSearch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threshold: Annotated[int, Field(strict=True, ge=0, le=64)]


class DuplicateImage(ImageRecord):
    distance: int


class DuplicateGroup(BaseModel):
    representative: ImageRecord
    duplicates: list[DuplicateImage]


class DuplicateReport(BaseModel):
    threshold: int
    total: int
    duplicate_count: int
    groups: list[DuplicateGroup]


class CaptionItemResponse(CaptionItem):
    image_url: str


class CaptionItemList(BaseModel):
    items: list[CaptionItemResponse]
    total: int


class LlmCallList(BaseModel):
    items: list[LlmCallRecord]
    total: int


@router.post("", status_code=201)
def create_task(body: TaskCreate, service: Tasks) -> Task:
    if isinstance(body, CaptionTaskCreate):
        return service.create_caption(body.input_dir, body.params)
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


@router.post("/{task_id}/retry")
def retry_task(task_id: str, service: Tasks) -> Task:
    return service.retry(task_id)


@router.get("/{task_id}/images", response_model=ImageList)
def get_images(
    task_id: str,
    service: Tasks,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 60,
) -> dict:
    try:
        return list_images(service.result_dir(task_id), task_id, offset, limit)
    except ResultDataError as error:
        raise HTTPException(409, "任务图片索引不完整或无法读取") from error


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
        return find_duplicates(service.result_dir(task_id), task_id, body.threshold)
    except ResultDataError as error:
        raise HTTPException(409, "任务图片索引不完整或无法读取") from error


@router.get("/{task_id}/caption-items", response_model=CaptionItemList)
def get_caption_items(
    task_id: str,
    service: Tasks,
    status: CaptionItemStatus | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> CaptionItemList:
    items, total = service.list_caption_items(task_id, status=status, offset=offset, limit=limit)
    encoded_task = quote(task_id, safe="")
    return CaptionItemList(
        items=[
            CaptionItemResponse(
                **item.model_dump(),
                image_url=f"/api/tasks/{encoded_task}/caption-items/{item.id}/image",
            )
            for item in items
        ],
        total=total,
    )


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
