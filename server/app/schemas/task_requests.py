from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, Json, StrictBool, StringConstraints

from .captions import (
    CaptionItem,
    CaptionItemStatus,
    CaptionTaskCounts,
    LlmCallRecord,
    Tags,
)
from .tasks import (
    CaptionConcurrency,
    CaptionModelId,
    CaptionParamsInput,
    CaptionTemplateId,
    ExtractionParams,
    Task,
)


class ExtractTaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["video_extract"]
    input_dir: Annotated[str, Field(min_length=1)]
    output_dir: Annotated[str, Field(min_length=1)]
    params: ExtractionParams


CollectionId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class CaptionArchiveCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    collection_id: CollectionId
    params: Json[CaptionParamsInput]


class CaptionTaskCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_type: Literal["image_caption"]
    input_dir: Annotated[str, Field(min_length=1)]
    collection_id: CollectionId
    source_task_id: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)] | None = None
    output_dir: Annotated[str, Field(min_length=1)] | None = None
    params: CaptionParamsInput


TaskCreate = Annotated[ExtractTaskCreate | CaptionTaskCreate, Field(discriminator="task_type")]


class CaptionRunOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")

    concurrency: CaptionConcurrency | None = None


class CaptionContinueOptions(CaptionRunOptions):
    model_id: CaptionModelId | None = None


class CaptionRelabelOptions(CaptionContinueOptions):
    template_id: CaptionTemplateId | None = None
    overwrite: StrictBool = False


class TaskList(BaseModel):
    items: list[Task]


class ImageRecord(BaseModel):
    id: int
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

    paths: Annotated[list[Annotated[str, Field(min_length=1, max_length=1024)]], Field(min_length=1, max_length=500)]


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


class CollectionImport(CollectionCreate):
    allow_unannotated: bool = False


class CaptionCollectionResponse(CollectionCreate):
    id: str
    status: Literal["active", "deleted"]
    created_at: str
    updated_at: str
    active_total: int
    deleted_total: int
    busy: bool


class CollectionImportResult(BaseModel):
    collection: CaptionCollectionResponse
    imported: int
    unannotated: int
    skipped: int
    renamed: int


class CollectionPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)] | None = None
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=2000)] | None = None
    status: CaptionItemStatus | None = None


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
