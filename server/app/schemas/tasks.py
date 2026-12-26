import builtins
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from .captions import Tags
from .llm import ANNOTATION_MAX_OUTPUT_TOKENS

CaptionConcurrency = Annotated[int, Field(strict=True, ge=1)]
CaptionOutputTokens = Annotated[int, Field(strict=True, ge=64, le=ANNOTATION_MAX_OUTPUT_TOKENS)]
CaptionModelId = Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]
CaptionTemplateId = Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]
CaptionRemark = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20)]
TaskAction = Literal["pause", "resume", "retry", "relabel"]


class ExtractionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_interval: Annotated[int, Field(strict=True, ge=1, le=1_000_000)]
    tags: Tags = Field(default_factory=list)


class CaptionReferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]


class CaptionReferenceSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    mime: str
    sha256: str
    bytes: int


class CaptionSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_name: str
    prompt_role: Literal["system", "user"] = "system"
    system_prompt: str
    # Existing tasks keep their original free-text contract on resume and relabel.
    annotation_schema: dict[str, Any] | None = None
    references: builtins.list[CaptionReferenceSnapshot] = Field(default_factory=list)


class CaptionParamsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: Tags = Field(default_factory=list)
    remark: CaptionRemark
    template_id: CaptionTemplateId
    model_id: CaptionModelId | None = None
    concurrency: CaptionConcurrency = 4
    overwrite: bool = False
    max_output_tokens: CaptionOutputTokens = ANNOTATION_MAX_OUTPUT_TOKENS
    references: Annotated[builtins.list[CaptionReferenceInput], Field(max_length=20)] = Field(default_factory=list)


class CaptionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Stored tasks created before remarks were introduced have no remark.
    tags: Tags = Field(default_factory=list)
    remark: CaptionRemark | None = None
    archive_name: str | None = None
    template_id: int
    model_id: int
    concurrency: CaptionConcurrency = 4
    overwrite: bool = False
    max_output_tokens: CaptionOutputTokens = ANNOTATION_MAX_OUTPUT_TOKENS
    references: builtins.list[CaptionReferenceInput] = Field(default_factory=list)
    snapshot: CaptionSnapshot


class Task(BaseModel):
    id: str
    task_type: str
    collection_id: str | None = None
    source_task_id: str | None = None
    status: Literal["pending", "running", "pausing", "paused", "succeeded", "failed", "cancelled"]
    input_dir: str
    output_dir: str
    params: ExtractionParams | CaptionParams | dict[str, Any]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    summary: dict[str, Any] | None
    created_by: Literal["admin"]
    result_dir: str | None
    deletion_pending: bool = False


@dataclass(frozen=True, slots=True)
class ExtractedImageRecord:
    video: str
    video_dir: str
    frame_index: int
    rel_path: str
    path: str
    phash: str
    file_sha256: str
    tags: list[str]
    width: int
    height: int
    file_size: int
    media_type: str | None = None
