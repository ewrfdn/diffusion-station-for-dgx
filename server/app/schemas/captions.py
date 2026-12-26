from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, StringConstraints

from .image_cache import ImageInfo

ProcessingStatus = Literal["pending", "running", "succeeded", "failed"]
CaptionItemStatus = Literal["active", "deleted"]
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Tags = Annotated[list[Tag], Field(max_length=100), AfterValidator(lambda tags: list(dict.fromkeys(tags)))]
GRADE_RANGES = {
    "S": range(90, 101),
    "A": range(80, 90),
    "B": range(65, 80),
    "C": range(50, 65),
    "D": range(50),
}


def caption_chars(caption: str | None) -> int:
    return len((caption or "").strip())


def caption_task_status(status: str, pause_requested: int) -> str:
    if pause_requested and status in ("pending", "running"):
        return "paused" if status == "pending" else "pausing"
    return status


@dataclass(frozen=True, slots=True)
class SeedCaptionItem:
    rel_path: str
    path: str
    file_sha256: str
    phash: str
    image_id: int | None = None
    tags: tuple[str, ...] = ()
    caption: str | None = None
    status: ProcessingStatus = "pending"
    info: ImageInfo | None = None


class CaptionItem(BaseModel):
    id: int
    task_id: str
    collection_id: str
    rel_path: str
    path: str
    image_id: int | None
    file_sha256: str
    phash: str
    tags: list[str]
    attribute: dict[str, Any]
    status: CaptionItemStatus
    processing_status: ProcessingStatus
    caption: str | None
    attempts: int
    last_error: str | None
    last_call_id: int | None
    revision: int
    created_at: datetime
    updated_at: datetime


class CaptionTaskCounts(BaseModel):
    active_total: int = 0
    deleted_total: int = 0
    succeeded: int = 0
    failed: int = 0
    pending: int = 0
    running: int = 0


class LlmCallRecord(BaseModel):
    id: int
    task_id: str
    task_input_dir: str | None = None
    template_name: str | None = None
    item_id: int | None
    item_rel_path: str | None = None
    template_id: int | None
    model_id: int | None
    model_key: str
    attempt: int
    status: Literal["succeeded", "failed"]
    http_status: int | None
    error: str | None
    prefix_hash: str
    caption: str | None
    input_tokens: int | None
    cached_tokens: int | None
    cache_write_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    usage_json: dict[str, Any] | None = None
    latency_ms: int | None
    started_at: datetime
    finished_at: datetime


class TokenSummary(BaseModel):
    calls_total: int = 0
    calls_succeeded: int = 0
    calls_failed: int = 0
    input_tokens: int = 0
    uncached_input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cache_hit_rate: float = 0.0
    avg_latency_ms: int | None = None


class TaskTokenSummary(TokenSummary):
    task_id: str
    input_dir: str
    template_name: str
    task_status: str
    created_at: datetime


class LlmCallExplorer(BaseModel):
    summary: TokenSummary
    tasks: list[TaskTokenSummary]
    items: list[LlmCallRecord]
    total: int
