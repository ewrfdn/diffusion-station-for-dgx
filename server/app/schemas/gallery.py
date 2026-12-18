from dataclasses import dataclass
from typing import TypedDict


class ImageRecord(TypedDict):
    id: int
    path: str
    video: str
    phash: str
    file_sha256: str | None
    file_size: int
    tags: list[str]
    url: str


class DuplicateRecord(ImageRecord):
    distance: int


class DuplicateGroup(TypedDict):
    representative: ImageRecord
    duplicates: list[DuplicateRecord]


@dataclass(frozen=True, slots=True)
class DeletionPlan:
    task_id: str
    image_ids: tuple[int, ...]
    fingerprint: str


@dataclass(frozen=True)
class DuplicateSelection:
    threshold: int
    report_token: str
