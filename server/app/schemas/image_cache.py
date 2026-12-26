import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ImageType = Literal["frame", "caption", "train_sample", "eval_sample", "preference_candidate"]
Variant = Literal["original", "thumbnail"]


@dataclass(frozen=True, slots=True)
class ImageInfo:
    digest: str
    size: int
    width: int
    height: int
    mime: str
    phash: str | None = None


@dataclass(frozen=True, slots=True)
class ThumbnailIdentity:
    digest: str
    signature: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ImageSource:
    path: Path
    digest: str | None
    owner_id: str
    size: int | None = None
    frame_root: Path | None = None
    verified: tuple[int, ...] | None = None
    thumbnail: ThumbnailIdentity | None = None
    generated_image_id: str | None = None
    retry_count: int = 0
    available: bool = False
    archived: bool = False
    manual_repair: bool = False
    # Legacy sample rows may have no digest yet. Retain the independently
    # verified content identity without changing the old callback's CAS fields.
    catalog_digest: str | None = None


@dataclass(frozen=True, slots=True)
class ImageResult:
    digest: str
    media_type: str
    path: Path
    stat: os.stat_result | None
    thumbnail: bytes | None = None
    generated_image_id: str | None = None
