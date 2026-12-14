import hashlib
import json
from pathlib import Path
from typing import TypedDict
from urllib.parse import quote

from .dedup import PHashDeduplicator
from .result_files import (
    FRAME_FILENAME, FRAME_PATTERN, VIDEO_DIRECTORY, VideoResult, is_link,
    read_image_metadata, read_video_index,
)
from .result_files import ResultDataError as ResultDataError


class ImageRecord(TypedDict):
    path: str
    video: str
    phash: str
    tags: list[str]
    url: str


class DuplicateRecord(ImageRecord):
    distance: int


class DuplicateGroup(TypedDict):
    representative: ImageRecord
    duplicates: list[DuplicateRecord]


def _image_record(result_dir: Path, task_id: str, video: VideoResult, index: int) -> ImageRecord:
    filename = FRAME_PATTERN % index
    path = f"{video.directory}/{filename}"
    phash, tags = read_image_metadata(result_dir / video.directory / filename)
    return {
        "path": path,
        "video": video.video,
        "phash": phash,
        "tags": tags,
        "url": f"/api/tasks/{quote(task_id, safe='')}/images/{quote(path, safe='/')}",
    }


def list_images(result_dir: Path, task_id: str, offset: int, limit: int) -> dict:
    videos = read_video_index(result_dir)
    total = sum(video.frames for video in videos)
    items = []
    for video in videos:
        if offset >= video.frames:
            offset -= video.frames
            continue
        for index in video.indices(offset, limit - len(items)):
            items.append(_image_record(result_dir, task_id, video, index))
        if len(items) == limit:
            break
        offset = 0
    return {"items": items, "total": total}


def resolve_image(result_dir: Path, image_path: str) -> Path:
    parts = image_path.split("/")
    if len(parts) != 2:
        raise FileNotFoundError(image_path)
    directory, filename = parts
    frame_match = FRAME_FILENAME.fullmatch(filename)
    if (
        not VIDEO_DIRECTORY.fullmatch(directory) or directory.endswith((".", " "))
        or frame_match is None
    ):
        raise FileNotFoundError(image_path)

    frame_index = int(frame_match[1])
    if filename != FRAME_PATTERN % frame_index or not any(
        entry.directory == directory and entry.contains(frame_index)
        for entry in read_video_index(result_dir)
    ):
        raise FileNotFoundError(image_path)

    video_dir = result_dir / directory
    image_file = video_dir / filename
    try:
        if is_link(result_dir) or is_link(video_dir) or is_link(image_file):
            raise FileNotFoundError(image_path)
        resolved = image_file.resolve(strict=True)
        if not resolved.is_relative_to(result_dir.resolve(strict=True)) or not resolved.is_file():
            raise FileNotFoundError(image_path)
    except (OSError, RuntimeError) as exc:
        raise FileNotFoundError(image_path) from exc
    return resolved


def find_duplicates(result_dir: Path, task_id: str, threshold: int) -> dict:
    """Compare each frame against existing representatives in gallery order."""
    index = PHashDeduplicator(threshold)
    digest = hashlib.sha256(json.dumps([task_id, threshold]).encode())
    groups: list[DuplicateGroup] = []
    total = 0
    for video in read_video_index(result_dir):
        for frame in video.indices(0, video.frames):
            image = _image_record(result_dir, task_id, video, frame)
            total += 1
            match = index.consider(image["phash"])
            digest.update(json.dumps([image["path"], image["phash"], match]).encode())
            if match is None:
                groups.append({"representative": image, "duplicates": []})
            else:
                representative, distance = match
                groups[representative]["duplicates"].append({**image, "distance": distance})

    return {
        "report_token": digest.hexdigest(),
        "threshold": threshold,
        "total": total,
        "duplicate_count": total - len(groups),
        "groups": [group for group in groups if group["duplicates"]],
    }
