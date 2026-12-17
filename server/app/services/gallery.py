import hashlib
import json
from collections.abc import Iterator
from itertools import batched
from pathlib import Path
from typing import TypedDict

from ..models.tasks import TaskRepository
from .dedup import PHashDeduplicator
from .result_files import (
    FRAME_FILENAME, FRAME_PATTERN, PHASH, VIDEO_DIRECTORY, VideoResult, is_link, read_video_index,
)
from .result_files import ResultDataError as ResultDataError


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


def _image_paths(videos: tuple[VideoResult, ...], offset: int, limit: int) -> Iterator[str]:
    for video in videos:
        if offset >= video.frames:
            offset -= video.frames
            continue
        for index in video.indices(offset, limit):
            yield f"{video.directory}/{FRAME_PATTERN % index}"
            limit -= 1
            if not limit:
                return
        offset = 0


def _records(repository: TaskRepository, root: Path, task_id: str, paths: Iterator[str]) -> Iterator[ImageRecord]:
    # The index defines deduplication order, including sparse ranges. Read
    # metadata for one page or batch at a time in a single SQLite snapshot.
    with repository._connect() as db:
        db.execute("BEGIN")
        for batch in batched(paths, 1000):
            records = {
                row["rel_path"]: row for row in db.execute(
                    """SELECT id, rel_path, path, video, phash, file_sha256, file_size, tags_json FROM extracted_images
                       WHERE task_id = ? AND rel_path IN (SELECT value FROM json_each(?))""",
                    (task_id, json.dumps(batch)),
                )
            }
            for path in batch:
                row = records.get(path)
                if row is None or Path(row["path"]) != root / path or not PHASH.fullmatch(row["phash"]):
                    raise ResultDataError(f"图片记录缺失或不可用 {path}")
                try:
                    tags = json.loads(row["tags_json"] or "[]")
                    if not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags):
                        raise ValueError
                except ValueError as error:
                    raise ResultDataError(f"图片标签不可用 {path}") from error
                yield {
                    "id": row["id"], "path": path, "video": row["video"], "phash": row["phash"].lower(),
                    "file_sha256": row["file_sha256"], "file_size": row["file_size"], "tags": tags,
                    "url": f"/api/images/{row['id']}?type=frame&variant=original",
                }


def list_images(repository: TaskRepository, result_dir: Path, task_id: str, offset: int, limit: int) -> dict:
    videos = read_video_index(result_dir)
    total = sum(video.frames for video in videos)
    items = list(_records(repository, result_dir, task_id, _image_paths(videos, offset, limit)))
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


def find_duplicates(repository: TaskRepository, result_dir: Path, task_id: str, threshold: int) -> dict:
    """Compare each frame against existing representatives in gallery order."""
    index = PHashDeduplicator(threshold)
    digest = hashlib.sha256(json.dumps([task_id, threshold]).encode())
    groups: list[DuplicateGroup] = []
    videos = read_video_index(result_dir)
    total = sum(video.frames for video in videos)
    for image in _records(repository, result_dir, task_id, _image_paths(videos, 0, total)):
        match = index.consider(image["phash"])
        digest.update(json.dumps([image["path"], image["phash"], image["file_sha256"], match]).encode())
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
