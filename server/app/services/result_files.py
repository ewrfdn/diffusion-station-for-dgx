import json
import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TypedDict


GALLERY_FILENAME = ".gallery.json"
SUMMARY_MARKER = ".task-summary.json"
FRAME_PATTERN = "frame_%09d.jpg"
VIDEO_DIRECTORY = re.compile(r'[0-9]{4,}-[^\\/:*?"<>|\x00-\x1f]+')
FRAME_FILENAME = re.compile(r"frame_([0-9]{9,19})\.jpg")
PHASH = re.compile(r"[0-9a-fA-F]{16}")


class ResultDataError(RuntimeError):
    pass


class VideoFrames(TypedDict):
    directory: str
    video: str
    frames: int


class RetainedVideoFrames(VideoFrames, total=False):
    ranges: list[tuple[int, int]]


@dataclass(frozen=True, slots=True)
class VideoResult:
    directory: str
    video: str
    frames: int
    ranges: tuple[tuple[int, int], ...] | None

    def contains(self, index: int) -> bool:
        if self.ranges is None:
            return 0 <= index < self.frames
        position = bisect_right(self.ranges, index, key=lambda span: span[0]) - 1
        return position >= 0 and index < self.ranges[position][1]

    def indices(self, offset: int, count: int) -> Iterator[int]:
        spans = self.ranges if self.ranges is not None else ((0, self.frames),)
        for start, stop in spans:
            size = stop - start
            if offset >= size:
                offset -= size
                continue
            first = start + offset
            end = min(first + count, stop)
            yield from range(first, end)
            count -= end - first
            if count == 0:
                return
            offset = 0


def is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def _read_json(path: Path) -> dict:
    try:
        if is_link(path) or is_link(path.parent):
            raise ValueError("链接不可用")
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ResultDataError(f"无法读取结果文件 {path.name}") from exc
    if not isinstance(record, dict):
        raise ResultDataError(f"结果文件格式无效 {path.name}")
    return record


def read_image_metadata(image: Path) -> tuple[str, list[str]]:
    meta = _read_json(image.with_suffix(".json"))
    phash = meta.get("phash")
    tags = meta.get("tags")
    if (
        not isinstance(phash, str) or not PHASH.fullmatch(phash)
        or not isinstance(tags, list) or any(not isinstance(tag, str) for tag in tags)
    ):
        raise ResultDataError(f"图片元数据格式无效 {image.name}")
    return phash.lower(), tags


def _parse_ranges(value: object, frames: int) -> tuple[tuple[int, int], ...] | None:
    if value is None:
        return None  # Legacy video entries stored a dense frame count only.
    if not isinstance(value, list):
        raise ResultDataError("任务视频帧范围格式无效")

    spans = []
    previous_end = count = 0
    for span in value:
        if not isinstance(span, list) or len(span) != 2:
            raise ResultDataError("任务视频帧范围格式无效")
        start, stop = span
        if type(start) is not int or type(stop) is not int or not previous_end <= start < stop <= 10**19:
            raise ResultDataError("任务视频帧范围格式无效")
        spans.append((start, stop))
        previous_end = stop
        count += stop - start
    if count != frames:
        raise ResultDataError("任务视频帧范围数量不符")
    return tuple(spans)


@lru_cache(maxsize=8)
def _parse_video_index(path: Path, _: tuple[int, int, int]) -> tuple[VideoResult, ...]:
    entries = _read_json(path).get("videos")
    if not isinstance(entries, list):
        raise ResultDataError("任务图片索引格式无效")

    videos = []
    directories = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ResultDataError("任务视频索引格式无效")
        directory = entry.get("directory")
        video = entry.get("video")
        frames = entry.get("frames")
        if (
            not isinstance(directory, str) or not VIDEO_DIRECTORY.fullmatch(directory)
            or directory.endswith((".", " ")) or directory in directories
            or not isinstance(video, str)
            or type(frames) is not int or not 0 <= frames <= 10**19
        ):
            raise ResultDataError("任务视频索引格式无效")
        videos.append(VideoResult(directory, video, frames, _parse_ranges(entry.get("ranges"), frames)))
        directories.add(directory)
    return tuple(videos)


def read_video_index(result_dir: Path) -> tuple[VideoResult, ...]:
    path = result_dir / GALLERY_FILENAME
    try:
        if is_link(result_dir) or is_link(path):
            raise ValueError("链接不可用")
        stat = path.stat()
    except (OSError, ValueError) as exc:
        raise ResultDataError(f"无法读取结果文件 {path.name}") from exc
    # Every thumbnail checks its membership. Reuse the immutable parsed index
    # while this published file's identity and contents stay unchanged.
    return _parse_video_index(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size))
