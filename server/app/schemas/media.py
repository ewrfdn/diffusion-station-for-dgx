from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from typing import TypedDict


@dataclass(frozen=True, slots=True)
class FrameRange:
    video_index: int
    directory: str
    start: int
    stop: int


@dataclass(frozen=True, slots=True)
class FrameMetadata:
    phash: str
    file_sha256: str
    width: int
    height: int
    file_size: int
    media_type: str = "image/jpeg"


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
