from dataclasses import dataclass, field
from pathlib import Path

from .result_files import FRAME_PATTERN, RetainedVideoFrames, VideoFrames, is_link, read_image_metadata


@dataclass(slots=True)
class HashNode:
    value: int
    order: int
    children: dict[int, "HashNode"] = field(default_factory=dict)

    def add(self, item: "HashNode") -> None:
        node = self
        while True:
            distance = (node.value ^ item.value).bit_count()
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = item
                return
            node = child

    def nearest(self, value: int, threshold: int) -> tuple["HashNode | None", int]:
        nearest = None
        limit = threshold
        candidates = [self]
        while candidates:
            node = candidates.pop()
            distance = (node.value ^ value).bit_count()
            if distance <= limit and (nearest is None or distance < limit or node.order < nearest.order):
                nearest = node
                limit = distance
            # Hamming distances obey the triangle inequality. A child subtree
            # outside this range cannot contain a closer representative.
            candidates.extend(child for edge, child in node.children.items() if abs(edge - distance) <= limit)
        return nearest, limit


class PHashDeduplicator:
    def __init__(self, threshold: int):
        self.threshold = threshold
        self.root: HashNode | None = None
        self.representatives = 0

    def consider(self, phash: str) -> tuple[int, int] | None:
        """Find the nearest earlier representative, retaining new hashes in input order."""
        value = int(phash, 16)
        if self.root is None:
            self.root = HashNode(value, 0)
        else:
            nearest, distance = self.root.nearest(value, self.threshold)
            if nearest is not None:
                return nearest.order, distance
            self.root.add(HashNode(value, self.representatives))
        self.representatives += 1
        return None


def deduplicate_staging(
    staging: Path, videos: list[VideoFrames], threshold: int
) -> tuple[list[RetainedVideoFrames], int, list[tuple[int, str, str, int, str, int]]]:
    """Remove duplicate frame pairs from an unpublished task's private directory.

    Returns (retained_video_entries, removed_count, kept_frames) where each kept frame is
    (video_index, video_dir, video_name, frame_index, phash, file_size).
    """
    index = PHashDeduplicator(threshold)
    retained: list[RetainedVideoFrames] = []
    kept_frames: list[tuple[int, str, str, int, str, int]] = []
    removed = 0
    if is_link(staging):
        raise OSError("任务临时目录已变成链接")
    root = staging.resolve(strict=True)
    for video_index, video in enumerate(videos):
        directory = root / video["directory"]
        if is_link(directory) or directory.resolve(strict=True).parent != root:
            raise OSError(f"无法安全读取任务临时目录 {directory.name}")
        spans: list[tuple[int, int]] = []
        kept = 0
        for number in range(video["frames"]):
            image = directory / (FRAME_PATTERN % number)
            phash, _ = read_image_metadata(image)
            if is_link(image) or not image.is_file():
                raise OSError(f"无法读取任务图片 {image.name}")
            if index.consider(phash) is not None:
                image.unlink()
                image.with_suffix(".json").unlink()
                removed += 1
                continue

            file_size = image.stat().st_size
            kept_frames.append((video_index, video["directory"], video["video"], number, phash, file_size))
            kept += 1
            if spans and spans[-1][1] == number:
                spans[-1] = (spans[-1][0], number + 1)
            else:
                spans.append((number, number + 1))

        if kept:
            entry: RetainedVideoFrames = {"directory": video["directory"], "video": video["video"], "frames": kept}
            if spans != [(0, kept)]:
                entry["ranges"] = spans
            retained.append(entry)
    return retained, removed, kept_frames
