import json
import logging
import multiprocessing
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import repeat
from pathlib import Path

from .result_files import FRAME_PATTERN, VideoFrames


logger = logging.getLogger("uvicorn.error")


@dataclass(frozen=True, slots=True)
class FrameRange:
    video_index: int
    directory: str
    start: int
    stop: int


def _worker_count(image_count: int) -> int:
    cores = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            cores = len(os.sched_getaffinity(0)) or cores
        except OSError:
            pass
    if os.name == "nt":
        # ProcessPoolExecutor imposes this limit on Windows.
        cores = min(cores, 61)
    return min(cores, image_count)


def _split_batches(
    videos: list[VideoFrames], image_count: int, workers: int
) -> Iterator[list[FrameRange]]:
    per_batch, remainder = divmod(image_count, workers)
    video_index = 0
    start = 0
    for batch_index in range(workers):
        remaining = per_batch + int(batch_index < remainder)
        batch = []
        while remaining:
            video = videos[video_index]
            length = min(remaining, video["frames"] - start)
            stop = start + length
            batch.append(FrameRange(video_index, video["directory"], start, stop))
            remaining -= length
            start = stop
            if stop == video["frames"]:
                video_index += 1
                start = 0
        yield batch


def _write_batch(
    staging: Path, batch: list[FrameRange]
) -> tuple[list[tuple[int, str]], list[tuple[int, int, str, int, int]]]:
    import imagehash
    from PIL import Image

    errors: list[tuple[int, str]] = []
    metadata: list[tuple[int, int, str, int, int]] = []
    for frames in batch:
        directory = staging / frames.directory
        for index in range(frames.start, frames.stop):
            frame = directory / (FRAME_PATTERN % index)
            try:
                with Image.open(frame) as image:
                    width, height = image.size
                    phash = str(imagehash.phash(image, hash_size=8)).lower()
                frame.with_suffix(".json").write_text(
                    json.dumps({"tags": [], "phash": phash}, indent=2) + "\n",
                    encoding="utf-8",
                )
                metadata.append((frames.video_index, index, phash, width, height))
            except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as error:
                errors.append((frames.video_index, f"pHash {frame.name}：{error}"))
                break
    return errors, metadata


def _limit_native_threads() -> None:
    # Keep NumPy/SciPy from starting another pool inside each hashing process.
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")


def write_sidecars(
    staging: Path, videos: list[VideoFrames]
) -> tuple[dict[int, str], dict[tuple[int, int], tuple[str, int, int]]]:
    """Write all sidecars, returning the first frame failure per video and frame metadata."""
    image_count = sum(video["frames"] for video in videos)
    if not image_count:
        return {}, {}

    workers = _worker_count(image_count)
    logger.info("Computing pHash for %d images with %d workers", image_count, workers)
    batches = _split_batches(videos, image_count, workers)
    if workers == 1:
        batch_errors, batch_meta = _write_batch(staging, next(batches))
        errors: dict[int, str] = {}
        for video_index, message in batch_errors:
            errors.setdefault(video_index, message)
        metadata = {
            (video_index, frame_index): (phash, width, height)
            for video_index, frame_index, phash, width, height in batch_meta
        }
        return errors, metadata

    errors = {}
    metadata: dict[tuple[int, int], tuple[str, int, int]] = {}
    # The task scheduler calls this service from a thread. Spawn gives children
    # their own interpreter without inheriting locks from server threads.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_limit_native_threads,
    ) as pool:
        for batch_errors, batch_meta in pool.map(_write_batch, repeat(staging), batches):
            for video_index, message in batch_errors:
                errors.setdefault(video_index, message)
            for video_index, frame_index, phash, width, height in batch_meta:
                metadata[(video_index, frame_index)] = (phash, width, height)
    return errors, metadata
