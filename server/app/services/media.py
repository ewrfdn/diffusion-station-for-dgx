import json
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import imageio_ffmpeg

from ..models.tasks import ExtractedImageRecord
from .dedup import deduplicate_staging
from .directories import is_staging_directory
from .hashing import hash_frames, inspect_frame
from .result_files import (
    FRAME_PATTERN, GALLERY_FILENAME, VideoFrames, is_link, read_video_index,
)

logger = logging.getLogger("uvicorn.error")
VIDEO_EXTENSIONS = frozenset({
    ".3g2", ".3gp", ".asf", ".avi", ".dv", ".f4v", ".flv", ".h264", ".h265",
    ".hevc", ".m2ts", ".m2v", ".m4v", ".mkv", ".mov", ".mp4", ".mpeg", ".mpg",
    ".mts", ".mxf", ".ogv", ".qt", ".rm", ".rmvb", ".ts", ".vob", ".webm", ".wmv",
})
# Restrict demuxing to video containers and elementary streams. Formats such as
# concat and HLS can treat a local input file as instructions to open other files.
VIDEO_FORMATS = (
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpegts,mpeg,mpegvideo,"
    "flv,asf,rm,ogg,mxf,dv,m4v,h264,hevc"
)


class MediaExtractionError(RuntimeError):
    def __init__(self, message: str, summary: dict):
        super().__init__(message)
        self.summary = summary


def _raise_walk_error(error: OSError) -> None:
    raise error


def _collect_videos(source: Path) -> list[Path]:
    videos = []
    for directory, subdirs, filenames in source.walk(on_error=_raise_walk_error):
        subdirs[:] = [
            name for name in subdirs
            if not is_staging_directory(name) and not is_link(directory / name)
        ]
        for name in filenames:
            video = directory / name
            if video.suffix.lower() in VIDEO_EXTENSIONS and not is_link(video) and video.is_file():
                videos.append(video)
    return sorted(videos, key=lambda video: (video.as_posix().casefold(), video.as_posix()))


def _ffmpeg_executable(configured: str | None) -> str:
    if configured:
        executable = shutil.which(configured)
        if executable is None:
            raise RuntimeError("找不到 APP_FFMPEG 指定的 FFmpeg 可执行文件")
        return os.path.abspath(executable)
    return shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()


def _video_folder_name(index: int, video: Path) -> str:
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", video.stem)
    # Cap the name in UTF-8 bytes as well as characters for common filesystems.
    stem = stem.encode("utf-8", errors="ignore")[:80].decode("utf-8", errors="ignore")
    return f"{index:04d}-{stem.strip(' .') or 'video'}"


def _extract_video(executable: str, video: Path, output: Path, interval: int) -> int:
    # Check the input when a slot opens, even if it was queued a long time ago.
    if video.resolve(strict=True) != video or not video.is_file():
        raise OSError("视频已移动或变成链接")
    output.mkdir()
    result = subprocess.run(
        [
            executable,
            "-hide_banner", "-nostdin", "-loglevel", "error", "-xerror", "-n",
            "-protocol_whitelist", "file", "-format_whitelist", VIDEO_FORMATS,
            "-i", str(video), "-map", "0:V:0",
            "-vf", rf"select=not(mod(n\,{interval}))",
            "-fps_mode", "passthrough", "-q:v", "2", "-start_number", "0",
            FRAME_PATTERN,
        ],
        cwd=output,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        detail = " ".join(result.stderr.split())[:800]
        raise RuntimeError(detail or f"FFmpeg 退出码为 {result.returncode}")

    frame_count = sum(1 for _ in output.glob("frame_*.jpg"))
    if not frame_count:
        raise RuntimeError("FFmpeg 未生成视频帧")
    return frame_count


def _extract_videos(
    executable: str, source: Path, videos: list[Path], staging: Path, interval: int, parallel: int,
) -> Iterator[tuple[VideoFrames, str | None]]:
    def extract_one(item: tuple[int, Path]) -> tuple[VideoFrames, str | None]:
        index, video = item
        folder = _video_folder_name(index, video)
        name = video.relative_to(source).as_posix().encode("utf-8", errors="replace").decode("utf-8")
        entry: VideoFrames = {"directory": folder, "video": name, "frames": 0}
        try:
            entry["frames"] = _extract_video(executable, video, staging / folder, interval)
        except (OSError, RuntimeError, ValueError) as exc:
            return entry, str(exc)
        return entry, None

    jobs = enumerate(videos, start=1)
    if parallel == 1:
        yield from map(extract_one, jobs)
        return
    # map yields in input order so completion timing cannot change which duplicate survives.
    with ThreadPoolExecutor(max_workers=parallel, thread_name_prefix="ffmpeg") as pool:
        yield from pool.map(extract_one, jobs)


def extract_task(
    source: Path,
    staging: Path,
    frame_interval: int,
    ffmpeg: str | None = None,
    *,
    ffmpeg_max_parallel: int = 1,
    dedup_threshold: int = 3,
    result_dir: Path | None = None,
    tags: Sequence[str] = (),
) -> tuple[dict, list[ExtractedImageRecord]]:
    """Populate a private staging directory for the worker to publish."""
    summary = {
        "videos_total": 0,
        "videos_processed": 0,
        "images_total": 0,
        "images_extracted": 0,
        "duplicates_removed": 0,
        "dedup_threshold": dedup_threshold,
        "errors": [],
    }
    video_index: list[VideoFrames] = []
    try:
        if is_link(source):
            raise ValueError("输入目录已变成链接")
        source = source.resolve(strict=True)
        videos = _collect_videos(source)
        summary["videos_total"] = len(videos)
        if not videos:
            raise ValueError("输入目录下未找到受支持的视频文件")
        executable = _ffmpeg_executable(ffmpeg)
    except (OSError, RuntimeError, ValueError) as exc:
        summary["errors"].append({"video": "", "message": str(exc)})
        raise MediaExtractionError(str(exc), summary) from exc

    task_id = (result_dir or staging).name
    parallel = min(len(videos), ffmpeg_max_parallel)
    logger.info("Task %s: FFmpeg videos=%d, parallel=%d, interval=%d", task_id, len(videos), parallel, frame_interval)
    started = perf_counter()
    for entry, error in _extract_videos(executable, source, videos, staging, frame_interval, parallel):
        if error is not None:
            summary["errors"].append({"video": entry["video"], "message": error})
            continue
        video_index.append(entry)
        summary["images_extracted"] += entry["frames"]

    extracted = perf_counter()
    logger.info(
        "Task %s: FFmpeg extracted %d frames in %.2fs", task_id, summary["images_extracted"], extracted - started,
    )
    try:
        hash_errors, frame_meta = hash_frames(staging, video_index)
    except Exception as exc:
        logger.exception("pHash processing failed")
        summary["errors"].append({"video": "", "message": f"pHash 处理失败：{exc}"})
        raise MediaExtractionError("pHash 处理失败", summary) from exc

    hashed = perf_counter()
    logger.info("Task %s: pHash and SHA-256 completed in %.2fs", task_id, hashed - extracted)
    for index, video in enumerate(video_index):
        if index in hash_errors:
            summary["errors"].append({"video": video["video"], "message": hash_errors[index]})
            continue
        summary["videos_processed"] += 1
        summary["images_total"] += video["frames"]

    if summary["errors"]:
        raise MediaExtractionError("部分视频处理失败", summary)

    try:
        retained, removed, kept_frames = deduplicate_staging(staging, video_index, dedup_threshold, frame_meta)
        (staging / GALLERY_FILENAME).write_text(
            json.dumps({"videos": retained}, ensure_ascii=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    except (OSError, RuntimeError) as exc:
        logger.exception("Could not finalize pHash deduplication")
        summary["errors"].append({"video": "", "message": f"pHash 去重失败：{exc}"})
        raise MediaExtractionError("pHash 去重失败", summary) from exc

    publish_root = result_dir if result_dir is not None else staging
    records: list[ExtractedImageRecord] = []
    for vid_idx, frame_index in kept_frames:
        video = video_index[vid_idx]
        video_dir = video["directory"]
        metadata = frame_meta[vid_idx, frame_index]
        filename = FRAME_PATTERN % frame_index
        records.append(
            ExtractedImageRecord(
                video=video["video"],
                video_dir=video_dir,
                frame_index=frame_index,
                rel_path=f"{video_dir}/{filename}",
                path=str(publish_root / video_dir / filename),
                phash=metadata.phash,
                file_sha256=metadata.file_sha256,
                tags=list(tags),
                width=metadata.width,
                height=metadata.height,
                file_size=metadata.file_size,
            )
        )

    summary["images_total"] -= removed
    summary["duplicates_removed"] = removed
    logger.info(
        "Task %s: deduplication and indexing completed in %.2fs, removed %d images at pHash threshold %d",
        task_id, perf_counter() - hashed, removed, dedup_threshold,
    )
    return summary, records


def collect_published_images(result_dir: Path, tags: Sequence[str] = ()) -> list[ExtractedImageRecord]:
    """Inspect a published video_extract output directory and build DB image records."""
    if is_link(result_dir):
        raise OSError("任务输出目录已变成链接")
    resolved_root = result_dir.resolve(strict=True)
    if resolved_root != result_dir or not resolved_root.is_dir():
        raise OSError("任务输出目录不可访问")

    records: list[ExtractedImageRecord] = []
    for video in read_video_index(resolved_root):
        directory = resolved_root / video.directory
        if is_link(directory) or directory.resolve(strict=True).parent != resolved_root:
            raise OSError(f"无法安全读取任务图片目录 {video.directory}")
        for frame_index in video.indices(0, video.frames):
            filename = FRAME_PATTERN % frame_index
            image_path = directory / filename
            metadata = inspect_frame(image_path)
            records.append(
                ExtractedImageRecord(
                    video=video.video,
                    video_dir=video.directory,
                    frame_index=frame_index,
                    rel_path=f"{video.directory}/{filename}",
                    path=str(image_path),
                    phash=metadata.phash,
                    file_sha256=metadata.file_sha256,
                    tags=list(tags),
                    width=metadata.width,
                    height=metadata.height,
                    file_size=metadata.file_size,
                )
            )
    return records
