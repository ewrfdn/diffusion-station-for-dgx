import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

import imageio_ffmpeg
from PIL import Image

from ..models.tasks import ExtractedImageRecord
from .dedup import deduplicate_staging
from .directories import is_staging_directory
from .hashing import write_sidecars
from .result_files import (
    FRAME_PATTERN, GALLERY_FILENAME, VideoFrames, is_link, read_image_metadata, read_video_index,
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


def extract_task(
    source: Path,
    staging: Path,
    frame_interval: int,
    ffmpeg: str | None = None,
    *,
    dedup_threshold: int = 3,
    result_dir: Path | None = None,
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

    for index, video in enumerate(videos, start=1):
        video_name = video.relative_to(source).as_posix().encode("utf-8", errors="replace").decode("utf-8")
        folder_name = _video_folder_name(index, video)
        try:
            if video.resolve(strict=True) != video or not video.is_file():
                raise OSError("视频已移动或变成链接")
            count = _extract_video(executable, video, staging / folder_name, frame_interval)
        except (OSError, RuntimeError, ValueError) as exc:
            summary["errors"].append({"video": video_name, "message": str(exc)})
            continue
        video_index.append({"directory": folder_name, "video": video_name, "frames": count})
        summary["images_extracted"] += count

    try:
        hash_errors, frame_meta = write_sidecars(staging, video_index)
    except Exception as exc:
        logger.exception("pHash processing failed")
        summary["errors"].append({"video": "", "message": f"pHash 处理失败：{exc}"})
        raise MediaExtractionError("pHash 处理失败", summary) from exc

    for index, video in enumerate(video_index):
        if index in hash_errors:
            summary["errors"].append({"video": video["video"], "message": hash_errors[index]})
            continue
        summary["videos_processed"] += 1
        summary["images_total"] += video["frames"]

    if summary["errors"]:
        raise MediaExtractionError("部分视频处理失败", summary)

    try:
        retained, removed, kept_frames = deduplicate_staging(staging, video_index, dedup_threshold)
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
    for vid_idx, video_dir, video_name, frame_index, phash, file_size in kept_frames:
        _, width, height = frame_meta[(vid_idx, frame_index)]
        filename = FRAME_PATTERN % frame_index
        records.append(
            ExtractedImageRecord(
                video=video_name,
                video_dir=video_dir,
                frame_index=frame_index,
                rel_path=f"{video_dir}/{filename}",
                path=str(publish_root / video_dir / filename),
                phash=phash,
                width=width,
                height=height,
                file_size=file_size,
            )
        )

    summary["images_total"] -= removed
    summary["duplicates_removed"] = removed
    logger.info("Removed %d duplicate images at pHash threshold %d", removed, dedup_threshold)
    return summary, records


def collect_published_images(result_dir: Path) -> list[ExtractedImageRecord]:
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
            if is_link(image_path) or not image_path.is_file():
                raise OSError(f"无法读取任务图片 {video.directory}/{filename}")
            phash, _ = read_image_metadata(image_path)
            with Image.open(image_path) as img:
                width, height = img.size
            file_size = image_path.stat().st_size
            records.append(
                ExtractedImageRecord(
                    video=video.video,
                    video_dir=video.directory,
                    frame_index=frame_index,
                    rel_path=f"{video.directory}/{filename}",
                    path=str(image_path),
                    phash=phash,
                    width=width,
                    height=height,
                    file_size=file_size,
                )
            )
    return records
