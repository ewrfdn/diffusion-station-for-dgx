"""Delete unreferenced published frames and their extraction records together."""
import hashlib
import json
import logging
import os
import shutil
import sqlite3
import tempfile
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path

from ..schemas.gallery import DuplicateSelection
from ..schemas.media import VideoResult
from ..utils.errors import DeletionConflict, ResultDataError, ServiceError
from ..utils.paths import is_link
from .directories import STAGING_PREFIX
from .extracted_images import apply_deletion, plan_deletion
from .gallery import find_duplicates, resolve_image
from .result_files import (
    FRAME_FILENAME,
    GALLERY_FILENAME,
    SUMMARY_MARKER,
    read_video_index,
)
from .tasks import TaskDataService

logger = logging.getLogger("uvicorn.error")


def _duplicate_paths(selection: DuplicateSelection, task_data: TaskDataService, root: Path, task_id: str) -> list[str]:
    report = find_duplicates(task_data, root, task_id, selection.threshold)
    if selection.report_token != report["report_token"]:
        raise ServiceError(409, "去重结果已变化，请重新应用阈值")
    if not report["duplicate_count"]:
        raise ServiceError(409, "当前阈值下没有可删除的重复图")
    paths = []
    for group in report["groups"]:
        # The pHash is stored in SQLite. The original must still exist.
        try:
            resolve_image(root, group["representative"]["path"])
        except FileNotFoundError as error:
            raise ServiceError(409, "保留图已不可用，无法删除重复图") from error
        paths.extend(item["path"] for item in group["duplicates"])
    return paths


def _updated_index(videos: Sequence[VideoResult], images: dict[str, Path]) -> dict:
    """Subtract selected indices from dense or sparse ranges without renumbering files."""
    removed = defaultdict(list)
    for relative in images:
        directory, filename = relative.split("/")
        removed[directory].append(int(FRAME_FILENAME.fullmatch(filename)[1]))

    entries = []
    for video in videos:
        cuts = sorted(removed[video.directory])
        entry = {"directory": video.directory, "video": video.video, "frames": video.frames - len(cuts)}
        if cuts:
            spans = []
            cursor = 0
            for start, end in video.ranges or ((0, video.frames),):
                while cursor < len(cuts) and cuts[cursor] < end:
                    index = cuts[cursor]
                    if start < index:
                        spans.append((start, index))
                    start = index + 1
                    cursor += 1
                if start < end:
                    spans.append((start, end))
            entry["ranges"] = spans
        elif video.ranges is not None:
            entry["ranges"] = video.ranges
        entries.append(entry)
    return {"videos": entries}


def _validate_files(root: Path, images: dict[str, Path]) -> list[Path]:
    for relative, image in images.items():
        if image != root / relative or is_link(image) or not image.is_file():
            raise ServiceError(409, "图片不可用，请刷新后重试")
    return list(images.values())


def _signature(file: Path) -> tuple:
    stat = file.stat()
    return str(file), stat.st_ino, stat.st_size, stat.st_mtime_ns


def _publish(db: sqlite3.Connection, root: Path, files: list[Path], updates: dict[Path, dict]) -> None:
    # Keep originals on the same filesystem until SQLite commits, including on commit failure.
    stage = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX + "delete-", dir=root))
    backups = []
    try:
        for path, content in updates.items():
            staged = stage / path.name
            staged.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            backup = stage / (path.name + ".old")
            shutil.copyfile(path, backup)
            os.replace(staged, path)
            backups.append((backup, path))
        for i, source in enumerate(files):
            backup = stage / str(i)
            os.replace(source, backup)
            backups.append((backup, source))
        db.commit()
    except BaseException:
        failed = False
        for backup, original in reversed(backups):
            try:
                os.replace(backup, original)
            except OSError:
                failed = True
                logger.exception("Could not restore %s from %s", original, backup)
        if failed:
            raise ServiceError(500, "图片删除回滚不完整，已保留临时文件，请检查服务日志")
        shutil.rmtree(stage, ignore_errors=True)
        raise
    try:
        shutil.rmtree(stage)
    except OSError:
        logger.exception("Deleted frames were detached but temporary files remain in %s", stage)


def process_image_deletion(
    task_data: TaskDataService, task_id: str, root: Path, selection: Sequence[str] | DuplicateSelection,
    *, token: str | None = None, on_deleted: Callable[[Sequence[Path]], None] | None = None,
) -> dict:
    try:
        index = root / GALLERY_FILENAME
        if isinstance(selection, DuplicateSelection):
            # Recompute before taking the SQLite write lock. A concurrent deletion
            # replaces the index and invalidates this scan when we acquire the lock.
            index_before_scan = _signature(index)
            paths = _duplicate_paths(selection, task_data, root, task_id)
        else:
            paths = selection
            if not 1 <= len(paths) <= 500 or len(set(paths)) != len(paths):
                raise ServiceError(422, "请选择 1 至 500 张不重复的图片")
        with task_data._connect() as db, db:
            db.execute("BEGIN" if token is None else "BEGIN IMMEDIATE")
            task = db.execute(
                """SELECT result_dir, summary_json FROM tasks WHERE id = ? AND task_type = 'video_extract'
                   AND status = 'succeeded' AND deletion_pending = 0""", (task_id,),
            ).fetchone()
            if not task or task["result_dir"] != str(root) or root.resolve(strict=True) != root:
                raise ServiceError(409, "抽帧任务已变化，请刷新后重试")
            if isinstance(selection, DuplicateSelection) and _signature(index) != index_before_scan:
                raise ServiceError(409, "去重期间图片已变化，请重新应用阈值")
            videos = read_video_index(root)
            images = {path: resolve_image(root, path) for path in sorted(paths)}
            files = _validate_files(root, images)
            marker = root / SUMMARY_MARKER
            if is_link(marker) or (marker.exists() and not marker.is_file()):
                raise ServiceError(409, "任务摘要路径不安全")
            plan = plan_deletion(db, task_id, root, images)
            remaining = sum(v.frames for v in videos) - len(images)
            revision = [task_id, plan.fingerprint, _signature(index), *map(_signature, files)]
            if isinstance(selection, DuplicateSelection):
                revision.append(selection.report_token)
            expected = hashlib.sha256(json.dumps(revision).encode()).hexdigest()
            result = {
                "images": len(images), "captions": 0, "calls": 0,
                "remaining": remaining, "token": expected,
            }
            if token is None:
                return result
            if token != expected:
                raise ServiceError(409, "图片已变化，请重新确认删除范围")

            summary = json.loads(task["summary_json"] or "{}")
            summary["images_total"] = remaining
            summary["images_deleted"] = summary.get("images_deleted", 0) + len(images)
            updates = {index: _updated_index(videos, images)}
            if marker.exists():
                updates[marker] = summary
            apply_deletion(plan, db, summary)
            _publish(db, root, files, updates)
            if on_deleted is not None:
                on_deleted(files)
            return result
    except DeletionConflict as error:
        raise ServiceError(409, str(error)) from error
    except FileNotFoundError as error:
        raise ServiceError(404, "所选图片已不存在，请刷新后重试") from error
    except (ResultDataError, ValueError, RuntimeError) as error:
        raise ServiceError(409, "任务图片索引或路径不可用，请刷新后重试") from error
    except (sqlite3.Error, OSError) as error:
        logger.exception("Could not update selected images for %s", task_id)
        raise ServiceError(409, "无法处理所选图片，请检查文件占用或权限后重试") from error
