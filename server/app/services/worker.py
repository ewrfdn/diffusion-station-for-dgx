from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile
import threading

from apscheduler.schedulers.background import BackgroundScheduler

from ..config import Settings
from ..models.captions import CaptionRepository
from ..models.llm import LlmRepository
from ..models.tasks import ExtractedImageRecord, Task, TaskRepository
from .captioning import run_caption_task
from .directories import STAGING_PREFIX, DirectoryService
from .errors import ServiceError
from .media import MediaExtractionError, collect_published_images, extract_task
from .result_files import ResultDataError


logger = logging.getLogger("uvicorn.error")
SUMMARY_MARKER = ".task-summary.json"


@contextmanager
def worker_lock(db_path: Path):
    lock_path = db_path.with_name(f"{db_path.name}.worker-lock")
    with closing(sqlite3.connect(lock_path, timeout=0, isolation_level=None)) as connection:
        try:
            connection.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as error:
            if "locked" in str(error).lower():
                raise RuntimeError(f"A worker already uses this task database: {db_path}") from error
            raise
        yield


class TaskWorker:
    def __init__(
        self,
        settings: Settings,
        repository: TaskRepository,
        directories: DirectoryService,
        llm_repository: LlmRepository | None = None,
        caption_repository: CaptionRepository | None = None,
    ):
        self.settings = settings
        self.repository = repository
        self.directories = directories
        self.llm_repository = llm_repository
        self.caption_repository = caption_repository
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._limits = {
            "video_extract": settings.video_extract_max_running,
            "image_caption": settings.image_caption_max_running,
        }
        self._active: dict[str, set[str]] = {
            "video_extract": set(),
            "image_caption": set(),
        }
        self._executors: dict[str, ThreadPoolExecutor] = {
            "video_extract": ThreadPoolExecutor(
                max_workers=settings.video_extract_max_running,
                thread_name_prefix="extract-worker",
            ),
            "image_caption": ThreadPoolExecutor(
                max_workers=settings.image_caption_max_running,
                thread_name_prefix="caption-worker",
            ),
        }

    def start(self) -> BackgroundScheduler:
        scheduler = BackgroundScheduler(timezone=timezone.utc)
        interval = self.settings.scan_interval_seconds
        now = datetime.now(timezone.utc)
        scheduler.add_job(
            self.backfill_extracted_images,
            "date",
            id="backfill_extracted_images",
            run_date=now,
        )
        scheduler.add_job(
            self.poll_type,
            "interval",
            args=["video_extract"],
            id="video_extract_queue",
            seconds=interval,
            coalesce=True,
            max_instances=1,
            next_run_time=now,
        )
        if self.caption_repository is not None and self.llm_repository is not None:
            scheduler.add_job(
                self.poll_type,
                "interval",
                args=["image_caption"],
                id="image_caption_queue",
                seconds=interval,
                coalesce=True,
                max_instances=1,
                next_run_time=now,
            )
        scheduler.start()
        return scheduler

    def shutdown(self, scheduler: BackgroundScheduler | None = None) -> None:
        self._stop_event.set()
        if scheduler is not None:
            scheduler.shutdown(wait=True)
        for executor in self._executors.values():
            executor.shutdown(wait=True)

    def backfill_extracted_images(self) -> int:
        total_inserted = 0
        for task in self.repository.list_tasks_missing_extracted_images():
            if self._stop_event.is_set():
                break
            try:
                target = self.directories.resolve("output", task.output_dir)
                result = target / task.id
                if task.result_dir is None or Path(task.result_dir) != result or not result.is_dir():
                    logger.warning("Skipping extracted_images backfill for task %s: result dir unavailable", task.id)
                    continue
                images = collect_published_images(result)
                count = self.repository.save_extracted_images(task.id, images)
                total_inserted += count
                logger.info("Backfilled %d extracted_images for task %s", count, task.id)
            except (OSError, RuntimeError, ServiceError, ResultDataError) as error:
                logger.warning("Failed to backfill extracted_images for task %s: %s", task.id, error)
        return total_inserted

    def poll_type(self, task_type: str) -> int:
        if self._stop_event.is_set():
            return 0
        limit = self._limits[task_type]
        dispatched = 0
        while not self._stop_event.is_set():
            with self._lock:
                if len(self._active[task_type]) >= limit:
                    break
                exclude = tuple(self._active[task_type])
            task = self.repository.claim(task_type, exclude_ids=exclude)
            if task is None:
                break
            with self._lock:
                if task.id in self._active[task_type]:
                    continue
                self._active[task_type].add(task.id)
            self._executors[task_type].submit(self._execute_task, task)
            dispatched += 1
        return dispatched

    def poll(self) -> None:
        """Synchronously claim and process one video_extract task (used in tests)."""
        task = self.repository.claim("video_extract")
        if task is None:
            return
        self._run_video_extract(task)

    def poll_caption(self, *, http_client=None) -> bool:
        """Synchronously claim and process one image_caption task (used in tests)."""
        task = self.repository.claim("image_caption")
        if task is None:
            return False
        self._run_image_caption(task, http_client=http_client)
        return True

    def _execute_task(self, task: Task) -> None:
        try:
            if task.task_type == "video_extract":
                self._run_video_extract(task)
            elif task.task_type == "image_caption":
                self._run_image_caption(task)
        finally:
            with self._lock:
                self._active[task.task_type].discard(task.id)

    def _run_video_extract(self, task: Task) -> None:
        logger.info("Processing video_extract task %s", task.id)
        try:
            result, summary, images = self.process(task)
        except MediaExtractionError as error:
            logger.warning("Task %s failed: %s", task.id, error)
            self.repository.finish(task.id, error.summary)
        except Exception as error:
            logger.exception("Task %s failed", task.id)
            detail = str(error) if isinstance(error, (OSError, ServiceError)) else "处理任务时出现错误，请查看服务端日志"
            summary = {
                "videos_total": 0,
                "videos_processed": 0,
                "images_total": 0,
                "errors": [],
                "error": detail,
            }
            self.repository.finish(task.id, summary)
        else:
            self.repository.finish(task.id, summary, result, images=images)
            logger.info("Completed video_extract task %s (%d images recorded)", task.id, len(images))

    def _run_image_caption(self, task: Task, *, http_client=None) -> None:
        if self.caption_repository is None or self.llm_repository is None:
            return
        logger.info("Processing image_caption task %s", task.id)
        try:
            final_status, summary = run_caption_task(
                task,
                settings=self.settings,
                task_repo=self.repository,
                caption_repo=self.caption_repository,
                llm_repo=self.llm_repository,
                stop_event=self._stop_event,
                http_client=http_client,
            )
        except Exception as error:
            if isinstance(error, ServiceError):
                logger.warning("Caption task %s failed: %s", task.id, error)
                detail = str(error)
            else:
                logger.exception("Caption task %s failed", task.id)
                detail = str(error) if isinstance(error, OSError) else "处理标注任务时出现错误，请查看服务端日志"
            if self.caption_repository.has_items(task.id):
                summary = self.caption_repository.summarize_task(task.id, error=detail)
            else:
                summary = {
                    "images_total": 0,
                    "succeeded": 0,
                    "failed": 0,
                    "skipped": 0,
                    "pending": 0,
                    "running": 0,
                    "calls_total": 0,
                    "input_tokens": 0,
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                    "output_tokens": 0,
                    "reasoning_tokens": 0,
                    "total_tokens": 0,
                    "cache_hit_rate": 0.0,
                    "errors": [],
                    "error": detail,
                }
            self.repository.finish(task.id, summary, status="failed")
            return

        if final_status is None:
            # Paused gracefully during shutdown; keep status = 'running' for resume.
            return
        self.repository.finish(task.id, summary, status=final_status)
        logger.info(
            "Finished image_caption task %s with status=%s (succeeded=%d, failed=%d, skipped=%d)",
            task.id,
            final_status,
            summary.get("succeeded", 0),
            summary.get("failed", 0),
            summary.get("skipped", 0),
        )

    def process(self, task: Task) -> tuple[Path, dict, list[ExtractedImageRecord]]:
        target = self.directories.resolve("output", task.output_dir)
        if target != Path(task.output_dir):
            raise ServiceError(400, "任务的输出目录发生变化")

        staging_prefix = f"{STAGING_PREFIX}{task.id}-"
        for stale in target.glob(f"{staging_prefix}*"):
            self.remove_staging(stale)

        result = target / task.id
        if os.path.lexists(result):
            summary = self.read_published_summary(result)
            try:
                images = collect_published_images(result)
            except (OSError, RuntimeError, ResultDataError) as error:
                raise ServiceError(409, "任务的输出目录已存在，但图片索引不完整") from error
            return result, summary, images

        source = self.directories.resolve("input", task.input_dir)
        if source != Path(task.input_dir):
            raise ServiceError(400, "任务的输入目录发生变化")

        staging = Path(tempfile.mkdtemp(prefix=staging_prefix, dir=target))
        try:
            summary, images = extract_task(
                source,
                staging,
                task.params.frame_interval,
                self.settings.ffmpeg,
                ffmpeg_max_parallel=self.settings.ffmpeg_max_parallel,
                dedup_threshold=self.settings.dedup_hamming_threshold,
                result_dir=result,
            )
            (staging / SUMMARY_MARKER).write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
            if os.path.lexists(result):
                raise ServiceError(409, "任务的输出目录已存在")
            staging.rename(result)
        finally:
            self.remove_staging(staging)
        return result, summary, images

    @staticmethod
    def read_published_summary(result: Path) -> dict:
        marker = result / SUMMARY_MARKER
        try:
            if result.resolve() != result or not result.is_dir() or marker.resolve() != marker:
                raise ValueError("The result directory or summary was redirected")
            summary = json.loads(marker.read_text(encoding="utf-8"))
            if not isinstance(summary, dict):
                raise ValueError("The summary is not a JSON object")
        except (ValueError, OSError, RuntimeError) as error:
            raise ServiceError(409, "任务的输出目录已存在，但缺少可用的任务摘要") from error
        logger.info("Recovered previously published task %s", result.name)
        return summary

    @staticmethod
    def remove_staging(path: Path) -> None:
        try:
            if path.is_dir() and path.resolve() == path:
                shutil.rmtree(path)
        except (OSError, RuntimeError):
            logger.warning("Could not clean up staging directory %s", path, exc_info=True)
