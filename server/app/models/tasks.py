import builtins
import json
import sqlite3
from collections.abc import Collection, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .captions import CaptionRepository, Tags, caption_task_status
from .gallery import DeletionConflict, ensure_no_caption_references

CaptionConcurrency = Annotated[int, Field(strict=True, ge=1)]
CaptionModelId = Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]
CaptionRemark = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=20)]
TaskAction = Literal["pause", "resume", "retry", "relabel"]


class ExtractionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_interval: Annotated[int, Field(strict=True, ge=1, le=1_000_000)]
    tags: Tags = Field(default_factory=list)


class CaptionReferenceInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""
    source: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)]


class CaptionReferenceSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file: str
    mime: str
    sha256: str
    bytes: int


class CaptionSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_name: str
    prompt_role: Literal["system", "user"] = "system"
    system_prompt: str
    references: builtins.list[CaptionReferenceSnapshot] = Field(default_factory=list)


class CaptionParamsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tags: Tags = Field(default_factory=list)
    remark: CaptionRemark
    template_id: Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]
    model_id: CaptionModelId | None = None
    concurrency: CaptionConcurrency = 4
    overwrite: bool = False
    max_output_tokens: Annotated[int, Field(strict=True, ge=64, le=16384)] = 10240
    references: Annotated[builtins.list[CaptionReferenceInput], Field(max_length=20)] = Field(default_factory=list)


class CaptionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Stored tasks created before remarks were introduced have no remark.
    tags: Tags = Field(default_factory=list)
    remark: CaptionRemark | None = None
    template_id: int
    model_id: int
    concurrency: CaptionConcurrency = 4
    overwrite: bool = False
    max_output_tokens: Annotated[int, Field(strict=True, ge=64, le=16384)] = 10240
    references: builtins.list[CaptionReferenceInput] = Field(default_factory=list)
    snapshot: CaptionSnapshot


class Task(BaseModel):
    id: str
    task_type: str
    collection_id: str | None = None
    source_task_id: str | None = None
    status: Literal["pending", "running", "pausing", "paused", "succeeded", "failed"]
    input_dir: str
    output_dir: str
    params: ExtractionParams | CaptionParams | dict[str, Any]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    summary: dict[str, Any] | None
    created_by: Literal["admin"]
    result_dir: str | None
    deletion_pending: bool = False


class TaskActionConflict(Exception):
    pass


class TaskDeleteConflict(Exception):
    pass


@dataclass(frozen=True, slots=True)
class ExtractedImageRecord:
    video: str
    video_dir: str
    frame_index: int
    rel_path: str
    path: str
    phash: str
    file_sha256: str
    tags: list[str]
    width: int
    height: int
    file_size: int


SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    collection_id TEXT,
    source_task_id TEXT,
    caption_scan_json TEXT,
    status TEXT NOT NULL CHECK (status IN ('pending', 'running', 'succeeded', 'failed')),
    input_dir TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    params_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    summary_json TEXT,
    created_by TEXT NOT NULL,
    result_dir TEXT,
    deletion_pending INTEGER NOT NULL DEFAULT 0,
    pause_requested INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS tasks_status_created_idx ON tasks (status, created_at, id);
CREATE TABLE IF NOT EXISTS extracted_images (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id      TEXT    NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    video        TEXT    NOT NULL,
    video_dir    TEXT    NOT NULL,
    frame_index  INTEGER NOT NULL,
    rel_path     TEXT    NOT NULL,
    path         TEXT    NOT NULL,
    phash        TEXT    NOT NULL CHECK (length(phash) = 16),
    file_sha256  TEXT    NOT NULL CHECK (length(file_sha256) = 64),
    tags_json    TEXT    NOT NULL DEFAULT '[]',
    width        INTEGER NOT NULL,
    height       INTEGER NOT NULL,
    file_size    INTEGER NOT NULL,
    created_at   TEXT    NOT NULL,
    UNIQUE (task_id, rel_path)
);
CREATE INDEX IF NOT EXISTS extracted_images_task_idx  ON extracted_images (task_id, video_dir, frame_index);
CREATE INDEX IF NOT EXISTS extracted_images_phash_idx ON extracted_images (phash);
CREATE INDEX IF NOT EXISTS extracted_images_path_idx  ON extracted_images (path);
"""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def task_from_row(row: sqlite3.Row) -> Task:
    fields = dict(row)
    params = json.loads(fields.pop("params_json"))
    task_type = fields["task_type"]
    if task_type == "video_extract":
        fields["params"] = ExtractionParams.model_validate(params)
    elif task_type == "image_caption":
        fields["status"] = caption_task_status(fields["status"], fields["pause_requested"])
        try:
            fields["params"] = CaptionParams.model_validate(params)
        except ValidationError:
            fields["params"] = params
    else:
        fields["params"] = params
    summary = fields.pop("summary_json")
    fields["summary"] = json.loads(summary) if summary is not None else None
    return Task.model_validate(fields)


class TaskRepository:
    def __init__(self, db_path: Path):
        self.db_path = db_path

    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return closing(connection)

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection, connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA)
            connection.execute("BEGIN IMMEDIATE")
            columns = {column["name"] for column in connection.execute("PRAGMA table_info(tasks)")}
            for field in ("collection_id", "source_task_id", "caption_scan_json"):
                if field not in columns:
                    connection.execute(f"ALTER TABLE tasks ADD COLUMN {field} TEXT")
            connection.execute("CREATE INDEX IF NOT EXISTS tasks_collection_idx ON tasks(collection_id,status)")
            if "deletion_pending" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN deletion_pending INTEGER NOT NULL DEFAULT 0")
            if "pause_requested" not in columns:
                connection.execute("ALTER TABLE tasks ADD COLUMN pause_requested INTEGER NOT NULL DEFAULT 0")
            image_columns = {column["name"] for column in connection.execute("PRAGMA table_info(extracted_images)")}
            for column in ("file_sha256", "tags_json"):
                if column not in image_columns:
                    # NULL distinguishes pre-migration records, including files awaiting recovery.
                    connection.execute(f"ALTER TABLE extracted_images ADD COLUMN {column} TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS extracted_images_sha256_idx ON extracted_images(file_sha256)"
            )

    def create(
        self,
        input_dir: Path,
        output_dir: Path,
        params: ExtractionParams | CaptionParams,
        *,
        task_type: str = "video_extract",
        task_id: str | None = None,
        collection_id: str | None = None,
        source_task_id: str | None = None,
    ) -> Task:
        resolved_id = task_id or str(uuid4())
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if task_type == "image_caption":
                CaptionRepository.require_active(connection, collection_id)
                if (
                    source_task_id
                    and not connection.execute(
                        """SELECT 1 FROM tasks WHERE task_type='video_extract' AND id=? AND status='succeeded'
                       AND deletion_pending=0 AND result_dir=?""",
                        (source_task_id, str(input_dir)),
                    ).fetchone()
                ):
                    raise TaskActionConflict("抽帧来源已变化")
            connection.execute(
                """INSERT INTO tasks
                   (id, task_type, status, input_dir, output_dir, params_json, created_at, created_by, collection_id, source_task_id)
                   VALUES (?, ?, 'pending', ?, ?, ?, ?, 'admin', ?, ?)""",
                (
                    resolved_id,
                    task_type,
                    str(input_dir),
                    str(output_dir),
                    params.model_dump_json(),
                    utc_now(),
                    collection_id,
                    source_task_id,
                ),
            )
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (resolved_id,)).fetchone()
            return task_from_row(row)

    def list(self) -> builtins.list[Task]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM tasks ORDER BY created_at DESC, id DESC")
            return [task_from_row(row) for row in rows]

    def list_caption_task_summaries(self, *, offset: int, limit: int) -> dict[str, Any]:
        where = "WHERE task_type = 'image_caption' AND deletion_pending = 0"
        with self._connect() as connection:
            connection.execute("BEGIN")
            total = connection.execute(f"SELECT COUNT(*) FROM tasks {where}").fetchone()[0]
            rows = connection.execute(
                f"""SELECT id AS task_id, input_dir, status, pause_requested, created_at, collection_id,
                           (SELECT name FROM caption_collections WHERE id=tasks.collection_id) AS collection_name,
                           json_extract(params_json, '$.remark') AS remark,
                           json_extract(params_json, '$.snapshot.template_name') AS template_name,
                           json_extract(summary_json, '$.images_total') AS images_total
                    FROM tasks {where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?""",
                (limit, offset),
            )
            items = [dict(row) for row in rows]
        for item in items:
            item["collection_name"] = item["collection_name"] or Path(item["input_dir"]).name
            del item["input_dir"]
            item["status"] = caption_task_status(item["status"], item.pop("pause_requested"))
        return {"items": items, "total": total}

    def get(self, task_id: str) -> Task | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return task_from_row(row) if row is not None else None

    def retry(self, task_id: str, concurrency: int | None = None) -> Task | None:
        return self.control(task_id, "retry", concurrency)

    def control(
        self,
        task_id: str,
        action: TaskAction,
        concurrency: int | None = None,
        *,
        model_id: int | None = None,
        overwrite: bool = False,
    ) -> Task | None:
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            task = task_from_row(row)
            if task.deletion_pending:
                raise TaskActionConflict("该任务正在删除")
            if model_id is not None and (task.task_type != "image_caption" or action not in ("resume", "retry")):
                raise TaskActionConflict("仅继续或重试图片标注任务时可更换模型")
            if task.task_type == "video_extract" and action == "retry" and concurrency is None:
                if task.status != "failed":
                    raise TaskActionConflict("只有失败的任务可以重试")
                connection.execute(
                    """UPDATE tasks
                       SET status = 'pending', started_at = NULL, finished_at = NULL,
                           summary_json = NULL, result_dir = NULL
                       WHERE id = ?""",
                    (task_id,),
                )
            elif task.task_type != "image_caption":
                raise TaskActionConflict("该操作仅适用于图片标注任务")
            elif action == "pause":
                if task.status not in ("pending", "running"):
                    raise TaskActionConflict("只有等待中或处理中的标注任务可以暂停")
                connection.execute("UPDATE tasks SET pause_requested = 1 WHERE id = ?", (task_id,))
            else:
                self._queue_caption(connection, task, action, concurrency, model_id=model_id, overwrite=overwrite)
            refreshed = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return task_from_row(refreshed)

    @staticmethod
    def _queue_caption(
        connection: sqlite3.Connection,
        task: Task,
        action: TaskAction,
        concurrency: int | None,
        *,
        model_id: int | None,
        overwrite: bool,
    ) -> None:
        if action in ("resume", "retry") and task.status not in ("paused", "failed"):
            raise TaskActionConflict("只有已暂停或失败的标注任务可以继续或重试")
        if action == "relabel" and task.status not in ("paused", "succeeded", "failed"):
            raise TaskActionConflict("请先暂停标注或等待任务结束后再重新标注")
        if not isinstance(task.params, CaptionParams):
            raise TaskActionConflict("标注任务参数格式无效")
        params = task.params.model_dump()
        if concurrency is not None:
            params["concurrency"] = concurrency
        if model_id is not None:
            params["model_id"] = model_id
        if action == "relabel":
            # Each new run needs an explicit opt-in, even if the previous run overwrote captions.
            params["overwrite"] = overwrite
        updated_params = CaptionParams.model_validate(params)

        CaptionRepository.require_active(connection, task.collection_id)
        CaptionRepository.requeue(connection, task.id, action)
        summary = CaptionRepository.summarize_in_transaction(connection, task.id)
        connection.execute(
            """UPDATE tasks
               SET status = 'pending', pause_requested = 0, params_json = ?,
                   started_at = ?, finished_at = NULL, summary_json = ?
               WHERE id = ?""",
            (
                updated_params.model_dump_json(),
                None if action == "relabel" or task.started_at is None else task.started_at.isoformat(),
                json.dumps(summary, ensure_ascii=False) if summary is not None else None,
                task.id,
            ),
        )

    def pause_requested(self, task_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute("SELECT pause_requested FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return row is not None and bool(row["pause_requested"])

    def pause_interrupted_captions(self) -> None:
        """Recover abandoned work under the worker lock, before any queue polling."""
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            interrupted = connection.execute(
                "SELECT id FROM tasks WHERE task_type = 'image_caption' AND status = 'running'"
            ).fetchall()
            for row in interrupted:
                task_id = row["id"]
                CaptionRepository.requeue(connection, task_id, "interrupt")
                summary = CaptionRepository.summarize_in_transaction(connection, task_id)
                self._finish_pause(connection, task_id, summary)

    @staticmethod
    def _finish_pause(connection: sqlite3.Connection, task_id: str, summary: dict[str, Any]) -> None:
        connection.execute(
            """UPDATE tasks SET status = 'pending', pause_requested = 1, finished_at = NULL, summary_json = ?
               WHERE id = ? AND task_type = 'image_caption' AND status = 'running'""",
            (json.dumps(summary, ensure_ascii=False), task_id),
        )

    def interrupt_caption(self, task_id: str, summary: dict[str, Any]) -> None:
        # Do not expose "paused" until the worker has drained all in-flight calls.
        with self._connect() as connection, connection:
            self._finish_pause(connection, task_id, summary)

    def begin_delete(self, task_id: str) -> Task | None:
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            if row["status"] == "running":
                raise TaskDeleteConflict

            task = task_from_row(row)
            if task.task_type == "video_extract":
                try:
                    ensure_no_caption_references(connection, Path(task.output_dir) / task.id)
                except DeletionConflict as error:
                    raise TaskDeleteConflict(str(error)) from error
            connection.execute("UPDATE tasks SET deletion_pending = 1 WHERE id = ?", (task_id,))
            return task

    def finish_delete(self, task_id: str) -> None:
        with self._connect() as connection, connection:
            connection.execute("DELETE FROM tasks WHERE id = ? AND deletion_pending = 1", (task_id,))

    def claim(self, task_type: str = "video_extract", exclude_ids: Collection[str] = ()) -> Task | None:
        excluded = tuple(exclude_ids)
        not_in = f" AND id NOT IN ({','.join('?' for _ in excluded)})" if excluded else ""
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if task_type == "video_extract":
                running = connection.execute(
                    f"""SELECT * FROM tasks
                        WHERE status = 'running' AND task_type = ? AND deletion_pending = 0{not_in}
                        ORDER BY created_at, id LIMIT 1""",
                    (task_type, *excluded),
                ).fetchone()
                if running is not None:
                    return task_from_row(running)

            pending = connection.execute(
                f"""SELECT id, started_at FROM tasks
                    WHERE status = 'pending' AND task_type = ? AND deletion_pending = 0
                      AND pause_requested = 0{not_in}
                      AND (collection_id IS NULL OR NOT EXISTS (
                          SELECT 1 FROM tasks other WHERE other.collection_id=tasks.collection_id AND other.status='running'
                      ))
                    ORDER BY created_at, id LIMIT 1""",
                (task_type, *excluded),
            ).fetchone()
            if pending is None:
                return None

            task_id = pending["id"]
            started_at = pending["started_at"] or utc_now()
            connection.execute(
                "UPDATE tasks SET status = 'running', started_at = ? WHERE id = ?",
                (started_at, task_id),
            )
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return task_from_row(row)

    def update_summary(self, task_id: str, summary: dict[str, Any]) -> None:
        with self._connect() as connection, connection:
            connection.execute(
                """UPDATE tasks SET summary_json = ?
                   WHERE id = ? AND status = 'running'""",
                (json.dumps(summary, ensure_ascii=False), task_id),
            )

    def refresh_summary(self, task_id: str, summary: dict[str, Any]) -> None:
        with self._connect() as connection, connection:
            connection.execute(
                """UPDATE tasks SET summary_json = ?
                   WHERE id = ? AND status != 'running' AND deletion_pending = 0""",
                (json.dumps(summary, ensure_ascii=False), task_id),
            )

    def finish(
        self,
        task_id: str,
        summary: dict[str, Any],
        result_dir: Path | None = None,
        *,
        status: Literal["succeeded", "failed"] | None = None,
        images: Sequence[ExtractedImageRecord] | None = None,
    ) -> None:
        final_status = status if status is not None else ("succeeded" if result_dir is not None else "failed")
        result_path = str(result_dir) if result_dir is not None else None
        now = utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            updated = connection.execute(
                """UPDATE tasks SET status = ?, pause_requested = 0, finished_at = ?, summary_json = ?, result_dir = ?
                   WHERE id = ? AND status = 'running'""",
                (final_status, now, json.dumps(summary, ensure_ascii=False), result_path, task_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError(f"Task {task_id} is not running")
            if images is not None:
                self._insert_extracted_images(connection, task_id, images, now)

    @staticmethod
    def _insert_extracted_images(
        connection: sqlite3.Connection,
        task_id: str,
        images: Sequence[ExtractedImageRecord],
        timestamp: str,
    ) -> None:
        # A repeated import must retain IDs and migrated tags referenced by caption items.
        connection.executemany(
            """INSERT INTO extracted_images
               (task_id, video, video_dir, frame_index, rel_path, path, phash, file_sha256, tags_json,
                width, height, file_size, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(task_id, rel_path) DO NOTHING""",
            (
                (
                    task_id,
                    item.video,
                    item.video_dir,
                    item.frame_index,
                    item.rel_path,
                    item.path,
                    item.phash,
                    item.file_sha256,
                    json.dumps(item.tags, ensure_ascii=False),
                    item.width,
                    item.height,
                    item.file_size,
                    timestamp,
                )
                for item in images
            ),
        )

    def backfill_extracted_images(self, output_roots: Sequence[Path]) -> dict[str, int]:
        """Run offline, before migrating captions that may reference these image IDs."""
        from .extraction_migration import backfill_extracted_images

        return backfill_extracted_images(self, output_roots)

    def save_extracted_images(self, task_id: str, images: Sequence[ExtractedImageRecord]) -> int:
        now = utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT summary_json FROM tasks WHERE id = ? AND task_type = 'video_extract' AND status = 'succeeded' AND deletion_pending = 0",
                (task_id,),
            ).fetchone()
            if row is None:
                return 0
            # A deletion can commit while startup backfill is reading the old gallery index.
            summary = json.loads(row["summary_json"] or "{}")
            if summary.get("images_deleted") and summary.get("images_total") != len(images):
                return 0
            self._insert_extracted_images(connection, task_id, images, now)
            return connection.total_changes
