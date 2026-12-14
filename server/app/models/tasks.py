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


class ExtractionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_interval: Annotated[int, Field(strict=True, ge=1, le=1_000_000)]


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

    template_id: Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)]
    model_id: Annotated[int, Field(strict=True, gt=0, le=2**53 - 1)] | None = None
    concurrency: Annotated[int, Field(strict=True, ge=1, le=16)] = 4
    overwrite: bool = False
    max_output_tokens: Annotated[int, Field(strict=True, ge=64, le=16384)] = 10240
    references: Annotated[builtins.list[CaptionReferenceInput], Field(max_length=20)] = Field(default_factory=list)


class CaptionParams(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template_id: int
    model_id: int
    concurrency: Annotated[int, Field(strict=True, ge=1, le=16)] = 4
    overwrite: bool = False
    max_output_tokens: Annotated[int, Field(strict=True, ge=64, le=16384)] = 10240
    references: builtins.list[CaptionReferenceInput] = Field(default_factory=list)
    snapshot: CaptionSnapshot


class Task(BaseModel):
    id: str
    task_type: str
    status: Literal["pending", "running", "succeeded", "failed"]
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


class TaskRetryConflict(Exception):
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
    width: int
    height: int
    file_size: int


SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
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
    deletion_pending INTEGER NOT NULL DEFAULT 0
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
            columns = connection.execute("PRAGMA table_info(tasks)")
            if "deletion_pending" not in {column["name"] for column in columns}:
                connection.execute("ALTER TABLE tasks ADD COLUMN deletion_pending INTEGER NOT NULL DEFAULT 0")

    def create(
        self,
        input_dir: Path,
        output_dir: Path,
        params: ExtractionParams | CaptionParams,
        *,
        task_type: str = "video_extract",
        task_id: str | None = None,
    ) -> Task:
        resolved_id = task_id or str(uuid4())
        with self._connect() as connection, connection:
            connection.execute(
                """INSERT INTO tasks
                   (id, task_type, status, input_dir, output_dir, params_json, created_at, created_by)
                   VALUES (?, ?, 'pending', ?, ?, ?, ?, 'admin')""",
                (resolved_id, task_type, str(input_dir), str(output_dir), params.model_dump_json(), utc_now()),
            )
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (resolved_id,)).fetchone()
            return task_from_row(row)

    def list(self) -> builtins.list[Task]:
        with self._connect() as connection:
            rows = connection.execute("SELECT * FROM tasks ORDER BY created_at DESC, id DESC")
            return [task_from_row(row) for row in rows]

    def get(self, task_id: str) -> Task | None:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return task_from_row(row) if row is not None else None

    def retry(self, task_id: str) -> Task | None:
        now = utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            if (
                row["task_type"] not in {"video_extract", "image_caption"}
                or row["status"] != "failed"
                or row["deletion_pending"] != 0
            ):
                raise TaskRetryConflict

            if row["task_type"] == "video_extract":
                connection.execute(
                    """UPDATE tasks
                       SET status = 'pending', started_at = NULL, finished_at = NULL,
                           summary_json = NULL, result_dir = NULL
                       WHERE id = ?""",
                    (task_id,),
                )
            else:
                # Reset only failed/running caption items so succeeded/skipped items are not re-called.
                has_caption_items = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'caption_items'"
                ).fetchone()
                if has_caption_items is not None:
                    caption_cols = {
                        column["name"] for column in connection.execute("PRAGMA table_info(caption_items)")
                    }
                    active_clause = " AND deleted_at IS NULL" if "deleted_at" in caption_cols else ""
                    connection.execute(
                        f"""UPDATE caption_items
                           SET status = 'pending', last_error = NULL, updated_at = ?
                           WHERE task_id = ? AND status IN ('failed', 'running'){active_clause}""",
                        (now, task_id),
                    )
                existing_summary = json.loads(row["summary_json"]) if row["summary_json"] else None
                if isinstance(existing_summary, dict):
                    existing_summary.pop("error", None)
                    existing_summary["errors"] = []
                    summary_payload = json.dumps(existing_summary, ensure_ascii=False)
                else:
                    summary_payload = None
                connection.execute(
                    """UPDATE tasks
                       SET status = 'pending', finished_at = NULL, summary_json = ?
                       WHERE id = ?""",
                    (summary_payload, task_id),
                )
            refreshed = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            return task_from_row(refreshed)

    def begin_delete(self, task_id: str) -> Task | None:
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute("SELECT * FROM tasks WHERE id = ?", (task_id,)).fetchone()
            if row is None:
                return None
            if row["status"] == "running":
                raise TaskDeleteConflict

            task = task_from_row(row)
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
                    WHERE status = 'pending' AND task_type = ? AND deletion_pending = 0{not_in}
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
                """UPDATE tasks SET status = ?, finished_at = ?, summary_json = ?, result_dir = ?
                   WHERE id = ? AND status = 'running'""",
                (final_status, now, json.dumps(summary, ensure_ascii=False), result_path, task_id),
            )
            if updated.rowcount != 1:
                raise RuntimeError(f"Task {task_id} is not running")
            if images is not None:
                self._replace_extracted_images(connection, task_id, images, now)

    @staticmethod
    def _replace_extracted_images(
        connection: sqlite3.Connection,
        task_id: str,
        images: Sequence[ExtractedImageRecord],
        timestamp: str,
    ) -> None:
        connection.execute("DELETE FROM extracted_images WHERE task_id = ?", (task_id,))
        if not images:
            return
        connection.executemany(
            """INSERT INTO extracted_images
               (task_id, video, video_dir, frame_index, rel_path, path, phash, width, height, file_size, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                (
                    task_id,
                    item.video,
                    item.video_dir,
                    item.frame_index,
                    item.rel_path,
                    item.path,
                    item.phash,
                    item.width,
                    item.height,
                    item.file_size,
                    timestamp,
                )
                for item in images
            ),
        )

    def list_tasks_missing_extracted_images(self) -> builtins.list[Task]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT t.* FROM tasks t
                   WHERE t.task_type = 'video_extract'
                     AND t.status = 'succeeded'
                     AND t.deletion_pending = 0
                     AND t.result_dir IS NOT NULL
                     AND NOT EXISTS (SELECT 1 FROM extracted_images e WHERE e.task_id = t.id)
                   ORDER BY t.created_at, t.id"""
            )
            return [task_from_row(row) for row in rows]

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
            self._replace_extracted_images(connection, task_id, images, now)
            return len(images)
