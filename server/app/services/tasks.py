import builtins
import json
import sqlite3
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import ValidationError

from ..llm.prompts.captioning import snapshot_prompt
from ..migrations import initialize_schema
from ..models import TASK_MODELS
from ..models import Task as TaskRow
from ..schemas.captions import caption_task_status
from ..schemas.llm import ANNOTATION_MAX_OUTPUT_TOKENS
from ..schemas.prompts import PromptTemplate
from ..schemas.tasks import (
    CaptionParams,
    ExtractedImageRecord,
    ExtractionParams,
    Task,
    TaskAction,
)
from ..utils.errors import (
    DeletionConflict,
    ServiceError,
    TaskActionConflict,
    TaskDeleteConflict,
)
from ..utils.time import utc_now
from .caption_items import CaptionItemService
from .caption_reference_images import bind_reference, inspect_reference
from .extracted_images import (
    ExtractedImageService,
    ensure_no_caption_references,
    insert_extracted_images,
)
from .image_gc_queue import release_candidates


def task_from_row(row: sqlite3.Row | dict[str, Any]) -> Task:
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
    if task_type == "model_review":
        fields["status"] = (
            "cancelled" if (fields["summary"] or {}).get("cancelled")
            else caption_task_status(fields["status"], fields["pause_requested"])
        )
    return Task.model_validate(fields)


class TaskDataService(ExtractedImageService):
    def initialize(self) -> None:
        initialize_schema(self.db_path, TASK_MODELS)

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
        references_dir: Path | None = None,
    ) -> Task:
        resolved_id = task_id or str(uuid4())
        references = []
        if task_type == "image_caption" and isinstance(params, CaptionParams):
            root = references_dir or (self.db_path.parent / "references")
            references = [inspect_reference(root, resolved_id, ref) for ref in params.snapshot.references]
        with self._database() as db, db.atomic("IMMEDIATE"):
            if task_type == "image_caption":
                CaptionItemService.require_active(db.connection(), collection_id)
                if source_task_id and not TaskRow.select().where(
                    TaskRow.task_type == "video_extract",
                    TaskRow.id == source_task_id,
                    TaskRow.status == "succeeded",
                    TaskRow.deletion_pending == 0,
                    TaskRow.result_dir == str(input_dir),
                ).exists(db):
                    raise TaskActionConflict("抽帧来源已变化")
            TaskRow.insert(
                id=resolved_id,
                task_type=task_type,
                status="pending",
                input_dir=str(input_dir),
                output_dir=str(output_dir),
                params_json=params.model_dump_json(),
                created_at=utc_now(),
                created_by="admin",
                collection_id=collection_id,
                source_task_id=source_task_id,
            ).execute(db)
            for position, info in enumerate(references):
                bind_reference(db.connection(), resolved_id, position, info)
            row = TaskRow.select().where(TaskRow.id == resolved_id).dicts().first(db)
            return task_from_row(row)

    def list(self) -> builtins.list[Task]:
        with self._database() as db:
            # Both single and batch reviews live in DPO history and the LLM call explorer.
            rows = TaskRow.select().where(TaskRow.task_type != "model_review").order_by(
                TaskRow.created_at.desc(), TaskRow.id.desc()
            )
            return [task_from_row(row) for row in rows.dicts().execute(db)]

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
        with self._database() as db:
            row = TaskRow.select().where(TaskRow.id == task_id).dicts().first(db)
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
        template_id: int | None = None,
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
            if template_id is not None and (task.task_type != "image_caption" or action != "relabel"):
                raise TaskActionConflict("仅重新标注时可更换提示词模板")
            if model_id is not None and (
                task.task_type != "image_caption" or action not in ("resume", "retry", "relabel")
            ):
                raise TaskActionConflict("仅在继续、重试或重新标注图片任务时可更换模型")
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
                self._queue_caption(
                    connection, task, action, concurrency, model_id=model_id, template_id=template_id, overwrite=overwrite
                )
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
        template_id: int | None,
        overwrite: bool,
    ) -> None:
        if action in ("resume", "retry") and task.status not in ("paused", "failed"):
            raise TaskActionConflict("只有已暂停或失败的标注任务可以继续或重试")
        if action == "relabel" and task.status not in ("paused", "succeeded", "failed"):
            raise TaskActionConflict("请先暂停标注或等待任务结束后再重新标注")
        if not isinstance(task.params, CaptionParams):
            raise TaskActionConflict("标注任务参数格式无效")
        params = task.params.model_dump()
        # Older workbench tasks stored the old default in their snapshots.
        # Upgrade it only on explicit requeue, leaving historical calls intact.
        if params["max_output_tokens"] == 10_240:
            params["max_output_tokens"] = ANNOTATION_MAX_OUTPUT_TOKENS
        if concurrency is not None:
            params["concurrency"] = concurrency
        if model_id is not None:
            params["model_id"] = model_id
        if action == "relabel":
            if template_id is not None:
                # Read the selected version in the same transaction as requeue. Even
                # selecting the previous ID explicitly requests its latest contents.
                row = connection.execute("SELECT * FROM prompt_templates WHERE id=?", (template_id,)).fetchone()
                if row is None:
                    raise ServiceError.not_found("提示词模板")
                snapshot = snapshot_prompt(PromptTemplate.model_validate(dict(row)))
                snapshot.references = task.params.snapshot.references
                params.update(template_id=template_id, snapshot=snapshot)
            # Each new run needs an explicit opt-in, even if the previous run overwrote captions.
            params["overwrite"] = overwrite
        updated_params = CaptionParams.model_validate(params)

        CaptionItemService.require_active(connection, task.collection_id)
        CaptionItemService.requeue(connection, task.id, action)
        summary = CaptionItemService.summarize_in_transaction(connection, task.id)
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
                CaptionItemService.requeue(connection, task_id, "interrupt")
                summary = CaptionItemService.summarize_in_transaction(connection, task_id)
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
            if row["task_type"] == "model_review":
                raise TaskDeleteConflict("模型评审调用记录随 DPO 素材组一起删除")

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
            release_candidates(connection)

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
                insert_extracted_images(connection, task_id, images, now)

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
            return insert_extracted_images(connection, task_id, images, now)
