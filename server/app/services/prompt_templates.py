import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from peewee import SQL, SqliteDatabase, fn

from ..migrations import initialize_schema
from ..models import PROMPT_MODELS
from ..models import PromptTemplate as TemplateRow
from ..models import Task as TaskRow
from ..models.base_model import DatabaseService
from ..schemas.prompts import PromptTemplate, PromptTemplateInput
from ..utils.errors import ServiceError
from ..utils.time import utc_now


def _task_count(template_id):
    return TaskRow.select(fn.COUNT(SQL("*"))).where(
        TaskRow.task_type == "image_caption",
        fn.json_extract(TaskRow.params_json, "$.template_id") == template_id,
    )


def _templates_with_counts():
    return TemplateRow.select(TemplateRow, _task_count(TemplateRow.id).alias("task_count"))


def _get(db: SqliteDatabase, template_id: int, *, count_tasks: bool = True) -> PromptTemplate:
    query = _templates_with_counts() if count_tasks else TemplateRow.select()
    row = query.where(TemplateRow.id == template_id).dicts().first(db)
    if row is None:
        raise ServiceError.not_found("提示词模板")
    return PromptTemplate.model_validate(row)


class PromptTemplateService(DatabaseService):
    def initialize(self) -> None:
        initialize_schema(self.db_path, PROMPT_MODELS)

    @contextmanager
    def _write(self, lock_type: str = "IMMEDIATE") -> Iterator[SqliteDatabase]:
        try:
            with self._database() as db, db.atomic(lock_type):
                yield db
        except sqlite3.IntegrityError as error:
            if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                raise ServiceError(409, "已有同名提示词模板") from None
            if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
                raise ServiceError(409, "该提示词模板已被调用记录引用，无法删除") from None
            raise

    def list_summaries(self, *, offset: int, limit: int) -> dict[str, Any]:
        with self._database() as db, db.atomic():
            total = TemplateRow.select().count(db)
            rows = (
                TemplateRow.select(
                    TemplateRow.id, TemplateRow.name, TemplateRow.description, TemplateRow.role, TemplateRow.updated_at
                )
                .order_by(TemplateRow.updated_at.desc(), TemplateRow.id.desc())
                .limit(limit)
                .offset(offset)
            )
            return {"items": list(rows.dicts().execute(db)), "total": total}

    def list(self) -> list[PromptTemplate]:
        with self._database() as db:
            rows = _templates_with_counts().order_by(TemplateRow.updated_at.desc(), TemplateRow.id.desc())
            return [PromptTemplate.model_validate(row) for row in rows.dicts().execute(db)]

    def get(self, template_id: int) -> PromptTemplate:
        with self._database() as db:
            return _get(db, template_id)

    def create(self, body: PromptTemplateInput) -> PromptTemplate:
        now = utc_now()
        with self._write("DEFERRED") as db:
            template_id = TemplateRow.insert(**body.model_dump(), created_at=now, updated_at=now).execute(db)
            return _get(db, template_id)

    def update(self, template_id: int, body: PromptTemplateInput) -> PromptTemplate:
        return self.patch(template_id, body.model_dump())

    def patch(
        self, template_id: int, changes: dict[str, str], *, expected_revision: str | None = None
    ) -> PromptTemplate:
        if not changes:
            raise ServiceError(422, "请至少提供一个要修改的模板字段")
        with self._write() as db:
            current = _get(db, template_id, count_tasks=False)
            if expected_revision is not None and current.revision != expected_revision:
                raise ServiceError(409, "提示词模板已变更，请重新获取模板后再编辑")
            values = current.model_dump(include=set(PromptTemplateInput.model_fields))
            body = PromptTemplateInput.model_validate({**values, **changes})
            update = TemplateRow.update(**body.model_dump(), updated_at=utc_now())
            update.where(TemplateRow.id == template_id).execute(db)
            return _get(db, template_id)

    def delete(self, template_id: int) -> None:
        with self._write() as db:
            if not TemplateRow.select().where(TemplateRow.id == template_id).exists(db):
                raise ServiceError.not_found("提示词模板")
            task_count = _task_count(template_id).scalar(db)
            if task_count > 0:
                raise ServiceError(409, f"该提示词模板已被 {task_count} 个标注任务使用，无法删除")
            TemplateRow.delete().where(TemplateRow.id == template_id).execute(db)
