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
from ..schemas.prompts import PromptTemplate, PromptTemplateInput, TemplateType
from ..utils.errors import ServiceError
from ..utils.time import utc_now


def _task_count(template_id):
    return TaskRow.select(fn.COUNT(SQL("*"))).where(
        TaskRow.task_type.in_(("image_caption", "model_review")),
        fn.json_extract(TaskRow.params_json, "$.template_id") == template_id,
    )


def _templates_with_counts():
    return TemplateRow.select(TemplateRow, _task_count(TemplateRow.id).alias("task_count"))


def _ordered(query, template_type: TemplateType | None):
    if template_type is not None:
        query = query.where(TemplateRow.template_type == template_type)
    return query.order_by(TemplateRow.updated_at.desc(), TemplateRow.id.desc())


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

    def list_summaries(self, *, offset: int, limit: int, template_type: TemplateType | None = None) -> dict[str, Any]:
        with self._database() as db, db.atomic():
            query = TemplateRow.select(
                TemplateRow.id, TemplateRow.name, TemplateRow.template_type,
                TemplateRow.description, TemplateRow.role, TemplateRow.updated_at,
            )
            summaries = _ordered(query, template_type)
            total = summaries.count(db)
            rows = summaries.limit(limit).offset(offset)
            return {"items": list(rows.dicts().execute(db)), "total": total}

    def list(self, *, template_type: TemplateType | None = None) -> list[PromptTemplate]:
        with self._database() as db:
            rows = _ordered(_templates_with_counts(), template_type)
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
        values = body.model_dump()
        # Older clients do not send the type. The create default must not reclassify DPO templates.
        if "template_type" not in body.model_fields_set:
            values.pop("template_type")
        return self.patch(template_id, values)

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
            if body.template_type != current.template_type:
                raise ServiceError(409, "模板类型创建后不可修改，请新建模板")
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
