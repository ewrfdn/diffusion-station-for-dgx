import hashlib
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator

from ..services.errors import ServiceError


TemplateName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
TemplateDescription = Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)]
TemplateContent = Annotated[str, StringConstraints(min_length=1, max_length=50_000)]
PromptRole = Literal["system", "user"]


class PromptTemplateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: TemplateName
    description: TemplateDescription = ""
    role: PromptRole = "system"
    content: TemplateContent

    @field_validator("content")
    @classmethod
    def require_non_blank_content(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("提示词内容不能为空")
        return value


class PromptTemplate(BaseModel):
    id: int
    name: str
    description: str
    role: PromptRole = "system"
    content: str
    task_count: int = 0
    created_at: datetime
    updated_at: datetime

    @property
    def revision(self) -> str:
        # Creating a task changes the count but not the template being reviewed.
        record = self.model_dump_json(exclude={"task_count"})
        return hashlib.sha256(record.encode()).hexdigest()


SCHEMA = """
CREATE TABLE IF NOT EXISTS prompt_templates (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL COLLATE NOCASE UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    role        TEXT NOT NULL DEFAULT 'system' CHECK (role IN ('system', 'user')),
    content     TEXT NOT NULL,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _template_from_row(row: sqlite3.Row) -> PromptTemplate:
    return PromptTemplate.model_validate(dict(row))


class PromptTemplateRepository:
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
            connection.executescript(SCHEMA)
            connection.execute("BEGIN IMMEDIATE")
            columns = {column["name"] for column in connection.execute("PRAGMA table_info(prompt_templates)")}
            if "role" not in columns:
                connection.execute(
                    "ALTER TABLE prompt_templates ADD COLUMN role TEXT NOT NULL DEFAULT 'system' CHECK (role IN ('system', 'user'))"
                )

    @staticmethod
    def _select_sql(where: str = "") -> str:
        return f"""
            SELECT p.id, p.name, p.description, p.role, p.content, p.created_at, p.updated_at,
                   (SELECT COUNT(*) FROM tasks t
                    WHERE t.task_type = 'image_caption'
                      AND json_extract(t.params_json, '$.template_id') = p.id) AS task_count
            FROM prompt_templates p
            {where}
        """

    def list_summaries(self, *, offset: int, limit: int) -> dict[str, Any]:
        with self._connect() as connection:
            connection.execute("BEGIN")
            total = connection.execute("SELECT COUNT(*) FROM prompt_templates").fetchone()[0]
            rows = connection.execute(
                """SELECT id, name, description, role, updated_at FROM prompt_templates
                   ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?""",
                (limit, offset),
            )
            return {"items": [dict(row) for row in rows], "total": total}

    def list(self) -> list[PromptTemplate]:
        with self._connect() as connection:
            rows = connection.execute(
                self._select_sql("ORDER BY p.updated_at DESC, p.id DESC")
            )
            return [_template_from_row(row) for row in rows]

    def get(self, template_id: int) -> PromptTemplate:
        with self._connect() as connection:
            row = connection.execute(
                self._select_sql("WHERE p.id = ?"), (template_id,)
            ).fetchone()
            if row is None:
                raise ServiceError(404, "提示词模板不存在")
            return _template_from_row(row)

    def create(self, body: PromptTemplateInput) -> PromptTemplate:
        now = _utc_now()
        with self._connect() as connection, connection:
            try:
                template_id = connection.execute(
                    """INSERT INTO prompt_templates (name, description, role, content, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (body.name, body.description, body.role, body.content, now, now),
                ).lastrowid
            except sqlite3.IntegrityError as error:
                if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                    raise ServiceError(409, "已有同名提示词模板") from None
                raise
            row = connection.execute(
                self._select_sql("WHERE p.id = ?"), (template_id,)
            ).fetchone()
            return _template_from_row(row)

    def update(self, template_id: int, body: PromptTemplateInput) -> PromptTemplate:
        return self.patch(template_id, body.model_dump())

    def patch(
        self, template_id: int, changes: dict[str, str], *, expected_revision: str | None = None
    ) -> PromptTemplate:
        if not changes:
            raise ServiceError(422, "请至少提供一个要修改的模板字段")
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM prompt_templates WHERE id = ?", (template_id,)
            ).fetchone()
            if row is None:
                raise ServiceError(404, "提示词模板不存在")
            current = _template_from_row(row)
            if expected_revision is not None and current.revision != expected_revision:
                raise ServiceError(409, "提示词模板已变更，请重新获取模板后再编辑")
            values = current.model_dump(include=set(PromptTemplateInput.model_fields))
            body = PromptTemplateInput.model_validate({**values, **changes})
            try:
                connection.execute(
                    """UPDATE prompt_templates
                       SET name = ?, description = ?, role = ?, content = ?, updated_at = ?
                       WHERE id = ?""",
                    (body.name, body.description, body.role, body.content, _utc_now(), template_id),
                )
            except sqlite3.IntegrityError as error:
                if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE:
                    raise ServiceError(409, "已有同名提示词模板") from None
                raise
            row = connection.execute(
                self._select_sql("WHERE p.id = ?"), (template_id,)
            ).fetchone()
            return _template_from_row(row)

    def delete(self, template_id: int) -> None:
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            exists = connection.execute(
                "SELECT id FROM prompt_templates WHERE id = ?", (template_id,)
            ).fetchone()
            if exists is None:
                raise ServiceError(404, "提示词模板不存在")
            task_count = connection.execute(
                """SELECT COUNT(*) FROM tasks
                   WHERE task_type = 'image_caption'
                     AND json_extract(params_json, '$.template_id') = ?""",
                (template_id,),
            ).fetchone()[0]
            if task_count > 0:
                raise ServiceError(409, f"该提示词模板已被 {task_count} 个标注任务使用，无法删除")
            try:
                connection.execute("DELETE FROM prompt_templates WHERE id = ?", (template_id,))
            except sqlite3.IntegrityError as error:
                if error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
                    raise ServiceError(409, "该提示词模板已被调用记录引用，无法删除") from None
                raise
