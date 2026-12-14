import json
import os
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel


CaptionItemStatus = Literal["pending", "running", "succeeded", "failed", "skipped"]


class CaptionEditConflict(Exception):
    pass


@dataclass(frozen=True, slots=True)
class SeedCaptionItem:
    rel_path: str
    path: str
    sidecar_path: str
    status: CaptionItemStatus
    caption: str | None = None
    last_error: str | None = None


class CaptionItem(BaseModel):
    id: int
    task_id: str
    rel_path: str
    path: str
    sidecar_path: str
    image_id: int | None
    status: CaptionItemStatus
    caption: str | None
    attempts: int
    last_error: str | None
    last_call_id: int | None
    updated_at: datetime
    deleted_at: datetime | None = None


class CaptionTaskCounts(BaseModel):
    active_total: int = 0
    deleted_total: int = 0
    succeeded: int = 0
    skipped: int = 0
    failed: int = 0
    pending: int = 0
    running: int = 0


class LlmCallRecord(BaseModel):
    id: int
    task_id: str
    task_input_dir: str | None = None
    template_name: str | None = None
    item_id: int | None
    item_rel_path: str | None = None
    template_id: int | None
    model_id: int | None
    model_key: str
    attempt: int
    status: Literal["succeeded", "failed"]
    http_status: int | None
    error: str | None
    prefix_hash: str
    caption: str | None
    input_tokens: int | None
    cached_tokens: int | None
    cache_write_tokens: int | None
    output_tokens: int | None
    reasoning_tokens: int | None
    total_tokens: int | None
    usage_json: dict[str, Any] | None = None
    latency_ms: int | None
    started_at: datetime
    finished_at: datetime


class TokenSummary(BaseModel):
    calls_total: int = 0
    calls_succeeded: int = 0
    calls_failed: int = 0
    input_tokens: int = 0
    uncached_input_tokens: int = 0
    cached_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cache_hit_rate: float = 0.0
    avg_latency_ms: int | None = None


class TaskTokenSummary(TokenSummary):
    task_id: str
    input_dir: str
    template_name: str
    task_status: str
    created_at: datetime


class LlmCallExplorer(BaseModel):
    summary: TokenSummary
    tasks: list[TaskTokenSummary]
    items: list[LlmCallRecord]
    total: int


SCHEMA = """
CREATE TABLE IF NOT EXISTS caption_items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT    NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    rel_path      TEXT    NOT NULL,
    path          TEXT    NOT NULL,
    sidecar_path  TEXT    NOT NULL,
    image_id      INTEGER REFERENCES extracted_images(id) ON DELETE SET NULL,
    status        TEXT    NOT NULL CHECK (status IN ('pending','running','succeeded','failed','skipped')),
    caption       TEXT,
    attempts      INTEGER NOT NULL DEFAULT 0,
    last_error    TEXT,
    last_call_id  INTEGER,
    updated_at    TEXT    NOT NULL,
    deleted_at    TEXT,
    UNIQUE (task_id, rel_path)
);
CREATE INDEX IF NOT EXISTS caption_items_task_status_idx ON caption_items (task_id, status, id);
CREATE INDEX IF NOT EXISTS caption_items_sidecar_idx ON caption_items (sidecar_path);
CREATE INDEX IF NOT EXISTS caption_items_image_idx ON caption_items (image_id);
CREATE INDEX IF NOT EXISTS caption_items_path_idx ON caption_items (path);

CREATE TABLE IF NOT EXISTS llm_calls (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id            TEXT    NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    item_id            INTEGER REFERENCES caption_items(id) ON DELETE CASCADE,
    template_id        INTEGER REFERENCES prompt_templates(id),
    model_id           INTEGER,
    model_key          TEXT    NOT NULL,
    attempt            INTEGER NOT NULL,
    status             TEXT    NOT NULL CHECK (status IN ('succeeded','failed')),
    http_status        INTEGER,
    error              TEXT,
    prefix_hash        TEXT    NOT NULL,
    caption            TEXT,
    input_tokens       INTEGER,
    cached_tokens      INTEGER,
    cache_write_tokens INTEGER,
    output_tokens      INTEGER,
    reasoning_tokens   INTEGER,
    total_tokens       INTEGER,
    usage_json         TEXT,
    latency_ms         INTEGER,
    started_at         TEXT    NOT NULL,
    finished_at        TEXT    NOT NULL
);
CREATE INDEX IF NOT EXISTS llm_calls_task_idx ON llm_calls (task_id, id);
CREATE INDEX IF NOT EXISTS llm_calls_item_idx ON llm_calls (item_id, id);
CREATE INDEX IF NOT EXISTS llm_calls_template_idx ON llm_calls (template_id);
"""

# Older imports could store both paths with redundant or mixed separators.
# Keep a partial index of those exceptions, rather than walking all captions.
LEGACY_PATHS = r"""
    instr(path, '/./') OR instr(path, '/../') OR instr(path, '//')
    OR instr(sidecar_path, '/./') OR instr(sidecar_path, '/../') OR instr(sidecar_path, '//')
"""
if os.name == "nt":
    LEGACY_PATHS = r"""
        instr(path, '/') OR instr(path, '\.\') OR instr(path, '\..\') OR instr(substr(path, 3), '\\')
        OR instr(sidecar_path, '/') OR instr(sidecar_path, '\.\')
        OR instr(sidecar_path, '\..\') OR instr(substr(sidecar_path, 3), '\\')
    """


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def normalize_path_key(path: str | Path) -> str:
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = Path(os.path.abspath(str(candidate)))
    return os.path.normcase(str(resolved))


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _call_from_row(row: sqlite3.Row) -> LlmCallRecord:
    fields = dict(row)
    raw_usage = fields.get("usage_json")
    if isinstance(raw_usage, str):
        try:
            fields["usage_json"] = json.loads(raw_usage)
        except ValueError:
            fields["usage_json"] = None
    return LlmCallRecord.model_validate(fields)


class CaptionRepository:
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
            if os.name == "nt":
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS caption_items_path_ci_idx ON caption_items(path COLLATE NOCASE)"
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS caption_items_sidecar_ci_idx ON caption_items(sidecar_path COLLATE NOCASE)"
                )
            connection.execute(
                f"CREATE INDEX IF NOT EXISTS caption_items_legacy_paths_idx ON caption_items(id) WHERE {LEGACY_PATHS}"
            )
            columns = connection.execute("PRAGMA table_info(caption_items)")
            if "deleted_at" not in {column["name"] for column in columns}:
                connection.execute("ALTER TABLE caption_items ADD COLUMN deleted_at TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS caption_items_task_deleted_idx ON caption_items (task_id, deleted_at, id)"
            )

    def has_items(self, task_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT 1 FROM caption_items WHERE task_id = ? LIMIT 1", (task_id,)
            ).fetchone()
            return row is not None

    def seed_items(self, task_id: str, items: Sequence[SeedCaptionItem]) -> None:
        if not items:
            return
        now = _utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            image_lookup: dict[str, int] = {}
            paths = [item.path for item in items]
            chunk_size = 400
            for start in range(0, len(paths), chunk_size):
                chunk = paths[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"SELECT id, path FROM extracted_images WHERE path IN ({placeholders})",
                    chunk,
                )
                for row in rows:
                    image_lookup[os.path.normcase(row["path"])] = row["id"]

            connection.executemany(
                """INSERT INTO caption_items
                   (task_id, rel_path, path, sidecar_path, image_id, status, caption, last_error, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    (
                        task_id,
                        item.rel_path,
                        item.path,
                        item.sidecar_path,
                        image_lookup.get(os.path.normcase(item.path)),
                        item.status,
                        item.caption,
                        item.last_error,
                        now,
                    )
                    for item in items
                ),
            )

    def reset_running_items(self, task_id: str) -> None:
        with self._connect() as connection, connection:
            connection.execute(
                """UPDATE caption_items
                   SET status = 'pending', updated_at = ?
                   WHERE task_id = ? AND status = 'running' AND deleted_at IS NULL""",
                (_utc_now(), task_id),
            )

    def list_pending_items(self, task_id: str) -> list[CaptionItem]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT * FROM caption_items
                   WHERE task_id = ? AND status = 'pending' AND deleted_at IS NULL
                   ORDER BY id""",
                (task_id,),
            )
            return [CaptionItem.model_validate(dict(row)) for row in rows]

    def conflicting_sidecars(self, task_id: str) -> set[str]:
        counts: dict[str, int] = {}
        with self._connect() as connection:
            for row in connection.execute(
                "SELECT sidecar_path FROM caption_items WHERE task_id = ?", (task_id,)
            ):
                key = os.path.normcase(row["sidecar_path"])
                counts[key] = counts.get(key, 0) + 1
        return {key for key, count in counts.items() if count > 1}

    def mark_item_running(self, item_id: int) -> None:
        with self._connect() as connection, connection:
            connection.execute(
                "UPDATE caption_items SET status = 'running', updated_at = ? WHERE id = ?",
                (_utc_now(), item_id),
            )

    def mark_item_pending(self, item_id: int) -> None:
        with self._connect() as connection, connection:
            connection.execute(
                "UPDATE caption_items SET status = 'pending', updated_at = ? WHERE id = ?",
                (_utc_now(), item_id),
            )

    def finish_item(
        self,
        item_id: int,
        status: Literal["succeeded", "failed", "skipped"],
        *,
        caption: str | None = None,
        error: str | None = None,
        last_call_id: int | None = None,
        increment_attempts: int = 0,
    ) -> None:
        with self._connect() as connection, connection:
            connection.execute(
                """UPDATE caption_items
                   SET status = ?,
                       caption = COALESCE(?, caption),
                       last_error = ?,
                       last_call_id = COALESCE(?, last_call_id),
                       attempts = attempts + ?,
                       updated_at = ?
                   WHERE id = ?""",
                (status, caption, error, last_call_id, increment_attempts, _utc_now(), item_id),
            )

    def record_call(
        self,
        *,
        task_id: str,
        item_id: int | None,
        template_id: int | None,
        model_id: int | None,
        model_key: str,
        attempt: int,
        status: Literal["succeeded", "failed"],
        http_status: int | None,
        error: str | None,
        prefix_hash: str,
        caption: str | None,
        input_tokens: int | None,
        cached_tokens: int | None,
        cache_write_tokens: int | None,
        output_tokens: int | None,
        reasoning_tokens: int | None,
        total_tokens: int | None,
        usage_json: dict[str, Any] | None,
        latency_ms: int | None,
        started_at: str,
        finished_at: str,
    ) -> int:
        serialized_usage = json.dumps(usage_json, ensure_ascii=False) if usage_json is not None else None
        with self._connect() as connection, connection:
            cursor = connection.execute(
                """INSERT INTO llm_calls (
                       task_id, item_id, template_id, model_id, model_key,
                       attempt, status, http_status, error, prefix_hash, caption,
                       input_tokens, cached_tokens, cache_write_tokens,
                       output_tokens, reasoning_tokens, total_tokens,
                       usage_json, latency_ms, started_at, finished_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    task_id, item_id, template_id, model_id, model_key,
                    attempt, status, http_status, error, prefix_hash, caption,
                    input_tokens, cached_tokens, cache_write_tokens,
                    output_tokens, reasoning_tokens, total_tokens,
                    serialized_usage, latency_ms, started_at, finished_at,
                ),
            )
            return int(cursor.lastrowid)

    def summarize_task(self, task_id: str, *, error: str | None = None) -> dict[str, Any]:
        with self._connect() as connection:
            return self.summarize_in_transaction(connection, task_id, error=error)

    @staticmethod
    def summarize_in_transaction(
        connection: sqlite3.Connection, task_id: str, *, error: str | None = None
    ) -> dict[str, Any]:
        counts = {
            row["status"]: row["cnt"]
            for row in connection.execute(
                """SELECT status, COUNT(*) AS cnt
                   FROM caption_items
                   WHERE task_id = ? AND deleted_at IS NULL
                   GROUP BY status""",
                (task_id,),
            )
        }
        deleted_count = int(
            connection.execute(
                "SELECT COUNT(*) FROM caption_items WHERE task_id = ? AND deleted_at IS NOT NULL",
                (task_id,),
            ).fetchone()[0]
        )
        usage = connection.execute(
            """SELECT
                   COUNT(*) AS calls_total,
                   COALESCE(SUM(input_tokens), 0) AS input_tokens,
                   COALESCE(SUM(cached_tokens), 0) AS cached_tokens,
                   COALESCE(SUM(cache_write_tokens), 0) AS cache_write_tokens,
                   COALESCE(SUM(output_tokens), 0) AS output_tokens,
                   COALESCE(SUM(reasoning_tokens), 0) AS reasoning_tokens,
                   COALESCE(SUM(COALESCE(total_tokens, COALESCE(input_tokens, 0) + COALESCE(output_tokens, 0))), 0) AS total_tokens
               FROM llm_calls
               WHERE task_id = ?""",
            (task_id,),
        ).fetchone()
        failed_rows = connection.execute(
            """SELECT rel_path, last_error FROM caption_items
               WHERE task_id = ? AND status = 'failed' AND deleted_at IS NULL
               ORDER BY id LIMIT 20""",
            (task_id,),
        ).fetchall()
        # Only a manual edit can give a failed item a caption. Re-evaluate on
        # delete/restore so a collection with no other usable images is exportable.
        has_manual_caption = counts.get("failed", 0) and connection.execute(
            """SELECT 1 FROM caption_items
               WHERE task_id = ? AND status = 'failed' AND deleted_at IS NULL
                 AND caption IS NOT NULL AND TRIM(caption) <> '' LIMIT 1""",
            (task_id,),
        ).fetchone()

        succeeded = counts.get("succeeded", 0)
        failed = counts.get("failed", 0)
        skipped = counts.get("skipped", 0)
        pending = counts.get("pending", 0)
        running = counts.get("running", 0)
        images_total = succeeded + failed + skipped + pending + running

        input_tokens = int(usage["input_tokens"])
        cached_tokens = int(usage["cached_tokens"])
        cache_write_tokens = int(usage["cache_write_tokens"])
        output_tokens = int(usage["output_tokens"])
        reasoning_tokens = int(usage["reasoning_tokens"])
        total_tokens = int(usage["total_tokens"])
        calls_total = int(usage["calls_total"])
        cache_hit_rate = round(cached_tokens / input_tokens, 4) if input_tokens > 0 else 0.0

        summary: dict[str, Any] = {
            "images_total": images_total,
            "succeeded": succeeded,
            "failed": failed,
            "skipped": skipped,
            "pending": pending,
            "running": running,
            "deleted": deleted_count,
            "calls_total": calls_total,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "cache_hit_rate": cache_hit_rate,
            "errors": [
                {"image": row["rel_path"], "message": row["last_error"] or "标注失败"}
                for row in failed_rows
            ],
        }
        if has_manual_caption:
            summary["has_manual_caption"] = True
        if error:
            summary["error"] = error
        return summary

    def count_items(self, task_id: str) -> CaptionTaskCounts:
        with self._connect() as connection:
            counts = {
                row["status"]: int(row["cnt"])
                for row in connection.execute(
                    """SELECT status, COUNT(*) AS cnt
                       FROM caption_items
                       WHERE task_id = ? AND deleted_at IS NULL
                       GROUP BY status""",
                    (task_id,),
                )
            }
            deleted_total = int(
                connection.execute(
                    "SELECT COUNT(*) FROM caption_items WHERE task_id = ? AND deleted_at IS NOT NULL",
                    (task_id,),
                ).fetchone()[0]
            )
        succeeded = counts.get("succeeded", 0)
        skipped = counts.get("skipped", 0)
        failed = counts.get("failed", 0)
        pending = counts.get("pending", 0)
        running = counts.get("running", 0)
        return CaptionTaskCounts(
            active_total=succeeded + skipped + failed + pending + running,
            deleted_total=deleted_total,
            succeeded=succeeded,
            skipped=skipped,
            failed=failed,
            pending=pending,
            running=running,
        )

    def list_items(
        self,
        task_id: str,
        *,
        status: CaptionItemStatus | None = None,
        deleted: Literal["active", "deleted", "all"] = "active",
        query: str | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[CaptionItem], int]:
        clauses = ["task_id = ?"]
        params: list[Any] = [task_id]
        if deleted == "active":
            clauses.append("deleted_at IS NULL")
        elif deleted == "deleted":
            clauses.append("deleted_at IS NOT NULL")
        if status:
            clauses.append("status = ?")
            params.append(status)
        cleaned_query = (query or "").strip()
        if cleaned_query:
            pattern = f"%{_escape_like(cleaned_query)}%"
            clauses.append("(rel_path LIKE ? ESCAPE '\\' OR COALESCE(caption, '') LIKE ? ESCAPE '\\')")
            params.extend((pattern, pattern))
        where = " AND ".join(clauses)
        with self._connect() as connection:
            total = connection.execute(f"SELECT COUNT(*) FROM caption_items WHERE {where}", params).fetchone()[0]
            rows = connection.execute(
                f"SELECT * FROM caption_items WHERE {where} ORDER BY id LIMIT ? OFFSET ?",
                (*params, limit, offset),
            )
            return [CaptionItem.model_validate(dict(row)) for row in rows], int(total)

    def get_item(self, task_id: str, item_id: int) -> CaptionItem | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM caption_items WHERE task_id = ? AND id = ?",
                (task_id, item_id),
            ).fetchone()
            return CaptionItem.model_validate(dict(row)) if row is not None else None

    @contextmanager
    def edit_caption(self, task_id: str, item_id: int, caption: str) -> Iterator[CaptionItem | None]:
        """Keep changes provisional until the caller has safely replaced the shared sidecar."""
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """SELECT ci.*, t.status AS task_status, t.deletion_pending
                   FROM caption_items ci JOIN tasks t ON t.id = ci.task_id
                   WHERE ci.task_id = ? AND ci.id = ?""",
                (task_id, item_id),
            ).fetchone()
            if row is None:
                yield None
                return
            if row["deletion_pending"] or row["deleted_at"] is not None:
                raise CaptionEditConflict("标注已删除或任务正在删除，无法编辑")
            if row["task_status"] in ("pending", "running") or row["status"] in ("pending", "running"):
                raise CaptionEditConflict("请等待标注任务结束后再编辑")

            # Other tasks may still be scanning this folder and have no caption_items yet.
            active = connection.execute(
                """SELECT input_dir FROM tasks
                   WHERE task_type = 'image_caption' AND status IN ('pending', 'running')"""
            )
            image = Path(row["path"])
            if any(image.is_relative_to(task["input_dir"]) for task in active):
                raise CaptionEditConflict("其他标注任务正在处理此目录，请等待结束后再编辑")
            shared = connection.execute(
                "SELECT path FROM caption_items WHERE sidecar_path = ?", (row["sidecar_path"],)
            )
            if any(Path(other["path"]) != image for other in shared):
                raise CaptionEditConflict("多张图片共用一个同名 JSON，无法单独编辑")

            connection.execute(
                "UPDATE caption_items SET caption = ?, updated_at = ? WHERE sidecar_path = ?",
                (caption, _utc_now(), row["sidecar_path"]),
            )
            connection.execute(
                """UPDATE tasks
                   SET summary_json = json_set(COALESCE(summary_json, '{}'), '$.has_manual_caption', json('true'))
                   WHERE status = 'failed' AND id IN (
                       SELECT task_id FROM caption_items
                       WHERE sidecar_path = ? AND status = 'failed' AND deleted_at IS NULL
                   )""",
                (row["sidecar_path"],),
            )
            updated = connection.execute("SELECT * FROM caption_items WHERE id = ?", (item_id,)).fetchone()
            yield CaptionItem.model_validate(dict(updated))

    def soft_delete_item(self, task_id: str, item_id: int) -> CaptionItem | None:
        now = _utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                """UPDATE caption_items
                   SET deleted_at = COALESCE(deleted_at, ?), updated_at = ?
                   WHERE task_id = ? AND id = ?""",
                (now, now, task_id, item_id),
            )
            if cursor.rowcount == 0:
                return None
            row = connection.execute(
                "SELECT * FROM caption_items WHERE task_id = ? AND id = ?",
                (task_id, item_id),
            ).fetchone()
            return CaptionItem.model_validate(dict(row)) if row is not None else None

    def restore_item(self, task_id: str, item_id: int) -> CaptionItem | None:
        now = _utc_now()
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                """UPDATE caption_items
                   SET deleted_at = NULL, updated_at = ?
                   WHERE task_id = ? AND id = ?""",
                (now, task_id, item_id),
            )
            if cursor.rowcount == 0:
                return None
            row = connection.execute(
                "SELECT * FROM caption_items WHERE task_id = ? AND id = ?",
                (task_id, item_id),
            ).fetchone()
            return CaptionItem.model_validate(dict(row)) if row is not None else None

    def soft_delete_items(self, task_id: str, item_ids: Sequence[int]) -> int:
        unique_ids = list(dict.fromkeys(int(i) for i in item_ids))
        if not unique_ids:
            return 0
        now = _utc_now()
        affected = 0
        chunk_size = 400
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            for start in range(0, len(unique_ids), chunk_size):
                chunk = unique_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                cursor = connection.execute(
                    f"""UPDATE caption_items
                        SET deleted_at = ?, updated_at = ?
                        WHERE task_id = ? AND id IN ({placeholders}) AND deleted_at IS NULL""",
                    (now, now, task_id, *chunk),
                )
                affected += int(cursor.rowcount)
        return affected

    def restore_items(self, task_id: str, item_ids: Sequence[int]) -> int:
        unique_ids = list(dict.fromkeys(int(i) for i in item_ids))
        if not unique_ids:
            return 0
        now = _utc_now()
        affected = 0
        chunk_size = 400
        with self._connect() as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            for start in range(0, len(unique_ids), chunk_size):
                chunk = unique_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                cursor = connection.execute(
                    f"""UPDATE caption_items
                        SET deleted_at = NULL, updated_at = ?
                        WHERE task_id = ? AND id IN ({placeholders}) AND deleted_at IS NOT NULL""",
                    (now, task_id, *chunk),
                )
                affected += int(cursor.rowcount)
        return affected

    def get_soft_deleted_paths_for_tasks(self, task_ids: Sequence[str]) -> set[str]:
        unique_ids = list(dict.fromkeys(task_ids))
        if not unique_ids:
            return set()
        deleted: set[str] = set()
        chunk_size = 400
        with self._connect() as connection:
            for start in range(0, len(unique_ids), chunk_size):
                chunk = unique_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"""SELECT ci.path, ci.rel_path, t.input_dir
                        FROM caption_items ci
                        JOIN tasks t ON t.id = ci.task_id
                        WHERE ci.task_id IN ({placeholders})
                          AND ci.deleted_at IS NOT NULL""",
                    chunk,
                )
                for row in rows:
                    deleted.add(normalize_path_key(row["path"]))
                    if row["input_dir"] and row["rel_path"]:
                        deleted.add(normalize_path_key(Path(row["input_dir"]) / row["rel_path"]))
        return deleted

    def get_soft_deleted_paths_for_dirs(self, dirs: Sequence[Path]) -> set[str]:
        if not dirs:
            return set()
        target_dirs = [Path(normalize_path_key(d)) for d in dirs]
        with self._connect() as connection:
            has_deleted = connection.execute(
                """SELECT 1
                   FROM caption_items ci
                   JOIN tasks t ON t.id = ci.task_id
                   WHERE t.task_type = 'image_caption'
                     AND t.deletion_pending = 0
                     AND ci.deleted_at IS NOT NULL
                   LIMIT 1"""
            ).fetchone()
            if has_deleted is None:
                return set()

            task_rows = connection.execute(
                """SELECT id, input_dir
                   FROM tasks
                   WHERE task_type = 'image_caption' AND deletion_pending = 0
                   ORDER BY created_at DESC, id DESC"""
            ).fetchall()

            matching_task_ids: list[str] = []
            for row in task_rows:
                task_dir = Path(normalize_path_key(row["input_dir"]))
                if any(
                    task_dir == td or task_dir.is_relative_to(td) or td.is_relative_to(task_dir)
                    for td in target_dirs
                ):
                    matching_task_ids.append(row["id"])

            if not matching_task_ids:
                return set()

            latest_deleted: dict[str, bool] = {}
            chunk_size = 400
            for start in range(0, len(matching_task_ids), chunk_size):
                chunk = matching_task_ids[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = connection.execute(
                    f"""SELECT ci.path, ci.rel_path, t.input_dir, ci.deleted_at
                        FROM caption_items ci
                        JOIN tasks t ON t.id = ci.task_id
                        WHERE ci.task_id IN ({placeholders})
                        ORDER BY t.created_at DESC, ci.id DESC""",
                    chunk,
                )
                for row in rows:
                    is_deleted = row["deleted_at"] is not None
                    keys = {normalize_path_key(row["path"])}
                    if row["input_dir"] and row["rel_path"]:
                        keys.add(normalize_path_key(Path(row["input_dir"]) / row["rel_path"]))
                    for key in keys:
                        if key not in latest_deleted:
                            latest_deleted[key] = is_deleted

        return {key for key, is_deleted in latest_deleted.items() if is_deleted}

    def list_calls(
        self,
        task_id: str,
        *,
        item_id: int | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[LlmCallRecord], int]:
        where = "c.task_id = ?" + (" AND c.item_id = ?" if item_id is not None else "")
        params: tuple[Any, ...] = (task_id, item_id) if item_id is not None else (task_id,)
        with self._connect() as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM llm_calls c WHERE {where}", params
            ).fetchone()[0]
            rows = connection.execute(
                f"""SELECT c.*, i.rel_path AS item_rel_path
                    FROM llm_calls c
                    LEFT JOIN caption_items i ON i.id = c.item_id
                    WHERE {where}
                    ORDER BY c.id DESC
                    LIMIT ? OFFSET ?""",
                (*params, limit, offset),
            )
            return [_call_from_row(row) for row in rows], int(total)

    @staticmethod
    def _token_summary_from_row(row: sqlite3.Row) -> dict[str, Any]:
        input_tokens = int(row["input_tokens"])
        cached_tokens = int(row["cached_tokens"])
        avg_latency = row["avg_latency_ms"]
        return {
            "calls_total": int(row["calls_total"]),
            "calls_succeeded": int(row["calls_succeeded"]),
            "calls_failed": int(row["calls_failed"]),
            "input_tokens": input_tokens,
            "uncached_input_tokens": int(row["uncached_input_tokens"]),
            "cached_tokens": cached_tokens,
            "cache_write_tokens": int(row["cache_write_tokens"]),
            "output_tokens": int(row["output_tokens"]),
            "reasoning_tokens": int(row["reasoning_tokens"]),
            "total_tokens": int(row["total_tokens"]),
            "cache_hit_rate": round(cached_tokens / input_tokens, 4) if input_tokens > 0 else 0.0,
            "avg_latency_ms": round(avg_latency) if avg_latency is not None else None,
        }

    def explore_calls(
        self,
        *,
        task_id: str | None = None,
        status: Literal["succeeded", "failed"] | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> LlmCallExplorer:
        agg_columns = """
            COUNT(c.id) AS calls_total,
            COALESCE(SUM(CASE WHEN c.status = 'succeeded' THEN 1 ELSE 0 END), 0) AS calls_succeeded,
            COALESCE(SUM(CASE WHEN c.status = 'failed' THEN 1 ELSE 0 END), 0) AS calls_failed,
            COALESCE(SUM(c.input_tokens), 0) AS input_tokens,
            COALESCE(SUM(MAX(0, COALESCE(c.input_tokens, 0) - COALESCE(c.cached_tokens, 0) - COALESCE(c.cache_write_tokens, 0))), 0) AS uncached_input_tokens,
            COALESCE(SUM(c.cached_tokens), 0) AS cached_tokens,
            COALESCE(SUM(c.cache_write_tokens), 0) AS cache_write_tokens,
            COALESCE(SUM(c.output_tokens), 0) AS output_tokens,
            COALESCE(SUM(c.reasoning_tokens), 0) AS reasoning_tokens,
            COALESCE(SUM(COALESCE(c.total_tokens, COALESCE(c.input_tokens, 0) + COALESCE(c.output_tokens, 0))), 0) AS total_tokens,
            AVG(c.latency_ms) AS avg_latency_ms
        """
        clauses = ["t.deletion_pending = 0"]
        params: list[Any] = []
        if task_id:
            clauses.append("c.task_id = ?")
            params.append(task_id)
        if status:
            clauses.append("c.status = ?")
            params.append(status)
        where = " AND ".join(clauses)

        with self._connect() as connection, connection:
            connection.execute("BEGIN")
            summary_row = connection.execute(
                f"""SELECT {agg_columns}
                    FROM llm_calls c
                    JOIN tasks t ON t.id = c.task_id
                    WHERE {where}""",
                params,
            ).fetchone()
            summary = TokenSummary(**self._token_summary_from_row(summary_row))

            task_rows = connection.execute(
                f"""SELECT
                        t.id AS task_id,
                        t.input_dir AS input_dir,
                        COALESCE(json_extract(t.params_json, '$.snapshot.template_name'), '') AS template_name,
                        t.status AS task_status,
                        t.created_at AS created_at,
                        {agg_columns}
                    FROM tasks t
                    LEFT JOIN llm_calls c ON c.task_id = t.id
                    WHERE t.task_type = 'image_caption' AND t.deletion_pending = 0
                    GROUP BY t.id
                    ORDER BY t.created_at DESC, t.id DESC"""
            ).fetchall()
            tasks = [
                TaskTokenSummary(
                    task_id=row["task_id"],
                    input_dir=row["input_dir"],
                    template_name=row["template_name"],
                    task_status=row["task_status"],
                    created_at=row["created_at"],
                    **self._token_summary_from_row(row),
                )
                for row in task_rows
            ]

            total = int(
                connection.execute(
                    f"""SELECT COUNT(*)
                        FROM llm_calls c
                        JOIN tasks t ON t.id = c.task_id
                        WHERE {where}""",
                    params,
                ).fetchone()[0]
            )
            call_rows = connection.execute(
                f"""SELECT
                        c.*,
                        t.input_dir AS task_input_dir,
                        COALESCE(json_extract(t.params_json, '$.snapshot.template_name'), '') AS template_name,
                        i.rel_path AS item_rel_path
                    FROM llm_calls c
                    JOIN tasks t ON t.id = c.task_id
                    LEFT JOIN caption_items i ON i.id = c.item_id
                    WHERE {where}
                    ORDER BY c.id DESC
                    LIMIT ? OFFSET ?""",
                (*params, limit, offset),
            ).fetchall()
            items = [_call_from_row(row) for row in call_rows]
            return LlmCallExplorer(summary=summary, tasks=tasks, items=items, total=total)
