"""LLM call history and token usage for captions and model reviews."""

import json
import sqlite3
from typing import Any, Literal

from ..models import LlmCall
from ..models.base_model import DatabaseService
from ..schemas.captions import (
    LlmCallExplorer,
    LlmCallRecord,
    TaskTokenSummary,
    TokenSummary,
    caption_task_status,
)


def _call_from_row(row: sqlite3.Row) -> LlmCallRecord:
    fields = dict(row)
    raw_usage = fields.get("usage_json")
    if isinstance(raw_usage, str):
        try:
            fields["usage_json"] = json.loads(raw_usage)
        except ValueError:
            fields["usage_json"] = None
    return LlmCallRecord.model_validate(fields)


def _call_page(
    connection: sqlite3.Connection, where: str, params: tuple[Any, ...]
) -> list[LlmCallRecord]:
    # A relabel can replace the task snapshot. Only use it for calls with a matching ID.
    # Legacy databases may have call history but no prompt template catalog.
    has_templates = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='prompt_templates'"
    ).fetchone()
    fallback = "(SELECT name FROM prompt_templates WHERE id = c.template_id)" if has_templates else "NULL"
    rows = connection.execute(
        f"""SELECT c.*, t.input_dir AS task_input_dir,
                   CASE WHEN t.task_type = 'model_review' AND json_type(t.params_json,'$.batch')='true' THEN (
                            SELECT json_extract(t.params_json,'$.items[' || s.key || '].prompt_item_id')
                            FROM json_each(t.summary_json,'$.items') s, json_each(s.value,'$.call_ids') r
                            WHERE r.type='integer' AND r.value=c.id LIMIT 1
                        )
                        WHEN t.task_type = 'model_review' THEN json_extract(t.params_json, '$.prompt_item_id')
                        ELSE i.rel_path END AS item_rel_path,
                   COALESCE(
                       CASE WHEN t.task_type = 'model_review' OR c.template_id = json_extract(t.params_json, '$.template_id')
                            THEN json_extract(t.params_json, '$.snapshot.template_name') END,
                       {fallback}
                   ) AS template_name
            FROM llm_calls c
            JOIN tasks t ON t.id = c.task_id
            LEFT JOIN caption_items i ON i.id = c.item_id
            WHERE {where}
            ORDER BY c.id DESC
            LIMIT ? OFFSET ?""",
        params,
    )
    return [_call_from_row(row) for row in rows]


def task_call_usage(connection: sqlite3.Connection, task_id: str) -> sqlite3.Row:
    return connection.execute(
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


def insert_call(db, *, usage_json, **fields) -> int:
    """Use the caller's transaction so a review can reference the assigned ID immediately."""
    usage = json.dumps(usage_json, ensure_ascii=False) if usage_json is not None else None
    return LlmCall.insert(usage_json=usage, **fields).execute(db)


class LlmCallService(DatabaseService):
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
        with self._database() as db:
            return insert_call(
                db,
                task_id=task_id,
                item_id=item_id,
                template_id=template_id,
                model_id=model_id,
                model_key=model_key,
                attempt=attempt,
                status=status,
                http_status=http_status,
                error=error,
                prefix_hash=prefix_hash,
                caption=caption,
                input_tokens=input_tokens,
                cached_tokens=cached_tokens,
                cache_write_tokens=cache_write_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                total_tokens=total_tokens,
                usage_json=usage_json,
                latency_ms=latency_ms,
                started_at=started_at,
                finished_at=finished_at,
            )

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
            total = connection.execute(f"SELECT COUNT(*) FROM llm_calls c WHERE {where}", params).fetchone()[0]
            return _call_page(connection, where, (*params, limit, offset)), int(total)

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
                        CASE WHEN t.task_type='model_review' AND json_extract(t.summary_json,'$.cancelled')=1
                             THEN 'cancelled' ELSE t.status END AS task_status, t.pause_requested,
                        t.created_at AS created_at,
                        {agg_columns}
                    FROM tasks t
                    LEFT JOIN llm_calls c ON c.task_id = t.id
                    WHERE t.task_type IN ('image_caption','model_review') AND t.deletion_pending = 0
                    GROUP BY t.id
                    ORDER BY t.created_at DESC, t.id DESC"""
            ).fetchall()
            tasks = [
                TaskTokenSummary(
                    task_id=row["task_id"],
                    input_dir=row["input_dir"],
                    template_name=row["template_name"],
                    task_status=caption_task_status(row["task_status"], row["pause_requested"]),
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
            items = _call_page(connection, where, (*params, limit, offset))
            return LlmCallExplorer(summary=summary, tasks=tasks, items=items, total=total)
