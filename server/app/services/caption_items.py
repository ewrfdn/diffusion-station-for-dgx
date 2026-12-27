"""Caption item lifecycle and per-task progress within a collection."""

import json
import os
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from ..migrations import initialize_schema
from ..models import CAPTION_MODELS
from ..schemas.captions import (
    CaptionItem,
    CaptionTaskCounts,
    ProcessingStatus,
    SeedCaptionItem,
    caption_chars,
)
from ..schemas.image_cache import ImageSource
from ..utils.errors import ServiceError
from ..utils.time import utc_now
from .caption_collections import CaptionCollectionService
from .extracted_images import ExtractedImageService
from .image_lru import ImageLRU
from .images import inspect_image, register_image
from .llm_calls import LlmCallService, task_call_usage


def normalize_path_key(path: str | Path) -> str:
    candidate = Path(path).expanduser()
    try:
        resolved = candidate.resolve(strict=False)
    except OSError:
        resolved = Path(os.path.abspath(str(candidate)))
    return os.path.normcase(str(resolved))


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _key(task_id):
    return '$."' + task_id + '"'


def _scope(scope_id):
    """Project one task's progress, or the latest processing result when browsing a collection."""
    if scope_id.startswith("cc_"):
        run = """json_extract(progress_json, '$."' || last_task_id || '"')"""
        match = "collection_id=?"
        args = (scope_id,)
    else:
        run = "json_extract(progress_json, ?)"
        match = "collection_id=(SELECT collection_id FROM tasks WHERE id=? AND deletion_pending=0)"
        args = (_key(scope_id), scope_id)
    return (
        f"""WITH records AS (
                  SELECT i.*, {run} AS run FROM caption_items i WHERE {match}
               ), scoped AS (
                  SELECT *, json_extract(run,'$.status') AS processing_status
                  FROM records WHERE run IS NOT NULL
               )""",
        args,
    )


def _item(row, scope_id):
    data = dict(row)
    run = json.loads(data.pop("run"))
    data.update(
        task_id=data["last_task_id"] if scope_id.startswith("cc_") else scope_id,
        attempts=run.get("attempts", 0),
        last_call_id=run.get("last_call_id"),
        last_error=run.get("last_error"),
        attribute=json.loads(data["attribute"]),
        tags=json.loads(data["tags_json"]),
    )
    return CaptionItem.model_validate(data)


def _stats(db, scope_id):
    scope, args = _scope(scope_id)
    rows = db.execute(
        scope
        + """
        SELECT status, processing_status, COUNT(*) AS cnt, SUM(json_extract(run,'$.reused')) AS reused,
               MAX(CASE WHEN trim(caption)<>'' THEN 1 ELSE 0 END) AS has_text
        FROM scoped GROUP BY status,processing_status""",
        args,
    )
    counts = CaptionTaskCounts()
    reused = 0
    manual = False
    for row in rows:
        if row["status"] == "deleted":
            counts.deleted_total += row["cnt"]
        else:
            counts.active_total += row["cnt"]
            setattr(counts, row["processing_status"], row["cnt"])
            reused += row["reused"] or 0
            if row["processing_status"] == "failed" and row["has_text"]:
                manual = True
    return counts, reused, manual


class CaptionItemService(CaptionCollectionService, ExtractedImageService, LlmCallService):
    def __init__(self, db_path: Path, *, frame_capacity: int = 200, caption_capacity: int = 200):
        super().__init__(db_path, caption_capacity=caption_capacity)
        self.frame_sources = ImageLRU(frame_capacity)

    def initialize(self, *, legacy_names: dict[str, str] | None = None) -> None:
        initialize_schema(
            self.db_path, CAPTION_MODELS, legacy_names=legacy_names, summarize=self.summarize_in_transaction
        )

    def caption_source(self, item_id: int) -> ImageSource | None:
        # A recycled item is still viewable in the trash of an active collection.
        with self._connect() as db:
            row = db.execute(
                """SELECT i.path, coalesce(a.file_sha256,i.file_sha256) AS file_sha256, i.collection_id
                   FROM caption_items i
                   JOIN caption_collections c ON c.id=i.collection_id
                   LEFT JOIN images a ON a.id=i.content_image_id
                   WHERE i.id=? AND c.status='active'
                     AND json_extract(i.progress_json, '$."' || i.last_task_id || '"') IS NOT NULL""",
                (item_id,),
            ).fetchone()
        if row is None:
            return None
        return ImageSource(Path(row["path"]), row["file_sha256"], row["collection_id"])

    def has_scanned(self, task_id: str) -> bool:
        with self._connect() as db:
            return (
                db.execute(
                    "SELECT 1 FROM tasks WHERE id=? AND caption_scan_json IS NOT NULL", (task_id,)
                ).fetchone()
                is not None
            )

    def seed_items(self, task_id: str, items: Sequence[SeedCaptionItem], issues=None) -> None:
        now = utc_now()
        report = list(issues or ())
        relocated = []
        # Normal scans already inspected each file before taking the writer lock.
        metadata = [
            item.info or inspect_image(Path(item.path), expected=item.file_sha256, phash=item.phash)
            for item in items
        ]
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            task = db.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
            cid = task["collection_id"]
            self.require_active(db, cid)
            if task["caption_scan_json"] is not None:
                return
            params = json.loads(task["params_json"])
            deleting = [
                Path(r[0])
                for r in db.execute(
                    "SELECT result_dir FROM tasks WHERE deletion_pending=1 AND task_type='video_extract' AND result_dir IS NOT NULL"
                )
            ]
            for item, info in zip(items, metadata, strict=True):
                if info.digest != item.file_sha256:
                    raise ServiceError(409, "标注图片摘要与扫描结果不一致")
                if any(Path(item.path).is_relative_to(p) for p in deleting):
                    raise ServiceError(409, "抽帧来源正在删除")
                if item.image_id is not None or task["source_task_id"]:
                    frame = db.execute(
                        """SELECT e.task_id FROM extracted_images e JOIN tasks t ON t.id=e.task_id
                           WHERE e.id=? AND e.file_sha256=? AND t.deletion_pending=0""",
                        (item.image_id, item.file_sha256),
                    ).fetchone()
                    if not frame or (task["source_task_id"] and frame[0] != task["source_task_id"]):
                        report.append({"image": item.rel_path, "message": "抽帧来源已变化"})
                        continue
                old = db.execute(
                    "SELECT * FROM caption_items WHERE collection_id=? AND rel_path=?", (cid, item.rel_path)
                ).fetchone()
                if old and old["status"] == "deleted":
                    report.append({"image": item.rel_path, "message": "标注在回收站中，请先恢复"})
                    continue
                if old and old["file_sha256"] != item.file_sha256:
                    report.append({"image": item.rel_path, "message": "同一集合内相对路径相同但文件哈希不同"})
                    continue
                tags = list(item.tags)
                if old:
                    tags.extend(json.loads(old["tags_json"]))
                tags.extend(params.get("tags", []))
                encoded = json.dumps(list(dict.fromkeys(tags)), ensure_ascii=False)
                caption = old["caption"] if old else item.caption
                reused = bool(old and not params.get("overwrite") and (caption or "").strip())
                progress = json.loads(old["progress_json"]) if old else {}
                progress[task_id] = {"status": "succeeded" if reused else item.status, "reused": reused, "attempts": 0}
                run = json.dumps(progress)
                content_id = register_image(db, info)
                if old:
                    if old["path"] != item.path:
                        relocated.append(old["id"])
                    db.execute(
                        """UPDATE caption_items SET tags_json=?,last_task_id=?,progress_json=?,
                               revision=revision+1,updated_at=?,image_id=?,path=?,phash=?,content_image_id=? WHERE id=?""",
                        (encoded, task_id, run, now, item.image_id, item.path, item.phash, content_id, old["id"]),
                    )
                else:
                    db.execute(
                        """INSERT INTO caption_items(collection_id,rel_path,path,image_id,file_sha256,phash,
                           tags_json,caption,last_task_id,progress_json,created_at,updated_at,content_image_id)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            cid,
                            item.rel_path,
                            item.path,
                            item.image_id,
                            item.file_sha256,
                            item.phash,
                            encoded,
                            caption,
                            task_id,
                            run,
                            now,
                            now,
                            content_id,
                        ),
                    )
            db.execute(
                "UPDATE tasks SET caption_scan_json=? WHERE id=?",
                (
                    json.dumps({"unmatched": len(report), "scan_errors": report[:20]}, ensure_ascii=False),
                    task_id,
                ),
            )

        # Reusing a relative path with the same digest can change its absolute path.
        for item_id in relocated:
            self.caption_sources.forget(item_id)

    @staticmethod
    def requeue(db, task_id, action):
        scope, args = _scope(task_id)
        # A scan with no valid matches has no rows to requeue. Retry the scan after files are repaired.
        if (
            action in ("retry", "relabel")
            and not db.execute(scope + " SELECT 1 FROM scoped LIMIT 1", args).fetchone()
        ):
            db.execute("UPDATE tasks SET caption_scan_json=NULL WHERE id=?", (task_id,))
        states = ["running"]
        if action == "relabel":
            states.extend(["pending", "succeeded", "failed"])
        elif action == "retry" or (
            action == "resume"
            and not db.execute(
                scope
                + " SELECT 1 FROM scoped WHERE status='active' AND processing_status IN ('pending','running') LIMIT 1",
                args,
            ).fetchone()
        ):
            states.append("failed")
        db.execute(
            scope
            + """ UPDATE caption_items SET progress_json=json_set(progress_json,
                    ?,'pending', ?,0, ?,NULL),last_task_id=?
                    WHERE id IN (SELECT id FROM scoped WHERE status='active'
                    AND processing_status IN (SELECT value FROM json_each(?)))""",
            (
                *args,
                _key(task_id) + ".status",
                _key(task_id) + ".reused",
                _key(task_id) + ".last_error",
                task_id,
                json.dumps(states),
            ),
        )

    def reset_running_items(self, task_id):
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            self.requeue(db, task_id, "interrupt")

    def list_pending_items(self, task_id: str) -> list[CaptionItem]:
        return self.list_items(task_id, status="pending", limit=-1)[0]

    def mark_item_running(self, item_id: int, task_id=None) -> bool:
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT last_task_id FROM caption_items WHERE id=?", (item_id,)).fetchone()
            if not row:
                return False
            task_id = task_id or row[0]
            key = _key(task_id) + ".status"
            return (
                db.execute(
                    """UPDATE caption_items SET progress_json=json_set(progress_json,?,'running'),last_task_id=?
                   WHERE id=? AND status='active' AND json_extract(progress_json,?)='pending'
                   AND EXISTS (SELECT 1 FROM tasks WHERE id=? AND collection_id=caption_items.collection_id
                               AND status='running' AND pause_requested=0)""",
                    (key, task_id, item_id, key, task_id),
                ).rowcount
                == 1
            )

    def mark_item_pending(self, item_id: int, task_id=None) -> None:
        self.finish_item(item_id, "pending", task_id=task_id)

    def finish_item(
        self,
        item_id: int,
        status: ProcessingStatus,
        *,
        task_id: str | None = None,
        caption: str | None = None,
        attribute: dict[str, Any] | None = None,
        reused: bool = False,
        error: str | None = None,
        last_call_id: int | None = None,
        increment_attempts: int = 0,
        expected_revision: int | None = None,
    ) -> None:
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM caption_items WHERE id=?", (item_id,)).fetchone()
            if not row or row["status"] != "active":
                raise ServiceError(409, "标注不存在或已移入回收站")
            self.require_active(db, row["collection_id"])
            task_id = task_id or row["last_task_id"]
            progress = json.loads(row["progress_json"])
            run = progress[task_id]
            if expected_revision is not None and row["revision"] != expected_revision:
                status, error, caption = "failed", "标注已更新，请重新检查", None
            run.update(
                status=status, reused=reused, last_error=error, attempts=run["attempts"] + increment_attempts
            )
            if last_call_id is not None:
                run["last_call_id"] = last_call_id
            # A valid structured result can explicitly clear a previously nonempty caption.
            write = status == "succeeded" and not reused and (caption is not None or attribute is not None)
            attribute_json = None
            if write and attribute is not None:
                attribute_json = json.dumps(
                    {**json.loads(row["attribute"]), **attribute}, ensure_ascii=False, allow_nan=False
                )
            db.execute(
                """UPDATE caption_items SET progress_json=?,last_task_id=?,
                       caption=CASE WHEN ? THEN ? ELSE caption END,attribute=coalesce(?,attribute),
                       revision=revision+?,updated_at=? WHERE id=?""",
                (json.dumps(progress), task_id, write, caption, attribute_json, int(write), utc_now(), item_id),
            )

    def summarize_task(self, task_id: str, *, error: str | None = None) -> dict[str, Any]:
        with self._connect() as connection:
            return self.summarize_in_transaction(connection, task_id, error=error)

    @staticmethod
    def summarize_in_transaction(
        connection: sqlite3.Connection, task_id: str, *, error: str | None = None
    ) -> dict[str, Any]:
        counts, reused, has_manual_caption = _stats(connection, task_id)
        scope, args = _scope(task_id)
        record = connection.execute("SELECT caption_scan_json FROM tasks WHERE id=?", (task_id,)).fetchone()
        scan = json.loads(record[0] or "{}") if record else {}
        usage = task_call_usage(connection, task_id)
        failed_rows = connection.execute(
            scope
            + """ SELECT rel_path, json_extract(run,'$.last_error') AS last_error
                        FROM scoped WHERE status='active' AND processing_status='failed' ORDER BY id LIMIT 20""",
            args,
        ).fetchall()
        input_tokens = int(usage["input_tokens"])
        cached_tokens = int(usage["cached_tokens"])
        cache_write_tokens = int(usage["cache_write_tokens"])
        output_tokens = int(usage["output_tokens"])
        reasoning_tokens = int(usage["reasoning_tokens"])
        total_tokens = int(usage["total_tokens"])
        calls_total = int(usage["calls_total"])
        cache_hit_rate = round(cached_tokens / input_tokens, 4) if input_tokens > 0 else 0.0

        summary: dict[str, Any] = {
            **scan,
            "images_total": counts.active_total,
            "succeeded": counts.succeeded,
            "failed": counts.failed,
            "reused": reused,
            "pending": counts.pending,
            "running": counts.running,
            "deleted": counts.deleted_total,
            "calls_total": calls_total,
            "input_tokens": input_tokens,
            "cached_tokens": cached_tokens,
            "cache_write_tokens": cache_write_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
            "cache_hit_rate": cache_hit_rate,
            "errors": [
                {"image": row["rel_path"], "message": row["last_error"] or "标注失败"} for row in failed_rows
            ],
        }
        if has_manual_caption:
            summary["has_manual_caption"] = True
        if error:
            summary["error"] = error
        return summary

    def count_items(self, task_id: str) -> CaptionTaskCounts:
        with self._connect() as db:
            return _stats(db, task_id)[0]

    def list_items(
        self,
        task_id: str,
        *,
        status: ProcessingStatus | None = None,
        deleted: Literal["active", "deleted", "all"] = "active",
        query: str | None = None,
        min_caption_chars: int | None = None,
        max_caption_chars: int | None = None,
        min_total_score: int | None = None,
        max_total_score: int | None = None,
        offset: int = 0,
        limit: int = 50,
    ) -> tuple[list[CaptionItem], int]:
        scope, args = _scope(task_id)
        params = list(args)
        clauses = ["1"]
        if deleted != "all":
            clauses.append("status=?")
            params.append(deleted)
        if status:
            clauses.append("processing_status=?")
            params.append(status)
        if query and query.strip():
            pattern = f"%{_escape_like(query.strip())}%"
            clauses.append("(rel_path LIKE ? ESCAPE '\\' OR COALESCE(caption,'') LIKE ? ESCAPE '\\')")
            params.extend([pattern, pattern])
        if min_caption_chars is not None or max_caption_chars is not None:
            clauses.append("caption_chars(caption) BETWEEN ? AND ?")
            params.extend(
                [min_caption_chars or 0, max_caption_chars if max_caption_chars is not None else 2**53 - 1]
            )
        if min_total_score is not None or max_total_score is not None:
            score = "json_extract(attribute, '$.total_score')"
            score_type = "json_type(attribute, '$.total_score')"
            clauses.append(f"{score} BETWEEN ? AND ?")
            # Match the viewer's integer check for 80 and 80.0, excluding JSON booleans (0/1).
            clauses.append(
                f"({score_type} = 'integer' OR ({score_type} = 'real' AND {score} = CAST({score} AS INTEGER)))"
            )
            params.extend([min_total_score or 0, max_total_score if max_total_score is not None else 100])
        condition = " FROM scoped WHERE " + " AND ".join(clauses)
        with self._connect() as db:
            db.create_function("caption_chars", 1, caption_chars, deterministic=True)
            db.execute("BEGIN")
            total = db.execute(scope + " SELECT count(*)" + condition, params).fetchone()[0]
            rows = db.execute(
                scope + " SELECT *" + condition + " ORDER BY id LIMIT ? OFFSET ?", (*params, limit, offset)
            )
            return [_item(row, task_id) for row in rows], total

    @staticmethod
    def _read_item(db, scope_id, item_id):
        scope, args = _scope(scope_id)
        row = db.execute(scope + " SELECT * FROM scoped WHERE id=?", (*args, item_id)).fetchone()
        return _item(row, scope_id) if row else None

    def get_item(self, task_id: str, item_id: int) -> CaptionItem | None:
        with self._connect() as db:
            return self._read_item(db, task_id, item_id)

    @staticmethod
    def _refresh(db, cid):
        for row in db.execute(
            """SELECT id,status,json_extract(summary_json,'$.error') AS error FROM tasks
               WHERE collection_id=? AND deletion_pending=0 AND caption_scan_json IS NOT NULL""",
            (cid,),
        ).fetchall():
            summary = CaptionItemService.summarize_in_transaction(db, row["id"], error=row["error"])
            if row["status"] == "succeeded" and summary["pending"]:
                db.execute(
                    "UPDATE tasks SET status='pending',pause_requested=1,finished_at=NULL WHERE id=?", (row["id"],)
                )
            db.execute("UPDATE tasks SET summary_json=? WHERE id=?", (json.dumps(summary), row["id"]))

    def edit_caption(
        self, scope_id, item_id, caption, expected_caption, *, expected_revision=None, tags=None, attribute=None
    ) -> CaptionItem:
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            item = self._read_item(db, scope_id, item_id)
            if not item:
                raise ServiceError.not_found("标注项")
            self.require_active(db, item.collection_id, writable=True)
            if item.status != "active":
                raise ServiceError(409, "请先从回收站恢复标注")
            if item.caption != expected_caption or (
                expected_revision is not None and item.revision != expected_revision
            ):
                raise ServiceError(409, "标注已变更，请刷新后重试")
            db.execute(
                """UPDATE caption_items SET caption=coalesce(?,caption), tags_json=coalesce(?,tags_json),
                       attribute=coalesce(?,attribute), revision=revision+1,updated_at=? WHERE id=?""",
                (
                    caption,
                    json.dumps(tags) if tags is not None else None,
                    json.dumps(attribute, allow_nan=False) if attribute is not None else None,
                    utc_now(),
                    item_id,
                ),
            )
            if caption is not None and bool((item.caption or "").strip()) != bool(caption.strip()):
                if item.task_id == item.collection_id:
                    # Direct imports have no job. Manual edits complete or reopen their empty captions.
                    db.execute(
                        "UPDATE caption_items SET progress_json=json_set(progress_json, ?, ?) WHERE id=?",
                        (_key(item.collection_id) + ".status", "succeeded" if caption.strip() else "pending", item_id),
                    )
                else:
                    self._refresh(db, item.collection_id)
            return self._read_item(db, scope_id, item_id)

    def _visibility(self, scope_id, item_ids, target):
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            scope, args = _scope(scope_id)
            ids = json.dumps(list(item_ids))
            rows = db.execute(
                scope
                + """ SELECT id,collection_id,status FROM scoped
                            WHERE id IN (SELECT value FROM json_each(?))""",
                (*args, ids),
            ).fetchall()
            if not rows:
                return 0
            cid = rows[0]["collection_id"]
            self.require_active(db, cid, writable=True)
            changed = [row["id"] for row in rows if row["status"] != target]
            if changed:
                db.execute(
                    """UPDATE caption_items SET status=?,revision=revision+1,updated_at=?
                              WHERE id IN (SELECT value FROM json_each(?))""",
                    (target, utc_now(), json.dumps(changed)),
                )
                self._refresh(db, cid)
        for item_id in changed:
            self.caption_sources.forget(item_id)
        return len(changed)

    def soft_delete_item(self, task_id, item_id):
        self._visibility(task_id, [item_id], "deleted")
        return self.get_item(task_id, item_id)

    def restore_item(self, task_id, item_id):
        self._visibility(task_id, [item_id], "active")
        return self.get_item(task_id, item_id)

    def soft_delete_items(self, task_id, item_ids):
        return self._visibility(task_id, item_ids, "deleted")

    def restore_items(self, task_id, item_ids):
        return self._visibility(task_id, item_ids, "active")
