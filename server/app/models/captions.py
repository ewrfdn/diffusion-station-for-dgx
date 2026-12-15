import json
import os
import sqlite3
from collections import OrderedDict
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, StringConstraints

from ..services.errors import ServiceError
from .caption_schema import create_collection, initialize_collections

ProcessingStatus = Literal["pending", "running", "succeeded", "failed"]
CaptionItemStatus = Literal["active", "deleted"]
Tag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
Tags = Annotated[list[Tag], Field(max_length=100), AfterValidator(lambda tags: list(dict.fromkeys(tags)))]


def caption_chars(caption: str | None) -> int:
    return len((caption or "").strip())


def caption_task_status(status: str, pause_requested: int) -> str:
    if pause_requested and status in ("pending", "running"):
        return "paused" if status == "pending" else "pausing"
    return status


@dataclass(frozen=True, slots=True)
class SeedCaptionItem:
    rel_path: str
    path: str
    file_sha256: str
    phash: str
    image_id: int | None = None
    tags: tuple[str, ...] = ()
    caption: str | None = None
    status: ProcessingStatus = "pending"


class CaptionItem(BaseModel):
    id: int
    task_id: str
    collection_id: str
    rel_path: str
    path: str
    image_id: int | None
    file_sha256: str
    phash: str
    tags: list[str]
    attribute: dict[str, Any]
    status: CaptionItemStatus
    processing_status: ProcessingStatus
    caption: str | None
    attempts: int
    last_error: str | None
    last_call_id: int | None
    revision: int
    created_at: datetime
    updated_at: datetime


class CaptionTaskCounts(BaseModel):
    active_total: int = 0
    deleted_total: int = 0
    succeeded: int = 0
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


def _key(task_id):
    return '$."' + task_id + '"'


def _busy(db, cid):
    return (
        db.execute(
            """SELECT 1 FROM tasks WHERE collection_id=? AND
           (status='running' OR (status='pending' AND pause_requested=0)) LIMIT 1""",
            (cid,),
        ).fetchone()
        is not None
    )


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


@dataclass(slots=True)
class ThumbnailSource:
    path: Path
    verified: tuple[int, ...] | None = None
    frame_root: Path | None = None


class ThumbnailSources:
    """Keep just one candidate path per digest, never pixels or open files."""

    capacity = 200

    def __init__(self):
        self._sources: OrderedDict[str, ThumbnailSource] = OrderedDict()
        self._lock = Lock()

    def get(self, digest: str) -> ThumbnailSource | None:
        with self._lock:
            source = self._sources.get(digest)
            if source is not None:
                self._sources.move_to_end(digest)
            return source

    def remember(self, digest: str, source: ThumbnailSource) -> None:
        with self._lock:
            previous = self._sources.get(digest)
            if previous is not None and previous.path == source.path and source.verified is None:
                # Keep the verified file identity when switching between views.
                source.verified = previous.verified
                if previous.frame_root == source.frame_root:
                    source = previous
            self._sources[digest] = source
            self._sources.move_to_end(digest)
            if len(self._sources) > self.capacity:
                self._sources.popitem(last=False)


class CaptionRepository:
    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.thumbnail_sources = ThumbnailSources()

    def _connect(self):
        connection = sqlite3.connect(self.db_path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return closing(connection)

    def initialize(self, *, legacy_names: dict[str, str] | None = None) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db, db:
            db.executescript(SCHEMA)
            initialize_collections(db, legacy_names or {}, self.summarize_in_transaction)

    @staticmethod
    def require_active(db, collection_id, *, writable=False):
        row = db.execute("SELECT * FROM caption_collections WHERE id=?", (collection_id,)).fetchone()
        if not row:
            raise ServiceError(404, "标注集合不存在")
        if row["status"] != "active":
            raise ServiceError(409, "集合已移到回收站，请先恢复")
        if writable and _busy(db, collection_id):
            raise ServiceError(409, "请先暂停或结束该集合中正在执行或排队的任务")
        return row

    def check_scope(self, scope_id):
        with self._connect() as db:
            if scope_id.startswith("cc_"):
                self.require_active(db, scope_id)
            else:
                row = db.execute(
                    "SELECT collection_id FROM tasks WHERE id=? AND task_type='image_caption' AND deletion_pending=0",
                    (scope_id,),
                ).fetchone()
                if not row:
                    raise ServiceError(404, "标注任务不存在")
                self.require_active(db, row[0])

    def collections(self) -> list[dict]:
        with self._connect() as db:
            return [
                dict(row, busy=bool(row["busy"]))
                for row in db.execute(
                    """SELECT c.*, count(i.id) FILTER (WHERE i.status='active') AS active_total,
                          count(i.id) FILTER (WHERE i.status='deleted') AS deleted_total,
                          EXISTS(SELECT 1 FROM tasks t WHERE t.collection_id=c.id AND
                            (t.status='running' OR (t.status='pending' AND t.pause_requested=0))) AS busy
                   FROM caption_collections c LEFT JOIN caption_items i ON i.collection_id=c.id
                   GROUP BY c.id ORDER BY c.created_at DESC, c.id"""
                )
            ]

    def save_collection(self, uid=None, *, name=None, description=None, status=None) -> dict:
        with self._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            if uid is None:
                uid = create_collection(db, name, description or "", _utc_now())
            else:
                if _busy(db, uid):
                    raise ServiceError(409, "请先暂停或结束集合中的标注任务")
                row = db.execute("SELECT status FROM caption_collections WHERE id=?", (uid,)).fetchone()
                if not row:
                    raise ServiceError(404, "标注集合不存在")
                if row["status"] == "deleted" and status != "active":
                    raise ServiceError(409, "请先恢复集合")
                db.execute(
                    """UPDATE caption_collections SET name=coalesce(?,name),
                           description=coalesce(?,description), status=coalesce(?,status),updated_at=? WHERE id=?""",
                    (name, description, status, _utc_now(), uid),
                )
        if status is not None:
            self.invalidate_thumbnails()
        return next(c for c in self.collections() if c["id"] == uid)

    def invalidate_thumbnails(self) -> None:
        # In-flight pages and encoders keep the old cache and cannot refill this one.
        self.thumbnail_sources = ThumbnailSources()

    def thumbnail_paths(self, digest: str) -> list[ThumbnailSource]:
        # A recycled item is still viewable in the trash of an active collection.
        with self._connect() as db:
            rows = db.execute(
                """SELECT DISTINCT i.path, NULL AS task_id, NULL AS output_dir, NULL AS result_dir, NULL AS rel_path
                   FROM caption_items i
                   JOIN caption_collections c ON c.id=i.collection_id
                   WHERE i.file_sha256=? AND c.status='active'
                     AND json_extract(i.progress_json, '$."' || i.last_task_id || '"') IS NOT NULL
                   UNION ALL
                   SELECT e.path, t.id, t.output_dir, t.result_dir, e.rel_path
                   FROM extracted_images e JOIN tasks t ON t.id=e.task_id
                   WHERE e.file_sha256=? AND t.task_type='video_extract' AND t.status='succeeded'
                     AND t.deletion_pending=0 AND t.result_dir IS NOT NULL""",
                (digest, digest),
            )
            sources = []
            for row in rows:
                path = Path(row["path"])
                if row["task_id"] is None:
                    sources.append(ThumbnailSource(path))
                    continue
                root = Path(row["result_dir"])
                if (
                    root.parent == Path(row["output_dir"])
                    and root.name == row["task_id"]
                    and path == root / row["rel_path"]
                ):
                    sources.append(ThumbnailSource(path, frame_root=root))
            return sources

    def match_images(self, digests: Sequence[str], source_id: str | None) -> dict[str, list[dict]]:
        matches: dict[str, list[dict]] = {}
        with self._connect() as db:
            for start in range(0, len(digests), 400):
                batch = digests[start : start + 400]
                args = [*batch]
                restrict = ""
                if source_id:
                    restrict = " AND e.task_id=?"
                    args.append(source_id)
                for row in db.execute(
                    f"""SELECT e.* FROM extracted_images e JOIN tasks t ON e.task_id=t.id
                        WHERE t.deletion_pending=0 AND t.status='succeeded'
                        AND e.file_sha256 IN ({",".join("?" for _ in batch)}){restrict}""",
                    args,
                ):
                    matches.setdefault(row["file_sha256"], []).append(dict(row))
        return matches

    def has_scanned(self, task_id: str) -> bool:
        with self._connect() as db:
            return (
                db.execute(
                    "SELECT 1 FROM tasks WHERE id=? AND caption_scan_json IS NOT NULL", (task_id,)
                ).fetchone()
                is not None
            )

    def seed_items(self, task_id: str, items: Sequence[SeedCaptionItem], issues=None) -> None:
        now = _utc_now()
        report = list(issues or ())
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
            for item in items:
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
                progress[task_id] = dict(status="succeeded" if reused else item.status, reused=reused, attempts=0)
                run = json.dumps(progress)
                if old:
                    db.execute(
                        """UPDATE caption_items SET tags_json=?,last_task_id=?,progress_json=?,
                               revision=revision+1,updated_at=?,image_id=?,path=?,phash=? WHERE id=?""",
                        (encoded, task_id, run, now, item.image_id, item.path, item.phash, old["id"]),
                    )
                else:
                    db.execute(
                        """INSERT INTO caption_items(collection_id,rel_path,path,image_id,file_sha256,phash,
                           tags_json,caption,last_task_id,progress_json,created_at,updated_at)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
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
        self.invalidate_thumbnails()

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
            write = status == "succeeded" and not reused and caption is not None
            db.execute(
                """UPDATE caption_items SET progress_json=?,last_task_id=?,
                       caption=CASE WHEN ? THEN ? ELSE caption END,revision=revision+?,updated_at=? WHERE id=?""",
                (json.dumps(progress), task_id, write, caption, int(write), _utc_now(), item_id),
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
                    task_id,
                    item_id,
                    template_id,
                    model_id,
                    model_key,
                    attempt,
                    status,
                    http_status,
                    error,
                    prefix_hash,
                    caption,
                    input_tokens,
                    cached_tokens,
                    cache_write_tokens,
                    output_tokens,
                    reasoning_tokens,
                    total_tokens,
                    serialized_usage,
                    latency_ms,
                    started_at,
                    finished_at,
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
        counts, reused, has_manual_caption = _stats(connection, task_id)
        scope, args = _scope(task_id)
        record = connection.execute("SELECT caption_scan_json FROM tasks WHERE id=?", (task_id,)).fetchone()
        scan = json.loads(record[0] or "{}") if record else {}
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
            summary = CaptionRepository.summarize_in_transaction(db, row["id"], error=row["error"])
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
                raise ServiceError(404, "标注项不存在")
            self.require_active(db, item.collection_id, writable=True)
            if item.status != "active":
                raise ServiceError(409, "请先从回收站恢复标注")
            if item.caption != expected_caption or (
                expected_revision is not None and item.revision != expected_revision
            ):
                raise ServiceError(409, "标注已变更，请刷新后重试")
            db.execute(
                """UPDATE caption_items SET caption=?, tags_json=coalesce(?,tags_json),
                       attribute=coalesce(?,attribute), revision=revision+1,updated_at=? WHERE id=?""",
                (
                    caption,
                    json.dumps(tags) if tags is not None else None,
                    json.dumps(attribute, allow_nan=False) if attribute is not None else None,
                    _utc_now(),
                    item_id,
                ),
            )
            if bool((item.caption or "").strip()) != bool(caption.strip()):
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
                    (target, _utc_now(), json.dumps(changed)),
                )
                self._refresh(db, cid)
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
                        t.status AS task_status, t.pause_requested,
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
