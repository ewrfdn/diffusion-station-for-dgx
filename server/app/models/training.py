from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, closing, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..services.errors import ServiceError
from .evaluation_schema import EVALUATION_SCHEMA
from .image_cache import ImageLRU, train_source
from .prompt_cache import apply_embedding_result


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def make_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{prefix}_{stamp}_{uuid4().hex[:8]}"


def sample_file_info(image: dict[str, Any]) -> tuple[str | None, int | None]:
    """Older Agents omit these fields. Incomplete metadata is recomputed on first access."""
    digest = image.get("file_sha256")
    size = image.get("file_size_bytes")
    if (
        isinstance(digest, str)
        and len(digest) == 64
        and all(c in "0123456789abcdef" for c in digest)
        and type(size) is int
        and 0 < size < 2**63
    ):
        return digest, size
    return None, None


class ValPromptSetConflict(Exception):
    """The set changed after the caller read it."""


def val_prompt_revision(record: dict[str, Any]) -> str:
    # Include the set ID and ordered items even when two writes share a timestamp.
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


PRECACHE_TABLE = """
CREATE TABLE IF NOT EXISTS precache_jobs (
    id                 TEXT PRIMARY KEY,
    feature_cache_id   TEXT NOT NULL REFERENCES feature_caches(id),
    trainer_image_id   TEXT NOT NULL REFERENCES trainer_images(id),
    image_digest       TEXT NOT NULL,
    target_nodes_json  TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('queued', 'running', 'pausing', 'paused', 'succeeded', 'failed', 'cancelled')),
    current_stage      TEXT NOT NULL,
    progress_pct       REAL NOT NULL DEFAULT 0.0,
    processed_count    INTEGER NOT NULL DEFAULT 0,
    total_count        INTEGER NOT NULL DEFAULT 0,
    samples_per_sec    REAL,
    eta_seconds        REAL,
    run_token          TEXT,
    last_seq           INTEGER NOT NULL DEFAULT -1,
    error_code         TEXT,
    error_detail       TEXT,
    created_at         TEXT NOT NULL,
    started_at         TEXT,
    finished_at        TEXT
);
"""
PRECACHE_INDEX = """
CREATE UNIQUE INDEX IF NOT EXISTS precache_jobs_active_cache_uidx
    ON precache_jobs (feature_cache_id)
    WHERE status IN ('queued', 'running', 'pausing', 'paused');
"""

TRAINING_SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS local_models (
    id                 TEXT PRIMARY KEY,
    display_name       TEXT NOT NULL,
    model_profile_id   TEXT NOT NULL,
    bind_mode          TEXT NOT NULL CHECK (bind_mode IN ('bundle_dir', 'component_assembly')),
    source_paths_json  TEXT NOT NULL,
    mount_dir          TEXT NOT NULL UNIQUE,
    revision_sha256    TEXT NOT NULL,
    total_bytes        INTEGER NOT NULL,
    created_at         TEXT NOT NULL,
    updated_at         TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trainer_images (
    id                   TEXT PRIMARY KEY,
    backend_id           TEXT NOT NULL,
    image_ref            TEXT NOT NULL UNIQUE,
    image_digest         TEXT NOT NULL,
    upstream_commit      TEXT NOT NULL DEFAULT '',
    contract_version     TEXT NOT NULL DEFAULT 'v1',
    cache_schema_version TEXT NOT NULL DEFAULT 'v1',
    synced_nodes_json    TEXT NOT NULL DEFAULT '[]',
    is_default           INTEGER NOT NULL DEFAULT 0,
    status               TEXT NOT NULL CHECK (status IN ('active', 'deprecated')),
    notes                TEXT NOT NULL DEFAULT '',
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL,
    deleted_at           TEXT
);
CREATE INDEX IF NOT EXISTS trainer_images_backend_idx ON trainer_images (backend_id, status, is_default);

CREATE TABLE IF NOT EXISTS exported_datasets (
    id                   TEXT PRIMARY KEY,
    display_name         TEXT NOT NULL,
    source_task_ids_json TEXT NOT NULL,
    collection_ids_json  TEXT NOT NULL DEFAULT '[]',
    trigger_word         TEXT NOT NULL DEFAULT '',
    filter_rules_json    TEXT NOT NULL,
    sample_count         INTEGER NOT NULL,
    shard_count          INTEGER NOT NULL,
    total_bytes          INTEGER NOT NULL,
    mount_dir            TEXT NOT NULL UNIQUE,
    manifest_sha256      TEXT NOT NULL,
    created_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS val_prompt_sets (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS val_prompt_items (
    id          TEXT PRIMARY KEY,
    set_id      TEXT NOT NULL REFERENCES val_prompt_sets(id) ON DELETE CASCADE,
    sort_order  INTEGER NOT NULL,
    label       TEXT NOT NULL DEFAULT '',
    prompt_text TEXT NOT NULL,
    seed        INTEGER NOT NULL DEFAULT 42,
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL,
    UNIQUE (set_id, sort_order)
);
CREATE INDEX IF NOT EXISTS val_prompt_items_set_idx ON val_prompt_items (set_id, sort_order);

CREATE TABLE IF NOT EXISTS feature_caches (
    id                     TEXT PRIMARY KEY,
    cache_type             TEXT NOT NULL CHECK (cache_type IN ('train_feature', 'val_prompt')),
    cache_key              TEXT NOT NULL UNIQUE,
    dataset_id             TEXT REFERENCES exported_datasets(id) ON DELETE CASCADE,
    val_prompt_set_id      TEXT REFERENCES val_prompt_sets(id) ON DELETE SET NULL,
    prompts_snapshot_json  TEXT,
    model_id               TEXT NOT NULL REFERENCES local_models(id),
    backend_id             TEXT NOT NULL,
    cache_schema_version   TEXT NOT NULL DEFAULT 'v1',
    resolution_profile     TEXT,
    text_encoder_precision TEXT NOT NULL,
    item_count             INTEGER NOT NULL DEFAULT 0,
    total_bytes            INTEGER NOT NULL DEFAULT 0,
    mount_dir              TEXT NOT NULL UNIQUE,
    synced_nodes_json      TEXT NOT NULL DEFAULT '[]',
    status                 TEXT NOT NULL CHECK (status IN ('building', 'ready', 'failed', 'evicted')),
    last_used_at           TEXT,
    created_at             TEXT NOT NULL,
    updated_at             TEXT NOT NULL,
    CHECK (
        (cache_type = 'train_feature' AND dataset_id IS NOT NULL AND resolution_profile IS NOT NULL AND val_prompt_set_id IS NULL)
        OR
        (cache_type = 'val_prompt' AND val_prompt_set_id IS NOT NULL AND prompts_snapshot_json IS NOT NULL AND dataset_id IS NULL)
    )
);
CREATE INDEX IF NOT EXISTS feature_caches_lookup_idx
    ON feature_caches (cache_type, model_id, backend_id, status);

""" + PRECACHE_TABLE + PRECACHE_INDEX + """

CREATE TABLE IF NOT EXISTS train_jobs (
    id                       TEXT PRIMARY KEY,
    display_name             TEXT NOT NULL,
    model_id                 TEXT NOT NULL REFERENCES local_models(id),
    model_profile_id         TEXT NOT NULL,
    backend_id               TEXT NOT NULL,
    trainer_image_id         TEXT NOT NULL REFERENCES trainer_images(id),
    image_digest             TEXT NOT NULL,
    dataset_id               TEXT NOT NULL REFERENCES exported_datasets(id),
    train_cache_id           TEXT NOT NULL REFERENCES feature_caches(id),
    val_cache_id             TEXT REFERENCES feature_caches(id),
    parent_job_id            TEXT REFERENCES train_jobs(id) ON DELETE SET NULL,
    init_checkpoint_id       TEXT REFERENCES lora_checkpoints(id) ON DELETE SET NULL,
    retry_count              INTEGER NOT NULL DEFAULT 0,
    target_nodes_json        TEXT NOT NULL,
    spec_json                TEXT NOT NULL,
    status                   TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    current_stage            TEXT NOT NULL,
    current_step             INTEGER NOT NULL DEFAULT 0,
    total_steps              INTEGER NOT NULL DEFAULT 0,
    latest_loss              REAL,
    latest_resume_state_dir  TEXT,
    latest_resume_step       INTEGER,
    output_dir               TEXT NOT NULL,
    error_code               TEXT,
    error_detail             TEXT,
    created_at               TEXT NOT NULL,
    started_at               TEXT,
    finished_at              TEXT
);
CREATE INDEX IF NOT EXISTS train_jobs_status_idx ON train_jobs (status, created_at);

CREATE TABLE IF NOT EXISTS train_metrics (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id             TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
    step               INTEGER NOT NULL,
    epoch              REAL NOT NULL,
    loss               REAL NOT NULL,
    ema_loss           REAL,
    lr                 REAL NOT NULL,
    step_time_sec      REAL,
    samples_per_sec    REAL,
    recorded_at        TEXT NOT NULL,
    UNIQUE (job_id, step)
);

CREATE TABLE IF NOT EXISTS lora_checkpoints (
    id                 TEXT PRIMARY KEY,
    job_id             TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
    step               INTEGER NOT NULL,
    epoch              REAL NOT NULL,
    loss               REAL,
    file_path          TEXT NOT NULL,
    file_size_bytes    INTEGER NOT NULL,
    sha256             TEXT NOT NULL,
    is_final           INTEGER NOT NULL DEFAULT 0,
    is_pruned          INTEGER NOT NULL DEFAULT 0,
    created_at         TEXT NOT NULL,
    UNIQUE (job_id, step)
);

CREATE TABLE IF NOT EXISTS lora_samples (
    id                 TEXT PRIMARY KEY,
    job_id             TEXT NOT NULL REFERENCES train_jobs(id) ON DELETE CASCADE,
    checkpoint_id      TEXT REFERENCES lora_checkpoints(id) ON DELETE SET NULL,
    step               INTEGER NOT NULL,
    prompt_index       INTEGER NOT NULL,
    prompt_text        TEXT NOT NULL,
    seed               INTEGER NOT NULL,
    steps              INTEGER NOT NULL,
    cfg_scale          REAL NOT NULL,
    width              INTEGER NOT NULL,
    height             INTEGER NOT NULL,
    image_path         TEXT NOT NULL,
    thumb_path         TEXT,
    file_sha256        TEXT,
    file_size_bytes    INTEGER,
    created_at         TEXT NOT NULL,
    UNIQUE (job_id, step, prompt_index)
);

CREATE TABLE IF NOT EXISTS lora_assets (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    version              TEXT NOT NULL DEFAULT 'v1',
    trigger_word         TEXT NOT NULL DEFAULT '',
    base_model_id        TEXT NOT NULL REFERENCES local_models(id),
    model_profile_id     TEXT NOT NULL,
    source_job_id        TEXT REFERENCES train_jobs(id) ON DELETE SET NULL,
    source_checkpoint_id TEXT REFERENCES lora_checkpoints(id) ON DELETE SET NULL,
    dataset_id           TEXT REFERENCES exported_datasets(id) ON DELETE SET NULL,
    rank                 INTEGER NOT NULL,
    alpha                REAL NOT NULL,
    recommended_weight   REAL NOT NULL DEFAULT 0.85,
    file_path            TEXT NOT NULL UNIQUE,
    comfyui_link_path    TEXT,
    file_size_bytes      INTEGER NOT NULL,
    sha256               TEXT NOT NULL,
    cover_sample_id      TEXT REFERENCES lora_samples(id) ON DELETE SET NULL,
    tags_json            TEXT NOT NULL DEFAULT '[]',
    notes                TEXT NOT NULL DEFAULT '',
    status               TEXT NOT NULL CHECK (status IN ('active', 'archived')),
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_callback_events (
    job_id      TEXT NOT NULL,
    run_token   TEXT NOT NULL,
    seq         INTEGER NOT NULL,
    event_type  TEXT NOT NULL,
    received_at TEXT NOT NULL,
    PRIMARY KEY (job_id, run_token, seq)
);
"""


def _decode_json_fields(row: sqlite3.Row, json_cols: tuple[str, ...] = ()) -> dict[str, Any]:
    out = dict(row)
    for col in json_cols:
        if col in out and isinstance(out[col], str):
            key = col[:-5] if col.endswith("_json") else col
            try:
                out[key] = json.loads(out[col])
            except ValueError:
                out[key] = None
    return out


class TrainingRepository:
    """SQLite Repository for all 12 distributed training, caching, and LoRA asset tables."""

    def __init__(self, db_path: Path, *, train_capacity: int = 200, eval_capacity: int = 200) -> None:
        self.db_path = db_path
        self.train_sources = ImageLRU(train_capacity)
        self.eval_sources = ImageLRU(eval_capacity)
        # The server holds a single process worker_lock. Protect resource checks
        # across Agent calls without holding a SQLite transaction over HTTP.
        self.resource_lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn:
            conn.executescript(TRAINING_SCHEMA)
            conn.executescript(EVALUATION_SCHEMA)
            conn.execute("BEGIN IMMEDIATE")
            for table in ("lora_samples", "lora_eval_samples"):
                columns = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                if "file_sha256" not in columns:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN file_sha256 TEXT")
                if "file_size_bytes" not in columns:
                    conn.execute(f"ALTER TABLE {table} ADD COLUMN file_size_bytes INTEGER")
            precache_cols = {row["name"] for row in conn.execute("PRAGMA table_info(precache_jobs)")}
            if "processed_count" not in precache_cols:
                # SQLite cannot widen a CHECK constraint in place. Keep the old rows and
                # callback history, including failed jobs created before pause support.
                conn.execute("ALTER TABLE precache_jobs RENAME TO precache_jobs_old")
                conn.execute(PRECACHE_TABLE)
                cols = ("id, feature_cache_id, trainer_image_id, image_digest, target_nodes_json, status, "
                        "current_stage, progress_pct, error_code, error_detail, created_at, started_at, finished_at")
                conn.execute(f"INSERT INTO precache_jobs ({cols}) SELECT {cols} FROM precache_jobs_old")
                conn.execute("DROP TABLE precache_jobs_old")
                conn.execute(PRECACHE_INDEX)
                conn.execute("""
                    UPDATE precache_jobs SET (run_token, last_seq) = (
                        SELECT run_token, seq FROM training_callback_events
                        WHERE job_id = precache_jobs.id ORDER BY received_at DESC, seq DESC LIMIT 1
                    ) WHERE EXISTS (SELECT 1 FROM training_callback_events WHERE job_id = precache_jobs.id)
                """)
            metric_cols = {row["name"] for row in conn.execute("PRAGMA table_info(train_metrics)").fetchall()}
            if "ema_loss" not in metric_cols:
                conn.execute("ALTER TABLE train_metrics ADD COLUMN ema_loss REAL")
            image_cols = {row["name"] for row in conn.execute("PRAGMA table_info(trainer_images)").fetchall()}
            if "deleted_at" not in image_cols:
                conn.execute("ALTER TABLE trainer_images ADD COLUMN deleted_at TEXT")
            dataset_cols = {row["name"] for row in conn.execute("PRAGMA table_info(exported_datasets)")}
            if "collection_ids_json" not in dataset_cols:
                conn.execute("ALTER TABLE exported_datasets ADD COLUMN collection_ids_json TEXT NOT NULL DEFAULT '[]'")
                # The IDs describe the original export. Deleting a source later must
                # never rewrite the provenance or invalidate an existing trainer cache.
                if any(row["name"] == "collection_id" for row in conn.execute("PRAGMA table_info(tasks)")):
                    conn.execute("""
                        UPDATE exported_datasets AS d SET collection_ids_json = (
                            SELECT json_group_array(collection_id) FROM (
                                SELECT t.collection_id
                                FROM json_each(CASE WHEN json_valid(d.source_task_ids_json)
                                                    THEN d.source_task_ids_json ELSE '[]' END) s
                                JOIN tasks t ON t.id = s.value
                                WHERE t.collection_id IS NOT NULL AND t.collection_id <> ''
                                GROUP BY t.collection_id ORDER BY MIN(s.key)
                            )
                        )
                    """)
            conn.commit()

    # ------------------------------------------------------------------
    # 1. local_models
    # ------------------------------------------------------------------

    def create_local_model(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO local_models (
                    id, display_name, model_profile_id, bind_mode,
                    source_paths_json, mount_dir, revision_sha256, total_bytes,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["display_name"],
                    record["model_profile_id"],
                    record["bind_mode"],
                    json.dumps(record["source_paths"], ensure_ascii=False),
                    record["mount_dir"],
                    record["revision_sha256"],
                    int(record["total_bytes"]),
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_local_model(record["id"])  # type: ignore[return-value]

    def list_local_models(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM local_models ORDER BY created_at DESC").fetchall()
        return [_decode_json_fields(r, ("source_paths_json",)) for r in rows]

    def get_local_model(self, model_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM local_models WHERE id = ?", (model_id,)).fetchone()
        return _decode_json_fields(row, ("source_paths_json",)) if row else None

    def update_local_model_name(self, model_id: str, display_name: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE local_models SET display_name = ?, updated_at = ? WHERE id = ?",
                (display_name, utc_now_iso(), model_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_local_model(model_id)

    def delete_local_model(self, model_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM local_models WHERE id = ?", (model_id,))
            conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 2. trainer_images
    # ------------------------------------------------------------------

    def create_trainer_image(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        img_id = record.get("id") or make_id("img")
        is_default = 1 if record.get("is_default") else 0
        with closing(self._connect()) as conn:
            if is_default:
                conn.execute(
                    "UPDATE trainer_images SET is_default = 0, updated_at = ? WHERE backend_id = ?",
                    (now, record["backend_id"]),
                )
            conn.execute(
                """
                INSERT INTO trainer_images (
                    id, backend_id, image_ref, image_digest, upstream_commit,
                    contract_version, cache_schema_version, synced_nodes_json,
                    is_default, status, notes, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    img_id,
                    record["backend_id"],
                    record["image_ref"],
                    record["image_digest"],
                    record.get("upstream_commit", ""),
                    record.get("contract_version", "v1"),
                    record.get("cache_schema_version", "v1"),
                    json.dumps(record.get("synced_nodes", ["spark-0"]), ensure_ascii=False),
                    is_default,
                    record.get("status", "active"),
                    record.get("notes", ""),
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_trainer_image(img_id)  # type: ignore[return-value]

    def list_trainer_images(
        self, backend_id: str | None = None, *, include_deleted: bool = False
    ) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            deleted_filter = "" if include_deleted else "deleted_at IS NULL"
            if backend_id:
                where = f"WHERE backend_id = ?{f' AND {deleted_filter}' if deleted_filter else ''}"
                rows = conn.execute(
                    f"SELECT * FROM trainer_images {where} ORDER BY is_default DESC, created_at DESC",
                    (backend_id,),
                ).fetchall()
            else:
                where = f"WHERE {deleted_filter}" if deleted_filter else ""
                rows = conn.execute(
                    f"SELECT * FROM trainer_images {where} ORDER BY is_default DESC, created_at DESC"
                ).fetchall()
        return [_decode_json_fields(r, ("synced_nodes_json",)) for r in rows]

    def get_trainer_image(self, image_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM trainer_images WHERE id = ?", (image_id,)).fetchone()
        return _decode_json_fields(row, ("synced_nodes_json",)) if row else None

    def get_default_trainer_image(self, backend_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute(
                """
                SELECT * FROM trainer_images
                WHERE backend_id = ? AND status = 'active' AND deleted_at IS NULL
                ORDER BY is_default DESC, created_at DESC LIMIT 1
                """,
                (backend_id,),
            ).fetchone()
        return _decode_json_fields(row, ("synced_nodes_json",)) if row else None

    def set_default_trainer_image(self, image_id: str) -> dict[str, Any] | None:
        existing = self.get_trainer_image(image_id)
        if not existing or existing.get("deleted_at"):
            return None
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                "UPDATE trainer_images SET is_default = 0, updated_at = ? WHERE backend_id = ?",
                (now, existing["backend_id"]),
            )
            conn.execute(
                "UPDATE trainer_images SET is_default = 1, status = 'active', updated_at = ? WHERE id = ? AND deleted_at IS NULL",
                (now, image_id),
            )
            conn.commit()
        return self.get_trainer_image(image_id)

    def update_trainer_image_status(self, image_id: str, status: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            cur = conn.execute(
                "UPDATE trainer_images SET status = ?, is_default = CASE WHEN ? = 'deprecated' THEN 0 ELSE is_default END, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
                (status, status, now, image_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_trainer_image(image_id)

    def count_active_jobs_using_image(self, image_id: str) -> tuple[int, int]:
        with closing(self._connect()) as conn:
            p_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM precache_jobs WHERE trainer_image_id = ? AND status IN ('queued', 'running', 'pausing', 'paused')",
                    (image_id,),
                ).fetchone()[0]
            )
            t_cnt = int(
                conn.execute(
                    "SELECT COUNT(*) FROM train_jobs WHERE trainer_image_id = ? AND status IN ('queued', 'running')",
                    (image_id,),
                ).fetchone()[0]
            )
        return p_cnt, t_cnt

    def count_other_images_with_digest(self, image_digest: str, exclude_image_id: str) -> int:
        if not image_digest:
            return 0
        with closing(self._connect()) as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM trainer_images WHERE image_digest = ? AND id != ? AND deleted_at IS NULL",
                    (image_digest, exclude_image_id),
                ).fetchone()[0]
            )

    def delete_trainer_image(self, image_id: str) -> str:
        """Hard-delete unreferenced image, or soft-archive if historical jobs reference it via FK.

        Returns `'deleted'` or `'archived'`.
        """
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            p_refs = int(
                conn.execute("SELECT COUNT(*) FROM precache_jobs WHERE trainer_image_id = ?", (image_id,)).fetchone()[0]
            )
            t_refs = int(
                conn.execute("SELECT COUNT(*) FROM train_jobs WHERE trainer_image_id = ?", (image_id,)).fetchone()[0]
            )
            if p_refs == 0 and t_refs == 0:
                conn.execute("DELETE FROM trainer_images WHERE id = ?", (image_id,))
                conn.commit()
                return "deleted"
            conn.execute(
                """
                UPDATE trainer_images
                SET status = 'deprecated', is_default = 0, synced_nodes_json = '[]',
                    deleted_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (now, now, image_id),
            )
            conn.commit()
            return "archived"

    # ------------------------------------------------------------------
    # 3. exported_datasets
    # ------------------------------------------------------------------

    @staticmethod
    def _collection_rows(
        conn: sqlite3.Connection, collection_ids: list[str], *, rechecking: bool = False
    ) -> sqlite3.Cursor:
        selected = json.dumps(collection_ids)
        statuses = dict(conn.execute(
            "SELECT id, status FROM caption_collections WHERE id IN (SELECT value FROM json_each(?))",
            (selected,),
        ))
        for cid in collection_ids:
            if cid not in statuses and not rechecking:
                raise ServiceError(404, f"标注集合不存在：{cid}")
            if statuses.get(cid) != "active":
                raise ServiceError(409, f"标注集合已删除或不可用，请重新选择集合：{cid}")
        busy = conn.execute("""
            SELECT id FROM tasks WHERE task_type = 'image_caption'
              AND collection_id IN (SELECT value FROM json_each(?))
              AND (status = 'running' OR (status = 'pending' AND pause_requested = 0)) LIMIT 1
        """, (selected,)).fetchone()
        if busy:
            raise ServiceError(409, f"集合仍有标注任务 {busy['id']} 排队或运行中，请暂停或等待完成后再导出")
        return conn.execute("""
            SELECT id, collection_id, status, revision, path, caption, tags_json, phash, file_sha256
            FROM caption_items WHERE collection_id IN (SELECT value FROM json_each(?))
            ORDER BY collection_id, id
        """, (selected,))

    @staticmethod
    def _collection_revision(rows: Iterable[sqlite3.Row]) -> str:
        digest = hashlib.sha256()
        for row in rows:
            digest.update(json.dumps(tuple(row), ensure_ascii=False, separators=(",", ":")).encode())
        return digest.hexdigest()

    def dataset_export_sources(
        self, collection_ids: list[str], source_task_ids: list[str], source_dirs: list[str],
    ) -> tuple[list[str], list[sqlite3.Row], str]:
        """Resolve legacy selectors and capture a consistent collection snapshot."""
        selected = dict.fromkeys(collection_ids)
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            for task_id in dict.fromkeys(source_task_ids):
                task = conn.execute("""
                    SELECT collection_id, deletion_pending FROM tasks
                    WHERE id = ? AND task_type = 'image_caption'
                """, (task_id,)).fetchone()
                if task is None:
                    raise ServiceError(404, f"标注任务不存在：{task_id}")
                if task["deletion_pending"] or not task["collection_id"]:
                    raise ServiceError(409, f"标注任务正在删除或未关联集合：{task_id}")
                selected[task["collection_id"]] = None
            # An old directory request may only resolve an unambiguous registered
            # collection. Never infer membership by walking the filesystem.
            for directory in dict.fromkeys(source_dirs):
                matches = conn.execute("""
                    SELECT DISTINCT c.id FROM tasks t JOIN caption_collections c ON c.id = t.collection_id
                    WHERE t.task_type = 'image_caption' AND t.deletion_pending = 0
                      AND t.input_dir = ? AND c.status = 'active' LIMIT 2
                """, (directory,)).fetchall()
                if len(matches) != 1:
                    raise ServiceError(409, "目录无法唯一匹配活动标注集合，请直接选择集合")
                selected[matches[0]["id"]] = None
            ids = list(selected)
            if not ids:
                raise ServiceError(400, "请至少选择一个标注集合")
            rows = self._collection_rows(conn, ids).fetchall()
        return ids, rows, self._collection_revision(rows)

    def _check_dataset_sources(self, conn: sqlite3.Connection, collection_ids: list[str], revision: str) -> None:
        rows = self._collection_rows(conn, collection_ids, rechecking=True)
        if self._collection_revision(rows) != revision:
            raise ServiceError(409, "标注集合中的图片或标注已变化，请重新进行质检预览")

    def check_dataset_sources(self, collection_ids: list[str], revision: str) -> None:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            self._check_dataset_sources(conn, collection_ids, revision)

    def create_exported_dataset(
        self,
        record: dict[str, Any],
        *,
        source_revision: str | None = None,
        publish: AbstractContextManager[None] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            # Avoid holding a writer lock while reading images and writing tar files.
            # Recheck under the lock before making the finished package visible.
            conn.execute("BEGIN IMMEDIATE")
            if source_revision is not None:
                self._check_dataset_sources(conn, record["collection_ids"], source_revision)
            conn.execute(
                """
                INSERT INTO exported_datasets (
                    id, display_name, source_task_ids_json, collection_ids_json, trigger_word,
                    filter_rules_json, sample_count, shard_count, total_bytes,
                    mount_dir, manifest_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["display_name"],
                    json.dumps(record.get("source_task_ids", []), ensure_ascii=False),
                    json.dumps(record.get("collection_ids", []), ensure_ascii=False),
                    record.get("trigger_word", ""),
                    json.dumps(record.get("filter_rules", {}), ensure_ascii=False),
                    int(record["sample_count"]),
                    int(record["shard_count"]),
                    int(record["total_bytes"]),
                    record["mount_dir"],
                    record["manifest_sha256"],
                    now,
                ),
            )
            with publish if publish is not None else nullcontext():
                conn.commit()
        return self.get_exported_dataset(record["id"])  # type: ignore[return-value]

    def list_exported_datasets(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM exported_datasets ORDER BY created_at DESC").fetchall()
        return [_decode_json_fields(r, ("source_task_ids_json", "collection_ids_json", "filter_rules_json")) for r in rows]

    def get_exported_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM exported_datasets WHERE id = ?", (dataset_id,)).fetchone()
        return _decode_json_fields(row, ("source_task_ids_json", "collection_ids_json", "filter_rules_json")) if row else None

    def delete_exported_dataset(
        self, dataset_id: str, stage_files: Callable[[dict[str, Any]], AbstractContextManager[None]]
    ) -> None:
        # Serialize the reference checks with cache/job creation. Relying on the
        # existing FK alone would silently cascade into feature_caches.
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM exported_datasets WHERE id = ?", (dataset_id,)).fetchone()
            if row is None:
                raise ServiceError(404, "导出数据集不存在")
            job = conn.execute("SELECT id FROM train_jobs WHERE dataset_id = ? LIMIT 1", (dataset_id,)).fetchone()
            if job:
                raise ServiceError(409, f"数据集仍被训练任务 {job['id']} 引用，请先处理关联的训练任务（含历史任务）")
            cache = conn.execute(
                "SELECT id, status FROM feature_caches WHERE dataset_id = ? LIMIT 1", (dataset_id,)
            ).fetchone()
            if cache:
                if cache["status"] == "evicted":
                    raise ServiceError(
                        409, f"数据集仍关联已逐出的特征缓存 {cache['id']}，"
                        f"请先通过 DELETE /api/training/caches/{cache['id']} 删除该缓存记录",
                    )
                raise ServiceError(409, f"数据集仍被特征缓存 {cache['id']} 引用，请先删除该缓存")
            asset = conn.execute("SELECT id FROM lora_assets WHERE dataset_id = ? LIMIT 1", (dataset_id,)).fetchone()
            if asset:
                raise ServiceError(409, f"数据集仍被 LoRA 成品 {asset['id']} 引用，无法删除")
            with stage_files(dict(row)):
                if conn.execute("DELETE FROM exported_datasets WHERE id = ?", (dataset_id,)).rowcount != 1:
                    raise ServiceError(409, "数据集已变化，请刷新后重试")
                conn.commit()

    # ------------------------------------------------------------------
    # 4 & 5. val_prompt_sets & val_prompt_items
    # ------------------------------------------------------------------

    @staticmethod
    def _insert_val_prompt_items(
        conn: sqlite3.Connection, set_id: str, items: list[dict[str, Any]], now: str
    ) -> None:
        conn.executemany(
            """INSERT INTO val_prompt_items (
                   id, set_id, sort_order, label, prompt_text, seed, created_at, updated_at
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (make_id("vpi"), set_id, int(item.get("sort_order", idx)), str(item.get("label", "")),
                 str(item["prompt_text"]), int(item.get("seed", 42)), now, now)
                for idx, item in enumerate(items)
            ],
        )

    def create_val_prompt_set(self, name: str, description: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        now = utc_now_iso()
        set_id = make_id("vps")
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT INTO val_prompt_sets (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (set_id, name, description, now, now),
            )
            self._insert_val_prompt_items(conn, set_id, items, now)
            created = self._read_val_prompt_set(conn, set_id)
            assert created is not None
            return created

    def update_val_prompt_set(
        self, set_id: str, name: str | None, description: str | None, items: list[dict[str, Any]] | None,
        *, expected_revision: str | None = None,
    ) -> dict[str, Any] | None:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            current = self._read_val_prompt_set(conn, set_id)
            if current is None:
                return None
            if expected_revision is not None and val_prompt_revision(current) != expected_revision:
                raise ValPromptSetConflict
            now = utc_now_iso()
            conn.execute(
                """UPDATE val_prompt_sets SET name = COALESCE(?, name),
                   description = COALESCE(?, description), updated_at = ? WHERE id = ?""",
                (name, description, now, set_id),
            )
            if items is not None:
                conn.execute("DELETE FROM val_prompt_items WHERE set_id = ?", (set_id,))
                self._insert_val_prompt_items(conn, set_id, items, now)
            return self._read_val_prompt_set(conn, set_id)

    def delete_val_prompt_set(self, set_id: str) -> bool:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM feature_caches WHERE val_prompt_set_id=?", (set_id,)).fetchone():
                raise ServiceError(409, "验证集合仍有关联缓存，请先清理缓存或保留集合继续编辑")
            cur = conn.execute("DELETE FROM val_prompt_sets WHERE id = ?", (set_id,))
            conn.commit()
            return cur.rowcount > 0

    def list_val_prompt_sets(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            sets = conn.execute("SELECT * FROM val_prompt_sets ORDER BY created_at DESC").fetchall()
            items_rows = conn.execute("SELECT * FROM val_prompt_items ORDER BY sort_order ASC").fetchall()
        by_set: dict[str, list[dict[str, Any]]] = {}
        for row in items_rows:
            by_set.setdefault(row["set_id"], []).append(dict(row))
        result: list[dict[str, Any]] = []
        for s in sets:
            d = dict(s)
            d["items"] = by_set.get(s["id"], [])
            result.append(d)
        return result

    def list_val_prompt_set_summaries(self, *, offset: int, limit: int) -> dict[str, Any]:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            total = conn.execute("SELECT COUNT(*) FROM val_prompt_sets").fetchone()[0]
            rows = conn.execute(
                """SELECT s.id, s.name, s.description, s.created_at, s.updated_at,
                          (SELECT COUNT(*) FROM val_prompt_items i WHERE i.set_id = s.id) AS item_count
                   FROM val_prompt_sets s ORDER BY s.created_at DESC, s.id DESC LIMIT ? OFFSET ?""",
                (limit, offset),
            ).fetchall()
            return {"items": [dict(row) for row in rows], "total": total}

    @staticmethod
    def _read_val_prompt_set(conn: sqlite3.Connection, set_id: str) -> dict[str, Any] | None:
        row = conn.execute("SELECT * FROM val_prompt_sets WHERE id = ?", (set_id,)).fetchone()
        if row is None:
            return None
        items = conn.execute("SELECT * FROM val_prompt_items WHERE set_id = ? ORDER BY sort_order", (set_id,))
        return {**dict(row), "items": [dict(item) for item in items]}

    def get_val_prompt_set(self, set_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            return self._read_val_prompt_set(conn, set_id)

    # ------------------------------------------------------------------
    # 6. feature_caches (unified train_feature + val_prompt)
    # ------------------------------------------------------------------

    def create_feature_cache(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            if record.get("dataset_id") is not None:
                # The export may have been deleted since the controller read its manifest.
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute("SELECT 1 FROM exported_datasets WHERE id = ?", (record["dataset_id"],)).fetchone():
                    raise ServiceError(409, "导出数据集已删除，请刷新后重试")
            conn.execute(
                """
                INSERT INTO feature_caches (
                    id, cache_type, cache_key, dataset_id, val_prompt_set_id,
                    prompts_snapshot_json, model_id, backend_id, cache_schema_version,
                    resolution_profile, text_encoder_precision, item_count, total_bytes,
                    mount_dir, synced_nodes_json, status, last_used_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["cache_type"],
                    record["cache_key"],
                    record.get("dataset_id"),
                    record.get("val_prompt_set_id"),
                    json.dumps(record["prompts_snapshot"], ensure_ascii=False)
                    if record.get("prompts_snapshot") is not None
                    else None,
                    record["model_id"],
                    record["backend_id"],
                    record.get("cache_schema_version", "v1"),
                    record.get("resolution_profile"),
                    record.get("text_encoder_precision", "bf16"),
                    int(record.get("item_count", 0)),
                    int(record.get("total_bytes", 0)),
                    record["mount_dir"],
                    json.dumps(record.get("synced_nodes", []), ensure_ascii=False),
                    record.get("status", "building"),
                    record.get("last_used_at"),
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_feature_cache(record["id"])  # type: ignore[return-value]

    def get_feature_cache(self, cache_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM feature_caches WHERE id = ?", (cache_id,)).fetchone()
        return _decode_json_fields(row, ("prompts_snapshot_json", "synced_nodes_json")) if row else None

    def get_feature_cache_by_key(self, cache_key: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM feature_caches WHERE cache_key = ?", (cache_key,)).fetchone()
        return _decode_json_fields(row, ("prompts_snapshot_json", "synced_nodes_json")) if row else None

    def list_feature_caches(
        self, cache_type: str | None = None, *, include_evicted: bool = False
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if cache_type:
            clauses.append("cache_type = ?")
            params.append(cache_type)
        if not include_evicted:
            clauses.append("status != 'evicted'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT * FROM feature_caches {where} ORDER BY created_at DESC",
                params,
            ).fetchall()
        return [_decode_json_fields(r, ("prompts_snapshot_json", "synced_nodes_json")) for r in rows]

    def count_active_jobs_using_cache(self, cache_id: str) -> tuple[int, int]:
        with closing(self._connect()) as conn:
            p_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM precache_jobs WHERE feature_cache_id = ? AND status IN ('queued', 'running', 'pausing')",
                (cache_id,),
            ).fetchone()
            t_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE (train_cache_id = ? OR val_cache_id = ?) AND status IN ('queued', 'running')",
                (cache_id, cache_id),
            ).fetchone()
        return int(p_row["cnt"]), int(t_row["cnt"])

    def count_train_jobs_referencing_cache(self, cache_id: str) -> int:
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE train_cache_id = ? OR val_cache_id = ?",
                (cache_id, cache_id),
            ).fetchone()
        return int(row["cnt"])

    def delete_feature_cache(self, cache_id: str) -> str:
        """Hard-delete unreferenced cache; otherwise mark evicted to preserve historical train_jobs."""
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            ref_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE train_cache_id = ? OR val_cache_id = ?",
                (cache_id, cache_id),
            ).fetchone()
            if int(ref_row["cnt"]) == 0:
                conn.execute("DELETE FROM precache_jobs WHERE feature_cache_id = ?", (cache_id,))
                conn.execute("DELETE FROM feature_caches WHERE id = ?", (cache_id,))
                conn.commit()
                return "deleted"
            conn.execute(
                """
                UPDATE feature_caches
                SET status = 'evicted', total_bytes = 0, synced_nodes_json = '[]', updated_at = ?
                WHERE id = ?
                """,
                (now, cache_id),
            )
            conn.commit()
            return "evicted"

    def update_feature_cache_status(
        self,
        cache_id: str,
        *,
        status: str,
        item_count: int | None = None,
        total_bytes: int | None = None,
        synced_nodes: list[str] | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        fields = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, now]
        if item_count is not None:
            fields.append("item_count = ?")
            params.append(int(item_count))
        if total_bytes is not None:
            fields.append("total_bytes = ?")
            params.append(int(total_bytes))
        if synced_nodes is not None:
            fields.append("synced_nodes_json = ?")
            params.append(json.dumps(synced_nodes, ensure_ascii=False))
        params.append(cache_id)
        with closing(self._connect()) as conn:
            cur = conn.execute(f"UPDATE feature_caches SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_feature_cache(cache_id)

    def touch_feature_cache_used(self, cache_id: str) -> None:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute("UPDATE feature_caches SET last_used_at = ?, updated_at = ? WHERE id = ?", (now, now, cache_id))
            conn.commit()

    # ------------------------------------------------------------------
    # 7. precache_jobs
    # ------------------------------------------------------------------

    def create_precache_job(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO precache_jobs (
                    id, feature_cache_id, trainer_image_id, image_digest,
                    target_nodes_json, status, current_stage, progress_pct,
                    total_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["feature_cache_id"],
                    record["trainer_image_id"],
                    record["image_digest"],
                    json.dumps(record["target_nodes"], ensure_ascii=False),
                    record.get("status", "queued"),
                    record.get("current_stage", "P_QUEUED"),
                    float(record.get("progress_pct", 0.0)),
                    int(record.get("total_count", 0)),
                    now,
                ),
            )
            conn.commit()
        return self.get_precache_job(record["id"])  # type: ignore[return-value]

    def get_precache_job(self, job_id: str) -> dict[str, Any] | None:
        rows = self.list_precache_jobs(job_id=job_id)
        return rows[0] if rows else None

    def list_precache_jobs(
        self, *, job_id: str | None = None, cache_id: str | None = None
    ) -> list[dict[str, Any]]:
        query = """
            SELECT p.*, c.cache_type, c.dataset_id, c.val_prompt_set_id, c.status AS cache_status, c.item_count,
                   i.deleted_at AS image_deleted_at,
                   NOT EXISTS (
                       SELECT 1 FROM precache_jobs n WHERE n.feature_cache_id = p.feature_cache_id
                       AND n.rowid > p.rowid
                   ) AS is_latest
            FROM precache_jobs p JOIN feature_caches c ON c.id = p.feature_cache_id
            JOIN trainer_images i ON i.id = p.trainer_image_id
        """
        params: tuple[str, ...] = ()
        if job_id is not None:
            query += " WHERE p.id = ?"
            params = (job_id,)
        elif cache_id is not None:
            query += " WHERE p.feature_cache_id = ?"
            params = (cache_id,)
        with closing(self._connect()) as conn:
            rows = conn.execute(query + " ORDER BY p.rowid DESC", params).fetchall()
        jobs = []
        for row in rows:
            job = _decode_json_fields(row, ("target_nodes_json",))
            job.pop("run_token")
            job.pop("last_seq")
            latest = job.pop("is_latest")
            image_deleted = job.pop("image_deleted_at")
            cache_status = job.pop("cache_status")
            item_count = job.pop("item_count")
            train = job["cache_type"] == "train_feature"
            job["can_pause"] = train and job["status"] == "running" and job["current_stage"] == "P_ENCODING"
            job["can_resume"] = bool(
                train and latest and not image_deleted and cache_status in ("building", "failed")
                and job["status"] in ("paused", "failed") and job["error_code"] != "AGENT_UNAVAILABLE"
            )
            if job["status"] == "succeeded" and not job["total_count"]:
                job["processed_count"] = job["total_count"] = item_count
            jobs.append(job)
        return jobs

    def apply_precache_state(
        self, job_id: str, state: dict[str, Any], *, event_type: str | None = None, resume: bool = False
    ) -> bool:
        """Apply a callback or an Agent snapshot, including its cache metadata, atomically."""
        now = utc_now_iso()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            old = conn.execute("SELECT * FROM precache_jobs WHERE id = ?", (job_id,)).fetchone()
            if not old:
                return False
            token = state.get("run_token") or old["run_token"]
            seq = int(state.get("seq", old["last_seq"]))
            status = state.get("status") or old["status"]
            terminal = old["status"] in ("failed", "paused", "succeeded", "cancelled")
            # A resume may send its first callback before the HTTP response reaches us.
            # Only a newer run can revive the job. Old callbacks must never roll it back.
            new_run = (
                token != old["run_token"] and old["status"] in ("paused", "failed")
                and (resume or event_type is not None or old["run_token"] is not None)
            )
            if new_run:
                prefix = f"{job_id}:r"
                prev = str(old["run_token"] or f"{prefix}0").removeprefix(prefix)
                nxt = str(token or "").removeprefix(prefix)
                if not resume and not (prev.isdigit() and nxt.isdigit() and int(nxt) > int(prev)):
                    return False
                if conn.execute(
                    "SELECT 1 FROM precache_jobs WHERE feature_cache_id = ? AND rowid > "
                    "(SELECT rowid FROM precache_jobs WHERE id = ?)", (old["feature_cache_id"], job_id),
                ).fetchone():
                    return False
            else:
                if (old["run_token"] and token != old["run_token"]) or seq < old["last_seq"]:
                    return False
                # A legacy failed job can acquire its first disk-based progress snapshot.
                if terminal and (event_type or status != old["status"] or old["total_count"] or not state.get("total_count")):
                    return False
                if old["status"] == "pausing" and status in ("queued", "running"):
                    return False
                if not event_type and seq == old["last_seq"] and status == old["status"]:
                    if not state.get("total_count") or (
                        state["total_count"] == old["total_count"] and state.get("processed_count", 0) <= old["processed_count"]
                    ):
                        return False
            if event_type:
                inserted = conn.execute(
                    """INSERT OR IGNORE INTO training_callback_events
                       (job_id, run_token, seq, event_type, received_at) VALUES (?, ?, ?, ?, ?)""",
                    (job_id, token, seq, event_type, now),
                )
                if not inserted.rowcount:
                    return False
                # Polling can get a newer live count between two emitted events.
                # Record the late callback but don't roll the snapshot back.
                if not new_run and seq == old["last_seq"] and event_type == "precache_progress":
                    return False

            total = int(state.get("total_count") or old["total_count"])
            done = int(state.get("processed_count", old["processed_count"]))
            if new_run and not done:
                done = old["processed_count"]
            pct = round(100 * done / total, 2) if total else float(state.get("progress_pct", old["progress_pct"]))
            stage = state.get("current_stage") or old["current_stage"]
            result = state.get("cache_result")
            if old["feature_cache_id"].startswith("vc2_"):
                apply_embedding_result(conn, old["feature_cache_id"], job_id, result, status, now)
            if result:
                count = int(result["item_count"])
                conn.execute(
                    """UPDATE feature_caches SET status = 'ready', item_count = ?, total_bytes = ?,
                       synced_nodes_json = ?, updated_at = ? WHERE id = ?""",
                    (count, int(result["total_bytes"]), json.dumps(result["synced_nodes"]), now, old["feature_cache_id"]),
                )
                done = total = count
                stage, pct = "P_READY", 100.0
            elif new_run or status in ("paused", "failed", "cancelled"):
                cache_status = "failed" if status in ("failed", "cancelled") else "building"
                conn.execute(
                    """UPDATE feature_caches SET status = ?, updated_at = ?
                       WHERE id = ? AND status IN ('building', 'failed')""",
                    (cache_status, now, old["feature_cache_id"]),
                )
            if status == "succeeded":
                done, pct = total, 100.0
            active = status == "running" and stage == "P_ENCODING"
            started = None if new_run else old["started_at"]
            finished = (old["finished_at"] if terminal and not new_run else None) or now
            conn.execute(
                """UPDATE precache_jobs SET status = ?, current_stage = ?, run_token = ?, last_seq = ?,
                   processed_count = ?, total_count = ?, progress_pct = ?, samples_per_sec = ?, eta_seconds = ?,
                   started_at = ?, finished_at = ?, error_code = ?, error_detail = ? WHERE id = ?""",
                (
                    status, stage, token, seq, done, total, min(100.0, max(0.0, pct)),
                    state.get("samples_per_sec", old["samples_per_sec"]) if active else None,
                    state.get("eta_seconds", old["eta_seconds"]) if active else None,
                    started or (now if status == "running" else None),
                    finished if status in ("failed", "succeeded", "cancelled") else None,
                    state.get("error_code", old["error_code"]) if status in ("failed", "paused", "cancelled") else None,
                    state.get("error_detail", old["error_detail"]) if status in ("failed", "paused", "cancelled") else None,
                    job_id,
                ),
            )
            return True

    def update_precache_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        current_stage: str | None = None,
        progress_pct: float | None = None,
        error_code: str | None = None,
        error_detail: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
            if status == "running":
                fields.append("started_at = COALESCE(started_at, ?)")
                params.append(now)
            elif status in ("succeeded", "failed", "cancelled"):
                fields.append("finished_at = ?")
                params.append(now)
        if current_stage is not None:
            fields.append("current_stage = ?")
            params.append(current_stage)
        if progress_pct is not None:
            fields.append("progress_pct = ?")
            params.append(float(progress_pct))
        if error_code is not None:
            fields.append("error_code = ?")
            params.append(error_code)
        if error_detail is not None:
            fields.append("error_detail = ?")
            params.append(error_detail)
        if not fields:
            return self.get_precache_job(job_id)
        params.append(job_id)
        with closing(self._connect()) as conn:
            cur = conn.execute(f"UPDATE precache_jobs SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_precache_job(job_id)

    # ------------------------------------------------------------------
    # 8. train_jobs
    # ------------------------------------------------------------------

    def create_train_job(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO train_jobs (
                    id, display_name, model_id, model_profile_id, backend_id,
                    trainer_image_id, image_digest, dataset_id, train_cache_id,
                    val_cache_id, parent_job_id, init_checkpoint_id, retry_count,
                    target_nodes_json, spec_json, status, current_stage,
                    current_step, total_steps, output_dir, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["display_name"],
                    record["model_id"],
                    record["model_profile_id"],
                    record["backend_id"],
                    record["trainer_image_id"],
                    record["image_digest"],
                    record["dataset_id"],
                    record["train_cache_id"],
                    record.get("val_cache_id"),
                    record.get("parent_job_id"),
                    record.get("init_checkpoint_id"),
                    int(record.get("retry_count", 0)),
                    json.dumps(record["target_nodes"], ensure_ascii=False),
                    json.dumps(record["spec"], ensure_ascii=False),
                    record.get("status", "queued"),
                    record.get("current_stage", "T_QUEUED"),
                    0,
                    int(record.get("total_steps", 0)),
                    record["output_dir"],
                    now,
                ),
            )
            conn.commit()
        return self.get_train_job(record["id"])  # type: ignore[return-value]

    def get_train_job(self, job_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM train_jobs WHERE id = ?", (job_id,)).fetchone()
        return _decode_json_fields(row, ("target_nodes_json", "spec_json")) if row else None

    def list_train_jobs(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM train_jobs ORDER BY created_at DESC").fetchall()
        return [_decode_json_fields(r, ("target_nodes_json", "spec_json")) for r in rows]

    # Keep status queries independent of the full spec (including callback credentials)
    # and avoid loading host paths, node names or unstructured agent errors.
    _TRAIN_STATUS_SQL = """
        SELECT id, display_name, status, current_stage, current_step, total_steps,
               CASE WHEN total_steps > 0 THEN
                    ROUND(MIN(100, MAX(0, 100.0 * current_step / total_steps)), 2)
               END AS progress_pct,
               latest_loss, latest_resume_step, retry_count, error_code,
               created_at, started_at, finished_at
        FROM train_jobs
    """

    def list_train_job_summaries(
        self, *, status: str | None, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], int]:
        where = " WHERE status = ?" if status is not None else ""
        params = (status,) if status is not None else ()
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            total = conn.execute("SELECT COUNT(*) FROM train_jobs" + where, params).fetchone()[0]
            rows = conn.execute(
                self._TRAIN_STATUS_SQL + where + " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows], total

    def get_train_job_status(self, job_id: str, *, metric_limit: int) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            job = conn.execute(self._TRAIN_STATUS_SQL + " WHERE id = ?", (job_id,)).fetchone()
            if job is None:
                return None
            metrics = conn.execute(
                """SELECT step, epoch, loss, ema_loss, lr, step_time_sec, samples_per_sec, recorded_at
                   FROM train_metrics WHERE job_id = ? ORDER BY step DESC LIMIT ?""",
                (job_id, metric_limit),
            ).fetchall()
        return {"job": dict(job), "metrics": [dict(point) for point in reversed(metrics)]}

    def update_train_job(
        self,
        job_id: str,
        *,
        status: str | None = None,
        current_stage: str | None = None,
        current_step: int | None = None,
        total_steps: int | None = None,
        latest_loss: float | None = None,
        latest_resume_state_dir: str | None = None,
        latest_resume_step: int | None = None,
        retry_count: int | None = None,
        error_code: str | None = None,
        error_detail: str | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        fields: list[str] = []
        params: list[Any] = []
        if status is not None:
            fields.append("status = ?")
            params.append(status)
            if status == "running":
                fields.append("started_at = COALESCE(started_at, ?)")
                params.append(now)
            elif status in ("succeeded", "failed", "cancelled"):
                fields.append("finished_at = ?")
                params.append(now)
        if current_stage is not None:
            fields.append("current_stage = ?")
            params.append(current_stage)
        if current_step is not None:
            fields.append("current_step = ?")
            params.append(int(current_step))
        if total_steps is not None:
            fields.append("total_steps = ?")
            params.append(int(total_steps))
        if latest_loss is not None:
            fields.append("latest_loss = ?")
            params.append(float(latest_loss))
        if latest_resume_state_dir is not None:
            fields.append("latest_resume_state_dir = ?")
            params.append(latest_resume_state_dir)
        if latest_resume_step is not None:
            fields.append("latest_resume_step = ?")
            params.append(int(latest_resume_step))
        if retry_count is not None:
            fields.append("retry_count = ?")
            params.append(int(retry_count))
        if error_code is not None:
            fields.append("error_code = ?")
            params.append(error_code)
        if error_detail is not None:
            fields.append("error_detail = ?")
            params.append(error_detail)
        if not fields:
            return self.get_train_job(job_id)
        params.append(job_id)
        with closing(self._connect()) as conn:
            cur = conn.execute(f"UPDATE train_jobs SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_train_job(job_id)

    def delete_train_job(self, job_id: str) -> bool:
        """Delete a train job and its dependent metrics, checkpoints, samples, callback logs, and linked lora_assets."""
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM training_callback_events WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM lora_assets WHERE source_job_id = ?", (job_id,))
            cur = conn.execute("DELETE FROM train_jobs WHERE id = ?", (job_id,))
            conn.commit()
            self.train_sources.forget_owner(job_id)
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # 9. train_metrics
    # ------------------------------------------------------------------

    def upsert_train_metrics(self, job_id: str, points: list[dict[str, Any]], total_steps: int | None = None) -> None:
        if not points:
            return
        with closing(self._connect()) as conn:
            for pt in points:
                ema_val = float(pt["ema_loss"]) if pt.get("ema_loss") is not None else None
                conn.execute(
                    """
                    INSERT INTO train_metrics (
                        job_id, step, epoch, loss, ema_loss, lr, step_time_sec, samples_per_sec, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, step) DO UPDATE SET
                        epoch = excluded.epoch,
                        loss = excluded.loss,
                        ema_loss = excluded.ema_loss,
                        lr = excluded.lr,
                        step_time_sec = excluded.step_time_sec,
                        samples_per_sec = excluded.samples_per_sec,
                        recorded_at = excluded.recorded_at
                    """,
                    (
                        job_id,
                        int(pt["step"]),
                        float(pt["epoch"]),
                        float(pt["loss"]),
                        ema_val,
                        float(pt["lr"]),
                        pt.get("step_time_sec"),
                        pt.get("samples_per_sec"),
                        str(pt.get("ts") or utc_now_iso()),
                    ),
                )
            last = points[-1]
            display_loss = float(last["ema_loss"]) if last.get("ema_loss") is not None else float(last["loss"])
            if total_steps is not None and total_steps > 0:
                conn.execute(
                    "UPDATE train_jobs SET current_step = ?, total_steps = ?, latest_loss = ? WHERE id = ?",
                    (int(last["step"]), int(total_steps), display_loss, job_id),
                )
            else:
                conn.execute(
                    "UPDATE train_jobs SET current_step = ?, latest_loss = ? WHERE id = ?",
                    (int(last["step"]), display_loss, job_id),
                )
            conn.commit()

    def list_train_metrics(self, job_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM train_metrics WHERE job_id = ? ORDER BY step ASC", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def prune_job_tail_after_step(self, job_id: str, resume_step: int) -> None:
        """Remove crash tail records > resume_step before in-place exact_state resume."""
        with closing(self._connect()) as conn:
            conn.execute("DELETE FROM train_metrics WHERE job_id = ? AND step > ?", (job_id, resume_step))
            removed = conn.execute(
                "SELECT id FROM lora_samples WHERE job_id = ? AND step > ?", (job_id, resume_step)
            ).fetchall()
            conn.execute("DELETE FROM lora_samples WHERE job_id = ? AND step > ?", (job_id, resume_step))
            conn.execute("DELETE FROM lora_checkpoints WHERE job_id = ? AND step > ?", (job_id, resume_step))
            conn.execute("UPDATE train_jobs SET current_step = ? WHERE id = ?", (resume_step, job_id))
            conn.commit()
            for row in removed:
                self.train_sources.forget(row["id"])

    # ------------------------------------------------------------------
    # 10. lora_checkpoints
    # ------------------------------------------------------------------

    def upsert_checkpoint(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        step = int(payload["step"])
        with closing(self._connect()) as conn:
            existing = conn.execute(
                "SELECT id FROM lora_checkpoints WHERE job_id = ? AND step = ?", (job_id, step)
            ).fetchone()
            ckpt_id = existing["id"] if existing else (payload.get("id") or f"ckpt_{job_id}_s{step}")
            conn.execute(
                """
                INSERT INTO lora_checkpoints (
                    id, job_id, step, epoch, loss, file_path, file_size_bytes,
                    sha256, is_final, is_pruned, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                ON CONFLICT(job_id, step) DO UPDATE SET
                    epoch = excluded.epoch,
                    loss = excluded.loss,
                    file_path = excluded.file_path,
                    file_size_bytes = excluded.file_size_bytes,
                    sha256 = excluded.sha256,
                    is_final = excluded.is_final,
                    is_pruned = 0
                """,
                (
                    ckpt_id,
                    job_id,
                    step,
                    float(payload.get("epoch", 0.0)),
                    payload.get("loss"),
                    str(payload["file_path"]),
                    int(payload.get("file_size_bytes", 0)),
                    str(payload.get("sha256", "")),
                    1 if payload.get("is_final") else 0,
                    now,
                ),
            )
            conn.commit()
        return self.get_checkpoint(ckpt_id)  # type: ignore[return-value]

    def get_checkpoint(self, checkpoint_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM lora_checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
        return dict(row) if row else None

    def list_checkpoints(self, job_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM lora_checkpoints WHERE job_id = ? ORDER BY step ASC", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_checkpoints_pruned(self, checkpoint_ids: list[str]) -> int:
        if not checkpoint_ids:
            return 0
        placeholders = ",".join("?" for _ in checkpoint_ids)
        with closing(self._connect()) as conn:
            cur = conn.execute(
                f"UPDATE lora_checkpoints SET is_pruned = 1 WHERE id IN ({placeholders})",
                checkpoint_ids,
            )
            conn.commit()
            return cur.rowcount

    # ------------------------------------------------------------------
    # 11. lora_samples
    # ------------------------------------------------------------------

    def upsert_samples(self, job_id: str, step: int, images: list[dict[str, Any]], checkpoint_id: str | None = None) -> list[dict[str, Any]]:
        now = utc_now_iso()
        changed = []
        with closing(self._connect()) as conn:
            if checkpoint_id is None:
                row = conn.execute(
                    "SELECT id FROM lora_checkpoints WHERE job_id = ? AND step = ?", (job_id, step)
                ).fetchone()
                if row:
                    checkpoint_id = row["id"]
            for img in images:
                pidx = int(img["prompt_index"])
                sample_id = f"smp_{job_id}_s{step}_p{pidx}"
                changed.append(sample_id)
                conn.execute(
                    """
                    INSERT INTO lora_samples (
                        id, job_id, checkpoint_id, step, prompt_index, prompt_text,
                        seed, steps, cfg_scale, width, height, image_path, thumb_path,
                        file_sha256, file_size_bytes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, step, prompt_index) DO UPDATE SET
                        checkpoint_id = excluded.checkpoint_id,
                        prompt_text = excluded.prompt_text,
                        image_path = excluded.image_path,
                        thumb_path = excluded.thumb_path,
                        file_sha256 = excluded.file_sha256,
                        file_size_bytes = excluded.file_size_bytes
                    """,
                    (
                        sample_id,
                        job_id,
                        checkpoint_id,
                        step,
                        pidx,
                        str(img.get("prompt_text", "")),
                        int(img.get("seed", 42)),
                        int(img.get("steps", 6)),
                        float(img.get("cfg_scale", 1.0)),
                        int(img.get("width", 1920)),
                        int(img.get("height", 1088)),
                        str(img["image_path"]),
                        img.get("thumb_path"),
                        *sample_file_info(img),
                        now,
                    ),
                )
            conn.commit()
        for sample_id in changed:
            self.train_sources.forget(sample_id)
        return self.list_samples(job_id)

    def list_samples(self, job_id: str) -> list[dict[str, Any]]:
        generation = self.train_sources.generation
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM lora_samples WHERE job_id = ? ORDER BY step ASC, prompt_index ASC", (job_id,)
            ).fetchall()
        samples = [dict(r) for r in rows]
        # The matrix shows the latest steps on the first page.
        for sample in samples[-self.train_sources.capacity:]:
            self.train_sources.remember(sample["id"], train_source(sample), generation)
        return samples

    def get_sample(self, sample_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM lora_samples WHERE id = ?", (sample_id,)).fetchone()
        return dict(row) if row else None

    # ------------------------------------------------------------------
    # 12. lora_assets
    # ------------------------------------------------------------------

    def create_lora_asset(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO lora_assets (
                    id, name, version, trigger_word, base_model_id, model_profile_id,
                    source_job_id, source_checkpoint_id, dataset_id, rank, alpha,
                    recommended_weight, file_path, comfyui_link_path, file_size_bytes,
                    sha256, cover_sample_id, tags_json, notes, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["name"],
                    record.get("version", "v1"),
                    record.get("trigger_word", ""),
                    record["base_model_id"],
                    record["model_profile_id"],
                    record.get("source_job_id"),
                    record.get("source_checkpoint_id"),
                    record.get("dataset_id"),
                    int(record["rank"]),
                    float(record["alpha"]),
                    float(record.get("recommended_weight", 0.85)),
                    record["file_path"],
                    record.get("comfyui_link_path"),
                    int(record["file_size_bytes"]),
                    record["sha256"],
                    record.get("cover_sample_id"),
                    json.dumps(record.get("tags", []), ensure_ascii=False),
                    record.get("notes", ""),
                    record.get("status", "active"),
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_lora_asset(record["id"])  # type: ignore[return-value]

    def list_lora_assets(self, status: str | None = None) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM lora_assets WHERE status = ? ORDER BY created_at DESC", (status,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM lora_assets ORDER BY created_at DESC").fetchall()
        return [_decode_json_fields(r, ("tags_json",)) for r in rows]

    def get_lora_asset(self, asset_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM lora_assets WHERE id = ?", (asset_id,)).fetchone()
        return _decode_json_fields(row, ("tags_json",)) if row else None

    def list_lora_assets_by_job(self, job_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM lora_assets WHERE source_job_id = ? ORDER BY created_at DESC",
                (job_id,),
            ).fetchall()
        return [_decode_json_fields(r, ("tags_json",)) for r in rows]

    def delete_lora_asset(self, asset_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM lora_assets WHERE id = ?", (asset_id,))
            conn.commit()
            return cur.rowcount > 0

    def update_lora_asset(self, asset_id: str, updates: dict[str, Any]) -> dict[str, Any] | None:
        allowed = {
            "name",
            "version",
            "trigger_word",
            "recommended_weight",
            "comfyui_link_path",
            "cover_sample_id",
            "notes",
            "status",
        }
        fields: list[str] = []
        params: list[Any] = []
        for k, v in updates.items():
            if k == "tags":
                fields.append("tags_json = ?")
                params.append(json.dumps(v, ensure_ascii=False))
            elif k in allowed:
                fields.append(f"{k} = ?")
                params.append(v)
        if not fields:
            return self.get_lora_asset(asset_id)
        fields.append("updated_at = ?")
        params.append(utc_now_iso())
        params.append(asset_id)
        with closing(self._connect()) as conn:
            cur = conn.execute(f"UPDATE lora_assets SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get_lora_asset(asset_id)

    # ------------------------------------------------------------------
    # Idempotent callback deduplication
    # ------------------------------------------------------------------

    def record_callback_event(self, job_id: str, run_token: str, seq: int, event_type: str) -> bool:
        """Return True if newly recorded, False if duplicate (idempotent)."""
        with closing(self._connect()) as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO training_callback_events (job_id, run_token, seq, event_type, received_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (job_id, run_token, int(seq), event_type, utc_now_iso()),
                )
                conn.commit()
                return True
            except sqlite3.IntegrityError:
                return False
