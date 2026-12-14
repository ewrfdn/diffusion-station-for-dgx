from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def make_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"{prefix}_{stamp}_{uuid4().hex[:8]}"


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

CREATE TABLE IF NOT EXISTS precache_jobs (
    id                 TEXT PRIMARY KEY,
    feature_cache_id   TEXT NOT NULL REFERENCES feature_caches(id),
    trainer_image_id   TEXT NOT NULL REFERENCES trainer_images(id),
    image_digest       TEXT NOT NULL,
    target_nodes_json  TEXT NOT NULL,
    status             TEXT NOT NULL CHECK (status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')),
    current_stage      TEXT NOT NULL,
    progress_pct       REAL NOT NULL DEFAULT 0.0,
    error_code         TEXT,
    error_detail       TEXT,
    created_at         TEXT NOT NULL,
    started_at         TEXT,
    finished_at        TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS precache_jobs_active_cache_uidx
    ON precache_jobs (feature_cache_id)
    WHERE status IN ('queued', 'running');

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

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path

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
            metric_cols = {row["name"] for row in conn.execute("PRAGMA table_info(train_metrics)").fetchall()}
            if "ema_loss" not in metric_cols:
                conn.execute("ALTER TABLE train_metrics ADD COLUMN ema_loss REAL")
            image_cols = {row["name"] for row in conn.execute("PRAGMA table_info(trainer_images)").fetchall()}
            if "deleted_at" not in image_cols:
                conn.execute("ALTER TABLE trainer_images ADD COLUMN deleted_at TEXT")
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
                    "SELECT COUNT(*) FROM precache_jobs WHERE trainer_image_id = ? AND status IN ('queued', 'running')",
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

    def create_exported_dataset(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT INTO exported_datasets (
                    id, display_name, source_task_ids_json, trigger_word,
                    filter_rules_json, sample_count, shard_count, total_bytes,
                    mount_dir, manifest_sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["display_name"],
                    json.dumps(record.get("source_task_ids", []), ensure_ascii=False),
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
            conn.commit()
        return self.get_exported_dataset(record["id"])  # type: ignore[return-value]

    def list_exported_datasets(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM exported_datasets ORDER BY created_at DESC").fetchall()
        return [_decode_json_fields(r, ("source_task_ids_json", "filter_rules_json")) for r in rows]

    def get_exported_dataset(self, dataset_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM exported_datasets WHERE id = ?", (dataset_id,)).fetchone()
        return _decode_json_fields(row, ("source_task_ids_json", "filter_rules_json")) if row else None

    # ------------------------------------------------------------------
    # 4 & 5. val_prompt_sets & val_prompt_items
    # ------------------------------------------------------------------

    def create_val_prompt_set(self, name: str, description: str, items: list[dict[str, Any]]) -> dict[str, Any]:
        now = utc_now_iso()
        set_id = make_id("vps")
        with closing(self._connect()) as conn:
            conn.execute(
                "INSERT INTO val_prompt_sets (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
                (set_id, name, description, now, now),
            )
            for idx, item in enumerate(items):
                conn.execute(
                    """
                    INSERT INTO val_prompt_items (
                        id, set_id, sort_order, label, prompt_text, seed, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        make_id("vpi"),
                        set_id,
                        int(item.get("sort_order", idx)),
                        str(item.get("label", "")),
                        str(item["prompt_text"]),
                        int(item.get("seed", 42)),
                        now,
                        now,
                    ),
                )
            conn.commit()
        return self.get_val_prompt_set(set_id)  # type: ignore[return-value]

    def update_val_prompt_set(
        self, set_id: str, name: str, description: str, items: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        if not self.get_val_prompt_set(set_id):
            return None
        now = utc_now_iso()
        with closing(self._connect()) as conn:
            conn.execute(
                "UPDATE val_prompt_sets SET name = ?, description = ?, updated_at = ? WHERE id = ?",
                (name, description, now, set_id),
            )
            conn.execute("DELETE FROM val_prompt_items WHERE set_id = ?", (set_id,))
            for idx, item in enumerate(items):
                conn.execute(
                    """
                    INSERT INTO val_prompt_items (
                        id, set_id, sort_order, label, prompt_text, seed, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        make_id("vpi"),
                        set_id,
                        int(item.get("sort_order", idx)),
                        str(item.get("label", "")),
                        str(item["prompt_text"]),
                        int(item.get("seed", 42)),
                        now,
                        now,
                    ),
                )
            conn.commit()
        return self.get_val_prompt_set(set_id)

    def delete_val_prompt_set(self, set_id: str) -> bool:
        with closing(self._connect()) as conn:
            cur = conn.execute("DELETE FROM val_prompt_sets WHERE id = ?", (set_id,))
            conn.commit()
            return cur.rowcount > 0

    def list_val_prompt_sets(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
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

    def get_val_prompt_set(self, set_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            s = conn.execute("SELECT * FROM val_prompt_sets WHERE id = ?", (set_id,)).fetchone()
            if not s:
                return None
            items = conn.execute(
                "SELECT * FROM val_prompt_items WHERE set_id = ? ORDER BY sort_order ASC", (set_id,)
            ).fetchall()
        d = dict(s)
        d["items"] = [dict(i) for i in items]
        return d

    # ------------------------------------------------------------------
    # 6. feature_caches (unified train_feature + val_prompt)
    # ------------------------------------------------------------------

    def create_feature_cache(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with closing(self._connect()) as conn:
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
                "SELECT COUNT(*) AS cnt FROM precache_jobs WHERE feature_cache_id = ? AND status IN ('queued', 'running')",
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
                    created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    now,
                ),
            )
            conn.commit()
        return self.get_precache_job(record["id"])  # type: ignore[return-value]

    def get_precache_job(self, job_id: str) -> dict[str, Any] | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM precache_jobs WHERE id = ?", (job_id,)).fetchone()
        return _decode_json_fields(row, ("target_nodes_json",)) if row else None

    def list_precache_jobs(self) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT * FROM precache_jobs ORDER BY created_at DESC").fetchall()
        return [_decode_json_fields(r, ("target_nodes_json",)) for r in rows]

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
            conn.execute("DELETE FROM lora_samples WHERE job_id = ? AND step > ?", (job_id, resume_step))
            conn.execute("DELETE FROM lora_checkpoints WHERE job_id = ? AND step > ?", (job_id, resume_step))
            conn.execute("UPDATE train_jobs SET current_step = ? WHERE id = ?", (resume_step, job_id))
            conn.commit()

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
                conn.execute(
                    """
                    INSERT INTO lora_samples (
                        id, job_id, checkpoint_id, step, prompt_index, prompt_text,
                        seed, steps, cfg_scale, width, height, image_path, thumb_path, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, step, prompt_index) DO UPDATE SET
                        checkpoint_id = excluded.checkpoint_id,
                        prompt_text = excluded.prompt_text,
                        image_path = excluded.image_path,
                        thumb_path = excluded.thumb_path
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
                        now,
                    ),
                )
            conn.commit()
        return self.list_samples(job_id)

    def list_samples(self, job_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM lora_samples WHERE job_id = ? ORDER BY step ASC, prompt_index ASC", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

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
