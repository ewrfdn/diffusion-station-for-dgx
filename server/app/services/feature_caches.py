from __future__ import annotations

import json
from typing import Any

from ..utils.errors import ServiceError
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService


class FeatureCacheService(TrainingTableService):
    _WITH_PURPOSE = "c.*, (SELECT purpose FROM exported_datasets WHERE id=c.dataset_id) AS dataset_purpose"

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self.training._connect() as conn:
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
        return self.get(record["id"])  # type: ignore[return-value]

    def get(self, cache_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute(f"SELECT {self._WITH_PURPOSE} FROM feature_caches c WHERE c.id = ?", (cache_id,)).fetchone()
        return decode_json_fields(row, ("prompts_snapshot_json", "synced_nodes_json")) if row else None

    def get_by_key(self, cache_key: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute(
                f"SELECT {self._WITH_PURPOSE} FROM feature_caches c WHERE c.cache_key = ?", (cache_key,)
            ).fetchone()
        return decode_json_fields(row, ("prompts_snapshot_json", "synced_nodes_json")) if row else None

    def list(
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
        with self.training._connect() as conn:
            rows = conn.execute(
                f"""SELECT {self._WITH_PURPOSE},
                           (SELECT json_extract(e.encoder_config_json, '$.image_digest')
                            FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING(encoding_key)
                            WHERE i.feature_cache_id=c.id LIMIT 1) AS encoder_image_digest
                    FROM feature_caches c {where} ORDER BY created_at DESC""",
                params,
            ).fetchall()
        return [decode_json_fields(r, ("prompts_snapshot_json", "synced_nodes_json")) for r in rows]

    def count_active_jobs(self, cache_id: str) -> tuple[int, int]:
        with self.training._connect() as conn:
            p_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM precache_jobs WHERE feature_cache_id = ? AND status IN ('queued', 'running', 'pausing')",
                (cache_id,),
            ).fetchone()
            t_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE (train_cache_id = ? OR val_cache_id = ?) AND status IN ('queued', 'running')",
                (cache_id, cache_id),
            ).fetchone()
        return int(p_row["cnt"]), int(t_row["cnt"])

    def count_train_jobs(self, cache_id: str) -> int:
        with self.training._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE train_cache_id = ? OR val_cache_id = ?",
                (cache_id, cache_id),
            ).fetchone()
        return int(row["cnt"])

    def delete(self, cache_id: str) -> str:
        """Hard-delete unreferenced cache; otherwise mark evicted to preserve historical train_jobs."""
        now = utc_now_iso()
        with self.training._connect() as conn:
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

    def update_status(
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
        with self.training._connect() as conn:
            cur = conn.execute(f"UPDATE feature_caches SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get(cache_id)

    def touch(self, cache_id: str) -> None:
        now = utc_now_iso()
        with self.training._connect() as conn:
            conn.execute("UPDATE feature_caches SET last_used_at = ?, updated_at = ? WHERE id = ?", (now, now, cache_id))
            conn.commit()
