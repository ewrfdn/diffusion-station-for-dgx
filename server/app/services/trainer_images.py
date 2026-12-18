from __future__ import annotations

import json
from typing import Any

from ..utils.ids import make_id
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService


class TrainerImageService(TrainingTableService):
    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        img_id = record.get("id") or make_id("img")
        is_default = 1 if record.get("is_default") else 0
        with self.training._connect() as conn:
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
        return self.get(img_id)  # type: ignore[return-value]

    def list(
        self, backend_id: str | None = None, *, include_deleted: bool = False
    ) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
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
        return [decode_json_fields(r, ("synced_nodes_json",)) for r in rows]

    def get(self, image_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute("SELECT * FROM trainer_images WHERE id = ?", (image_id,)).fetchone()
        return decode_json_fields(row, ("synced_nodes_json",)) if row else None

    def get_default(self, backend_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM trainer_images
                WHERE backend_id = ? AND status = 'active' AND deleted_at IS NULL
                ORDER BY is_default DESC, created_at DESC LIMIT 1
                """,
                (backend_id,),
            ).fetchone()
        return decode_json_fields(row, ("synced_nodes_json",)) if row else None

    def set_default(self, image_id: str) -> dict[str, Any] | None:
        existing = self.get(image_id)
        if not existing or existing.get("deleted_at"):
            return None
        now = utc_now_iso()
        with self.training._connect() as conn:
            conn.execute(
                "UPDATE trainer_images SET is_default = 0, updated_at = ? WHERE backend_id = ?",
                (now, existing["backend_id"]),
            )
            conn.execute(
                "UPDATE trainer_images SET is_default = 1, status = 'active', updated_at = ? WHERE id = ? AND deleted_at IS NULL",
                (now, image_id),
            )
            conn.commit()
        return self.get(image_id)

    def update_status(self, image_id: str, status: str) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.training._connect() as conn:
            cur = conn.execute(
                "UPDATE trainer_images SET status = ?, is_default = CASE WHEN ? = 'deprecated' THEN 0 ELSE is_default END, updated_at = ? WHERE id = ? AND deleted_at IS NULL",
                (status, status, now, image_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get(image_id)

    def count_active_jobs(self, image_id: str) -> tuple[int, int]:
        with self.training._connect() as conn:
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

    def count_others_with_digest(self, image_digest: str, exclude_image_id: str) -> int:
        if not image_digest:
            return 0
        with self.training._connect() as conn:
            return int(
                conn.execute(
                    "SELECT COUNT(*) FROM trainer_images WHERE image_digest = ? AND id != ? AND deleted_at IS NULL",
                    (image_digest, exclude_image_id),
                ).fetchone()[0]
            )

    def delete(self, image_id: str) -> str:
        """Hard-delete unreferenced image, or soft-archive if historical jobs reference it via FK.

        Returns `'deleted'` or `'archived'`.
        """
        now = utc_now_iso()
        with self.training._connect() as conn:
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
