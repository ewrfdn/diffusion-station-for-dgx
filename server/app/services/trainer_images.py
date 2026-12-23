from __future__ import annotations

import json
from typing import Any

from ..utils.errors import ServiceError
from ..utils.ids import make_id
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from . import lora_eval_runs
from .base_service import TrainingTableService


def _repository(ref: str) -> str:
    """Keep registry host (including port) and path. Drop only the tag or digest."""
    name = ref.strip().partition("@")[0]
    return (name.rsplit(":", 1)[0] if ":" in name.rsplit("/", 1)[-1] else name).lower()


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

    def check_deletion(self, image: dict[str, Any]) -> bool:
        """Protect pinned IDs and the last usable copy after a registry migration.

        Return whether another tag in this exact registry/repository shares the manifest.
        The caller holds resource_lock until the Agent and database changes have completed.
        """
        image_id, digest = image["id"], image["image_digest"]
        repository = _repository(image["image_ref"])
        with self.training._connect() as db:
            others = db.execute(
                """SELECT image_ref, status, backend_id, cache_schema_version FROM trainer_images
                   WHERE image_digest=? AND id<>? AND deleted_at IS NULL""", (digest, image_id),
            ).fetchall()
            shared = any(_repository(r["image_ref"]) == repository for r in others)
            # A deprecated record at the old endpoint cannot replace an active encoder
            # or be pulled to restore a historical image on a new node.
            spare = any(
                r["status"] == "active" and r["backend_id"] == image["backend_id"]
                and r["cache_schema_version"] == image["cache_schema_version"]
                and (image["status"] == "deprecated" or _repository(r["image_ref"]) == repository)
                for r in others
            )
            training_ids = {
                row[0] for row in db.execute(
                    """SELECT DISTINCT j.trainer_image_id FROM train_jobs j
                       JOIN trainer_images t ON t.id=j.trainer_image_id
                       WHERE t.image_digest=? AND t.deleted_at IS NULL AND (
                           j.status IN ('queued','running') OR
                           (j.latest_resume_step IS NOT NULL AND coalesce(j.latest_resume_state_dir,'')<>'') OR
                           EXISTS (SELECT 1 FROM lora_checkpoints c WHERE c.job_id=j.id AND c.is_pruned=0)
                       )""", (digest,),
                )
            }
            evaluation_ids = lora_eval_runs.protected_image_ids(db, digest)
            encoder_used = not spare and db.execute(
                """SELECT 1 FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING(encoding_key)
                   JOIN feature_caches c ON c.id=i.feature_cache_id
                   WHERE c.status IN ('building','ready') AND c.backend_id=?
                   AND json_extract(e.encoder_config_json,'$.image_digest')=? LIMIT 1""",
                (image["backend_id"], digest),
            ).fetchone()

        # Reuse the precise resume rules, including failed latest jobs with partial shards.
        cache_ids = {
            j["trainer_image_id"] for j in self.training.precache_jobs.list()
            if j["image_digest"] == digest and (j["status"] in ("queued", "running", "pausing", "paused")
                                               or j["can_resume"])
        }
        for ids, name in ((training_ids, "训练"), (cache_ids, "预缓存"), (evaluation_ids, "评测或批量生成")):
            if image_id in ids:
                raise ServiceError(409, f"正在运行或可恢复的{name}任务依赖此镜像，请保留原登记和本地标签")
            if ids and not spare:
                raise ServiceError(409, f"这是{name}任务所需镜像的最后一个可用版本，请先同步并登记相同摘要的替代标签")
        if encoder_used:
            raise ServiceError(409, "验证词缓存仍依赖此编码镜像，请先同步并登记相同摘要的替代标签")
        return shared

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
