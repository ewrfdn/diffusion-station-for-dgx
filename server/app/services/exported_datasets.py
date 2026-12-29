from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

from ..utils.errors import ServiceError
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService


class ExportedDatasetService(TrainingTableService):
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

    def export_sources(
        self, collection_ids: list[str], source_task_ids: list[str], source_dirs: list[str],
    ) -> tuple[list[str], list[sqlite3.Row], str]:
        """Resolve legacy selectors and capture a consistent collection snapshot."""
        selected = dict.fromkeys(collection_ids)
        with self.training._connect() as conn:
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

    def check_sources(self, collection_ids: list[str], revision: str) -> None:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            self._check_dataset_sources(conn, collection_ids, revision)

    def create(
        self,
        record: dict[str, Any],
        *,
        source_revision: str | None = None,
        publish: AbstractContextManager[None] | None = None,
    ) -> dict[str, Any]:
        with self.training._connect() as conn:
            # Avoid holding a writer lock while reading images and writing tar files.
            # Recheck under the lock before making the finished package visible.
            conn.execute("BEGIN IMMEDIATE")
            if source_revision is not None:
                self._check_dataset_sources(conn, record["collection_ids"], source_revision)
            self.insert(conn, record)
            with publish if publish is not None else nullcontext():
                conn.commit()
        return self.get(record["id"])  # type: ignore[return-value]

    @staticmethod
    def insert(conn: sqlite3.Connection, record: dict[str, Any], *, purpose: str = "sft") -> None:
        """Use the caller's transaction so a DPO pool and its first version appear together."""
        conn.execute(
            """INSERT INTO exported_datasets (
                id, display_name, source_task_ids_json, collection_ids_json, trigger_word,
                filter_rules_json, sample_count, shard_count, total_bytes,
                mount_dir, manifest_sha256, created_at, purpose
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record["id"], record["display_name"],
                json.dumps(record.get("source_task_ids", []), ensure_ascii=False),
                json.dumps(record.get("collection_ids", []), ensure_ascii=False),
                record.get("trigger_word", ""),
                json.dumps(record.get("filter_rules", {}), ensure_ascii=False),
                int(record["sample_count"]), int(record["shard_count"]), int(record["total_bytes"]),
                record["mount_dir"], record["manifest_sha256"], utc_now_iso(), purpose,
            ),
        )

    @staticmethod
    def _decode(conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        datasets = [
            decode_json_fields(r, ("source_task_ids_json", "collection_ids_json", "filter_rules_json"))
            for r in rows
        ]
        pools = {d["id"]: d for d in datasets if d["purpose"] == "preference"}
        if pools:
            for dataset in pools.values():
                dataset["preference_versions"] = []
            for version in conn.execute(
                """SELECT v.*, json_extract(r.runtime_json, '$.model_id') AS model_id,
                          json_extract(r.runtime_json, '$.model_revision_sha256') AS model_revision_sha256,
                          CASE WHEN r.lora_weight>0
                               AND coalesce(json_extract(j.spec_json,'$.training.objective'),'sft')='sft'
                          THEN json_extract(r.asset_snapshot_json, '$.source_checkpoint_id')
                          END AS source_checkpoint_id,
                          json_extract(r.asset_snapshot_json, '$.name') AS source_lora_name,
                          (SELECT json_group_array(s.group_id) FROM preference_version_groups s
                           WHERE s.version_id=v.id) AS additional_groups
                   FROM preference_versions v JOIN preference_groups g ON g.id=v.group_id
                   JOIN lora_eval_runs r ON r.id=g.run_id
                   LEFT JOIN train_jobs j ON j.id=json_extract(r.asset_snapshot_json, '$.source_job_id')
                   WHERE v.dataset_id IN (SELECT value FROM json_each(?))
                   ORDER BY v.created_at DESC, v.rowid DESC""", (json.dumps(list(pools)),)
            ):
                item = dict(version)
                additional = json.loads(item.pop("additional_groups"))
                item["group_ids"] = [item["group_id"], *sorted(additional)]
                if additional:
                    item["source_checkpoint_id"] = item["source_lora_name"] = None
                pools[version["dataset_id"]]["preference_versions"].append(item)
            for version in conn.execute(
                """WITH revisions AS (
                     SELECT m.*,
                            coalesce(m.source_collection_id,json_extract(d.filter_rules_json,'$.mask_collection_id'),d.id)
                              AS mask_collection_id,
                            coalesce(json_extract(d.filter_rules_json,'$.rl_version'),
                                     json_extract(d.filter_rules_json,'$.mask_revision'),1) AS mask_revision
                     FROM rl_export_versions m JOIN exported_datasets d ON d.id=m.dataset_id
                   ), heads AS (
                     SELECT *, max(mask_revision) OVER (PARTITION BY mask_collection_id,export_type) AS latest_revision
                     FROM revisions
                   )
                   SELECT * FROM heads WHERE dataset_id IN (SELECT value FROM json_each(?))""",
                (json.dumps(list(pools)),),
            ):
                dataset = pools[version["dataset_id"]]
                item = dict(version)
                item.update(json.loads(item.pop("metadata_json")))
                dataset["mask_count"] = item.get("mask_count", 0)
                dataset["rl_export_type"] = item["export_type"]
                dataset["rl_collection_id"] = item["source_collection_id"]
                item["pair_count"] = item["item_count"]
                dataset["mask_collection_id"] = item.pop("mask_collection_id")
                dataset["mask_revision"] = item.pop("mask_revision")
                dataset["mask_is_latest"] = dataset["mask_revision"] == item.pop("latest_revision")
                dataset["preference_versions"].append({
                    **item, "group_ids": [item["group_id"]], "source_checkpoint_id": None,
                    "source_lora_name": None, "display_name": dataset["display_name"], "created_at": dataset["created_at"],
                })
        return datasets

    def list(self) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            rows = conn.execute("SELECT * FROM exported_datasets ORDER BY created_at DESC").fetchall()
            return self._decode(conn, rows)

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            row = conn.execute("SELECT * FROM exported_datasets WHERE id = ?", (dataset_id,)).fetchone()
            return self._decode(conn, [row])[0] if row else None

    def delete(
        self, dataset_id: str, stage_files: Callable[[dict[str, Any]], AbstractContextManager[None]]
    ) -> None:
        # Serialize the reference checks with cache/job creation. Relying on the
        # existing FK alone would silently cascade into feature_caches.
        with self.training._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM exported_datasets WHERE id = ?", (dataset_id,)).fetchone()
            if row is None:
                raise ServiceError.not_found("导出数据集")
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
            with stage_files(self._decode(conn, [row])[0]):
                if conn.execute("DELETE FROM exported_datasets WHERE id = ?", (dataset_id,)).rowcount != 1:
                    raise ServiceError(409, "数据集已变化，请刷新后重试")
                conn.commit()
