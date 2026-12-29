from __future__ import annotations

import json
import sqlite3
from typing import Any

from ..utils.errors import ServiceError
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService
from .train_metrics import decode_metric


def _check_dpo_binding(conn: sqlite3.Connection, record: dict[str, Any]) -> None:
    """Recheck immutable inputs under the same write lock as the job insert."""
    spec = record["spec"]
    binding = spec.get("preference")
    required = {
        "reference_checkpoint_id", "reference_sha256", "reference_source_path", "cache_key", "dataset_manifest_sha256",
        "version_id", "group_id", "pair_count", "pairs_sha256", "archive_sha256",
    }
    masked = isinstance(binding, dict) and "mask_count" in binding
    if masked:
        required.update(("mask_count", "masks_sha256"))
    if masked != ("dpo_mask_ratio" in spec.get("training", {})):
        raise ServiceError(409, "Mask DPO 局部权重与配对版本不一致")
    if (not isinstance(binding, dict) or set(binding) != required or not record.get("parent_job_id")
            or spec.get("dataset_id") != record["dataset_id"] or spec.get("train_cache_id") != record["train_cache_id"]
            or spec.get("init_checkpoint_id") != binding.get("reference_checkpoint_id")
            or record.get("init_checkpoint_id") != binding.get("reference_checkpoint_id")
            or spec.get("init_checkpoint_sha256") != binding.get("reference_sha256")
            or spec.get("init_checkpoint_source_path") != binding.get("reference_source_path")):
        raise ServiceError(409, "DPO 起步配置与冻结参考不一致")
    offline = masked or str(binding["group_id"]).startswith("rd_")
    versions = "preference_versions"
    mask_check = ""
    if offline:
        versions = """(SELECT id,dataset_id,model_id,export_type,item_count AS pair_count,
                       json_extract(metadata_json,'$.group_id') AS group_id,
                       json_extract(metadata_json,'$.pairs_sha256') AS pairs_sha256,
                       json_extract(metadata_json,'$.archive_sha256') AS archive_sha256,
                       json_extract(metadata_json,'$.mask_count') AS mask_count,
                       json_extract(metadata_json,'$.masks_sha256') AS masks_sha256 FROM rl_export_versions)"""
        mask_check = " AND p.model_id=f.model_id AND " + (
            "p.export_type='mask_dpo' AND p.mask_count=:mask_count AND p.masks_sha256=:masks_sha256"
            if masked else "p.export_type='flow_dpo' AND p.mask_count IS NULL"
        )
    match = conn.execute(
        f"""SELECT 1 FROM feature_caches f JOIN exported_datasets d ON d.id=f.dataset_id
           JOIN {versions} p ON p.dataset_id=d.id {mask_check}
           JOIN lora_checkpoints c ON c.id=:reference_checkpoint_id AND c.job_id=:parent_job_id
           WHERE f.id=:train_cache_id AND f.cache_key=:cache_key AND f.status='ready' AND f.model_id=:model_id
             AND f.cache_type='train_feature' AND f.item_count=2*p.pair_count
             AND d.id=:dataset_id AND d.purpose='preference' AND d.manifest_sha256=:dataset_manifest_sha256
             AND p.id=:version_id AND p.group_id=:group_id AND p.pair_count=:pair_count
             AND p.pairs_sha256=:pairs_sha256 AND p.archive_sha256=:archive_sha256
             AND c.is_pruned=0 AND c.sha256=:reference_sha256 AND c.file_path=:reference_source_path""",
        {**binding, **record},
    ).fetchone()
    if not match:
        raise ServiceError(409, "DPO 训练所需的版本、缓存或参考权重已变化")


class TrainJobService(TrainingTableService):
    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self.training._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            spec = record["spec"]
            objective = spec.get("training", {}).get("objective", "sft")
            if objective == "flow_dpo":
                _check_dpo_binding(conn, record)
            elif objective != "sft" or spec.get("preference") or conn.execute(
                """SELECT 1 FROM exported_datasets WHERE purpose='preference'
                   AND (id=? OR id=(SELECT dataset_id FROM feature_caches WHERE id=?))""",
                (record["dataset_id"], record["train_cache_id"]),
            ).fetchone():
                raise ServiceError(409, "RL 数据集含有劣选图，不能用于普通 LoRA 训练")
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
        return self.get(record["id"])  # type: ignore[return-value]

    _JOB_WITH_PROTECTION = """
        SELECT j.*, (SELECT MAX(c.step) FROM lora_checkpoints c
                     WHERE c.job_id=j.id AND c.published_once=1) AS last_published_step
        FROM train_jobs j
    """

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute(self._JOB_WITH_PROTECTION + " WHERE j.id = ?", (job_id,)).fetchone()
        return decode_json_fields(row, ("target_nodes_json", "spec_json")) if row else None

    # Select the page before accessing metrics. Only group narrow keys and times,
    # not a copy of the job spec for every step. Restarts can leave a stale tail.
    _JOB_LIST = f"""
        WITH page AS (
            SELECT id, current_step FROM train_jobs
            ORDER BY created_at DESC, id DESC LIMIT :limit OFFSET :offset
        ), timing AS (
            SELECT p.id, SUM(m.step_time_sec) AS training_time_sec, AVG(m.step_time_sec) AS avg_step_time_sec
            FROM page p
            LEFT JOIN train_metrics m ON m.job_id = p.id AND m.step BETWEEN 1 AND p.current_step
                AND m.step_time_sec > 0 AND m.step_time_sec < :infinity
            GROUP BY p.id
        )
        SELECT j.*, t.training_time_sec, t.avg_step_time_sec
        FROM timing t JOIN ({_JOB_WITH_PROTECTION}) j ON j.id = t.id
        ORDER BY j.created_at DESC, j.id DESC
    """

    def list_page(self, *, limit: int | None, offset: int) -> dict[str, Any]:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            total, active = conn.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE status IN ('running', 'queued')) FROM train_jobs"
            ).fetchone()
            rows = conn.execute(
                self._JOB_LIST, {"infinity": float("inf"), "limit": limit if limit is not None else -1, "offset": offset}
            ).fetchall()
        return {
            "items": [decode_json_fields(r, ("target_nodes_json", "spec_json")) for r in rows],
            "total": total, "active": active, "offset": offset, "limit": limit,
        }

    def list(self) -> list[dict[str, Any]]:
        return self.list_page(limit=None, offset=0)["items"]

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

    def list_summaries(
        self, *, status: str | None, offset: int, limit: int
    ) -> tuple[list[dict[str, Any]], int]:
        where = " WHERE status = ?" if status is not None else ""
        params = (status,) if status is not None else ()
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            total = conn.execute("SELECT COUNT(*) FROM train_jobs" + where, params).fetchone()[0]
            rows = conn.execute(
                self._TRAIN_STATUS_SQL + where + " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (*params, limit, offset),
            ).fetchall()
        return [dict(row) for row in rows], total

    def get_status(self, job_id: str, *, metric_limit: int) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            conn.execute("BEGIN")
            job = conn.execute(self._TRAIN_STATUS_SQL + " WHERE id = ?", (job_id,)).fetchone()
            if job is None:
                return None
            metrics = conn.execute(
                """SELECT step, epoch, loss, ema_loss, lr, step_time_sec, samples_per_sec, recorded_at, dpo_json
                   FROM train_metrics WHERE job_id = ? ORDER BY step DESC LIMIT ?""",
                (job_id, metric_limit),
            ).fetchall()
        return {"job": dict(job), "metrics": [decode_metric(point) for point in reversed(metrics)]}

    def update(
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
        exact_resume_step: int | None = None,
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
        if exact_resume_step is not None:
            fields.extend([
                ("spec_json=json_set(spec_json,'$.resume_mode','exact_state','$.expected_resume_step',?,"
                 "'$.retry_count',retry_count+1)"),
                "finished_at=NULL", "error_code=NULL", "error_detail=NULL",
            ])
            params.append(exact_resume_step)
        if error_code is not None:
            fields.append("error_code = ?")
            params.append(error_code)
        if error_detail is not None:
            fields.append("error_detail = ?")
            params.append(error_detail)
        if not fields:
            return self.get(job_id)
        params.append(job_id)
        with self.training._connect() as conn:
            cur = conn.execute(f"UPDATE train_jobs SET {', '.join(fields)} WHERE id = ?", params)
            if status in ("failed", "cancelled", "succeeded"):
                # An interrupted round must not leave pending records permanently stuck in history.
                conn.execute("""
                    UPDATE generated_images SET status=?,finished_at=?,error_detail=?
                    WHERE id IN (SELECT generated_image_id FROM train_validation_items WHERE job_id=?)
                      AND status IN ('pending','running')
                """, ("cancelled" if status == "cancelled" else "failed", now,
                      error_detail or "训练结束时未收到该图", job_id))
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get(job_id)

    def restart_validation_training(
        self, job_id: str, *, policy: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """A weights-only execution restarts progress, but retains all published validation versions."""
        with self.training._connect() as db, db:
            if policy is not None:
                # An in-place policy restart never changes the original frozen reference.
                db.execute("""
                    UPDATE train_jobs SET init_checkpoint_id=?, spec_json=json_set(json_remove(spec_json,'$.expected_resume_step'),
                        '$.init_checkpoint_id', ?, '$.init_checkpoint_sha256', ?, '$.init_checkpoint_source_path', ?,
                        '$.resume_mode', 'weights_only', '$.retry_count', retry_count+1)
                    WHERE id=?""", (policy["id"], policy["id"], policy["sha256"], policy["file_path"], job_id))
                db.execute("DELETE FROM train_metrics WHERE job_id=?", (job_id,))
            db.execute("""
                UPDATE train_jobs SET status='queued',current_stage='T_QUEUED',current_step=0,total_steps=0,
                    latest_resume_step=NULL,latest_resume_state_dir=NULL,latest_loss=NULL,
                    started_at=NULL,finished_at=NULL,error_code=NULL,error_detail=NULL,
                    spec_json=json_set(spec_json,'$.validation_base_attempt',retry_count+1),
                    retry_count=retry_count+1
                WHERE id=?""", (job_id,))
        return self.get(job_id)

    def delete(self, job_id: str) -> bool:
        """Delete a train job and its dependent metrics, checkpoints, samples, callback logs, and linked lora_assets."""
        with self.training.resource_lock, self.training._connect() as conn:
            self.training.lora_checkpoints.check_protection(job_id)
            conn.execute("DELETE FROM training_callback_events WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM lora_assets WHERE source_job_id = ?", (job_id,))
            cur = conn.execute("DELETE FROM train_jobs WHERE id = ?", (job_id,))
            conn.commit()
            self.training.train_sources.forget_owner(job_id)
            return cur.rowcount > 0
