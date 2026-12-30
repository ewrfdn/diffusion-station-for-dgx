from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

from ..utils.errors import ServiceError
from ..utils.paths import is_link
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService
from .image_profiles import DPO_PROFILES, VERSIONED_PROFILES


def checkpoint_file(work_root: Path, checkpoint: dict[str, Any]) -> Path:
    """Only use the file belonging to this training job and step."""
    job_id, step = checkpoint["job_id"], checkpoint["step"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job_id) or step < 0:
        raise ServiceError(409, "无效的 Checkpoint 归属")
    expected = work_root.resolve() / "jobs" / job_id / "checkpoints" / f"step_{step:06d}.safetensors"
    if Path(checkpoint["file_path"]) != expected or expected.resolve() != expected or is_link(expected):
        raise ServiceError(409, "Checkpoint 文件路径与任务或步数不一致")
    return expected


def checkpoint_parameters(job: dict[str, Any]) -> tuple[int, float]:
    cfg = (job.get("spec") or {}).get("lora") or {}
    try:
        rank, alpha = int(cfg.get("rank", 64)), float(cfg.get("alpha", 32.0))
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise ServiceError(409, "所选 Checkpoint 的训练参数无效") from exc
    if rank < 1 or not math.isfinite(alpha) or alpha <= 0:
        raise ServiceError(409, "所选 Checkpoint 的训练参数无效")
    return rank, alpha


class LoraCheckpointService(TrainingTableService):
    def evaluation_sources(self, work_root: Path, checkpoint_id: str | None = None,
                           *, dpo_model_id: str | None = None) -> list[dict[str, Any]]:
        """List intact files without hashing every checkpoint when the dialog opens."""
        sql = """
            SELECT c.id, c.job_id, c.step, c.file_path, c.file_size_bytes, c.sha256, c.is_final, c.created_at,
                   j.display_name AS job_name, j.model_id AS base_model_id, j.model_profile_id,
                   d.trigger_word,coalesce(json_extract(j.spec_json,'$.training.objective'),'sft') AS objective
            FROM lora_checkpoints c
            JOIN train_jobs j ON j.id = c.job_id
            JOIN local_models m ON m.id = j.model_id AND m.model_profile_id = j.model_profile_id
            JOIN exported_datasets d ON d.id = j.dataset_id
            WHERE c.is_pruned = 0 AND c.file_size_bytes > 0 AND length(c.sha256) = 64
              AND c.sha256 NOT GLOB '*[^0-9a-f]*'
              AND j.backend_id = 'diffsynth_studio'
        """
        args = []
        if dpo_model_id is not None:
            sql += """ AND j.model_id=? AND j.model_profile_id IN (?,?)
                       AND coalesce(json_extract(j.spec_json,'$.training.objective'),'sft') IN ('sft','flow_dpo')
                       AND json_extract(j.spec_json,'$.lora.layer_range') IS NULL
                       AND coalesce(json_extract(j.spec_json,'$.model_revision_sha256'),m.revision_sha256)
                           = m.revision_sha256"""
            args.extend((dpo_model_id, *DPO_PROFILES))
        if checkpoint_id is not None:
            sql += " AND c.id = ?"
            args.append(checkpoint_id)
        sql += " ORDER BY j.created_at DESC, j.id, c.step DESC"
        with self.training._connect() as conn:
            rows = conn.execute(sql, args).fetchall()
        sources = []
        for row in rows:
            source = dict(row)
            try:
                path = checkpoint_file(work_root, source)
                if path.is_file() and path.stat().st_size == source["file_size_bytes"]:
                    sources.append(source)
            except (OSError, RuntimeError, ServiceError):
                # A stale entry must not hide the other jobs' usable checkpoints.
                continue
        return sources

    def published_steps(self, job_id: str | None = None) -> list[tuple[str, int]]:
        query = "SELECT job_id,step FROM lora_checkpoints WHERE published_once=1"
        if job_id is not None:
            query += " AND job_id=?"
        with self.training._connect() as conn:
            rows = conn.execute(query, (job_id,) if job_id is not None else ())
            return [(row["job_id"], row["step"]) for row in rows]

    def in_use(self, job_id: str, *, after_step: int | None = None, pruning: bool = False) -> set[str]:
        """Protect evaluation, DPO and queued versioned initialization inputs from removal."""
        source = (job_id, -1 if after_step is None else after_step)
        with self.training._connect() as conn:
            rows = conn.execute(
                """SELECT json_extract(asset_snapshot_json, '$.source_checkpoint_id')
                   FROM lora_eval_runs
                   WHERE status IN ('queued','running')
                     AND json_extract(asset_snapshot_json, '$.source_type') = 'checkpoint'
                     AND json_extract(asset_snapshot_json, '$.source_job_id') = ?
                     AND json_extract(asset_snapshot_json, '$.step') > ?
                   UNION
                   SELECT c.id FROM lora_checkpoints c JOIN train_jobs j
                     ON c.id=json_extract(j.spec_json, '$.preference.reference_checkpoint_id')
                   WHERE c.job_id=? AND c.step>?
                   UNION
                   SELECT c.id FROM lora_checkpoints c JOIN train_jobs j ON c.id=j.init_checkpoint_id
                   WHERE c.job_id=? AND c.step>? AND j.model_profile_id IN (?,?) AND j.status IN ('queued','running')
                     AND (j.id<>c.job_id OR ?)""",
                (*source, *source, *source, *VERSIONED_PROFILES, pruning),
            )
            return {row[0] for row in rows}

    def check_protection(self, job_id: str, resume_step: int | None = None) -> None:
        """Check under resource_lock before a caller removes files or clears a training job."""
        with self.training._connect() as conn:
            last = conn.execute(
                "SELECT MAX(step) FROM lora_checkpoints WHERE job_id=? AND published_once=1", (job_id,)
            ).fetchone()[0]
        if last is not None and (resume_step is None or last > resume_step):
            raise ServiceError(409, f"操作涉及已发布的 Checkpoint，无法删除或覆盖（Step {last}）")
        if self.in_use(job_id, after_step=resume_step):
            raise ServiceError(409, "评测或训练任务正在引用该 Checkpoint，无法删除或覆盖")

    def upsert(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        step = int(payload["step"])
        with self.training.resource_lock, self.training._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM lora_checkpoints WHERE job_id = ? AND step = ?", (job_id, step)
            ).fetchone()
            if existing and (existing["published_once"] or existing["id"] in self.in_use(job_id)):
                # Agent restart/resume replays the checkpoint manifest, including protected steps.
                if (existing["file_path"] == str(payload["file_path"])
                        and existing["sha256"] == payload.get("sha256")
                        and existing["file_size_bytes"] == payload.get("file_size_bytes")):
                    return dict(existing)
                if not existing["published_once"]:
                    raise ServiceError(409, "评测或训练任务正在引用该 Checkpoint，无法覆盖")
                raise ServiceError(409, f"操作涉及已发布的 Checkpoint，无法删除或覆盖（Step {step}）")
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
        return self.get(ckpt_id)  # type: ignore[return-value]

    def get(self, checkpoint_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute("SELECT * FROM lora_checkpoints WHERE id = ?", (checkpoint_id,)).fetchone()
        return dict(row) if row else None

    def list(self, job_id: str) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM lora_checkpoints WHERE job_id = ? ORDER BY step ASC", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def mark_pruned(self, checkpoint_ids: list[str]) -> int:
        if not checkpoint_ids:
            return 0
        placeholders = ",".join("?" for _ in checkpoint_ids)
        with self.training.resource_lock, self.training._connect() as conn:
            cur = conn.execute(
                f"""UPDATE lora_checkpoints SET is_pruned = 1 WHERE published_once=0 AND id IN ({placeholders})
                    AND NOT EXISTS (SELECT 1 FROM train_jobs j WHERE
                        json_extract(j.spec_json, '$.preference.reference_checkpoint_id')=lora_checkpoints.id
                        OR (j.init_checkpoint_id=lora_checkpoints.id AND j.model_profile_id IN (?,?)
                            AND j.status IN ('queued','running')))""",
                [*checkpoint_ids, *VERSIONED_PROFILES],
            )
            conn.commit()
            return cur.rowcount
