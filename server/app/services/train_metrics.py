from __future__ import annotations

from typing import Any

from ..utils.time import utc_now_iso
from .base_service import TrainingTableService


class TrainMetricService(TrainingTableService):
    def upsert(self, job_id: str, points: list[dict[str, Any]], total_steps: int | None = None) -> None:
        if not points:
            return
        with self.training._connect() as conn:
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
            # An exact validation request can arrive before an earlier batch of metrics.
            conn.execute("""
                UPDATE train_jobs SET
                    current_step=CASE WHEN json_extract(spec_json,'$.validation.parallel_generation')
                                      THEN max(current_step,:step) ELSE :step END,
                    total_steps=coalesce(:total,total_steps), latest_loss=:loss WHERE id=:job
            """, {"step": int(last["step"]), "total": int(total_steps) if total_steps and total_steps > 0 else None,
                  "loss": display_loss, "job": job_id})
            conn.commit()

    def list(self, job_id: str) -> list[dict[str, Any]]:
        with self.training._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM train_metrics WHERE job_id = ? ORDER BY step ASC", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def prune_job_tail_after_step(self, job_id: str, resume_step: int) -> None:
        """Remove crash tail records > resume_step before in-place exact_state resume."""
        with self.training.resource_lock, self.training._connect() as conn:
            self.training.lora_checkpoints.check_protection(job_id, resume_step)
            conn.execute("DELETE FROM train_metrics WHERE job_id = ? AND step > ?", (job_id, resume_step))
            removed = conn.execute(
                "SELECT id FROM lora_samples WHERE job_id = ? AND step > ?", (job_id, resume_step)
            ).fetchall()
            conn.execute("DELETE FROM lora_samples WHERE job_id = ? AND step > ?", (job_id, resume_step))
            conn.execute("DELETE FROM lora_checkpoints WHERE job_id = ? AND step > ?", (job_id, resume_step))
            conn.execute("UPDATE train_jobs SET current_step = ? WHERE id = ?", (resume_step, job_id))
            conn.commit()
            for row in removed:
                self.training.train_sources.forget(row["id"])
