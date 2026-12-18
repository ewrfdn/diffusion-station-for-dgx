from __future__ import annotations

from typing import Any

from ..utils.errors import ServiceError
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService


class LoraCheckpointService(TrainingTableService):
    def published_steps(self, job_id: str | None = None) -> list[tuple[str, int]]:
        query = "SELECT job_id,step FROM lora_checkpoints WHERE published_once=1"
        if job_id is not None:
            query += " AND job_id=?"
        with self.training._connect() as conn:
            rows = conn.execute(query, (job_id,) if job_id is not None else ())
            return [(row["job_id"], row["step"]) for row in rows]

    def check_protection(self, job_id: str, resume_step: int | None = None) -> None:
        """Check under resource_lock before a caller removes files or clears a training job."""
        with self.training._connect() as conn:
            last = conn.execute(
                "SELECT MAX(step) FROM lora_checkpoints WHERE job_id=? AND published_once=1", (job_id,)
            ).fetchone()[0]
        if last is not None and (resume_step is None or last > resume_step):
            raise ServiceError(409, f"操作涉及已发布的 Checkpoint，无法删除或覆盖（Step {last}）")

    def upsert(self, job_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        step = int(payload["step"])
        with self.training.resource_lock, self.training._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM lora_checkpoints WHERE job_id = ? AND step = ?", (job_id, step)
            ).fetchone()
            if existing and existing["published_once"]:
                # Agent restart/resume replays the checkpoint manifest, including protected steps.
                if (existing["file_path"] == str(payload["file_path"])
                        and existing["sha256"] == payload.get("sha256")
                        and existing["file_size_bytes"] == payload.get("file_size_bytes")):
                    return dict(existing)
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
                f"UPDATE lora_checkpoints SET is_pruned = 1 WHERE published_once=0 AND id IN ({placeholders})",
                checkpoint_ids,
            )
            conn.commit()
            return cur.rowcount
