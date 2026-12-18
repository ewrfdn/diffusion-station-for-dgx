from __future__ import annotations

import sqlite3

from ..utils.time import utc_now_iso
from .base_service import TrainingTableService


class TrainingCallbackEventService(TrainingTableService):
    def record(self, job_id: str, run_token: str, seq: int, event_type: str) -> bool:
        """Return True if newly recorded, False if duplicate (idempotent)."""
        with self.training._connect() as conn:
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
