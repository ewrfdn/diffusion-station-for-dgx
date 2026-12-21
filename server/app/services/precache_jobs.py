from __future__ import annotations

import json
from typing import Any

from ..utils.errors import ServiceError
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService
from .val_prompt_embeddings import apply_embedding_result


class PrecacheJobService(TrainingTableService):
    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self.training._connect() as conn:
            conn.execute(
                """
                INSERT INTO precache_jobs (
                    id, feature_cache_id, trainer_image_id, image_digest,
                    target_nodes_json, status, current_stage, progress_pct,
                    total_count, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    int(record.get("total_count", 0)),
                    now,
                ),
            )
            conn.commit()
        return self.get(record["id"])  # type: ignore[return-value]

    def get(self, job_id: str) -> dict[str, Any] | None:
        rows = self.list(job_id=job_id)
        return rows[0] if rows else None

    def list(
        self, *, job_id: str | None = None, cache_id: str | None = None
    ) -> list[dict[str, Any]]:
        query = """
            SELECT p.*, c.cache_type, c.dataset_id, c.val_prompt_set_id, c.status AS cache_status, c.item_count,
                   i.deleted_at AS image_deleted_at,
                   NOT EXISTS (
                       SELECT 1 FROM precache_jobs n WHERE n.feature_cache_id = p.feature_cache_id
                       AND n.rowid > p.rowid
                   ) AS is_latest
            FROM precache_jobs p JOIN feature_caches c ON c.id = p.feature_cache_id
            JOIN trainer_images i ON i.id = p.trainer_image_id
        """
        params: tuple[str, ...] = ()
        if job_id is not None:
            query += " WHERE p.id = ?"
            params = (job_id,)
        elif cache_id is not None:
            query += " WHERE p.feature_cache_id = ?"
            params = (cache_id,)
        with self.training._connect() as conn:
            rows = conn.execute(query + " ORDER BY p.rowid DESC", params).fetchall()
        jobs = []
        for row in rows:
            job = decode_json_fields(row, ("target_nodes_json",))
            job.pop("run_token")
            job.pop("last_seq")
            latest = job.pop("is_latest")
            image_deleted = job.pop("image_deleted_at")
            cache_status = job.pop("cache_status")
            item_count = job.pop("item_count")
            train = job["cache_type"] == "train_feature"
            job["can_pause"] = train and job["status"] == "running" and job["current_stage"] == "P_ENCODING"
            job["can_resume"] = bool(
                train and latest and not image_deleted and cache_status in ("building", "failed")
                and job["status"] in ("paused", "failed") and job["error_code"] != "AGENT_UNAVAILABLE"
            )
            if job["status"] == "succeeded" and not job["total_count"]:
                job["processed_count"] = job["total_count"] = item_count
            jobs.append(job)
        return jobs

    def apply_state(
        self, job_id: str, state: dict[str, Any], *, event_type: str | None = None, resume: bool = False
    ) -> bool:
        """Apply a callback or an Agent snapshot, including its cache metadata, atomically."""
        now = utc_now_iso()
        with self.training._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            old = conn.execute("SELECT * FROM precache_jobs WHERE id = ?", (job_id,)).fetchone()
            if not old:
                return False
            token = state.get("run_token") or old["run_token"]
            seq = int(state.get("seq", old["last_seq"]))
            status = state.get("status") or old["status"]
            terminal = old["status"] in ("failed", "paused", "succeeded", "cancelled")
            # A resume may send its first callback before the HTTP response reaches us.
            # Only a newer run can revive the job. Old callbacks must never roll it back.
            new_run = (
                token != old["run_token"] and old["status"] in ("paused", "failed")
                and (resume or event_type is not None or old["run_token"] is not None)
            )
            if new_run:
                prefix = f"{job_id}:r"
                prev = str(old["run_token"] or f"{prefix}0").removeprefix(prefix)
                nxt = str(token or "").removeprefix(prefix)
                if not resume and not (prev.isdigit() and nxt.isdigit() and int(nxt) > int(prev)):
                    return False
                if conn.execute(
                    "SELECT 1 FROM precache_jobs WHERE feature_cache_id = ? AND rowid > "
                    "(SELECT rowid FROM precache_jobs WHERE id = ?)", (old["feature_cache_id"], job_id),
                ).fetchone():
                    return False
            else:
                if (old["run_token"] and token != old["run_token"]) or seq < old["last_seq"]:
                    return False
                # A legacy failed job can acquire its first disk-based progress snapshot.
                if terminal and (event_type or status != old["status"] or old["total_count"] or not state.get("total_count")):
                    return False
                if old["status"] == "pausing" and status in ("queued", "running"):
                    return False
                same_snapshot = not event_type and seq == old["last_seq"] and status == old["status"]
                if same_snapshot and (
                    not state.get("total_count")
                    or (
                        state["total_count"] == old["total_count"]
                        and state.get("processed_count", 0) <= old["processed_count"]
                    )
                ):
                    return False
            if event_type:
                inserted = conn.execute(
                    """INSERT OR IGNORE INTO training_callback_events
                       (job_id, run_token, seq, event_type, received_at) VALUES (?, ?, ?, ?, ?)""",
                    (job_id, token, seq, event_type, now),
                )
                if not inserted.rowcount:
                    return False
                # Polling can get a newer live count between two emitted events.
                # Record the late callback but don't roll the snapshot back.
                if not new_run and seq == old["last_seq"] and event_type == "precache_progress":
                    return False

            total = int(state.get("total_count") or old["total_count"])
            done = int(state.get("processed_count", old["processed_count"]))
            if new_run and not done:
                done = old["processed_count"]
            pct = round(100 * done / total, 2) if total else float(state.get("progress_pct", old["progress_pct"]))
            stage = state.get("current_stage") or old["current_stage"]
            result = state.get("cache_result")
            if old["feature_cache_id"].startswith("vc2_"):
                apply_embedding_result(conn, old["feature_cache_id"], job_id, result, status, now)
            if result:
                count = int(result["item_count"])
                pool = conn.execute(
                    """SELECT d.sample_count, c.cache_key FROM feature_caches c
                       JOIN exported_datasets d ON d.id=c.dataset_id
                       WHERE c.id=? AND d.purpose='preference'""", (old["feature_cache_id"],)
                ).fetchone()
                if pool and (count != pool["sample_count"] or count % 2
                             or result.get("feature_cache_id", old["feature_cache_id"]) != old["feature_cache_id"]
                             or result.get("cache_key", pool["cache_key"]) != pool["cache_key"]):
                    raise ServiceError(409, "RL 缓存回传的样本数或缓存标识与数据集不匹配")
                conn.execute(
                    """UPDATE feature_caches SET status = 'ready', item_count = ?, total_bytes = ?,
                       synced_nodes_json = ?, updated_at = ? WHERE id = ?""",
                    (count, int(result["total_bytes"]), json.dumps(result["synced_nodes"]), now, old["feature_cache_id"]),
                )
                done = total = count
                stage, pct = "P_READY", 100.0
            elif new_run or status in ("paused", "failed", "cancelled"):
                cache_status = "failed" if status in ("failed", "cancelled") else "building"
                conn.execute(
                    """UPDATE feature_caches SET status = ?, updated_at = ?
                       WHERE id = ? AND status IN ('building', 'failed')""",
                    (cache_status, now, old["feature_cache_id"]),
                )
            if status == "succeeded":
                done, pct = total, 100.0
            active = status == "running" and stage == "P_ENCODING"
            started = None if new_run else old["started_at"]
            finished = (old["finished_at"] if terminal and not new_run else None) or now
            conn.execute(
                """UPDATE precache_jobs SET status = ?, current_stage = ?, run_token = ?, last_seq = ?,
                   processed_count = ?, total_count = ?, progress_pct = ?, samples_per_sec = ?, eta_seconds = ?,
                   started_at = ?, finished_at = ?, error_code = ?, error_detail = ? WHERE id = ?""",
                (
                    status, stage, token, seq, done, total, min(100.0, max(0.0, pct)),
                    state.get("samples_per_sec", old["samples_per_sec"]) if active else None,
                    state.get("eta_seconds", old["eta_seconds"]) if active else None,
                    started or (now if status == "running" else None),
                    finished if status in ("failed", "succeeded", "cancelled") else None,
                    state.get("error_code", old["error_code"]) if status in ("failed", "paused", "cancelled") else None,
                    state.get("error_detail", old["error_detail"]) if status in ("failed", "paused", "cancelled") else None,
                    job_id,
                ),
            )
            return True

    def update(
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
            return self.get(job_id)
        params.append(job_id)
        with self.training._connect() as conn:
            cur = conn.execute(f"UPDATE precache_jobs SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get(job_id)
