from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..migrations.image_backfill import bind_legacy_outputs
from ..schemas.image_cache import ImageSource
from ..schemas.training import sample_file_info
from ..utils.time import utc_now_iso
from . import generated_images
from .base_service import TrainingTableService
from .image_lru import is_archived


def train_source(row: dict) -> ImageSource:
    return ImageSource(
        Path(row["image_path"]),
        row.get("file_sha256"),
        row["job_id"],
        row.get("file_size_bytes"),
        generated_image_id=row.get("generated_image_id"),
        archived=is_archived(row),
        available=row.get("file_state") == "available",
        catalog_digest=row.get("catalog_digest"),
    )


class LoraSampleService(TrainingTableService):
    def upsert(
        self, job_id: str, step: int, images: list[dict[str, Any]], checkpoint_id: str | None = None,
        *, callback: tuple[str, int] | None = None, manifest: str | None = None,
    ) -> list[dict[str, Any]] | None:
        now = utc_now_iso()
        changed = set()
        # A resume may replace the tail and increment the run token while the
        # Agent is already re-sending old manifests. Wait for it to commit.
        with self.training.resource_lock, self.training._connect() as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            if callback is not None:
                token, seq = callback
                job = conn.execute("SELECT retry_count FROM train_jobs WHERE id=?", (job_id,)).fetchone()
                if not job or token != f"{job_id}:r{job['retry_count']}":
                    return None
                accepted = conn.execute("""
                    INSERT INTO training_callback_events(job_id,run_token,seq,event_type,received_at)
                    VALUES(?,?,?,'validation_samples',?) ON CONFLICT(job_id,run_token,seq) DO NOTHING
                """, (job_id, token, seq, now))
                if not accepted.rowcount:
                    return None
            if checkpoint_id is None:
                row = conn.execute(
                    "SELECT id FROM lora_checkpoints WHERE job_id = ? AND step = ?", (job_id, step)
                ).fetchone()
                if row:
                    checkpoint_id = row["id"]
            for img in images:
                pidx = int(img["prompt_index"])
                sample_id = f"smp_{job_id}_s{step}_p{pidx}"
                saved = conn.execute(
                    """
                    INSERT INTO lora_samples (
                        id, job_id, checkpoint_id, step, prompt_index, prompt_text,
                        seed, steps, cfg_scale, width, height, image_path, thumb_path,
                        file_sha256, file_size_bytes, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id, step, prompt_index) DO UPDATE SET
                        checkpoint_id = excluded.checkpoint_id,
                        prompt_text = excluded.prompt_text,
                        seed = excluded.seed, steps = excluded.steps, cfg_scale = excluded.cfg_scale,
                        width = excluded.width, height = excluded.height, created_at = excluded.created_at,
                        image_path = excluded.image_path,
                        thumb_path = excluded.thumb_path,
                        file_sha256 = excluded.file_sha256,
                        file_size_bytes = excluded.file_size_bytes
                    RETURNING id
                    """,
                    (
                        sample_id,
                        job_id,
                        checkpoint_id,
                        step,
                        pidx,
                        str(img.get("prompt_text", "")),
                        int(img.get("seed", 42)),
                        int(img.get("steps", 6)),
                        float(img.get("cfg_scale", 1.0)),
                        int(img.get("width", 1920)),
                        int(img.get("height", 1088)),
                        str(img["image_path"]),
                        img.get("thumb_path"),
                        *sample_file_info(img),
                        now,
                    ),
                ).fetchone()
                changed.add(saved["id"])
            generated = generated_images.link_training(conn, job_id, step, changed, manifest)
        bind_legacy_outputs(self.training, generated)
        for sample_id in changed:
            self.training.train_sources.forget(sample_id)
        return self.list(job_id) if callback is None else []

    _SAMPLE_SQL = """SELECT s.*, g.file_state, g.retry_count, g.file_relpath,
                            json_extract(g.params_json, '$.mode') AS image_mode,
                            json_extract(g.params_json, '$.image_sha256s') AS image_digests,
                            i.file_sha256 AS catalog_digest
                     FROM lora_samples s JOIN generated_images g ON g.id=s.generated_image_id
                     LEFT JOIN images i ON i.id=g.content_image_id"""

    @staticmethod
    def _sample(row):
        data = dict(row)
        mode, digests = data.pop("image_mode"), data.pop("image_digests")
        if mode:
            data.update(mode=mode, image_sha256s=json.loads(digests), seed_text=str(data["seed"]))
        return data

    def list(self, job_id: str) -> list[dict[str, Any]]:
        generation = self.training.train_sources.generation
        with self.training._connect() as conn:
            rows = conn.execute(
                self._SAMPLE_SQL + " WHERE s.job_id = ? ORDER BY s.step, s.prompt_index", (job_id,)
            ).fetchall()
        samples = [self._sample(r) for r in rows]
        # The matrix shows the latest steps on the first page.
        for sample in samples[-self.training.train_sources.capacity:]:
            self.training.train_sources.remember(sample["id"], train_source(sample), generation)
        return samples

    def get(self, sample_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute(self._SAMPLE_SQL + " WHERE s.id = ?", (sample_id,)).fetchone()
        return self._sample(row) if row else None
