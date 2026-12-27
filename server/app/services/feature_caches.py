from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ..schemas.training import ResolutionProfileInput
from ..utils.errors import ServiceError
from ..utils.json_fields import decode_json_fields
from ..utils.time import utc_now_iso
from .base_service import TrainingTableService
from .image_gc_queue import release_candidates


def training_key(dataset, model, precision, resolution, backend, schema, version) -> str:
    fields = {
        "cache_type": "train_feature",
        "dataset_manifest_sha256": dataset["manifest_sha256"],
        "model_revision_sha256": model["revision_sha256"],
        "model_profile_id": model["model_profile_id"],
        "text_encoder_precision": precision,
        "resolution_profile": resolution,
        "backend_id": backend,
        "cache_schema_version": schema,
    }
    if version:
        fields["feature_version"] = version
    blob = json.dumps(fields, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def training_cache_id(name: str, cache_key: str) -> str:
    return f"fc_{name}_{cache_key[:8]}"


def _resolutions(training, work_root: Path | None, cache, profile):
    # P2 persisted only the preset name in SQLite. The pre-cache job retains
    # the complete resolution for custom profiles. Re-hash every candidate.
    for preset in profile.resolution_presets:
        if preset.get("name") == cache["resolution_profile"]:
            fields = {k: v for k, v in preset.items() if k in ResolutionProfileInput.model_fields}
            yield {**fields, "max_pixels": preset.get("max_pixels")}
            if "max_pixels" not in fields:
                yield fields  # Older API clients omitted the fixed-size max_pixels field.
    if work_root is None:
        return
    root = work_root.resolve() / "jobs"
    for job in training.precache_jobs.list(cache_id=cache["id"]):
        path = root / job["id"] / "run_spec_rank0.json"
        try:
            if (path.parent.parent != root or path.resolve() != path or not path.is_file()
                    or path.stat().st_size > 1024 * 1024):
                continue
            spec = json.loads(path.read_bytes())
            if spec["job_id"] == job["id"] and spec["feature_cache_id"] == cache["id"]:
                yield spec["resolution_profile"]
        except (OSError, RuntimeError, ValueError, KeyError, TypeError):
            continue


def _training_resolution(training, work_root: Path | None, cache, dataset, model, profile, *, frozen=None) -> dict | None:
    """Match the original pixel budget even when a custom profile reused a preset name."""
    version = profile.capabilities.feature_version
    candidates = [frozen] if frozen else _resolutions(training, work_root, cache, profile)
    for candidate in candidates:
        try:
            resolution = ResolutionProfileInput.model_validate(candidate).model_dump()
        except ValidationError:
            continue
        key = training_key(dataset, model, cache["text_encoder_precision"], resolution,
                           cache["backend_id"], cache["cache_schema_version"], version)
        if (cache["cache_key"] == key and resolution["name"] == cache["resolution_profile"]
                and cache["id"] == training_cache_id(resolution["name"], key)):
            return resolution
    return None


def h3_cache_resolution(training, cache, model, profile) -> dict | None:
    """Older H3 caches can have a preset name but no content-based ID or sample count."""
    name = cache["resolution_profile"]
    if cache["id"] != training_cache_id(name, cache["cache_key"]):
        return next((p for p in profile.resolution_presets if p.get("name") == name), None)
    dataset = training.exported_datasets.get(cache["dataset_id"])
    if not dataset:
        return None
    return _training_resolution(training, training.train_work_root, cache, dataset, model, profile)


def training_features(training, work_root: Path, cache, model, profile, *, frozen=None) -> dict:
    """Recover and verify a versioned cache before binding it to a training job."""
    dataset = training.exported_datasets.get(cache["dataset_id"])
    if not dataset or not cache["item_count"] or cache["item_count"] != dataset["sample_count"]:
        raise ServiceError(409, "训练特征缓存与图文数据集样本数不一致，请检查缓存")
    resolution = _training_resolution(training, work_root, cache, dataset, model, profile, frozen=frozen)
    if resolution is None:
        raise ServiceError(409, "无法核对训练缓存的模型、分辨率或编码版本，请检查原预缓存任务")
    return {
        "resolution_profile": resolution, "feature_version": profile.capabilities.feature_version,
        "dataset_manifest_sha256": dataset["manifest_sha256"], "train_cache_item_count": cache["item_count"],
    }


class FeatureCacheService(TrainingTableService):
    _WITH_PURPOSE = "c.*, (SELECT purpose FROM exported_datasets WHERE id=c.dataset_id) AS dataset_purpose"
    _CONDITION = """(SELECT json_extract(e.encoder_config_json, '$.image_conditioning')
                     FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING(encoding_key)
                     WHERE i.feature_cache_id=c.id LIMIT 1) AS image_conditioning_json"""

    def create(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now_iso()
        with self.training._connect() as conn:
            if record.get("dataset_id") is not None:
                # The export may have been deleted since the controller read its manifest.
                conn.execute("BEGIN IMMEDIATE")
                if not conn.execute("SELECT 1 FROM exported_datasets WHERE id = ?", (record["dataset_id"],)).fetchone():
                    raise ServiceError(409, "导出数据集已删除，请刷新后重试")
            conn.execute(
                """
                INSERT INTO feature_caches (
                    id, cache_type, cache_key, dataset_id, val_prompt_set_id,
                    prompts_snapshot_json, trigger_word, model_id, backend_id, cache_schema_version,
                    resolution_profile, text_encoder_precision, item_count, total_bytes,
                    mount_dir, synced_nodes_json, status, last_used_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["id"],
                    record["cache_type"],
                    record["cache_key"],
                    record.get("dataset_id"),
                    record.get("val_prompt_set_id"),
                    json.dumps(record["prompts_snapshot"], ensure_ascii=False)
                    if record.get("prompts_snapshot") is not None
                    else None,
                    record.get("trigger_word"),
                    record["model_id"],
                    record["backend_id"],
                    record.get("cache_schema_version", "v1"),
                    record.get("resolution_profile"),
                    record.get("text_encoder_precision", "bf16"),
                    int(record.get("item_count", 0)),
                    int(record.get("total_bytes", 0)),
                    record["mount_dir"],
                    json.dumps(record.get("synced_nodes", []), ensure_ascii=False),
                    record.get("status", "building"),
                    record.get("last_used_at"),
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get(record["id"])  # type: ignore[return-value]

    def get(self, cache_id: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute(
                f"SELECT {self._WITH_PURPOSE}, {self._CONDITION} FROM feature_caches c WHERE c.id = ?", (cache_id,)
            ).fetchone()
        return decode_json_fields(row, ("prompts_snapshot_json", "synced_nodes_json", "image_conditioning_json")) if row else None

    def get_by_key(self, cache_key: str) -> dict[str, Any] | None:
        with self.training._connect() as conn:
            row = conn.execute(
                f"SELECT {self._WITH_PURPOSE} FROM feature_caches c WHERE c.cache_key = ?", (cache_key,)
            ).fetchone()
        return decode_json_fields(row, ("prompts_snapshot_json", "synced_nodes_json")) if row else None

    def list(
        self, cache_type: str | None = None, *, include_evicted: bool = False
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if cache_type:
            clauses.append("cache_type = ?")
            params.append(cache_type)
        if not include_evicted:
            clauses.append("status != 'evicted'")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.training._connect() as conn:
            rows = conn.execute(
                f"""SELECT {self._WITH_PURPOSE},
                           (SELECT model_profile_id FROM local_models WHERE id=c.model_id) AS model_profile_id,
                           {self._CONDITION},
                           (SELECT json_extract(e.encoder_config_json, '$.image_digest')
                            FROM val_prompt_cache_items i JOIN val_prompt_embeddings e USING(encoding_key)
                            WHERE i.feature_cache_id=c.id LIMIT 1) AS encoder_image_digest
                    FROM feature_caches c {where} ORDER BY created_at DESC""",
                params,
            ).fetchall()
        return [decode_json_fields(r, ("prompts_snapshot_json", "synced_nodes_json", "image_conditioning_json"))
                for r in rows]

    def count_active_jobs(self, cache_id: str) -> tuple[int, int]:
        with self.training._connect() as conn:
            p_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM precache_jobs WHERE feature_cache_id = ? AND status IN ('queued', 'running', 'pausing')",
                (cache_id,),
            ).fetchone()
            t_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE (train_cache_id = ? OR val_cache_id = ?) AND status IN ('queued', 'running')",
                (cache_id, cache_id),
            ).fetchone()
        return int(p_row["cnt"]), int(t_row["cnt"])

    def count_train_jobs(self, cache_id: str) -> int:
        with self.training._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE train_cache_id = ? OR val_cache_id = ?",
                (cache_id, cache_id),
            ).fetchone()
        return int(row["cnt"])

    def delete(self, cache_id: str) -> str:
        """Hard-delete unreferenced cache; otherwise mark evicted to preserve historical train_jobs."""
        now = utc_now_iso()
        with self.training._connect() as conn:
            ref_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM train_jobs WHERE train_cache_id = ? OR val_cache_id = ?",
                (cache_id, cache_id),
            ).fetchone()
            if int(ref_row["cnt"]) == 0:
                conn.execute("DELETE FROM precache_jobs WHERE feature_cache_id = ?", (cache_id,))
                conn.execute("DELETE FROM feature_caches WHERE id = ?", (cache_id,))
                release_candidates(conn)
                conn.commit()
                return "deleted"
            conn.execute(
                """
                UPDATE feature_caches
                SET status = 'evicted', total_bytes = 0, synced_nodes_json = '[]', updated_at = ?
                WHERE id = ?
                """,
                (now, cache_id),
            )
            conn.commit()
            return "evicted"

    def update_status(
        self,
        cache_id: str,
        *,
        status: str,
        item_count: int | None = None,
        total_bytes: int | None = None,
        synced_nodes: list[str] | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        fields = ["status = ?", "updated_at = ?"]
        params: list[Any] = [status, now]
        if item_count is not None:
            fields.append("item_count = ?")
            params.append(int(item_count))
        if total_bytes is not None:
            fields.append("total_bytes = ?")
            params.append(int(total_bytes))
        if synced_nodes is not None:
            fields.append("synced_nodes_json = ?")
            params.append(json.dumps(synced_nodes, ensure_ascii=False))
        params.append(cache_id)
        with self.training._connect() as conn:
            cur = conn.execute(f"UPDATE feature_caches SET {', '.join(fields)} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                return None
        return self.get(cache_id)

    def touch(self, cache_id: str) -> None:
        now = utc_now_iso()
        with self.training._connect() as conn:
            conn.execute("UPDATE feature_caches SET last_used_at = ?, updated_at = ? WHERE id = ?", (now, now, cache_id))
            conn.commit()
