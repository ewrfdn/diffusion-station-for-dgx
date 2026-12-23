"""Training-cache identity and progress, independent of optimizer steps."""
from __future__ import annotations

import json
import math
import re
import tempfile
from collections import deque
from pathlib import Path

from ..config import PathsConfig
from ..models import PrecacheJobSpec
from ..plugins.backend_base import BackendValidationError
from ..plugins.dataset_views import DatasetViewResult, write_csv
from ..sync import sha256_file


def shard_size(total: int, count: int, rank: int) -> int:
    return (total + count - 1 - rank) // count


def validate_precache_inputs(paths: PathsConfig, spec: PrecacheJobSpec, *, allow_preference: bool) -> None:
    """Match the registered model and dataset to the cache request before accepting a job."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", spec.model_id):
        raise BackendValidationError("Invalid precache model ID")
    root = paths.model_root / spec.model_id
    try:
        model = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        # A registration without per-file hashes still has its own unique revision.
        if (not isinstance(model, dict) or model.get("model_profile_id") != spec.model_profile_id
                or not spec.model_revision_sha256 or model.get("revision_sha256") != spec.model_revision_sha256
                or (root / ".verified").read_text().strip() != spec.model_revision_sha256):
            raise BackendValidationError("Model profile or revision changed before encoding")
        if spec.cache_type == "train_feature":
            source = paths.dataset_root / str(spec.dataset_id) / "manifest.json"
            dataset = json.loads(source.read_text(encoding="utf-8"))
            if not isinstance(dataset, dict) or dataset.get("revision_sha256") != spec.dataset_manifest_sha256:
                raise BackendValidationError("Dataset revision changed before encoding")
            if not allow_preference and dataset.get("purpose") == "preference":
                raise BackendValidationError(f"{spec.model_profile_id} does not support preference data")
    except (OSError, json.JSONDecodeError, UnicodeError) as exc:
        raise BackendValidationError("Missing or invalid precache input manifest") from exc


class EncodingRate:
    """Estimate remaining wall time from each shard's own recent throughput."""

    def __init__(self, total: int, nodes: int):
        self.sizes = [shard_size(total, nodes, i) for i in range(nodes)]
        self.history: deque[tuple[float, list[int]]] = deque()

    def update(self, now: float, counts: list[int]) -> tuple[float | None, int | None]:
        self.history.append((now, counts))
        while len(self.history) > 2 and self.history[1][0] <= now - 60:
            self.history.popleft()
        start, baseline = self.history[0]
        elapsed = now - start
        if elapsed < 1:
            return None, None
        rates = [max(0, n - old) / elapsed for n, old in zip(counts, baseline)]
        pending = [(size - n, rate) for size, n, rate in zip(self.sizes, counts, rates) if size > n]
        eta = None
        if all(rate > 0 for _, rate in pending):
            eta = math.ceil(max((left / rate for left, rate in pending), default=0))
        return round(sum(rates), 3), eta


def _archive_csvs(cache: Path, view: DatasetViewResult) -> None:
    """Persist the complete plan, including already encoded rows and empty partitions."""
    for rank, (samples, digest) in enumerate(zip(view.shards, view.csv_sha256, strict=True)):
        path = cache / f"metadata_shard_{rank}.csv"
        if path.is_symlink() or (path.exists() and (not path.is_file() or sha256_file(path) != digest)):
            raise ValueError(f"Cached CSV differs from the original plan: {path.name}")
        if path.exists():
            continue
        with tempfile.TemporaryDirectory(dir=cache, prefix=".pending-") as staging:
            tmp = Path(staging) / path.name
            with tmp.open("w", encoding="utf-8", newline="") as stream:
                write_csv(samples, stream)
            if sha256_file(tmp) != digest:
                raise ValueError(f"CSV serialization mismatch: {path.name}")
            tmp.replace(path)


def validate_cache_identity(
    paths: PathsConfig, spec: PrecacheJobSpec, cache_key: str, view: DatasetViewResult
) -> None:
    """Bind cached indices to immutable inputs, partitioning, and exact CSV order."""
    dataset = paths.dataset_root / str(spec.dataset_id)
    preference = False
    for root, expected in ((dataset, spec.dataset_manifest_sha256),
                           (paths.model_root / spec.model_id, spec.model_revision_sha256)):
        if expected:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("revision_sha256") != expected:
                raise ValueError(f"Cache source revision changed: {root.name}")
            if root == dataset and manifest.get("purpose") == "preference":
                preference = True
                if view.sample_count != manifest.get("sample_count") or view.sample_count % 2:
                    raise ValueError("Incomplete DPO image pairs in dataset shards")

    original = {
        "cache_key": cache_key,
        "nodes": spec.target_nodes,
        "image": spec.trainer_image.expected_digest,
        "csv_sha256": view.csv_sha256,
    }
    if spec.feature_version:
        original.update(model_profile_id=spec.model_profile_id, feature_version=spec.feature_version)
    identity = {**original, "dataset_purpose": "preference"} if preference else original
    cache = paths.cache_root / spec.feature_cache_id
    marker = cache / ".precache.json"
    publish = not marker.exists()
    if not publish:
        recorded = json.loads(marker.read_text(encoding="utf-8"))
        # A paused pre-upgrade DPO job has the exact old identity but no purpose or archived CSVs.
        publish = preference and recorded == original and not (cache / ".verified").exists()
        if not publish and recorded != identity:
            raise ValueError("Cache inputs, partitioning or CSV order changed. Existing features were preserved.")
    if preference:
        _archive_csvs(cache, view)
    if publish:
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")
        tmp.replace(marker)
