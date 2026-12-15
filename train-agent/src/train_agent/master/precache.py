"""Training-cache identity and progress, independent of optimizer steps."""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from pathlib import Path

from ..config import PathsConfig
from ..models import PrecacheJobSpec


def shard_size(total: int, count: int, rank: int) -> int:
    return (total + count - 1 - rank) // count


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


def validate_cache_identity(paths: PathsConfig, spec: PrecacheJobSpec, cache_key: str) -> list[str]:
    """Bind cached indices to immutable inputs, partitioning, and exact CSV order."""
    dataset = paths.dataset_root / str(spec.dataset_id)
    for root, expected in ((dataset, spec.dataset_manifest_sha256),
                           (paths.model_root / spec.model_id, spec.model_revision_sha256)):
        if expected:
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("revision_sha256") != expected:
                raise ValueError(f"Cache source revision changed: {root.name}")

    view = dataset / "unpacked" / "views" / spec.backend_id
    hashes = [hashlib.sha256((view / f"metadata_shard_{r}.csv").read_bytes()).hexdigest()
              for r in range(len(spec.target_nodes))]
    identity = {
        "cache_key": cache_key,
        "nodes": spec.target_nodes,
        "image": spec.trainer_image.expected_digest,
        "csv_sha256": hashes,
    }
    cache = paths.cache_root / spec.feature_cache_id
    marker = cache / ".precache.json"
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != identity:
            raise ValueError("Cache inputs, partitioning or CSV order changed. Existing features were preserved.")
    else:
        tmp = marker.with_suffix(".tmp")
        tmp.write_text(json.dumps(identity, sort_keys=True), encoding="utf-8")
        tmp.replace(marker)
    return hashes
