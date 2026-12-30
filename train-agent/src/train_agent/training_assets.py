"""Read-only checks of a merged, versioned training cache on either Spark."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .config import PathsConfig
from .models import PrecacheShardRequest, TrainingAssetsRequest, TrainingAssetsStatus
from .precache import inspect_precache_shard
from .sync import verify_directory_manifest


def _read(root: Path, name: str) -> bytes:
    path = root / name
    if root.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing or linked training asset: {path}")
    return path.read_bytes()


def _model(paths: PathsConfig, req: TrainingAssetsRequest, deep: bool) -> str:
    root = paths.model_root / req.model_id
    raw = _read(root, "manifest.json")
    model = json.loads(raw)
    if (not isinstance(model, dict) or model.get("model_profile_id") != req.model_profile_id
            or model.get("revision_sha256") != req.model_revision_sha256
            or _read(root, ".verified").decode().strip() != req.model_revision_sha256):
        raise ValueError("Training model profile or revision changed")
    if deep:
        # Per-file hashes are optional at registration. Always check file sizes.
        if not model.get("files"):
            raise ValueError("Empty model manifest")
        verify_directory_manifest(root, req.model_revision_sha256)
    return hashlib.sha256(raw).hexdigest()


def _cache(paths: PathsConfig, req: TrainingAssetsRequest, deep: bool) -> str:
    root = paths.cache_root / req.train_cache_id
    if _read(root, ".verified").decode().strip() != req.train_cache_key:
        raise ValueError("Training feature cache key mismatch")
    raw = _read(root, ".precache.json")
    plan = json.loads(raw)
    if (not isinstance(plan, dict) or plan.get("cache_key") != req.train_cache_key
            or plan.get("model_profile_id") != req.model_profile_id
            or plan.get("feature_version") != req.feature_version
            or plan.get("dataset_purpose", "sft") != req.dataset_purpose):
        raise ValueError("Training cache profile, version or purpose mismatch")
    # A two-way cache is also valid for a single-node trainer and conversely.
    nodes, hashes = plan.get("nodes"), plan.get("csv_sha256")
    if (not isinstance(nodes, list) or len(nodes) not in (1, 2) or len(set(nodes)) != len(nodes)
            or not isinstance(hashes, list) or len(hashes) != len(nodes)):
        raise ValueError("Missing or invalid original training shard plan")
    fingerprint = hashlib.sha256(raw)
    if deep:
        allowed = {f"shard_{i}" for i in range(len(nodes))}
        if any(p.name not in allowed for p in root.glob("shard_*")):
            raise ValueError("Unexpected training cache shard")
        for rank in range(len(nodes)):
            count = (req.train_cache_item_count + len(nodes) - 1 - rank) // len(nodes)
            status = inspect_precache_shard(paths.cache_root, PrecacheShardRequest(
                feature_cache_id=req.train_cache_id, rank=rank, expected_count=count,
                verify=True, cache_key=req.train_cache_key,
            ))
            if status.completed != count or status.unexpected_count or (rank == 0 and not status.empty_prompt_ready):
                raise ValueError(f"Incomplete or corrupt training feature shard {rank}")
            for index in range(count):
                fingerprint.update(_read(root / f"shard_{rank}" / "0", f"{index}.pth.sha256"))
        fingerprint.update(_read(root, "empty_prompt_embed.pt.sha256"))
    return fingerprint.hexdigest()


def inspect_training_assets(
    paths: PathsConfig, req: TrainingAssetsRequest, *, deep: bool = True
) -> TrainingAssetsStatus:
    """Inventory is just a hint. Report the individual assets requiring synchronization."""
    result = TrainingAssetsStatus()
    try:
        result.model_fingerprint = _model(paths, req, deep)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.model_error = str(exc)
    try:
        result.cache_fingerprint = _cache(paths, req, deep)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.cache_error = str(exc)
    return result
