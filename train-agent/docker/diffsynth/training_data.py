"""Immutable cached-feature ordering and per-rank optimizer windows."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def verify_training_inputs(spec: dict, models_root: Path = Path("/workspace/models")) -> None:
    """Recheck the mounted assets on this rank, including inventory cache hits."""
    if spec.get("model_revision_sha256"):
        root = models_root / spec["model_id"]
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (manifest.get("revision_sha256") != spec["model_revision_sha256"]
                or manifest.get("model_profile_id", spec["model_profile_id"]) != spec["model_profile_id"]):
            raise ValueError("Mounted model revision or profile differs from the training job")
    key = spec.get("train_cache_key")
    if key:
        cache = Path(spec["train_cache_dir"])
        if (cache / ".verified").read_text(encoding="utf-8").strip() != key:
            raise ValueError("Mounted feature cache key differs from the training job")
        marker = cache / ".precache.json"
        if marker.exists() and json.loads(marker.read_text(encoding="utf-8")).get("cache_key") != key:
            raise ValueError("Mounted feature shard plan differs from its verified key")


class CachedFeatureDataset:
    """Reads merged DiffSynth-Studio .pth feature files across shard_0/ and shard_1/."""

    def __init__(self, cache_dir: Path, *, weights_only: bool = False) -> None:
        self.weights_only = weights_only
        files = sorted(p for p in cache_dir.glob("shard_*/**/*.pth") if p.is_file())
        if not files:
            files = sorted(p for p in cache_dir.rglob("*.pth") if p.is_file())
        if not files:
            raise FileNotFoundError(f"No cached .pth feature files found under {cache_dir}")
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> Any:
        import torch

        return torch.load(self.files[idx], map_location="cpu", weights_only=self.weights_only)


def _compute_epoch_batch_plan(per_rank_batches: int, grad_accum: int) -> tuple[int, int]:
    """Return (usable_batches_per_epoch, steps_per_epoch), dropping incomplete tail accumulation batches.

    When per_rank_batches >= grad_accum, truncates to an exact multiple of grad_accum so every
    optimizer update uses the exact same global batch size (eliminating high-variance tail spikes).
    For tiny smoke-test datasets smaller than one accumulation window, falls back to 1 step/epoch.
    """
    if per_rank_batches <= 0:
        return 0, 1
    accum = max(1, int(grad_accum))
    if per_rank_batches >= accum:
        steps_per_epoch = per_rank_batches // accum
        return steps_per_epoch * accum, steps_per_epoch
    return per_rank_batches, 1


@dataclass(frozen=True)
class BatchPlan:
    """One shared permutation, split exactly once across ranks and optimizer windows."""

    samples: int
    world_size: int
    micro_batch_size: int
    gradient_accumulation_steps: int
    seed: int
    epochs: int
    cache_manifest: str

    @classmethod
    def from_spec(cls, spec: dict, dataset: CachedFeatureDataset) -> BatchPlan:
        cfg = spec["training"]
        if cfg.get("micro_batch_size", 1) not in (1, 2) and spec.get("model_profile_id") != "qwen_image_21":
            raise ValueError("Only Qwen-Image-2.1 supports batches larger than two")
        root = Path(spec["train_cache_dir"])
        names = [path.relative_to(root).as_posix() for path in dataset.files]
        manifest = hashlib.sha256(json.dumps([root.name, names]).encode()).hexdigest()
        return cls(len(dataset), spec["world_size"], cfg.get("micro_batch_size", 1),
                   cfg["gradient_accumulation_steps"], cfg.get("seed", 42), cfg["epochs"], manifest)

    def __post_init__(self) -> None:
        if type(self.micro_batch_size) is not int or self.micro_batch_size not in (1, 2, 4, 8):
            raise ValueError("micro_batch_size must be 1, 2, 4 or 8")
        if type(self.gradient_accumulation_steps) is not int or not 1 <= self.gradient_accumulation_steps <= 256:
            raise ValueError("gradient_accumulation_steps must be an integer in 1..256")
        if self.world_size not in (1, 2) or self.samples < 1:
            raise ValueError("Training requires a nonempty cache and one or two ranks")
        if self.micro_batch_size > 1 and self.samples < self.world_size * self.micro_batch_size:
            raise ValueError("Insufficient cached images for one full micro-batch per rank. Use B=1 or fewer nodes.")

    @property
    def batches(self) -> int:
        count = self.samples // (self.world_size * self.micro_batch_size)
        # Preserve the legacy two-rank B=1 smoke test with one image.
        return _compute_epoch_batch_plan(max(1, count), self.gradient_accumulation_steps)[0]

    @property
    def accumulation(self) -> int:
        return min(self.batches, self.gradient_accumulation_steps)

    @property
    def steps(self) -> int:
        return self.batches // self.accumulation

    @property
    def effective_batch(self) -> int:
        return self.micro_batch_size * self.world_size * self.accumulation

    def metadata(self) -> dict:
        return {**asdict(self), "version": 1, "actual_accumulation_steps": self.accumulation,
                "steps_per_epoch": self.steps, "effective_batch_size": self.effective_batch}

    def permutation(self, epoch: int) -> list[int]:
        indices = list(range(self.samples))
        random.Random(self.seed + epoch).shuffle(indices)
        return indices

    def rank_batches(self, epoch: int, rank: int, skip: int = 0) -> list[list[int]]:
        indices = self.permutation(epoch)
        width = self.micro_batch_size
        stride = width * self.world_size
        if len(indices) < stride:
            indices *= stride  # Only the legacy one-image, two-rank case above.
        return [indices[i:i + width] for i in range(skip * stride + rank * width, self.batches * stride, stride)]

    def check_resume(self, meta: dict) -> None:
        previous = meta.get("batch_plan")
        if previous != self.metadata() and not (previous is None and self.micro_batch_size == 1):
            raise ValueError("Batch plan changed. Start a new job from the checkpoint instead of exact resume.")
        step, epoch, cursor = (meta.get(key) for key in ("step", "epoch_index", "micro_batch_in_epoch"))
        if (any(type(value) is not int for value in (step, epoch, cursor))
                or not 0 <= epoch < self.epochs or not 0 < cursor <= self.batches or cursor % self.accumulation
                or step != epoch * self.steps + cursor // self.accumulation):
            raise ValueError("Inconsistent optimizer step or micro-batch cursor in trainer_meta.json")
