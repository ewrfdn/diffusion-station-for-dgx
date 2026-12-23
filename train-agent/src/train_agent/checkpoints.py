"""Enforce the workbench's persistent publication markers on the training host."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .models import TrainJobSpec


def _digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_initial_checkpoint(spec: TrainJobSpec, checkpoint_format: str) -> None:
    """Reject incompatible native LoRAs before accepting a weights-only restart or child."""
    if spec.resume_mode == "exact_state":
        return
    selected = (spec.init_checkpoint_id, spec.init_checkpoint_source_path, spec.init_checkpoint_sha256)
    if spec.resume_mode == "none" and all(value is None for value in selected):
        return
    if not all(selected):
        raise ValueError("Initialization requires a checkpoint ID, path and SHA256")
    source = Path(spec.init_checkpoint_source_path)
    if source.is_symlink() or source.suffix != ".safetensors" or not source.is_file():
        raise ValueError("Expected a native LoRA checkpoint")
    if _digest(source) != spec.init_checkpoint_sha256:
        raise ValueError("Selected LoRA checkpoint SHA256 changed")
    # No torch or safetensors runtime is required on the host. The actual
    # instantiated model validates the complete key set and tensor shapes.
    with source.open("rb") as stream:
        size = int.from_bytes(stream.read(8), "little")
        if not 0 < size <= min(16 * 1024**2, source.stat().st_size - 8):
            raise ValueError("Invalid native LoRA header size")
        header = json.loads(stream.read(size))
    metadata = header.pop("__metadata__", None) if isinstance(header, dict) else None
    if (not isinstance(metadata, dict) or metadata.get("model_profile_id") != spec.model_profile_id
            or metadata.get("model_revision_sha256") != spec.model_revision_sha256
            or metadata.get("format_version") != checkpoint_format or metadata.get("comfyui_converted") == "true"):
        raise ValueError("Checkpoint model, revision or LoRA format mismatch")
    if (metadata.get("lora_rank") != str(spec.lora.rank) or not isinstance(metadata.get("lora_alpha"), str)
            or float(metadata.get("lora_alpha", "nan")) != spec.lora.alpha):
        raise ValueError("Checkpoint rank or alpha mismatch")
    modules = set()
    pairs = {}
    for key, tensor in header.items():
        match = re.fullmatch(r"(.+)\.lora_([AB])\.default\.weight", key)
        if not match or not isinstance(tensor, dict):
            raise ValueError(f"Unexpected LoRA key: {key}")
        path, side = match.groups()
        target = next((m for m in spec.lora.target_modules if path == m or path.endswith("." + m)), None)
        shape = tensor.get("shape")
        if (not target or not isinstance(shape, list) or len(shape) != 2
                or shape[0 if side == "A" else 1] != spec.lora.rank):
            raise ValueError(f"Unexpected LoRA target or rank: {key}")
        pairs.setdefault(path, set()).add(side)
        modules.add(target)
    if modules != set(spec.lora.target_modules) or any(sides != {"A", "B"} for sides in pairs.values()):
        raise ValueError("Incomplete LoRA target modules")


def verify_snapshot_files(directory: Path, latest: dict) -> None:
    """Validate the immutable Accelerate bundle before allowing history to be trimmed."""
    required = {"trainer_meta.json", "lora_model_0.safetensors", "optimizer.bin", "custom_checkpoint_0.pkl"}
    required.update(f"random_states_{rank}.pkl" for rank in latest["complete_ranks"])
    seen = set()
    for entry in latest.get("files") or ():
        name = entry.get("rel_path") if isinstance(entry, dict) else None
        if not isinstance(name, str) or Path(name).name != name or name in seen:
            raise ValueError("Invalid or repeated resume snapshot file")
        path = directory / name
        if (directory.is_symlink() or path.is_symlink() or not path.is_file()
                or not entry.get("size") or path.stat().st_size != entry.get("size") or _digest(path) != entry.get("sha256")):
            raise ValueError(f"Invalid resume snapshot checksum: {name}")
        seen.add(name)
    if not required <= seen or seen != {p.name for p in directory.iterdir() if p.is_file()}:
        raise ValueError("Incomplete resume snapshot file manifest")


def guard_published_checkpoints(job_dir: Path, *, resume_step: int | None = None) -> list[int]:
    """Only exact resume at or beyond the last published step can reuse this directory."""
    markers = job_dir / ".published-checkpoints"
    try:
        if markers.is_symlink():
            raise RuntimeError("Refusing a linked checkpoint protection directory")
        try:
            entries = list(markers.iterdir())
        except FileNotFoundError:
            return []
        steps = []
        for entry in entries:
            match = re.fullmatch(r"([0-9]{1,19})\.lock", entry.name)
            if not match or entry.is_symlink() or not entry.is_file():
                raise RuntimeError("Invalid checkpoint protection marker")
            steps.append(int(match[1]))
    except OSError as exc:
        raise RuntimeError("Cannot verify checkpoint protection markers") from exc

    if steps and (resume_step is None or max(steps) > resume_step):
        raise RuntimeError(f"Job {job_dir.name} has a published checkpoint at Step {max(steps)}")
    return sorted(steps)


def checkpoint_mounts(job_dir: Path, *, resume_step: int | None) -> list[str]:
    """Pin protected files read-only inside the otherwise writable rank-zero output mount."""
    mounts = []
    for step in guard_published_checkpoints(job_dir, resume_step=resume_step):
        path = job_dir / "checkpoints" / f"step_{step:06d}.safetensors"
        if path.parent.is_symlink() or path.is_symlink() or not path.is_file():
            raise RuntimeError(f"Cannot mount published checkpoint at Step {step}")
        mounts.append(f"{path}:/workspace/output/checkpoints/{path.name}:ro")
    return mounts
