"""Enforce the workbench's persistent publication markers on the training host."""

from __future__ import annotations

import re
from pathlib import Path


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
