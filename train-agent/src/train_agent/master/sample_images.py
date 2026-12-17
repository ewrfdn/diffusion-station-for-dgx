"""Collect image identities on Master, including outputs of older pinned images."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..sync import sha256_file

logger = logging.getLogger(__name__)


def sample_metadata(path: Path) -> dict[str, Any]:
    if path.resolve() != path.absolute() or not path.is_file():
        raise ValueError(f"Invalid sample image {path.name}")
    before = path.stat()
    digest = sha256_file(path)
    after = path.stat()
    if (
        not before.st_size
        or before.st_ino != after.st_ino
        or before.st_size != after.st_size
        or before.st_mtime_ns != after.st_mtime_ns
        or before.st_ctime_ns != after.st_ctime_ns
    ):
        raise ValueError(f"Empty or changing sample image {path.name}")
    return {"file_sha256": digest, "file_size_bytes": before.st_size}


def training_sample_payload(job_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Hash each published image once when emitting its step, not on every artifact poll."""
    directory = job_dir / "samples" / f"step_{int(manifest['step']):06d}"
    images = []
    for item in manifest.get("images") or ():
        image = directory / f"prompt_{int(item['prompt_index']):02d}.png"
        if Path(item.get("image_path") or "") != image:
            logger.warning("Ignoring unexpected training image path for %s", image)
            continue
        try:
            images.append({**item, **sample_metadata(image)})
        except (OSError, ValueError, RuntimeError) as exc:
            # A missing historical sample on resume must not abort training.
            logger.warning("Cannot read training sample %s: %s", image, exc)
    return {**manifest, "images": images}
