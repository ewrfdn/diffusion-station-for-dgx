"""Scan caption inputs and match them with previously extracted frames."""

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PIL import Image

from ..schemas.captions import SeedCaptionItem
from ..services.caption_items import CaptionItemService
from ..services.directories import is_staging_directory
from ..services.images import inspect_image
from ..utils.errors import ServiceError
from ..utils.hashing import perceptual_hash
from ..utils.paths import IMAGE_EXTENSIONS, is_link, raise_walk_error


def scan_caption_images(
    source: Path,
    *,
    caption_items: CaptionItemService,
    source_task_id: str | None = None,
    interrupted: Callable[[], bool] | None = None,
) -> tuple[list[SeedCaptionItem], list[dict[str, str]]]:
    if is_link(source) or source.resolve(strict=True) != source or not source.is_dir():
        raise ServiceError(409, "标注目录已变化，请重新选择")
    files = []
    issues = []
    for directory, subdirs, filenames in source.walk(on_error=raise_walk_error):
        subdirs[:] = [name for name in subdirs if not is_staging_directory(name) and not is_link(directory / name)]
        for name in filenames:
            if interrupted and interrupted():
                return [], []
            image = directory / name
            if image.suffix.lower() not in IMAGE_EXTENSIONS or is_link(image) or not image.is_file():
                continue
            rel = image.relative_to(source).as_posix()
            try:
                files.append((rel, image, inspect_image(image)))
            except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
                issues.append({"image": rel, "message": "无法读取图片"})
    matches = caption_items.match_images(list(dict.fromkeys(f[2].digest for f in files)), source_task_id)
    seeded = []
    for rel, image, info in sorted(files, key=lambda f: (f[0].casefold(), f[0])):
        if interrupted and interrupted():
            return [], []
        candidates = matches.get(info.digest, [])
        if len(candidates) > 1:
            # Prefer the physical file, then a unique relative path within an explicitly selected task.
            exact = [c for c in candidates if c["path"] == str(image)]
            candidates = exact or ([c for c in candidates if c["rel_path"] == rel] if source_task_id else [])
        frame = candidates[0] if len(candidates) == 1 else None
        if not frame and source_task_id:
            issues.append({"image": rel, "message": "在指定抽帧任务中无法唯一匹配文件哈希"})
            continue
        try:
            phash = frame["phash"] if frame else perceptual_hash(image)
        except (OSError, ValueError):
            issues.append({"image": rel, "message": "图片无法解码"})
            continue
        seeded.append(
            SeedCaptionItem(
                rel,
                str(image),
                info.digest,
                phash,
                frame["id"] if frame else None,
                tuple(json.loads(frame["tags_json"])) if frame else (),
                info=replace(info, phash=phash),
            )
        )
    return seeded, issues
