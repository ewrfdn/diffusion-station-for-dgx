"""Resolve the requested image record before consulting the shared WebP store."""

import asyncio
import os
import re
from dataclasses import replace
from pathlib import Path

from PIL import Image

from ..config import Settings
from ..schemas.image_cache import (
    ImageResult,
    ImageSource,
    ImageType,
    ThumbnailIdentity,
    Variant,
)
from ..utils.errors import ServiceError
from ..utils.hashing import stream_hash
from ..utils.paths import IMAGE_EXTENSIONS, is_link
from .caption_items import CaptionItemService
from .directories import PREVIEW_IMAGE_MIME, STAGING_PREFIX, DirectoryService
from .evaluations import evaluation_directory
from .gallery import resolve_image
from .generated_images import mark_unavailable, update_sample_identity
from .images import managed_path, managed_root
from .lora_eval_samples import eval_source, sample
from .lora_samples import train_source
from .preference_candidates import candidate_source
from .thumbnails import SIZE, WebPStore, signature
from .training import TrainingService


class ImageCacheService:
    def __init__(
        self,
        captions: CaptionItemService,
        training: TrainingService,
        directories: DirectoryService,
        settings: Settings,
    ):
        self.captions = captions
        self.training = training
        self.directories = directories
        self.settings = settings
        self.sources = {
            "frame": captions.frame_sources,
            "caption": captions.caption_sources,
            "train_sample": training.train_sources,
            "eval_sample": training.eval_sources,
            "preference_candidate": training.candidate_sources,
        }
        self.root = settings.db_path.resolve().parent / f"{STAGING_PREFIX}thumbnails" / f"v1-{SIZE}"
        self.webp = WebPStore(self.root)
        self._slots = asyncio.Semaphore(min(6, os.cpu_count() or 1))
        self._pending: dict[tuple, asyncio.Task[ImageResult | None]] = {}

    async def get_input(self, kind: str, owner: str, position: int, index: int, variant: Variant) -> ImageResult | None:
        # Always look up the live business association. Shared IDs alone grant no access.
        async with self._slots:
            return await asyncio.to_thread(self._resolve_input, kind, owner, position, index, variant)

    def _resolve_input(self, kind, owner, position, index, variant):
        table, predicate = {
            "validation": ("val_prompt_item_images", "r.item_id=?"),
            "generated": ("generated_image_inputs", "r.generated_image_id=?"),
            "val_cache": ("val_prompt_cache_images", "r.feature_cache_id=? AND r.prompt_index=?"),
        }[kind]
        args = (position, owner, index) if kind == "val_cache" else (position, owner)
        with self.training._connect() as db:
            row = db.execute(
                f"""SELECT i.managed_relpath,i.file_sha256,i.media_type FROM {table} r
                    JOIN images i ON i.id=r.image_id WHERE r.position=? AND {predicate}""", args,
            ).fetchone()
        if not row or not row[0]:
            return None
        try:
            path = managed_path(managed_root(self.training.db_path), row[0])
            info = path.stat()
            stamp = signature(info)
            with path.open("rb") as stream:
                if stream_hash(stream) != row[1] or signature(path.stat()) != stamp:
                    return None
            if variant == "thumbnail":
                target, stat, data, tag = self.webp.get(path, row[1], stamp, None)
                return ImageResult(tag, "image/webp", target, stat, data)
            return ImageResult(row[1], row[2], path, info)
        except (OSError, RuntimeError, ValueError, SyntaxError):
            return None

    async def get(self, kind: ImageType, item_id: str, variant: Variant) -> ImageResult | None:
        if kind in ("frame", "caption"):
            if not re.fullmatch(r"[1-9][0-9]{0,18}", item_id) or int(item_id) >= 2**63:
                return None
        elif not re.fullmatch(r"[A-Za-z0-9_-]{1,255}", item_id):
            return None
        # Coalesce only identical, equally authorized records. A deletion or
        # replacement prevents later readers from joining an earlier request.
        key = (kind, item_id, variant, self.sources[kind].generation)
        task = self._pending.get(key)
        if task is None:
            task = asyncio.create_task(self._load(key))
            self._pending[key] = task
        return await asyncio.shield(task)

    async def _load(self, key: tuple) -> ImageResult | None:
        try:
            async with self._slots:
                return await asyncio.to_thread(self._resolve, *key[:3])
        finally:
            self._pending.pop(key, None)

    def _lookup(self, kind: ImageType, item_id: str) -> ImageSource | None:
        if kind == "frame":
            return self.captions.frame_source(int(item_id))
        if kind == "caption":
            return self.captions.caption_source(int(item_id))
        if kind == "train_sample":
            row = self.training.lora_samples.get(item_id)
            return train_source(row) if row else None
        if kind == "preference_candidate":
            return candidate_source(self.training, item_id)
        return eval_source(sample(self.training, item_id))

    def _path(self, kind: ImageType, source: ImageSource) -> Path:
        path = source.path
        if kind == "frame":
            root = source.frame_root
            if root is None or self.directories.resolve("output", str(root)) != root:
                raise FileNotFoundError("Frame directory is unavailable")
            if resolve_image(root, path.relative_to(root).as_posix()) != path:
                raise FileNotFoundError("Frame is not in the gallery")
        elif source.archived and kind in ("train_sample", "eval_sample", "preference_candidate"):
            gid = source.generated_image_id or ""
            if not re.fullmatch(r"gi_[0-9a-f]{32}([0-9a-f]{32})?", gid):
                raise FileNotFoundError("Invalid generated image")
            path = self.settings.train_work_root.resolve() / "generated" / gid / "image.png"
        elif kind == "eval_sample":
            directory = evaluation_directory(self.settings, source.owner_id)
            if source.retry_count:
                directory = directory / f"retry_{source.retry_count}"
            path = directory / path
        elif kind == "train_sample":
            if not re.fullmatch(r"[A-Za-z0-9_-]+", source.owner_id):
                raise FileNotFoundError("Invalid training job")
            root = self.settings.train_work_root.resolve() / "jobs" / source.owner_id / "samples"
            if not path.is_relative_to(root):
                raise FileNotFoundError("Sample is outside its training job")
        if (
            not path.is_absolute()
            or path.suffix.lower() not in IMAGE_EXTENSIONS
            or is_link(path)
            or path.resolve(strict=True) != path
            or not path.is_file()
        ):
            raise FileNotFoundError("Unavailable image")
        return path

    def _resolve(self, kind: ImageType, item_id: str, variant: Variant) -> ImageResult | None:
        cache = self.sources[kind]
        # A concurrent deletion, re-scan or callback can complete while we read.
        # Recheck the current row once, without falling back to another record.
        for attempt in range(2):
            generation = cache.generation
            source = cache.get(item_id) if not attempt else None
            try:
                source = source or self._lookup(kind, item_id)
                if source is None:
                    return None
                path = self._path(kind, source)
                info = path.stat()
                if info.st_size == 0:
                    if source.generated_image_id:
                        mark_unavailable(self.training, source, invalid=True)
                        cache.forget(item_id)
                    return None
                stamp = signature(info)
                digest = source.digest
                if stamp != source.verified or not digest:
                    with path.open("rb") as stream:
                        if signature(os.fstat(stream.fileno())) != stamp:
                            continue
                        digest = stream_hash(stream)
                    if signature(path.stat()) != stamp:
                        continue
                    if kind in ("frame", "caption"):
                        if digest != source.digest:
                            return None
                    elif (not source.available or digest != source.digest or info.st_size != source.size
                          or digest != source.catalog_digest):
                        with Image.open(path) as original:
                            dimensions = original.size
                            mime = original.get_format_mimetype()
                            original.verify()
                        if signature(path.stat()) != stamp or not update_sample_identity(
                            self.training, kind, item_id, source, digest, info.st_size, dimensions, mime=mime
                        ):
                            continue
                        source = replace(source, catalog_digest=digest)
                    source = replace(source, verified=stamp, digest=digest, size=info.st_size, thumbnail=None, available=True)
                if variant == "thumbnail":
                    target, stat, data, tag = self.webp.get(path, digest, stamp, source.thumbnail)
                    if stat is not None:
                        source = replace(source, thumbnail=ThumbnailIdentity(tag, signature(stat)))
                    result = ImageResult(tag, "image/webp", target, stat, data, source.generated_image_id)
                else:
                    result = ImageResult(digest, PREVIEW_IMAGE_MIME[path.suffix.lower()], path, info,
                                         generated_image_id=source.generated_image_id)
                if signature(path.stat()) != stamp:
                    continue
                if cache.remember(item_id, source, generation) is not None:
                    return result
            except ServiceError as exc:
                if exc.status_code >= 500:
                    raise
                return None
            except FileNotFoundError:
                if source and source.generated_image_id:
                    mark_unavailable(self.training, source)
                    cache.forget(item_id)
                continue
            except (Image.UnidentifiedImageError, Image.DecompressionBombError):
                if source and source.generated_image_id:
                    mark_unavailable(self.training, source, invalid=True)
                    cache.forget(item_id)
                return None
            except (OSError, RuntimeError, ValueError, SyntaxError):
                continue
        return None
