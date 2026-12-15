import asyncio
import hashlib
import logging
import os
import re
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from PIL import Image, ImageOps

from ..models.captions import CaptionRepository, ThumbnailSource, ThumbnailSources
from .captioning import IMAGE_EXTENSIONS
from .directories import STAGING_PREFIX, DirectoryService
from .errors import ServiceError
from .gallery import resolve_image
from .result_files import is_link

logger = logging.getLogger("uvicorn.error")
SIZE = 512


def _signature(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _encode(stream: BinaryIO) -> bytes:
    with Image.open(stream, formats=("JPEG", "PNG", "WEBP")) as image:
        # Resize before applying EXIF orientation so JPEG can use reduced decoding.
        image.thumbnail((SIZE, SIZE), Image.Resampling.LANCZOS)
        ImageOps.exif_transpose(image, in_place=True)
        output = BytesIO()
        image.save(output, "WEBP", quality=80, method=2)
        return output.getvalue()


def _publish(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.parent.resolve(strict=True) != target.parent:
        raise OSError("Redirected thumbnail directory")
    path = None
    try:
        with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
            path = Path(temp.name)
            temp.write(data)
        path.replace(target)
    finally:
        if path is not None:
            path.unlink(missing_ok=True)


def _cached_webp(target: Path) -> bytes | None:
    if target.is_file():
        data = target.read_bytes()
        if (
            data[:4] == b"RIFF"
            and data[8:12] == b"WEBP"
            and int.from_bytes(data[4:8], "little") == len(data) - 8
        ):
            return data
    return None


class ThumbnailService:
    def __init__(self, captions: CaptionRepository, directories: DirectoryService):
        self.captions = captions
        self.directories = directories
        self.root = captions.db_path.resolve().parent / f"{STAGING_PREFIX}thumbnails" / f"v1-{SIZE}"
        self._slots = asyncio.Semaphore(min(6, os.cpu_count() or 1))
        self._pending: dict[str, asyncio.Task[bytes | None]] = {}

    async def get(self, digest: str) -> bytes | None:
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            return None
        # Only the event loop touches _pending. Waiters consume no worker threads.
        task = self._pending.get(digest)
        if task is None:
            task = asyncio.create_task(self._load(digest))
            self._pending[digest] = task
        return await asyncio.shield(task)

    async def _load(self, digest: str) -> bytes | None:
        try:
            async with self._slots:
                return await asyncio.to_thread(self._resolve, digest)
        finally:
            self._pending.pop(digest, None)

    def _resolve(self, digest: str) -> bytes | None:
        # If a scan, deletion or collection recycle committed during decoding, recheck
        # eligibility once against the new cache before returning any bytes.
        for _ in range(2):
            sources = self.captions.thumbnail_sources
            data = self._lookup(digest, sources)
            if sources is self.captions.thumbnail_sources:
                return data
        return None

    def _lookup(self, digest: str, sources: ThumbnailSources) -> bytes | None:
        target = self.root / digest[:2] / f"{digest}.webp"
        cached = sources.get(digest)
        if cached is not None:
            data = self._read(cached, digest, target)
            if data is not None:
                return data

        # Recheck all eligible copies, including a cached path that may have
        # failed transiently. Fresh sources must pass the full hash check.
        for source in self.captions.thumbnail_paths(digest):
            # The gallery listing already checked the output root. On a cold
            # lookup we must establish the same boundary before caching a frame.
            if source.frame_root is not None:
                try:
                    if self.directories.resolve("output", str(source.frame_root)) != source.frame_root:
                        continue
                except ServiceError:
                    continue
            data = self._read(source, digest, target)
            if data is not None:
                sources.remember(digest, source)
                return data
        return None

    @staticmethod
    def _read(source: ThumbnailSource, digest: str, target: Path) -> bytes | None:
        path = source.path
        try:
            if source.frame_root is not None:
                relative = path.relative_to(source.frame_root).as_posix()
                if resolve_image(source.frame_root, relative) != path:
                    return None
            elif (
                not path.is_absolute()
                or path.suffix.lower() not in IMAGE_EXTENSIONS
                or is_link(path)
                or not path.is_file()
                or path.resolve(strict=True) != path
            ):
                return None
            if target.resolve() != target or is_link(target):
                return None
            signature = _signature(path.stat())
            cached = _cached_webp(target)
            if cached is not None and source.verified == signature:
                return cached
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    return None
                if cached is None:
                    stream.seek(0)
                    data = _encode(stream)
                else:
                    data = cached
            if _signature(path.stat()) != signature:
                return None
            source.verified = signature
            if cached is not None:
                return data
        except (OSError, RuntimeError, ValueError, SyntaxError, Image.DecompressionBombError):
            return None
        try:
            _publish(target, data)
        except OSError:
            # A read-only or full cache directory need not break the preview.
            logger.warning("Could not store thumbnail %s", digest, exc_info=True)
        return data
