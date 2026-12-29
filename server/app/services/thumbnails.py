import hashlib
import logging
import os
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import BinaryIO

from PIL import Image, ImageOps

from ..schemas.image_cache import ThumbnailIdentity
from ..utils.paths import is_link

logger = logging.getLogger("uvicorn.error")
SIZE = 512


def signature(info: os.stat_result) -> tuple[int, ...]:
    # On Windows stat(path) and fstat(handle) can expose different ctime
    # semantics for the same file. Keep the change time on POSIX.
    common = info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns
    return common if os.name == "nt" else (*common, info.st_ctime_ns)


def encode_thumbnail(raw: bytes) -> bytes:
    return _encode(BytesIO(raw))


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


class WebPStore:
    """Share a single derivative by SHA-256, after each source has passed its own checks."""

    def __init__(self, root: Path):
        self.root = root
        # Bound the number of locks, including when the dataset has millions of hashes.
        self._locks = [Lock() for _ in range(64)]

    def get(
        self, path: Path, digest: str, verified: tuple[int, ...], previous: ThumbnailIdentity | None
    ) -> tuple[Path, os.stat_result | None, bytes | None, str]:
        """Return verified WebP metadata. Reuse the ETag without opening an unchanged derivative."""
        target = self.root / digest[:2] / f"{digest}.webp"
        with self._locks[int(digest[:2], 16) % len(self._locks)]:
            if target.resolve() != target or is_link(target):
                raise FileNotFoundError("Invalid thumbnail path")
            if target.is_file():
                info = target.stat()
                if previous is not None and signature(info) == previous.signature:
                    return target, info, None, previous.digest
                cached = _cached_webp(target)
                if cached is not None:
                    return target, info, cached, hashlib.sha256(cached).hexdigest()
            with path.open("rb") as stream:
                if signature(os.fstat(stream.fileno())) != verified:
                    raise FileNotFoundError("Source changed before decoding")
                data = _encode(stream)
                if signature(os.fstat(stream.fileno())) != verified:
                    raise FileNotFoundError("Source changed during decoding")
            try:
                _publish(target, data)
                info = target.stat()
            except OSError:
                # A read-only or full cache directory need not break the preview.
                logger.warning("Could not store thumbnail %s", digest, exc_info=True)
                info = None
            return target, info, data, hashlib.sha256(data).hexdigest()
