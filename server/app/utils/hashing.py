"""SHA-256 for files and open streams, and perceptual hashes for images."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

if TYPE_CHECKING:
    from PIL import Image


def stream_hash(stream: BinaryIO) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return stream_hash(stream)


def image_phash(image: Image.Image) -> str:
    import imagehash

    return str(imagehash.phash(image, hash_size=8)).lower()


def perceptual_hash(path: Path) -> str:
    from PIL import Image

    with Image.open(path) as image:
        return image_phash(image)
