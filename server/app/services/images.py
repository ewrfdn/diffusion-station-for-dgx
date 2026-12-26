"""Shared content identity. File access and visibility stay with the owning business record."""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from PIL import Image

from ..schemas.image_cache import ImageInfo
from ..utils.hashing import stream_hash
from ..utils.paths import is_link
from .directories import STAGING_PREFIX
from .thumbnails import signature

_FORMATS = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "GIF": "image/gif"}


class ImageConflict(ValueError):
    """The file, its expected identity or the catalog disagrees."""


def inspect_image(path: Path, *, expected: str | None = None, phash: str | None = None) -> ImageInfo:
    """Read the bytes once for SHA-256. A matching filename alone is never proof of identity."""
    if not path.is_absolute() or is_link(path) or path.resolve(strict=True) != path or not path.is_file():
        raise ImageConflict("图片路径不可用")
    stamp = signature(path.stat())
    with path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        if not stat.st_size or signature(stat) != stamp:
            raise ImageConflict("图片为空或正在变化")
        digest = stream_hash(stream)
        if expected is not None and digest != expected:
            raise ImageConflict("图片内容与原记录不一致")
        stream.seek(0)
        with Image.open(stream, formats=tuple(_FORMATS)) as image:
            width, height = image.size
            mime = _FORMATS[image.format]
            image.verify()
    if signature(path.stat()) != stamp:
        raise ImageConflict("读取期间图片已变化")
    return ImageInfo(digest, stat.st_size, width, height, mime, phash)


def register_image(db: sqlite3.Connection, info: ImageInfo) -> int:
    """Called in the owner's write transaction, after any expensive I/O."""
    if not db.in_transaction:
        raise RuntimeError("Image registration requires an owner transaction")
    row = db.execute(
        "SELECT id,file_size_bytes,width,height,media_type,phash FROM images WHERE file_sha256=?",
        (info.digest,),
    ).fetchone()
    facts = (info.size, info.width, info.height, info.mime)
    if row is None:
        return db.execute(
            """INSERT INTO images(file_sha256,file_size_bytes,width,height,media_type,phash)
               VALUES(?,?,?,?,?,?) RETURNING id""",
            (info.digest, *facts, info.phash),
        ).fetchone()[0]
    if tuple(row[1:5]) != facts:
        raise ImageConflict("相同 SHA-256 的文件大小、尺寸或格式不一致")
    # An imported image may acquire its perceptual hash later. pHash is
    # for similarity search, never the identity of a byte stream.
    if row[5] is None and info.phash:
        db.execute("UPDATE images SET phash=? WHERE id=? AND phash IS NULL", (info.phash, row[0]))
    return row[0]


def managed_path(root: Path, relpath: str) -> Path:
    """Only the private, write-once namespace is eligible for shared-file GC."""
    if not re.fullmatch(r"[a-f0-9]{2}/[a-f0-9]{32}\.(jpg|png|webp|gif)", relpath):
        raise ImageConflict("无效的受管图片路径")
    path = root / relpath
    if path.resolve() != path or is_link(root) or is_link(path.parent) or is_link(path):
        raise ImageConflict("受管图片路径不可包含链接")
    return path


def managed_root(db_path: Path) -> Path:
    return db_path.resolve().parent / f"{STAGING_PREFIX}images"


@contextmanager
def stage_inputs(db_path: Path, files: Iterable[tuple[str, bytes]]):
    """Prepare original bytes outside a DB transaction, not links to mutable source files.

    The caller must own the inner transaction through commit. Clean up only
    the files this invocation created if publishing or committing fails.
    """
    root = managed_root(db_path)
    if root.resolve() != root or is_link(root):
        raise ImageConflict("受管图片目录不可用")
    root.mkdir(mode=0o700, exist_ok=True)
    created = []
    with TemporaryDirectory(dir=root) as folder:
        staged = []
        for pos, (name, data) in enumerate(files):
            path = Path(folder) / str(pos)
            with path.open("xb") as out:
                out.write(data)
                out.flush()
                os.fsync(out.fileno())
            staged.append((name, path, inspect_image(path)))

        def publish(db):
            result = []
            for name, source, info in staged:
                image_id = register_image(db, info)
                rel = db.execute("SELECT managed_relpath FROM images WHERE id=?", (image_id,)).fetchone()[0]
                if rel is None:
                    ext = "jpg" if info.mime == "image/jpeg" else info.mime.split("/")[1]
                    rel = f"{info.digest[:2]}/{uuid4().hex}.{ext}"
                    target = managed_path(root, rel)
                    target.parent.mkdir(mode=0o700, exist_ok=True)
                    # Only link the private staging file, on the same filesystem.
                    os.link(source, target)
                    created.append(target)
                    db.execute("UPDATE images SET managed_relpath=? WHERE id=?", (rel, image_id))
                elif not managed_path(root, rel).is_file():
                    raise ImageConflict("受管图片文件缺失")
                result.append((image_id, name))
            return result

        try:
            yield publish
        except BaseException:
            for target in created:
                target.unlink(missing_ok=True)
            raise
