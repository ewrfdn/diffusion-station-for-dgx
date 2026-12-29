"""Read explicit offline pairs. User paths are ZIP lookups only and never filesystem paths."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import zlib
from contextlib import contextmanager
from pathlib import PurePosixPath
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from PIL import Image

from ..utils.errors import ServiceError
from .caption_archive import (
    MAX_ENTRIES,
    ZipReader,
    archive_filename,
    archive_key,
    checked_entry_name,
)

MAX_BYTES = 8 * 1024**3
MAX_FILE_BYTES = 16 * 1024**2
MAX_PAIRS = 4096
_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}


def _read(archive: ZipFile, info: ZipInfo) -> bytes:
    # Read in bounded chunks so a large PNG never trips the central-directory read cap.
    with archive.open(info) as src:
        raw = b"".join(iter(lambda: src.read(1024**2), b""))
    if len(raw) != info.file_size:
        raise BadZipFile(info.filename)
    return raw


def _unique_fields(fields):
    if len(dict(fields)) != len(fields):
        raise ValueError("duplicate JSON key")
    return dict(fields)


def _index(archive: ZipFile, *, require_mask: bool = True) -> list[dict]:
    if len(archive.infolist()) > MAX_ENTRIES:
        raise ServiceError(413, "ZIP 内文件和目录总数不能超过 20000")
    files, names, total = {}, set(), 0
    for entry in archive.infolist():
        name = checked_entry_name(entry)
        if (archive_key(name.rstrip("/")) in names or "\\" in entry.orig_filename
                or "." in name.split("/") or entry.compress_type not in (ZIP_STORED, ZIP_DEFLATED)):
            raise ServiceError(422, f"ZIP 路径重复或格式不受支持「{name}」")
        names.add(archive_key(name.rstrip("/")))
        if entry.is_dir() and not entry.file_size:
            continue
        if entry.is_dir() or stat.S_ISDIR(entry.external_attr >> 16):
            raise ServiceError(422, "ZIP 中有异常目录")
        total += entry.file_size
        if entry.file_size > MAX_FILE_BYTES or total > MAX_BYTES:
            raise ServiceError(413, "解压后单文件不能超过 16 MiB，合计不能超过 8 GiB")
        if not name.startswith("__MACOSX/") and not PurePosixPath(name).name.startswith(("._", ".DS_Store")):
            files[name] = entry
    manifests = [p for p in files if PurePosixPath(p).name == "pairs.jsonl"]
    if len(manifests) != 1 or manifests[0].count("/") > 1:
        raise ServiceError(422, "请在 ZIP 根目录或唯一的顶层文件夹内提供 pairs.jsonl")
    name = manifests[0]
    prefix = name.removesuffix("pairs.jsonl")
    lines = io.StringIO(_read(archive, files.pop(name)).decode("utf-8-sig"))
    result = []
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if len(result) >= MAX_PAIRS:
            raise ServiceError(413, "一个 RL 训练集最多 4096 对有效配对")
        error = f"pairs.jsonl 第 {line_no} 行"
        try:
            row = json.loads(line, object_pairs_hook=_unique_fields)
            if (not isinstance(row, dict) or set(row) - {"chosen", "rejected", "prompt", "mask"}
                    or not all(isinstance(v, str) and v.strip() for v in row.values())):
                raise ValueError()
            prompt = row["prompt"].strip()
            if "\x00" in prompt or len(prompt.encode()) > 64 * 1024:
                raise ValueError()
        except (ValueError, KeyError, RecursionError) as exc:
            raise ServiceError(422, f"{error} 需要有效的 prompt、chosen、rejected 和可选的 mask") from exc
        pair = {"prompt": prompt, "pair_id": f"p{len(result) + 1:06d}"}
        for role in ("chosen", "rejected", "mask"):
            if role == "mask" and role not in row:
                continue
            path = row.get(role, "")
            info = files.pop(prefix + path, None)
            ext = PurePosixPath(path).suffix.lower()
            if info is None or ext not in _FORMATS or (role == "mask" and ext != ".png"):
                raise ServiceError(422, f"{error} 的 {role} 文件不存在、重复引用或格式不支持")
            pair[role] = info
        result.append(pair)
    if files:
        raise ServiceError(422, f"ZIP 中有未列入清单的文件「{next(iter(files))}」")
    if not result:
        raise ServiceError(422, "pairs.jsonl 中没有配对")
    if require_mask and not any("mask" in pair for pair in result):
        raise ServiceError(422, "Mask DPO 集合至少需要一对附带灰度 Mask 的图片")
    return result


def read_image(archive: ZipFile, pair: dict, role: str, seen: set[bytes]) -> tuple[bytes, str]:
    entry = pair[role]
    suffix = PurePosixPath(entry.filename).suffix.lower()
    raw = _read(archive, entry)
    validate_image(raw, suffix, pair, role, seen)
    return raw, suffix


def validate_image(raw: bytes, suffix: str, pair: dict, role: str, seen: set[bytes]) -> None:
    error = f"{pair['pair_id']} 的 {role}"
    if not 0 < len(raw) <= MAX_FILE_BYTES or suffix not in _FORMATS or (role == "mask" and suffix != ".png"):
        raise ServiceError(422, f"{error} 文件大小或格式不支持")
    try:
        with Image.open(io.BytesIO(raw), formats=[_FORMATS[suffix]]) as image:
            if image.width * image.height > 4096**2 or max(image.size) > 8192:
                raise ServiceError(413, f"{error} 超过 16777216 像素或单边超过 8192 像素")
            if getattr(image, "is_animated", False) or image.getexif().get(274, 1) != 1:
                raise ServiceError(422, f"{error} 需要静态图片，请先应用 EXIF 方向")
            image.load()
            if role == "chosen":
                pair["width"], pair["height"] = image.size
            elif image.size != (pair["width"], pair["height"]):
                raise ServiceError(422, f"{error} 与正图尺寸不一致")
            if role == "mask":
                if image.mode != "L" or "transparency" in image.info or image.getextrema()[1] == 0:
                    raise ServiceError(422, f"{error} 必须为非全黑的 8 位单通道灰度 PNG")
            else:
                if ("A" in image.getbands() or "transparency" in image.info) and (
                    image.convert("RGBA").getextrema()[3][0] != 255
                ):
                    raise ServiceError(422, f"{error} 含透明区域，请先合并到不透明背景")
                digest = hashlib.sha256(image.convert("RGB").tobytes()).digest()
                if digest in seen:
                    raise ServiceError(422, f"{error} 与集合中的其他图片像素重复")
                seen.add(digest)
                pair[role + "_pixels"] = digest.hex()
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ServiceError(422, f"{error} 损坏或格式与扩展名不符") from exc


@contextmanager
def open_pairs(stream: BinaryIO, filename: str, *, require_mask: bool = True):
    archive_filename(filename)
    if stream.seek(0, os.SEEK_END) > MAX_BYTES:
        raise ServiceError(413, "配对 ZIP 不能超过 8 GiB")
    stream.seek(0)
    try:
        with ZipFile(ZipReader(stream)) as archive:
            yield archive, _index(archive, require_mask=require_mask)
    except (BadZipFile, EOFError, NotImplementedError, UnicodeError, zlib.error, ValueError) as exc:
        raise ServiceError(422, "配对 ZIP 无效或已损坏，请检查压缩包和 UTF-8 清单") from exc
