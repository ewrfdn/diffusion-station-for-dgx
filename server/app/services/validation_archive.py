"""One validation set per ZIP. Each root JSON is a complete validation case."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import stat
import unicodedata
import zlib
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import SpooledTemporaryFile, TemporaryDirectory
from typing import BinaryIO
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from pydantic import ValidationError

from ..schemas.val_prompts import MAX_VAL_PROMPTS
from ..schemas.validation_cases import (
    ArchiveCase,
    CollectionInfo,
    ImageCase,
    ImageCollection,
    Uploaded,
)
from ..utils.errors import ServiceError
from ..utils.paths import is_link
from .caption_archive import (
    MAX_ARCHIVE_BYTES,
    MAX_ENTRIES,
    MAX_IMAGE_BYTES,
    ZipReader,
    checked_entry_name,
)
from .images import ImageConflict, managed_path, managed_root
from .validation_collections import (
    EXTENSIONS,
    image_filename,
    invalid_fields,
    read_images,
    save_image_set,
)

MAX_CASE_BYTES = 128 * 1024
MAX_ZIP_BYTES = MAX_ARCHIVE_BYTES + MAX_CASE_BYTES * MAX_VAL_PROMPTS + 16 * 1024**2


def _key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _order(name: str):
    return (tuple(int(s) if s.isascii() and s.isdecimal() else _key(s) for s in re.split("([0-9]+)", name)), name)


def _index(archive: ZipFile):
    cases = {}
    images = {}
    seen = set()
    total = 0
    if len(archive.infolist()) > MAX_ENTRIES:
        raise ServiceError(413, "ZIP 内文件数量过多")
    for entry in archive.infolist():
        name = checked_entry_name(entry)
        if _key(name) in seen:
            raise ServiceError(422, f"ZIP 文件名重复或大小写冲突「{name}」")
        seen.add(_key(name))
        if "\\" in entry.orig_filename or entry.compress_type not in (ZIP_DEFLATED, ZIP_STORED):
            raise ServiceError(422, "ZIP 路径请使用 /，压缩方式仅支持存储和 Deflate")
        if name == "images/" and entry.file_size == 0:
            continue
        if stat.S_ISDIR(entry.external_attr >> 16) or entry.is_dir():
            raise ServiceError(422, "ZIP 内只允许 images/ 目录")
        if "/" not in name and name.lower().endswith(".json") and len(name) > 5:
            if entry.file_size > MAX_CASE_BYTES:
                raise ServiceError(413, f"{name} 超过 128 KiB")
            cases[name] = entry
        elif name.startswith("images/") and name.count("/") == 1 and Path(name).suffix.lower() in EXTENSIONS:
            total += entry.file_size
            if entry.file_size > MAX_IMAGE_BYTES or total > MAX_ARCHIVE_BYTES:
                raise ServiceError(413, "单张图不能超过 64 MiB，图片总大小不能超过 2 GiB")
            images[name] = entry
        else:
            raise ServiceError(422, f"不支持「{name}」，请将用例 JSON 放在根目录，图片放在 images/ 下")
    if not 1 <= len(cases) <= MAX_VAL_PROMPTS:
        raise ServiceError(422, f"请在 ZIP 根目录放置 1–{MAX_VAL_PROMPTS} 个 JSON 用例")
    return cases, images, "images/" in seen


def _unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"重复的 JSON 字段「{key}」")
        result[key] = value
    return result


def _read_entry(archive: ZipFile, entry: ZipInfo) -> bytes:
    # ZipReader also caps single reads to protect the central directory. A valid
    # stored image can be larger, so stream it using bounded reads.
    with archive.open(entry) as source, BytesIO() as data:
        shutil.copyfileobj(source, data, length=1024 * 1024)
        if data.tell() != entry.file_size:
            raise BadZipFile("Incomplete validation entry")
        return data.getvalue()


def _case(archive: ZipFile, entry: ZipInfo, name: str) -> ArchiveCase:
    try:
        raw = _read_entry(archive, entry).decode("utf-8-sig")
        obj = json.loads(raw, object_pairs_hook=_unique_keys)
        return ArchiveCase.model_validate(obj)
    except ValidationError as exc:
        raise invalid_fields(exc, name) from exc
    except (ValueError, RecursionError) as exc:
        raise ServiceError(422, f"{name} 不是有效的 UTF-8 JSON：{exc}") from exc


def _import(training, archive: ZipFile, filename: str, preview: bool, name: str | None) -> dict:
    cases, images, image_dir = _index(archive)
    meta = meta_file = kind = None
    rows = []
    used = {}
    references = 0
    for key in sorted(cases, key=_order):
        case = _case(archive, cases[key], key)
        if case.collection is not None:
            if meta and case.collection != meta:
                raise ServiceError(422, f"{meta_file} 与 {key} 的 collection 不一致")
            meta, meta_file = case.collection, key
        row_kind = "text" if case.mode == "t2i" else "image"
        if kind and kind != row_kind:
            raise ServiceError(422, f"{key} 与其他条目类型不同，T2I 和图像用例请分开打包")
        kind = row_kind
        for pos, path in enumerate(case.images or (), 1):
            if path not in images:
                raise ServiceError(422, f"{key} 的图 {pos} 缺少 {path}，请检查 images/ 路径和大小写")
            used.setdefault(path, len(used))
            references += 1
        rows.append((key, case))
    if kind == "text" and (images or image_dir):
        raise ServiceError(422, "T2I 集合只允许根目录的 JSON，不应包含图片或 images/ 目录")
    try:
        info = CollectionInfo(
            name=name if name is not None else (meta.name if meta else Path(filename.replace("\\", "/")).stem),
            description=meta.description if meta else "",
        )
    except ValidationError as exc:
        raise invalid_fields(exc, "集合信息") from exc
    files = [(path.split("/")[1], partial(_read_entry, archive, images[path])) for path in used]
    if preview:
        digests = {hashlib.sha256(data).hexdigest() for _, data in read_images(files)}
        with training._connect() as db:
            db.execute("BEGIN")
            conflict = db.execute("SELECT 1 FROM val_prompt_sets WHERE name=?", (info.name,)).fetchone()
            reused = sum(1 for digest in digests if db.execute(
                "SELECT 1 FROM images WHERE file_sha256=?", (digest,),
            ).fetchone())
        return {
            **info.model_dump(), "kind": kind, "name_conflict": bool(conflict),
            "item_count": len(rows), "reference_count": references, "unique_count": len(digests),
            "new_count": len(digests) - reused, "reused_count": reused,
            "unused_images": sorted(images.keys() - used.keys(), key=_order),
            "items": [{"filename": key, **case.model_dump(exclude={"schema_version", "collection"}, exclude_none=True)}
                      for key, case in rows],
        }
    if kind == "text":
        try:
            return training.val_prompt_sets.create(info.name, info.description, [
                case.model_dump(include={"label", "prompt_text", "use_trigger", "aspect_ratio", "seed"}) for _, case in rows
            ])
        except sqlite3.IntegrityError as exc:
            raise ServiceError(409, f"验证集合「{info.name}」已存在，请更换名称") from exc
    items = [
        ImageCase(mode=case.mode, label=case.label, prompt_text=case.prompt_text, use_trigger=case.use_trigger,
                  seed=case.seed,
                  images=[Uploaded(upload=used[p]) for p in case.images])
        for _, case in rows
    ]
    return save_image_set(training, ImageCollection(**info.model_dump(), items=items), files)


def import_set(training, stream: BinaryIO, filename: str, *, preview: bool, name: str | None = None) -> dict:
    if stream.seek(0, os.SEEK_END) > MAX_ZIP_BYTES:
        raise ServiceError(413, "ZIP 文件过大")
    stream.seek(0)
    try:
        with ZipFile(ZipReader(stream)) as archive:
            return _import(training, archive, filename, preview, name)
    except (BadZipFile, EOFError, NotImplementedError, UnicodeError, zlib.error, ValueError) as exc:
        raise ServiceError(422, "ZIP 压缩包无效或损坏，请重新打包") from exc


def _unique_name(original: str, digest: str, taken: set[str]) -> str:
    try:
        name = image_filename(original)
    except ServiceError:
        name = digest + Path(original).suffix.lower()
    path = Path(name)
    n = 1
    while _key(name) in taken:
        n += 1
        name = f"{path.stem}-{n}{path.suffix}"
        if len(name.encode("utf-8")) > 255:
            name = f"{digest}-{n}{path.suffix}"
    taken.add(_key(name))
    return "images/" + name


def _snapshot(training, set_id: str, folder: Path):
    """Hold same-filesystem links until the ZIP is complete. Never lock SQLite during compression."""
    root = managed_root(training.db_path)
    pinned = {}
    names = set()
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        group = training.val_prompt_sets.read_in_transaction(db, set_id)
        if group is None:
            raise ServiceError.not_found("验证集合")
        for index, row in enumerate(group["items"], 1):
            for ref in row.get("images", []):
                digest = ref["file_sha256"]
                if digest in pinned:
                    continue
                label = f"第 {index} 条的图 {ref['position'] + 1}「{ref['original_name']}」"
                rel = db.execute("SELECT managed_relpath FROM images WHERE id=?", (ref["image_id"],)).fetchone()[0]
                dest = folder / str(len(pinned))
                try:
                    os.link(managed_path(root, rel or ""), dest)
                except (OSError, ImageConflict) as exc:
                    raise ServiceError(409, f"{label} 原图不可用，无法导出") from exc
                pinned[digest] = (_unique_name(ref["original_name"], digest, names), dest, label)
    return group, pinned


def _write(archive: ZipFile, group: dict, pinned: dict):
    if not 1 <= len(group["items"]) <= MAX_VAL_PROMPTS:
        raise ServiceError(409, "请先检查验证集合的条目数")
    for index, row in enumerate(group["items"], 1):
        payload = {
            "schema_version": 1, "mode": row["mode"], "label": row["label"],
            "prompt_text": row["prompt_text"], "use_trigger": row["use_trigger"], "seed": str(row["seed"]),
        }
        if row.get("aspect_ratio", "auto") != "auto":
            payload["aspect_ratio"] = row["aspect_ratio"]
        if index == 1:
            payload["collection"] = {"name": group["name"], "description": group["description"]}
        if row.get("images"):
            payload["images"] = [pinned[image["file_sha256"]][0] for image in row["images"]]
        if (row["mode"] == "t2i") != (group["kind"] == "text"):
            raise ServiceError(409, f"第 {index} 条与集合类型不符")
        try:
            ArchiveCase.model_validate(payload)
        except ValidationError as exc:
            raise invalid_fields(exc, f"第 {index} 条") from exc
        data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
        if len(data) > MAX_CASE_BYTES:
            raise ServiceError(413, f"第 {index} 条 JSON 过大")
        archive.writestr(f"{index:04}.json", data, compress_type=ZIP_DEFLATED)
    total = 0
    for digest, (name, path, label) in pinned.items():
        hasher = hashlib.sha256()
        size = path.stat().st_size
        total += size
        if size > MAX_IMAGE_BYTES or total > MAX_ARCHIVE_BYTES:
            raise ServiceError(413, "图片超过导入限额，请拆分集合")
        with path.open("rb") as source, archive.open(name, "w") as target:
            while block := source.read(1024 * 1024):
                hasher.update(block)
                target.write(block)
        if hasher.hexdigest() != digest:
            raise ServiceError(409, f"{label} 内容发生变化，无法导出")


def export_set(training, set_id: str):
    stream = SpooledTemporaryFile(max_size=8 * 1024**2)  # noqa: SIM115 - closed after HTTP streaming
    try:
        root = managed_root(training.db_path)
        if root.resolve() != root or is_link(root):
            raise ServiceError(409, "受管图片目录不可用")
        root.mkdir(mode=0o700, exist_ok=True)
        with TemporaryDirectory(dir=root) as tmp, ZipFile(stream, "w") as archive:
            group, pinned = _snapshot(training, set_id, Path(tmp))
            _write(archive, group, pinned)
        size = stream.tell()
        stream.seek(0)
        return group["name"], stream, size
    except BaseException:
        stream.close()
        raise
