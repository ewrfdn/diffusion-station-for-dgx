"""The editor and the ZIP importer share image validation and one owner transaction."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable, Iterable, Iterator
from io import BytesIO
from pathlib import Path
from zipfile import ZipInfo

from PIL import Image
from pydantic import ValidationError

from ..schemas.validation_cases import ImageCollection, Uploaded
from ..utils.errors import ServiceError
from ..utils.ids import make_id
from ..utils.time import utc_now_iso
from .caption_archive import MAX_ARCHIVE_BYTES, MAX_IMAGE_BYTES, checked_entry_name
from .directories import PREVIEW_IMAGE_MIME
from .image_gc_queue import release_candidates
from .images import ImageConflict, stage_inputs
from .val_prompt_item_images import replace_inputs
from .val_prompt_items import new_item_id
from .val_prompt_sets import val_prompt_revision

ImageFile = tuple[str, Callable[[], bytes]]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_PIXELS = 40_000_000


def invalid_fields(error: ValidationError, context: str) -> ServiceError:
    detail = error.errors(include_input=False, include_url=False)[0]
    field = ".".join(str(s) for s in detail["loc"])
    return ServiceError(422, f"{context} {field} {detail['msg']}".strip())


def image_filename(name: str) -> str:
    entry = ZipInfo(name)
    entry.flag_bits |= 0x800
    if (not name or "/" in name or "\\" in name or Path(name).suffix.lower() not in EXTENSIONS
            or checked_entry_name(entry) != name):
        raise ServiceError(422, "图片文件名无效，仅支持 PNG、JPEG 和 WebP")
    return name


def read_images(files: Iterable[ImageFile]) -> Iterator[tuple[str, bytes]]:
    total = 0
    for name, read in files:
        image_filename(name)
        data = read()
        total += len(data)
        if len(data) > MAX_IMAGE_BYTES or total > MAX_ARCHIVE_BYTES:
            raise ServiceError(413, "单张图不能超过 64 MiB，图片总大小不能超过 2 GiB")
        try:
            with Image.open(BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as image:
                if image.width * image.height > MAX_PIXELS:
                    raise ServiceError(413, f"图片「{name}」超过 4000 万像素")
                if image.get_format_mimetype() != PREVIEW_IMAGE_MIME[Path(name).suffix.lower()]:
                    raise ServiceError(422, f"「{name}」的扩展名与图片内容不匹配")
                if getattr(image, "is_animated", False):
                    raise ServiceError(422, f"「{name}」请使用静态图片")
                image.load()
            with Image.open(BytesIO(data)) as image:
                image.verify()
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
            raise ServiceError(422, f"图片「{name}」损坏或格式不支持") from exc
        yield name, data


def save_image_set(training, group: ImageCollection, files: list[ImageFile], set_id: str | None = None) -> dict:
    uploads = {ref.upload for item in group.items for ref in item.images if isinstance(ref, Uploaded)}
    if uploads != set(range(len(files))):
        raise ServiceError(422, "上传的图片文件与条目中的图片编号不匹配")
    if bool(group.revision) != bool(set_id):
        raise ServiceError(422, "修改图像集合时请提供当前集合的 revision")

    try:
        with stage_inputs(training.db_path, read_images(files)) as publish, training._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            now = utc_now_iso()
            source_id = set_id or group.source_set_id
            previous = []
            if source_id:
                current = training.val_prompt_sets.read_in_transaction(db, source_id)
                if current is None:
                    raise ServiceError.not_found("验证集合")
                if current["kind"] != "image":
                    raise ServiceError(409, "源集合必须是图像集合")
                if (group.revision or group.source_revision) != val_prompt_revision(current):
                    raise ServiceError(409, "验证集合已变更，请刷新后重试")
                previous = current["items"]
            # Copies may reuse the source's pinned images, never its item IDs.
            existing = {item["id"]: item for item in previous} if set_id else {}
            if set_id:
                db.execute(
                    "UPDATE val_prompt_sets SET name=?, description=?, updated_at=? WHERE id=?",
                    (group.name, group.description, now, set_id),
                )
            else:
                set_id = make_id("vps")
                db.execute(
                    """INSERT INTO val_prompt_sets (id, name, description, kind, created_at, updated_at)
                       VALUES (?,?,?,'image',?,?)""", (set_id, group.name, group.description, now, now),
                )
            pins = {ref["image_id"]: ref["original_name"] for item in previous for ref in item.get("images", [])}
            keep = [item.id for item in group.items if item.id is not None]
            if len(set(keep)) != len(keep) or not set(keep) <= existing.keys():
                raise ServiceError(422, "条目 ID 重复或不属于当前集合")
            # Preserve IDs across moves without tripping UNIQUE(set_id, sort_order).
            db.executemany("DELETE FROM val_prompt_items WHERE id=?", [(i,) for i in existing.keys() - keep])
            if keep:
                db.execute("UPDATE val_prompt_items SET sort_order=-1-sort_order WHERE set_id=?", (set_id,))
            published = publish(db)
            for index, item in enumerate(group.items):
                item_id = item.id or new_item_id()
                use_trigger = item.use_trigger
                if item.id and "use_trigger" not in item.model_fields_set:
                    use_trigger = existing[item.id]["use_trigger"]
                values = (index, item.mode, item.label, item.prompt_text, use_trigger, int(item.seed), now, item_id)
                if item.id:
                    db.execute(
                        """UPDATE val_prompt_items SET sort_order=?, mode=?, label=?, prompt_text=?,
                           use_trigger=?, seed=?, updated_at=? WHERE id=?""", values,
                    )
                else:
                    db.execute(
                        """INSERT INTO val_prompt_items
                           (sort_order, mode, label, prompt_text, use_trigger, seed, updated_at, id, created_at, set_id)
                           VALUES (?,?,?,?,?,?,?,?,?,?)""", (*values, now, set_id),
                    )
                inputs = []
                for ref in item.images:
                    if isinstance(ref, Uploaded):
                        inputs.append(published[ref.upload])
                    elif ref.image_id in pins:
                        inputs.append((ref.image_id, pins[ref.image_id]))
                    else:
                        raise ServiceError(422, f"第 {index + 1} 条使用了不属于本集合的图片")
                replace_inputs(db, item_id, inputs)
            release_candidates(db)
            return training.val_prompt_sets.read_in_transaction(db, set_id)
    except sqlite3.IntegrityError as exc:
        if "val_prompt_sets.name" in str(exc):
            raise ServiceError(409, f"验证集合「{group.name}」已存在，请更换名称") from exc
        raise
    except ImageConflict as exc:
        raise ServiceError(409, str(exc)) from exc
