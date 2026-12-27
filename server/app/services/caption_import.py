"""Prepare a flat, already annotated collection before acquiring the SQLite writer lock."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from zipfile import BadZipFile, ZipFile

from PIL import Image
from pydantic import TypeAdapter, ValidationError

from ..llm.annotation import load_annotation, validate_annotation
from ..llm.prompts.captioning import load_annotation_schema
from ..schemas.captions import Tags
from ..schemas.image_cache import ImageInfo
from ..utils.errors import ServiceError
from ..utils.hashing import perceptual_hash
from .caption_archive import CaptionEntry, archive_key, caption_entries, extract_image
from .images import inspect_image

MAX_JSON_BYTES = 1024**2
MAX_TOTAL_JSON_BYTES = 64 * 1024**2
_TAGS = TypeAdapter(Tags)
_ATTRIBUTES = TypeAdapter(dict[str, Any])


@dataclass(frozen=True, slots=True)
class ImportedCaption:
    name: str
    info: ImageInfo
    caption: str | None
    tags_json: str
    attribute_json: str


def _pairs(archive: ZipFile) -> list[tuple[CaptionEntry, CaptionEntry | None]]:
    """Pair siblings first. Separate image/JSON folders work for globally unique stems."""
    images = defaultdict(list)
    labels = defaultdict(dict)
    for entry in caption_entries(archive, include_json=True):
        path = entry.path
        stem = archive_key(path.stem)
        if path.suffix.lower() == ".json":
            labels[stem][archive_key(path.parent.as_posix())] = entry
        else:
            images[stem].append(entry)

    pairs = []
    for stem, group in images.items():
        candidates = labels[stem]
        if len(group) == len(candidates) == 1:
            pairs.append((group[0], next(iter(candidates.values()))))
            continue
        used = set()
        for image in group:
            folder = archive_key(image.path.parent.as_posix())
            if folder in candidates:
                if folder in used:
                    raise ServiceError(422, f"同名标注无法唯一匹配图片「{candidates[folder].path.as_posix()}」")
                used.add(folder)
            pairs.append((image, candidates.get(folder)))
        # Both images and JSON remain unmatched under a repeated stem. Do not guess.
        if len(used) < len(group) and len(used) < len(candidates):
            raise ServiceError(422, f"同名标注无法唯一匹配图片「{group[0].path.stem}」")
    return sorted(pairs, key=lambda pair: archive_key(pair[0].path.as_posix()))


def _annotation(archive: ZipFile, label: CaptionEntry, schema: dict) -> tuple[str | None, str, str]:
    entry, path = label
    with archive.open(entry) as source:
        raw = source.read(MAX_JSON_BYTES + 1)
        if len(raw) != entry.file_size:
            raise BadZipFile("Incomplete annotation")
    try:
        row = load_annotation(raw.decode("utf-8-sig"))
        tags = _TAGS.validate_python(row.pop("tags", []))
        attributes = row.pop("attribute", {})
        if not isinstance(attributes, dict):
            raise ServiceError(422, "attribute 必须是 JSON 对象")
        if "caption" not in row:
            raise ServiceError(422, "标注缺少必填字段 $.caption")
        caption = row.pop("caption")
        for key, value in row.items():
            if key in attributes and (type(attributes[key]) is not type(value) or attributes[key] != value):
                raise ServiceError(422, "顶层字段与 attribute 中的同名字段冲突")
            attributes[key] = value

        # Only the schema-defined dimensions participate in the score calculation.
        # Keep every extra key, including nested scores, in the stored attributes.
        core = {key: attributes[key] for key in schema["properties"] if key in attributes}
        core["caption"] = caption
        if isinstance(core.get("scores"), dict):
            dimensions = schema["properties"]["scores"]["properties"]
            core["scores"] = {key: value for key, value in core["scores"].items() if key in dimensions}
        validate_annotation(core, schema)
        # Use the API's serializer to reject excessive nesting and invalid Unicode before commit.
        encoded = _ATTRIBUTES.dump_json(attributes).decode("utf-8")
        return caption, json.dumps(tags, ensure_ascii=False), encoded
    except ServiceError as error:
        detail = str(error)
    except ValidationError:
        detail = "tags 须为最多 100 个标签的数组，每个标签为 1 至 80 字"
    except (ValueError, RecursionError):
        detail = "请使用有效的 UTF-8 JSON，不能包含非有限数值或过深的嵌套"
    raise ServiceError(422, f"标注文件「{path.as_posix()}」校验失败，{detail}")


def _flat_name(path: Path, reserved: set[str], counts: Counter) -> str:
    key = archive_key(path.name)
    counts[key] += 1
    if counts[key] == 1:
        return path.name
    while True:
        end = f"-{counts[key]}{path.suffix}"
        stem = path.stem.encode("utf-8")[:255 - len(end.encode("utf-8"))].decode("utf-8", "ignore")
        name = stem + end
        if archive_key(name) not in reserved:
            reserved.add(archive_key(name))
            return name
        counts[key] += 1


def prepare_collection(
    archive: ZipFile, staging: Path, *, allow_unannotated: bool,
) -> tuple[list[ImportedCaption], int, int]:
    pairs = _pairs(archive)
    selected = [(image, label) for image, label in pairs if label or allow_unannotated]
    if not selected:
        raise ServiceError(422, "没有可导入的图片。请提供同名 JSON，或勾选「允许导入无标注图片」。")
    sizes = [label.info.file_size for _, label in selected if label]
    if any(size > MAX_JSON_BYTES for size in sizes) or sum(sizes) > MAX_TOTAL_JSON_BYTES:
        raise ServiceError(413, "单个标注 JSON 不能超过 1 MB，标注 JSON 总大小不能超过 64 MB")
    # Report bad annotations before spending time decoding and hashing the entire image set.
    schema = load_annotation_schema()[1] if sizes else {}
    annotations = [_annotation(archive, label, schema) if label else ("", "[]", "{}") for _, label in selected]
    reserved = {archive_key(image.path.name) for image, _ in selected}
    counts = Counter()
    items = []
    renamed = 0
    for (image, _), (caption, tags, attributes) in zip(selected, annotations, strict=True):
        name = _flat_name(image.path, reserved, counts)
        renamed += name != image.path.name
        target = staging / name
        extract_image(archive, image.info, target)
        try:
            info = inspect_image(target)
            if info.mime not in ("image/jpeg", "image/png", "image/webp"):
                raise ValueError
            info = replace(info, phash=perceptual_hash(target))
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as error:
            raise ServiceError(400, f"ZIP 中的图片「{image.path.as_posix()}」损坏或格式不受支持") from error
        items.append(ImportedCaption(name, info, caption, tags, attributes))
    return items, len(pairs) - len(items), renamed
