"""Stage independent ZIP uploads, then commit exactly once to editable RL items."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from uuid import uuid4

from ..utils.errors import ServiceError
from ..utils.paths import is_link
from . import mask_dpo_zip, rl_export_versions, rl_items
from .caption_archive import archive_filename
from .directories import STAGING_PREFIX
from .preference_versions import _sha

TTL = 24 * 60 * 60
_PREFIX = STAGING_PREFIX + "rl-import-"
_ID = re.compile("[0-9a-f]{32}")
_EXPIRED = "暂存已过期或已移除，请重新选择 ZIP"
_BUSY = "正在处理这批 ZIP，请稍后再试"
_log = logging.getLogger("uvicorn.error")
# The app's existing worker_lock allows one workbench process per database.
_mutex = threading.Lock()
_active: set[Path] = set()


def _root(exporter):
    path = exporter.settings.train_data_root / ".staging"
    if is_link(path) or path.resolve() != path:
        raise ServiceError(409, "数据集暂存目录不可用")
    return path


def _expired(folder):
    return time.time() - folder.stat().st_mtime >= TTL


def cleanup(exporter):
    """Reap only our own inactive uploads, never the general dataset staging area."""
    root = _root(exporter)
    if not root.is_dir():
        return
    for folder in root.glob(STAGING_PREFIX + "*-import-*"):
        if not re.fullmatch(re.escape(STAGING_PREFIX) + r"(?:mask|rl)-import-[0-9a-f]{32}", folder.name):
            continue
        with _mutex:
            if folder in _active:
                continue
            _active.add(folder)
        try:
            if (not is_link(folder) and folder.resolve() == folder and folder.is_dir()
                    and not folder.is_mount() and _expired(folder)):
                shutil.rmtree(folder)
        except OSError:
            _log.warning("Cannot clean an expired RL upload", exc_info=True)
        finally:
            with _mutex:
                _active.discard(folder)


def _save(folder, draft):
    tmp = folder / "next.json"
    tmp.unlink(missing_ok=True)
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(draft, f, ensure_ascii=False, separators=(",", ":"))
    tmp.replace(folder / "draft.json")


@contextmanager
def _locked(exporter, uid):
    if not _ID.fullmatch(uid):
        raise ServiceError(404, _EXPIRED)
    folder = _root(exporter) / (_PREFIX + uid)
    with _mutex:
        if folder in _active:
            raise ServiceError(409, _BUSY)
        _active.add(folder)
    try:
        path = folder / "draft.json"
        if (not path.is_file() or is_link(folder) or is_link(path) or path.resolve() != path
                or folder.is_mount() or _expired(folder)):
            raise ServiceError(404, _EXPIRED)
        draft = json.loads(path.read_bytes())
        if draft["id"] != uid:
            raise ServiceError(409, _EXPIRED)
        yield folder, draft
    except (OSError, ValueError, KeyError) as exc:
        raise ServiceError(409, "无法读写暂存，请检查磁盘空间和权限") from exc
    finally:
        with _mutex:
            _active.discard(folder)


def _summary(draft):
    parts = [{k: v for k, v in part.items() if k != "rows"} for part in draft["parts"]]
    return {
        "id": draft["id"], "display_name": draft["display_name"], "description": draft["description"],
        "base_count": len(draft["base"]), "parts": parts,
        "collection_id": draft["collection_id"], "revision": draft["revision"],
        "pair_count": len(draft["base"]) + sum(p["pair_count"] for p in parts),
        "mask_count": sum("mask" in r for r in draft["base"]) + sum(p["mask_count"] for p in parts),
        "skipped": sum(p["skipped"] for p in parts),
    }


def create(exporter, *, collection_id=None, display_name=None, description=""):
    cleanup(exporter)
    base, revision = [], None
    if collection_id:
        source, base = rl_items.snapshot(exporter.training, collection_id)
        display_name, revision = source["display_name"], source["revision"]
    uid = uuid4().hex
    draft = {
        "id": uid, "collection_id": collection_id, "revision": revision,
        "display_name": display_name, "description": description, "base": base, "parts": [],
    }
    folder = _root(exporter) / (_PREFIX + uid)
    try:
        folder.mkdir(mode=0o700, parents=True)
        _save(folder, draft)
    except OSError as exc:
        raise ServiceError(409, "无法读写暂存，请检查磁盘空间和权限") from exc
    return _summary(draft)


def _published(exporter, draft):
    # A lost response or restart must not duplicate an already committed batch.
    return rl_items.imported(exporter.training, draft["id"])


def status(exporter, uid):
    with _locked(exporter, uid) as (_, draft):
        return {**_summary(draft), "result": _published(exporter, draft)}


def recheck(exporter, uid):
    """Keep validated uploads when another editor has changed the source."""
    with _locked(exporter, uid) as (folder, draft):
        if _published(exporter, draft) or not draft["collection_id"]:
            raise ServiceError(409, "此批次无需重新核对")
        source, base = rl_items.snapshot(exporter.training, draft["collection_id"])
        known = {_identity(row) for row in base}
        pixels = {row[side + "_pixels"] for row in base for side in ("chosen", "rejected")}
        for part in draft["parts"]:
            remaining = []
            for row in part["rows"]:
                if _identity(row) in known:
                    part["skipped"] += 1
                elif row["chosen_pixels"] in pixels or row["rejected_pixels"] in pixels:
                    raise ServiceError(409, f"「{part['filename']}」与当前训练集图片冲突，请核对配对方向、提示词和掩码")
                else:
                    remaining.append(row)
            part.update(rows=remaining, pair_count=len(remaining), mask_count=sum("mask" in r for r in remaining))
        rl_items.check_limits(base + [r for part in draft["parts"] for r in part["rows"]])
        draft.update(base=base, display_name=source["display_name"], revision=source["revision"])
        _save(folder, draft)
        return _summary(draft)


def _identity(row):
    return row["chosen_pixels"], row["rejected_pixels"], row["prompt"], row.get("mask", {}).get("sha256")


def _store(stream, raw, suffix):
    offset = stream.tell()
    stream.write(raw)
    return {"offset": offset, "size": len(raw), "ext": suffix, "sha256": _sha(raw)}


def _stage(archive, pairs, pending, draft, part_id, filename, size):
    base = {_identity(row) for row in draft["base"]}
    current = draft["base"] + [r for p in draft["parts"] for r in p["rows"]]
    pixels = {r[side + "_pixels"] for r in current for side in ("chosen", "rejected")}
    payload_size = sum(r[side]["size"] for r in current for side in ("chosen", "rejected", "mask") if side in r)
    prompt_size = sum(len(r["prompt"].encode()) for r in current)
    seen, rows = set(), []
    with pending.open("xb") as out:
        for pair in pairs:
            row = {"prompt": pair["prompt"]}
            start = out.tell()
            for role in ("chosen", "rejected", "mask"):
                if role in pair:
                    raw, suffix = mask_dpo_zip.read_image(archive, pair, role, seen)
                    row[role] = _store(out, raw, suffix)
            row.update({k: pair[k] for k in ("width", "height", "chosen_pixels", "rejected_pixels")})
            if _identity(row) in base:
                out.seek(start)
                out.truncate()
                continue
            if row["chosen_pixels"] in pixels or row["rejected_pixels"] in pixels:
                raise ServiceError(409, f"{pair['pair_id']} 与已暂存的 ZIP 或原集合图片重复，请核对配对方向、提示词和掩码")
            rows.append(row)
            prompt_size += len(row["prompt"].encode())
            if len(current) + len(rows) > mask_dpo_zip.MAX_PAIRS:
                raise ServiceError(413, "一个 RL 训练集最多 4096 对有效配对")
            if out.tell() + payload_size > mask_dpo_zip.MAX_BYTES or prompt_size > mask_dpo_zip.MAX_FILE_BYTES:
                raise ServiceError(413, "合并后图片总量不能超过 8 GiB，提示词合计不能超过 16 MiB")
    return {
        "id": part_id, "filename": filename, "size": size, "pair_count": len(rows), "skipped": len(pairs) - len(rows),
        "mask_count": sum("mask" in row for row in rows), "rows": rows,
    }


def add_part(exporter, uid, stream, filename, size):
    filename = archive_filename(filename)
    with _locked(exporter, uid) as (folder, draft):
        if _published(exporter, draft):
            raise ServiceError(409, "此批次已合并，请刷新")
        part_id = hashlib.file_digest(stream, "sha256").hexdigest()
        if any(p["id"] == part_id for p in draft["parts"]):
            return _summary(draft)
        if size + sum(p["size"] for p in draft["parts"]) > mask_dpo_zip.MAX_BYTES:
            raise ServiceError(413, "本批 ZIP 合计不能超过 8 GiB")
        if len(draft["parts"]) >= mask_dpo_zip.MAX_PAIRS:
            raise ServiceError(413, "每次导入最多暂存 4096 个 ZIP")
        path = folder / (part_id + ".bin")
        path.unlink(missing_ok=True)  # An interrupted upload may have left an unreferenced part.
        try:
            with mask_dpo_zip.open_pairs(stream, filename, require_mask=False) as (archive, pairs):
                part = _stage(archive, pairs, path, draft, part_id, filename, size)
            draft["parts"].append(part)
            _save(folder, draft)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return _summary(draft)


def remove(exporter, uid, part_id=None):
    with _locked(exporter, uid) as (folder, draft):
        if _published(exporter, draft):
            raise ServiceError(409, "此批次已合并，请刷新")
        if part_id is None:
            shutil.rmtree(folder)
            return {"deleted": True}
        if not re.fullmatch("[a-f0-9]{64}", part_id):
            raise ServiceError.not_found("ZIP")
        draft["parts"] = [p for p in draft["parts"] if p["id"] != part_id]
        _save(folder, draft)
        (folder / (part_id + ".bin")).unlink(missing_ok=True)
        return _summary(draft)


def commit(exporter, uid, part_ids):
    with _locked(exporter, uid) as (folder, draft):
        parts = draft["parts"]
        if len(set(part_ids)) != len(part_ids) or set(part_ids) != {p["id"] for p in parts}:
            raise ServiceError(409, "暂存文件已变化，请重新打开导入窗口")
        result = _published(exporter, draft)
        if result:
            return result
        info = _summary(draft)
        if info["pair_count"] == info["base_count"]:
            raise ServiceError(422, "没有可新增的配对")
        by_id = {p["id"]: p for p in parts}
        rows = [{**r, "_part": pid} for pid in part_ids for r in by_id[pid]["rows"]]
        result = rl_items.save_batch(
            exporter, uid, draft["display_name"], rows,
            lambda row, role: rl_export_versions.read_entry(folder / (row["_part"] + ".bin"), row[role]),
            cid=draft["collection_id"], revision=draft["revision"], description=draft["description"],
        )
        # The database commit is the authority. Failure to clear temporary data cannot undo it.
        with suppress(OSError):
            for part_id in part_ids:
                (folder / (part_id + ".bin")).unlink(missing_ok=True)
        return result


def import_zip(exporter, stream, filename, size, **new_collection):
    """Use the same validation and storage path for a single multipart upload."""
    uid = create(exporter, **new_collection)["id"]
    try:
        part, = add_part(exporter, uid, stream, filename, size)["parts"]
        return commit(exporter, uid, [part["id"]])
    finally:
        with suppress(ServiceError, OSError), _locked(exporter, uid) as (folder, _):
            shutil.rmtree(folder)
