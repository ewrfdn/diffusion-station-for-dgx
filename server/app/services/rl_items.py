"""Editable offline pairs. Only an explicit export creates a training dataset."""

from __future__ import annotations

import json
import re
import tempfile
import zipfile
from pathlib import Path
from uuid import uuid4

from ..utils.errors import ServiceError
from ..utils.ids import make_id
from ..utils.paths import is_link
from ..utils.time import utc_now_iso
from . import mask_dpo_zip, rl_collections
from . import rl_export_versions as snapshots
from .image_profiles import DPO_PROFILES
from .preference_versions import _jsonl, _sha

_ROLES = ("chosen", "rejected", "mask")


def _source(db, cid, revision=None):
    source = rl_collections.get(db, cid, revision=revision)
    if source["data_format"] != "pair":
        raise ServiceError(409, "此训练集不支持配对操作")
    return source


def _pair(db, cid, pid):
    if re.fullmatch(r"p[0-9]{6,9}", pid):
        ordinal = int(pid[1:])
        if pid == f"p{ordinal:06d}":
            row = db.execute("SELECT * FROM rl_items WHERE collection_id=? AND ordinal=?", (cid, ordinal)).fetchone()
            if row:
                return row
    raise ServiceError.not_found("RL 配对")


def list_pairs(training, cid, offset, limit, deleted):
    with training._connect() as db:
        db.execute("BEGIN")
        source = _source(db, cid)
        items = [dict(row) for row in db.execute("""
            SELECT printf('p%06d',ordinal) AS pair_id,prompt,revision,
                   json_extract(payload_json,'$.width') AS width,json_extract(payload_json,'$.height') AS height,
                   json_type(payload_json,'$.mask') IS NOT NULL AS has_mask
            FROM rl_items WHERE collection_id=? AND (deleted_at IS NOT NULL)=?
            ORDER BY ordinal LIMIT ? OFFSET ?
        """, (cid, deleted, limit, offset))]
        for item in items:
            item["has_mask"] = bool(item["has_mask"])
        return {"items": items, "total": source["trash_count" if deleted else "pair_count"], "collection": source}


def _record(row):
    assets = json.loads(row["payload_json"])
    return {**assets, "prompt": row["prompt"], "item_id": row["id"],
            "pair_id": f"p{row['ordinal']:06d}", "batch_id": json.loads(row["metadata_json"])["batch_id"],
            "chosen_pixels": assets["chosen"]["pixels"], "rejected_pixels": assets["rejected"]["pixels"]}


def _active(db, cid):
    return [_record(r) for r in db.execute(
        "SELECT * FROM rl_items WHERE collection_id=? AND deleted_at IS NULL ORDER BY ordinal", (cid,)
    )]


def snapshot(training, cid, revision=None):
    with training._connect() as db:
        db.execute("BEGIN")
        return _source(db, cid, revision=revision), _active(db, cid)


def check_limits(rows):
    if len(rows) > mask_dpo_zip.MAX_PAIRS:
        raise ServiceError(413, "一个 RL 训练集最多 4096 对有效配对")
    if (sum(len(row["prompt"].encode()) for row in rows) > mask_dpo_zip.MAX_FILE_BYTES
            or sum(row[role]["size"] for row in rows for role in _ROLES if role in row) > mask_dpo_zip.MAX_BYTES):
        raise ServiceError(413, "合并后图片总量不能超过 8 GiB，提示词合计不能超过 16 MiB")


def _prompt(text):
    if not text.strip() or "\x00" in text or len(text.encode()) > 64 * 1024:
        raise ServiceError(422, "请填写完整提示词，最多 64 KiB")
    return text.strip()


def change_pair(training, cid, pid, *, deleted=None, prompt=None, swap=False, revision=None):
    with training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        source = _source(db, cid)
        row = _pair(db, cid, pid)
        if revision is not None and row["revision"] != revision:
            raise ServiceError(409, rl_collections.STALE)
        if deleted is not None:
            if bool(row["deleted_at"]) == deleted:
                return source
            if not deleted:
                active, target = _active(db, cid), _record(row)
                pixels = {target["chosen_pixels"], target["rejected_pixels"]}
                if any(r[role + "_pixels"] in pixels for r in active for role in ("chosen", "rejected")):
                    raise ServiceError(409, "当前配对中已使用这张图片，请先移除重复配对")
                check_limits([*active, target])
            db.execute("UPDATE rl_items SET deleted_at=? WHERE collection_id=? AND ordinal=?",
                       (utc_now_iso() if deleted else None, cid, row["ordinal"]))
        else:
            if row["deleted_at"]:
                raise ServiceError(409, "请先恢复配对再编辑")
            prompt = _prompt(prompt)
            assets = json.loads(row["payload_json"])
            if swap:
                assets["chosen"], assets["rejected"] = assets["rejected"], assets["chosen"]
            elif row["prompt"] == prompt:
                return source
            db.execute("UPDATE rl_items SET prompt=?,payload_json=? WHERE collection_id=? AND ordinal=?",
                       (prompt, json.dumps(assets), cid, row["ordinal"]))
            check_limits(_active(db, cid))
        db.execute("UPDATE rl_items SET updated_at=?,revision=revision+1 WHERE id=?", (utc_now_iso(), row["id"]))
        rl_collections.touch(db, cid)
        return _source(db, cid)


def _batch_path(exporter, batch_id: str) -> Path:
    root = exporter.settings.train_data_root / ".rl-sources"
    if (not re.fullmatch("[a-f0-9]{64}", batch_id) or is_link(root) or root.resolve() != root):
        raise ServiceError(409, "RL 训练集目录不可用")
    return root / (batch_id + ".bin")


def _read(exporter, row, role):
    return snapshots.read_entry(_batch_path(exporter, row["batch_id"]), row[role])


def pair_image(exporter, cid, pid, role):
    with exporter.training._connect() as db:
        db.execute("BEGIN")
        if not db.execute("SELECT 1 FROM rl_collections WHERE id=? AND deleted_at IS NULL", (cid,)).fetchone():
            raise ServiceError.not_found("RL 训练集")
        row = _record(_pair(db, cid, pid))
    if role not in _ROLES or role not in row:
        raise ServiceError.not_found("配对图片")
    return _read(exporter, row, role), snapshots._MIME[row[role]["ext"]]


def imported(training, uid):
    with training._connect() as db:
        row = db.execute("SELECT collection_id FROM rl_items WHERE json_extract(metadata_json,'$.batch_id')=? LIMIT 1",
                         (_sha(uid.encode()),)).fetchone()
        return rl_collections.get(db, row[0], active=False) if row else None


def add_pair(exporter, cid, prompt, files):
    source, active = snapshot(exporter.training, cid)
    seen = {bytes.fromhex(r[role + "_pixels"]) for r in active for role in ("chosen", "rejected")}
    row = {"pair_id": "新配对", "prompt": _prompt(prompt)}
    images = {}
    for role, file in files.items():
        suffix = Path(file.filename or "").suffix.lower()
        raw = file.file.read(mask_dpo_zip.MAX_FILE_BYTES + 1)
        mask_dpo_zip.validate_image(raw, suffix, row, role, seen)
        row[role] = {"ext": suffix, "size": len(raw), "sha256": _sha(raw)}
        images[role] = raw
    check_limits([*active, row])
    try:
        return save_batch(exporter, uuid4().hex, source["display_name"], [row], lambda _, role: images[role],
                          cid=cid, revision=source["revision"])
    except OSError as exc:
        raise ServiceError(409, "无法保存配对，请检查磁盘空间和权限") from exc


def save_batch(exporter, uid, name, rows, read, *, cid=None, revision=None, description=""):
    """Store only the new, validated bytes. A commit retry never duplicates rows."""
    if not rows:
        raise ServiceError(422, "没有可新增的配对")
    check_limits(rows)
    if cid:
        # Avoid copying a large batch when the draft is already stale. The
        # final transaction still checks for changes during the copy.
        with exporter.training._connect() as db:
            _source(db, cid, revision=revision)
    batch_id = _sha(uid.encode())
    target = _batch_path(exporter, batch_id)
    with exporter.staging_area() as staging:
        target.parent.mkdir(exist_ok=True)
        pending = staging / "images.bin"
        entries = []
        with pending.open("xb") as out:
            for row in rows:
                assets = {}
                for role in _ROLES:
                    if role in row:
                        raw = read(row, role)
                        entry = {**row[role], "offset": out.tell()}
                        if role != "mask":
                            entry["pixels"] = row[role + "_pixels"]
                        assets[role] = entry
                        out.write(raw)
                assets.update(width=row["width"], height=row["height"])
                metadata = {"batch_id": batch_id}
                if "_part" in row:
                    metadata["part_sha256"] = row["_part"]
                entries.append((row["prompt"], json.dumps(assets), json.dumps(metadata)))
        with exporter.training._connect() as db, db:
            db.execute("BEGIN IMMEDIATE")
            if cid:
                _source(db, cid, revision=revision)
                rl_collections.touch(db, cid)
            else:
                cid = rl_collections.insert(db, name, description)
            start = db.execute("SELECT coalesce(max(ordinal),0) FROM rl_items WHERE collection_id=?", (cid,)).fetchone()[0]
            now = utc_now_iso()
            db.executemany("""
                INSERT INTO rl_items(id,collection_id,ordinal,created_at,updated_at,prompt,payload_json,metadata_json)
                VALUES (?,?,?,?,?,?,?,?)
            """, ((uuid4().hex, cid, start + i, now, now, *entry) for i, entry in enumerate(entries, 1)))
            result = _source(db, cid)
            if target.exists() or is_link(target):
                raise ServiceError(409, "上传批次已存在，请刷新后重试")
            with exporter._publish(pending, target):
                db.commit()
    return result


def export(exporter, cid, *, revision, display_name, model_id):
    source, rows = snapshot(exporter.training, cid, revision)
    if not rows:
        raise ServiceError(422, "当前没有可导出的配对")
    model = exporter.training.local_models.get(model_id)
    if not model or model["model_profile_id"] not in DPO_PROFILES:
        raise ServiceError(422, "请选择已登记的 MiniMax H3 或 MOSS-Image-Base 基模")
    rules = {"rl_collection_id": cid, "rl_revision": revision, "rl_version": source["export_count"] + 1}
    group_id = make_id("md" if source["mask_count"] else "rd")
    try:
        with exporter.staging_area() as staging:
            dataset, version = snapshots.package(
                exporter, staging, rows, display_name, model,
                lambda row, role: (_read(exporter, row, role), row[role]["ext"]),
                group_id=group_id, rules=rules,
            )
            return snapshots.publish(exporter, staging, dataset, version, source=source)
    except OSError as exc:
        raise ServiceError(409, "无法导出 RL 数据集，请检查磁盘空间和权限") from exc


def download(exporter, cid):
    source, rows = snapshot(exporter.training, cid)
    if not rows:
        raise ServiceError(422, "当前没有可导出的配对")
    stream = tempfile.TemporaryFile()  # noqa: SIM115 - closed by the streaming response
    try:
        with zipfile.ZipFile(stream, "w", allowZip64=True) as archive:
            manifest = []
            for row in rows:
                item = {"prompt": row["prompt"]}
                for role in _ROLES:
                    if role in row:
                        name = f"{role}/{row['pair_id']}{row[role]['ext']}"
                        archive.writestr(name, _read(exporter, row, role))
                        item[role] = name
                manifest.append(item)
            archive.writestr("pairs.jsonl", _jsonl(manifest))
        size = stream.tell()
        stream.seek(0)
        return source["display_name"], stream, size
    except BaseException:
        stream.close()
        raise
