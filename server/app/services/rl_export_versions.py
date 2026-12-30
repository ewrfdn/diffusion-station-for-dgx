"""Freeze editable RL samples into a verified, immutable preference training export."""

from __future__ import annotations

import json
import re
import tarfile
from contextlib import nullcontext
from pathlib import Path

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.ids import make_id
from ..utils.paths import is_link
from ..utils.time import utc_now_iso
from . import mask_dpo_zip
from .preference_versions import _jsonl, _read_member, _sha, write_archive

_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def _location(archive: tarfile.TarFile, raw: bytes, suffix: str) -> dict:
    # add_bytes writes short ASCII names, one header block and uncompressed file data.
    return {"offset": archive.offset + tarfile.BLOCKSIZE, "size": len(raw), "ext": suffix, "sha256": _sha(raw)}


def package(exporter, staging, pairs, display_name, model, read, *, group_id, rules):
    """Always renumber the complete, ordered set. ZIP-local names never select a partner."""
    version_id = make_id("pv")
    versions = staging / "versions"
    versions.mkdir()
    masks_path = versions / f"{version_id}.masks.tar"
    records, mapping = [], []
    samples = [{"pair": pair, "role": role} for pair in pairs for role in ("chosen", "rejected")]

    def write_sample(shard, stem, item):
        pair, role = item["pair"], item["role"]
        prompt = pair["prompt"]
        raw, suffix = read(pair, role)
        if role == "chosen":
            pid = f"p{len(records) + 1:06d}"
            record = {"pair_id": pid, "prompt": prompt, "width": pair["width"], "height": pair["height"],
                      "source_item_id": pair["item_id"], "shard": Path(shard.name).name}
            if "mask" in pair:
                mask, _ = read(pair, "mask")
                record["mask"] = _location(masks, mask, ".png")
                exporter.add_bytes(masks, pid + ".png", mask)
            records.append(record)
        location = _location(shard, raw, suffix)
        records[-1][role] = {**location, "sample_id": stem, "pixels": pair[role + "_pixels"]}
        source = {"group_id": group_id, "pair_id": records[-1]["pair_id"], "item_id": stem,
                  "prompt_sha256": _sha(prompt.encode())}
        mapping.append({"sample_id": stem, "image_sha256": location["sha256"], "prompt_sha256": source["prompt_sha256"]})
        meta = {"width": pair["width"], "height": pair["height"], "caption": prompt,
                "file_sha256": location["sha256"], "ext": suffix}
        return exporter.add_sample(shard, stem, meta, raw, source)

    # Only one pair in memory. Never unpack user filenames or put mask PNGs into the feature pool.
    masked = any("mask" in pair for pair in pairs)
    with (tarfile.open(masks_path, "x") if masked else nullcontext()) as masks:
        dataset = exporter.write_package(
            staging, display_name, samples, collection_ids=[], filter_rules=rules, preference=True,
            target_shard_bytes=768 * 1024**2, sample_writer=write_sample,
        )
    payload = _jsonl({
        "pair_id": r["pair_id"], "group_id": group_id, "split": "train",
        "chosen_id": r["chosen"]["sample_id"], "rejected_id": r["rejected"]["sample_id"],
        "width": r["width"], "height": r["height"], "prompt_sha256": _sha(r["prompt"].encode()),
        **({"mask_sha256": r["mask"]["sha256"]} if "mask" in r else {}),
    } for r in records)
    version = {
        "id": version_id, "dataset_id": dataset["id"], "group_id": group_id,
        "model_id": model["id"], "model_revision_sha256": model["revision_sha256"],
        "pair_count": len(records), "pairs_sha256": _sha(payload),
    }
    if masked:
        version.update(mask_count=sum("mask" in r for r in records), masks_sha256=file_hash(masks_path))
    files = {"pairs.jsonl": payload, "selection.jsonl": _jsonl(records), "export_items.jsonl": _jsonl(mapping)}
    return dataset, write_archive(exporter, versions / f"{version_id}.tar", dataset, version, files, (group_id,))


def publish(exporter, staging, dataset, version, *, source):
    training = exporter.training
    with training.resource_lock, training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        if not db.execute(
            "SELECT 1 FROM local_models WHERE id=:model_id AND revision_sha256=:model_revision_sha256",
            version,
        ).fetchone():
            raise ServiceError(409, "基模已变化，请刷新后重试")
        updated = db.execute("""
            UPDATE rl_collections SET export_count=export_count+1
            WHERE id=:id AND revision=:revision AND export_count=:export_count AND deleted_at IS NULL
        """, source)
        if updated.rowcount != 1:
            raise ServiceError(409, "RL 训练集已变化，请刷新后重新导出")
        training.exported_datasets.insert(db, dataset, purpose="preference")
        metadata = {key: version[key] for key in (
            "group_id", "pairs_sha256", "archive_sha256", "mask_count", "masks_sha256"
        ) if key in version}
        db.execute("""
            INSERT INTO rl_export_versions
                (id,dataset_id,source_collection_id,source_revision,export_type,model_id,
                 model_revision_sha256,item_count,metadata_json,created_at)
            VALUES (:id,:dataset_id,:cid,:revision,:kind,:model_id,:model_revision_sha256,
                    :pair_count,:metadata,:now)
        """, {**version, "cid": source["id"], "revision": source["revision"], "now": utc_now_iso(),
              "kind": "mask_dpo" if "mask_count" in version else "flow_dpo", "metadata": json.dumps(metadata)})
        with exporter._publish(staging, Path(dataset["mount_dir"])):
            db.commit()
    return {"dataset": training.exported_datasets.get(dataset["id"]), "version_id": version["id"], "reused": False}


def _records(exporter, dataset_id):
    dataset = exporter.training.exported_datasets.get(dataset_id)
    if not dataset or dataset.get("rl_export_type") not in ("mask_dpo", "flow_dpo"):
        raise ServiceError.not_found("离线 RL 数据集")
    version, = dataset["preference_versions"]
    folder = exporter._dataset_folder(dataset)
    data = _read_member(folder, version, "selection.jsonl")
    return folder, version, data.splitlines()


def list_pairs(exporter, dataset_id: str, offset: int, limit: int) -> dict:
    _, _, lines = _records(exporter, dataset_id)
    items = []
    for row in map(json.loads, lines[offset:offset + limit]):
        items.append({"pair_id": row["pair_id"], "prompt": row["prompt"], "width": row["width"],
                      "height": row["height"], "has_mask": "mask" in row})
    return {"total": len(lines), "items": items}


def pair_image(exporter, dataset_id: str, pair_id: str, role: str) -> tuple[bytes, str]:
    folder, version, lines = _records(exporter, dataset_id)
    if not re.fullmatch(r"p[0-9]{6}", pair_id) or not 1 <= int(pair_id[1:]) <= len(lines):
        raise ServiceError.not_found("Mask DPO 配对")
    row = json.loads(lines[int(pair_id[1:]) - 1])
    if role not in ("chosen", "rejected", "mask") or role not in row or row["pair_id"] != pair_id:
        raise ServiceError.not_found("配对图片")
    return read_stored(folder, version, row, role), _MIME[row[role]["ext"]]


def read_stored(folder, version, row, role):
    if not re.fullmatch(r"shard_[0-9]{3,}\.tar", row["shard"]):
        raise ServiceError(409, "配对图片缺失或校验失败")
    path = (folder / "versions" / (version["id"] + ".masks.tar") if role == "mask"
            else folder / "shards" / row["shard"])
    return read_entry(path, row[role])


def read_entry(path: Path, entry: dict) -> bytes:
    try:
        if (is_link(path) or path.resolve(strict=True) != path or not path.is_file()
                or not 0 < entry["size"] <= mask_dpo_zip.MAX_FILE_BYTES):
            raise ValueError()
        with path.open("rb") as stream:
            stream.seek(entry["offset"])
            raw = stream.read(entry["size"])
        if _sha(raw) != entry["sha256"]:
            raise ValueError()
    except (OSError, ValueError, RuntimeError) as exc:
        raise ServiceError(409, "配对图片缺失或校验失败") from exc
    return raw
