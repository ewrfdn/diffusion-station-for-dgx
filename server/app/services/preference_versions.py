"""Freeze DPO decisions, reusing WebDataset shards independently of preference direction."""

from __future__ import annotations

import hashlib
import io
import json
import re
import sqlite3
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..utils.errors import ServiceError
from ..utils.hashing import file_hash
from ..utils.ids import make_id
from ..utils.paths import is_link
from ..utils.time import utc_now_iso
from .dataset_export import DatasetExportService


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _jsonl(rows) -> bytes:
    return b"".join(
        json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode() + b"\n"
        for row in rows
    )


@dataclass
class Selection:
    group_id: str
    prompt_count: int
    decisions: list[dict[str, Any]]
    samples: list[dict[str, Any]]
    selection_data: bytes
    pool_sha256: str

    @property
    def selection_sha256(self) -> str:
        return _sha(self.selection_data)

    def preview(self):
        return {
            "group_id": self.group_id, "prompt_count": self.prompt_count, "pair_count": len(self.decisions),
            "sample_count": len(self.samples), "selection_sha256": self.selection_sha256,
        }


def _selection(db: sqlite3.Connection, group_id: str) -> Selection:
    group = db.execute(
        "SELECT params_json FROM preference_groups WHERE id=? AND group_type='DPO'", (group_id,)
    ).fetchone()
    if not group:
        raise ServiceError.not_found("DPO 素材组")
    snapshot = json.loads(group["params_json"])
    prompts = {p["prompt_item_id"]: p for p in snapshot["prompts"]}
    # Filter AFTER resolving the latest decision. A withdrawal must not reveal an older pair.
    active = db.execute(
        """SELECT id,prompt_item_id,revision,rubric_version,validate_json FROM preference_current_decisions
           WHERE group_id=? AND kind='pairwise' AND actor_type='human' AND rubric_version='v1'
             AND json_extract(validate_json,'$.decision')='pair'""", (group_id,)
    ).fetchall()
    active = [(row, json.loads(row["validate_json"])) for row in active]
    selected_ids = [value[side] for _, value in active for side in ("chosen_id", "rejected_id")]
    candidates = {
        row["id"]: row for row in db.execute(
            """SELECT c.id,c.prompt_item_id,c.ordinal,c.generated_image_id,g.file_relpath,g.file_sha256,
                      g.file_width,g.file_height,json_extract(g.params_json,'$.positive_prompt') AS prompt
               FROM preference_candidates c JOIN generated_images g ON g.id=c.generated_image_id
               WHERE c.group_id=? AND c.id IN (SELECT value FROM json_each(?))
                 AND g.origin='preference_candidate' AND g.status='succeeded' AND g.file_state='available'""",
            (group_id, json.dumps(selected_ids)),
        )
    }
    samples, decisions = [], []
    seen = set()
    for row, decision in sorted(active, key=lambda entry: prompts[entry[0]["prompt_item_id"]]["index"]):
        prompt_id = row["prompt_item_id"]
        prompt = prompts[prompt_id]
        caption = prompt["text"].strip()
        prompt_hash = _sha(caption.encode())
        pair_id = f"p{prompt['index'] + 1:06d}"
        pair = [candidates.get(decision[side]) for side in ("chosen_id", "rejected_id")]
        if not caption or any(c is None or c["prompt_item_id"] != prompt_id or c["prompt"] != prompt["text"]
                              for c in pair):
            raise ServiceError(409, f"提示词 {prompt_id} 的优劣图不可用或与生成时的提示词不匹配")
        # The archive order is fixed by generation. Changing the winner cannot change a sample ID.
        for c in sorted(pair, key=lambda item: item["ordinal"]):
            gid, digest = c["generated_image_id"], c["file_sha256"]
            if (not re.fullmatch(r"gi_[0-9a-f]{32}([0-9a-f]{32})?", gid)
                    or c["file_relpath"] != f"generated/{gid}/image.png" or not digest
                    or (c["file_width"], c["file_height"]) != (snapshot["run"]["width"], snapshot["run"]["height"])):
                raise ServiceError(409, f"候选图 {c['id']} 的路径、摘要或尺寸异常")
            if digest in seen:
                raise ServiceError(409, f"提示词 {prompt_id} 存在重复图片，无法导出该偏好对")
            seen.add(digest)
            samples.append({
                "group_id": group_id, "prompt_item_id": prompt_id, "pair_id": pair_id,
                "candidate_id": c["id"], "generated_image_id": gid, "file_sha256": digest,
                "caption": caption, "prompt_sha256": prompt_hash, "ext": ".png",
                "width": c["file_width"], "height": c["file_height"],
            })
        decisions.append({
            "group_id": group_id, "prompt_item_id": prompt_id, "pair_id": pair_id,
            "prompt_sha256": prompt_hash, "annotation_id": row["id"], "revision": row["revision"],
            "rubric_version": row["rubric_version"], "decision": decision,
        })

    pool_hash = _sha(_jsonl(samples))
    # Include the immutable group snapshot and both image identities in the optimistic preview token.
    run = snapshot["run"]
    source = {
        "group_id": group_id, "run_id": run["id"], "model_id": run["runtime"]["model_id"],
        "model_revision_sha256": run["runtime"]["model_revision_sha256"],
        "lora_sha256": run["lora_sha256"], "lora_weight": run["lora_weight"],
        "snapshot_sha256": _sha(group["params_json"].encode()), "pool_sha256": pool_hash,
    }
    selection_data = _jsonl([{"source": source}, *decisions])
    return Selection(group_id, len(prompts), decisions, samples, selection_data, pool_hash)


def _read_selection(exporter: DatasetExportService, group_id: str) -> Selection:
    with exporter.training._connect() as db:
        db.execute("BEGIN")
        return _selection(db, group_id)


def preview(exporter: DatasetExportService, group_id: str):
    return _read_selection(exporter, group_id).preview()


def _read_member(folder: Path, version: dict, name: str) -> bytes:
    """Read a bounded, trusted metadata archive without extracting user-controlled paths."""
    path = folder / "versions" / (version["id"] + ".tar")
    try:
        if (not re.fullmatch(r"pv_[0-9]{8}_[0-9a-f]{8}", version["id"])
                or path.resolve(strict=True) != path or is_link(path) or not path.is_file()
                or path.stat().st_size > 32 * 1024 * 1024):
            raise ValueError("invalid preference archive")
        content = path.read_bytes()
        if _sha(content) != version["archive_sha256"]:
            raise ValueError("archive digest mismatch")
        with tarfile.open(fileobj=io.BytesIO(content), mode="r:") as archive:
            member = archive.getmember(name)
            if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
                raise ValueError("unexpected preference archive member")
            with archive.extractfile(member) as stream:
                return stream.read()
    except (OSError, ValueError, RuntimeError, KeyError, tarfile.TarError) as exc:
        raise ServiceError(409, "偏好版本文件缺失或校验失败") from exc


def pairs(exporter: DatasetExportService, version_id: str) -> bytes:
    with exporter.training._connect() as db:
        version = db.execute("SELECT * FROM preference_versions WHERE id=?", (version_id,)).fetchone()
    if not version:
        raise ServiceError.not_found("偏好版本")
    dataset = exporter.training.exported_datasets.get(version["dataset_id"])
    if not dataset:
        raise ServiceError.not_found("RL 数据集")
    payload = _read_member(exporter._dataset_folder(dataset), dict(version), "pairs.jsonl")
    if _sha(payload) != version["pairs_sha256"]:
        raise ServiceError(409, "配对清单摘要不匹配")
    return payload


def verify_training_version(exporter: DatasetExportService, dataset: dict, version: dict) -> None:
    """Verify only the selected version, never substitute the latest direction of a reused pool."""
    folder = exporter._dataset_folder(dataset)
    try:
        manifest = json.loads(_read_member(folder, version, "manifest.json"))
        payload = _read_member(folder, version, "pairs.jsonl")
        if (manifest["schema_version"] != 1 or manifest["version_id"] != version["id"]
                or manifest["dataset_manifest_sha256"] != dataset["manifest_sha256"]
                or any(manifest[k] != version[k] for k in ("dataset_id", "group_id", "pair_count", "pairs_sha256"))
                or len(payload.splitlines()) != version["pair_count"] or _sha(payload) != version["pairs_sha256"]):
            raise ValueError("preference version mismatch")
    except (ValueError, KeyError, TypeError) as exc:
        raise ServiceError(409, "偏好版本文件与数据集或配对清单不一致") from exc


def _mapping(selection: Selection) -> list[dict]:
    return [{
        "sample_id": item["sample_id"], "candidate_id": item["candidate_id"],
        "generated_image_id": item["generated_image_id"], "image_sha256": item["file_sha256"],
        "prompt_sha256": item["prompt_sha256"],
    } for item in selection.samples]


def _write_version(exporter, path: Path, dataset: dict, selection: Selection, display_name: str) -> dict:
    mapping = _mapping(selection)
    lookup = {item["candidate_id"]: item["sample_id"] for item in mapping}
    pairs_data = _jsonl({
        "pair_id": entry["pair_id"], "group_id": selection.group_id, "split": "train",
        "chosen_id": lookup[entry["decision"]["chosen_id"]],
        "rejected_id": lookup[entry["decision"]["rejected_id"]], "prompt_sha256": entry["prompt_sha256"],
    } for entry in selection.decisions)
    version = {
        "id": path.stem, "dataset_id": dataset["id"], "group_id": selection.group_id,
        "display_name": display_name, "pair_count": len(selection.decisions),
        "selection_sha256": selection.selection_sha256, "pool_sha256": selection.pool_sha256,
        "pairs_sha256": _sha(pairs_data), "created_at": utc_now_iso(),
    }
    files = {"pairs.jsonl": pairs_data, "export_items.jsonl": _jsonl(mapping), "selection.jsonl": selection.selection_data}
    manifest = {
        **version, "schema_version": 1, "version_id": version["id"],
        "dataset_manifest_sha256": dataset["manifest_sha256"],
        "files": {name: _sha(content) for name, content in files.items()},
    }
    with tarfile.open(path, "x") as archive:
        for name, data in files.items():
            exporter.add_bytes(archive, name, data)
        exporter.add_bytes(archive, "manifest.json", _jsonl([manifest]))
    return {**version, "archive_sha256": file_hash(path)}


def _pool_id(db, selection: Selection) -> str | None:
    row = db.execute(
        "SELECT dataset_id FROM preference_versions WHERE group_id=? AND pool_sha256=? LIMIT 1",
        (selection.group_id, selection.pool_sha256),
    ).fetchone()
    return row[0] if row else None


def _publish(exporter, selection, dataset, version, staged, destination, *, reused):
    training = exporter.training
    # Serialise with destructive group operations only for the short final check and publish.
    with training.resource_lock, training._connect() as db, db:
        db.execute("BEGIN IMMEDIATE")
        if _selection(db, selection.group_id).selection_sha256 != selection.selection_sha256:
            raise ServiceError(409, "偏好裁决或候选图已变化，请重新预览")
        previous = db.execute(
            "SELECT dataset_id,id FROM preference_versions WHERE selection_sha256=?", (selection.selection_sha256,)
        ).fetchone()
        if previous:
            return previous["dataset_id"], previous["id"], True
        if _pool_id(db, selection) != (dataset["id"] if reused else None):
            raise ServiceError(409, "RL 数据集已变化，请重新预览")
        if not reused:
            training.exported_datasets.insert(db, dataset, purpose="preference")
        db.execute(
            """INSERT INTO preference_versions (
                   id,dataset_id,group_id,display_name,pair_count,selection_sha256,pool_sha256,
                   pairs_sha256,archive_sha256,created_at
               ) VALUES (
                   :id,:dataset_id,:group_id,:display_name,:pair_count,:selection_sha256,:pool_sha256,
                   :pairs_sha256,:archive_sha256,:created_at
               )""", version,
        )
        with exporter._publish(staged, destination):
            db.commit()
        return dataset["id"], version["id"], reused


def export(exporter: DatasetExportService, group_id: str, display_name: str, selection_sha256: str,
           *, target_shard_bytes: int = 768 * 1024 * 1024):
    selection = _read_selection(exporter, group_id)
    if selection_sha256 != selection.selection_sha256:
        raise ServiceError(409, "偏好裁决或候选图已变化，请重新预览")
    if not selection.decisions:
        raise ServiceError(400, "该素材组没有已裁决的有效偏好对")
    if not display_name.strip():
        raise ServiceError(422, "请填写 RL 数据集名称")

    training = exporter.training
    with training._connect() as db:
        existing_id = _pool_id(db, selection)
    try:
        with exporter.staging_area() as staging:
            name = make_id("pv") + ".tar"
            if existing_id:
                dataset = training.exported_datasets.get(existing_id)
                if not dataset or dataset["purpose"] != "preference":
                    raise ServiceError(409, "RL 数据集已变化，请重新预览")
                folder = exporter.verify_preference_pool(dataset)
                # Use the first export's actual IDs. Never assign IDs based on winner/loser order.
                saved = _read_member(folder, dataset["preference_versions"][0], "export_items.jsonl")
                ids = {entry["candidate_id"]: entry["sample_id"] for entry in map(json.loads, saved.splitlines())}
                for sample in selection.samples:
                    sample["sample_id"] = ids[sample["candidate_id"]]
                if saved != _jsonl(_mapping(selection)):
                    raise ServiceError(409, "原数据集的图文映射与本次选择不一致")
                staged = staging / name
                destination = folder / "versions" / name
                version_path = staged
            else:
                root = exporter.settings.train_work_root.resolve()
                for sample in selection.samples:
                    sample["image_path"] = str(root / "generated" / sample["generated_image_id"] / "image.png")
                dataset = exporter.write_package(
                    staging, display_name.strip(), selection.samples, collection_ids=[], filter_rules={},
                    target_shard_bytes=target_shard_bytes, preference=True,
                )
                staged = staging
                destination = Path(dataset["mount_dir"])
                (staging / "versions").mkdir()
                version_path = staging / "versions" / name
            version = _write_version(exporter, version_path, dataset, selection, display_name.strip())
            dataset_id, version_id, reused = _publish(
                exporter, selection, dataset, version, staged, destination, reused=bool(existing_id),
            )
    except (OSError, tarfile.TarError) as exc:
        raise ServiceError(409, "无法写入 RL 数据集，请检查磁盘空间和目录权限") from exc

    return {"dataset": training.exported_datasets.get(dataset_id), "version_id": version_id, "reused": reused}
